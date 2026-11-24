"""Route handling: densify/resample the global plan, project the ego onto it, compute curvature.

Why not use the route Bench2Drive's agent base class gives us? `set_global_plan` downsamples to
~one point per 50 m (closed_loop_eval.md, gotcha 3). Pure pursuit with a 5–15 m look-ahead
needs a dense path, so the agent keeps the dense 1 m plan the evaluator built with CARLA's
GlobalRoutePlanner (D-007) and this module turns it into a clean, uniformly spaced polyline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.types import Route

MIN_SEGMENT = 1e-3  # [m] points closer than this are duplicates (trace joins repeat a point)


def resample_polyline(xy: np.ndarray, step: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Resample a polyline to uniform arc-length spacing `step`, keeping both endpoints.

    Uniform spacing makes "the point L_d metres ahead" an index lookup and keeps finite-difference
    curvature well-conditioned (a 1 cm segment next to a 2 m one gives garbage headings).

    Returns (xy_uniform (K, 2), s (K,)), with s[0] = 0 and s[-1] = total length.
    """
    xy = np.asarray(xy, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2:
        raise ValueError(f"need an (N>=2, 2) polyline, got shape {xy.shape}")
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    keep = np.concatenate([[True], seg > MIN_SEGMENT])  # drop duplicates
    xy = xy[keep]
    if len(xy) < 2:
        raise ValueError("polyline has zero length after removing duplicate points")
    s_raw = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    n = max(int(np.floor(s_raw[-1] / step)), 1)
    s_new = np.arange(n + 1) * step
    if s_raw[-1] - s_new[-1] > 1e-9:  # keep the exact endpoint (the goal)
        s_new = np.append(s_new, s_raw[-1])
    out = np.column_stack([np.interp(s_new, s_raw, xy[:, 0]), np.interp(s_new, s_raw, xy[:, 1])])
    return out, s_new


def curvature(xy: np.ndarray, s: np.ndarray, smooth_m: float = 5.0) -> np.ndarray:
    """Signed curvature kappa = d(heading)/ds [1/m]; positive = turning right in CARLA's frame.

    Heading comes from consecutive points; the derivative is smoothed with a moving average of
    ~`smooth_m` metres because lane-centre waypoints have small zig-zags that would otherwise
    show up as spiky curvature (and spiky speed limits from the v <= sqrt(a_lat / kappa) rule).
    """
    if len(xy) < 3:
        return np.zeros(len(xy))
    d = np.diff(xy, axis=0)
    heading = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))  # atan2(dy, dx): CARLA's yaw convention
    ds = np.diff(s)
    k_seg = np.diff(heading) / (0.5 * (ds[1:] + ds[:-1]))  # at interior points 1..N-2
    k = np.concatenate([[k_seg[0]], k_seg, [k_seg[-1]]])
    w = max(round(smooth_m / max(float(np.median(ds)), 1e-6)), 1)
    if w > 1:
        k = np.convolve(np.pad(k, (w // 2, w - 1 - w // 2), mode="edge"), np.ones(w) / w, mode="valid")
    return k


def build_route(xy: np.ndarray, step: float = 1.0) -> Route:
    """Dense world-coordinate plan → uniformly resampled Route with curvature."""
    pts, s = resample_polyline(xy, step)
    return Route(xy=pts, s=s, kappa=curvature(pts, s))


@dataclass
class Projection:
    index: int  # index of the segment start on the route
    s: float  # arc length of the projected point [m]
    cte: float  # signed cross-track error [m], positive = ego is RIGHT of the path (CARLA frame)
    dist: float  # unsigned distance to the path [m]


def project(xy: np.ndarray, s: np.ndarray, p: tuple[float, float], start: int = 0,
            window: int | None = None) -> Projection:
    """Project point `p` onto the polyline, searching segments [start, start + window).

    The search window matters: Town12/13 routes can pass near themselves again (loops, overpasses,
    returning on the opposite lane). A global nearest-point search can jump to a later part of the
    route and make the ego "skip ahead". Callers pass the previous index as `start`.
    """
    n_seg = len(xy) - 1
    lo = min(max(start, 0), n_seg - 1)
    hi = n_seg if window is None else min(lo + window, n_seg)
    a = xy[lo:hi]
    b = xy[lo + 1:hi + 1]
    ab = b - a
    ap = np.asarray(p, dtype=np.float64) - a
    ab2 = np.einsum("ij,ij->i", ab, ab)
    t = np.clip(np.einsum("ij,ij->i", ap, ab) / np.maximum(ab2, 1e-12), 0.0, 1.0)
    foot = a + t[:, None] * ab
    d2 = np.sum((np.asarray(p) - foot) ** 2, axis=1)
    i = int(np.argmin(d2))
    seg_len = np.sqrt(ab2[i])
    # 2-D cross product (segment × (p − a)): positive when p is to the RIGHT in CARLA's y-right frame.
    cross = ab[i, 0] * ap[i, 1] - ab[i, 1] * ap[i, 0]
    cte = float(cross / max(seg_len, 1e-12))
    return Projection(index=lo + i, s=float(s[lo + i] + t[i] * seg_len), cte=cte, dist=float(np.sqrt(d2[i])))


def point_at(xy: np.ndarray, s: np.ndarray, s_query: float) -> np.ndarray:
    """Interpolated point at arc length `s_query` (clamped to the polyline's ends)."""
    sq = float(np.clip(s_query, s[0], s[-1]))
    return np.array([np.interp(sq, s, xy[:, 0]), np.interp(sq, s, xy[:, 1])])
