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
    return Route(xy=pts, s=s, kappa=curvature(pts, s), raw_xy=np.asarray(xy, dtype=np.float64))


# peak |σ''| of the quintic smoothstep σ(u) = 10u³ − 15u⁴ + 6u⁵ (at u = 1/2 ± 1/(2√3)): 10/√3
_SIGMA_DD_MAX = 10.0 / np.sqrt(3.0)


def lane_change_length(w: float, v: float, a_lat: float = 1.0, l_min: float = 10.0) -> float:
    """Distance over which to spread a lateral shift of w metres driven at v m/s (D-036).

    A quintic smoothstep d(s) = w σ(s/L) driven at speed v has lateral acceleration v² d''(s) ≤ v² |w| 5.77 / L²,
    so L = v √(5.77 |w| / a_lat) caps it at a_lat. Example: w = 3.5 m, v = 8.33 m/s (30 km/h), a_lat = 1 m/s² →
    L ≈ 37 m and peak path curvature 5.77·3.5/37² ≈ 0.015 1/m (the planner's limit is 0.25)."""
    return max(l_min, v * float(np.sqrt(_SIGMA_DD_MAX * abs(w) / a_lat)))


def smooth_lane_changes(xy: np.ndarray, v: float, a_lat: float = 1.0, l_min: float = 10.0,
                        jump_min: float = 1.5) -> tuple[np.ndarray, list[dict]]:
    """Replace GlobalRoutePlanner's lane-change JUMPS with smooth quintic shifts (D-036).

    Why: the evaluator's dense plan (1 m hops) encodes a lane change as ONE step of ~3.5 m sideways (26023: 5.3 m at
    −41°). As a Frenet reference that's a ~40° kink, so every lattice candidate, including d = 0, fails the
    curvature check and the car stops for good before it (B1 v2: 26023, 36792).
    Detection: with 1 m hops a genuine road step can't move > jump_min sideways, so a step whose component normal to
    the previous heading exceeds it is a lane change. Each jump k (shift w_k at arc s_k) is spread over
    L_k = lane_change_length(w_k, v) centred on s_k (clipped to start at s = 0): points before the jump move
    towards the new lane by σ w, points after it move back by (1 − σ) w, along their local normals, so outside the
    window the path is exactly the original lane geometry. Consecutive changes (36792: two in 5 m) superpose.
    Returns (new dense xy, [{"s", "w", "L"} per jump]). Assumes lanes are locally parallel within each window.
    """
    xy = np.asarray(xy, dtype=np.float64)
    keep = np.concatenate([[True], np.hypot(*np.diff(xy, axis=0).T) > 0.05])  # GRP emits duplicate points
    xy = xy[keep]
    if len(xy) < 3:
        return xy, []
    seg = np.diff(xy, axis=0)
    hseg = np.arctan2(seg[:, 1], seg[:, 0])
    jumps, s_pt, href = [], np.zeros(len(xy)), hseg[0]
    h_good = hseg.copy()
    for i, (dx, dy) in enumerate(seg):
        t, n = np.array([np.cos(href), np.sin(href)]), np.array([-np.sin(href), np.cos(href)])
        lat, along = dx * n[0] + dy * n[1], dx * t[0] + dy * t[1]
        if abs(lat) > jump_min:
            jumps.append((i, float(lat)))
            h_good[i] = href  # the jump's own direction is not the road's
            s_pt[i + 1] = s_pt[i] + max(along, 0.0)
        else:
            href = hseg[i]
            s_pt[i + 1] = s_pt[i] + np.hypot(dx, dy)
    if not jumps:
        return xy, []
    # per-point heading from the adjacent non-jump segments → left-of-path normal (same convention as above)
    h_pt = np.concatenate([[h_good[0]], h_good])
    nrm = np.stack([-np.sin(h_pt), np.cos(h_pt)], axis=1)
    # consecutive changes closer than one manoeuvre (36792: two left changes 1.7 m apart) share ONE window sized
    # for their total shift, so lateral acceleration stays at a_lat (separate windows would superpose to 2 a_lat)
    centres = [0.5 * (s_pt[i] + s_pt[i + 1]) for i, _ in jumps]
    groups: list[list[int]] = [[0]]
    for k in range(1, len(jumps)):
        prev = groups[-1]
        w_tot = sum(jumps[j][1] for j in prev) + jumps[k][1]
        if centres[k] - centres[prev[0]] < lane_change_length(w_tot, v, a_lat, l_min) / 2:
            prev.append(k)
        else:
            groups.append([k])
    out, info = xy.copy(), []
    for g in groups:
        L = lane_change_length(sum(jumps[k][1] for k in g), v, a_lat, l_min)
        sk = float(np.mean([centres[k] for k in g]))
        s0 = max(sk - L / 2, 0.0)
        for k in g:
            i, w = jumps[k]
            u = np.clip((s_pt - s0) / L, 0.0, 1.0)
            sig = u ** 3 * (10 - 15 * u + 6 * u ** 2)
            shift = np.where(np.arange(len(xy)) <= i, sig * w, -(1.0 - sig) * w)
            out += shift[:, None] * nrm
            info.append({"s": float(centres[k]), "w": w, "L": float(L), "group_s": sk, "s0": float(s0)})
    return out, info


def lane_change_shift(info: list[dict], s) -> np.ndarray:
    """Lateral shift [m] that smooth_lane_changes added to the reference at arc length s, relative to the lane
    the route STARTS in (0 before any change, Σw after all of them). Physical offset from the original route lanes =
    lane_change_shift(s) + d. Used to judge 'stays in my lane' physically, not against the smoothed reference
    (D-036 update). s is the smoothed route's arc length; its difference from the raw arc length is ~0.2 m per change."""
    s = np.asarray(s, dtype=np.float64)
    q = np.zeros_like(s)
    for j in info:
        u = np.clip((s - j["s0"]) / j["L"], 0.0, 1.0)
        q += j["w"] * u ** 3 * (10 - 15 * u + 6 * u ** 2)
    return q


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
