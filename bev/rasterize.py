"""World ↔ BEV-grid geometry and drawing primitives (pure numpy; no CARLA), see docs/concepts/bev.md.

Grid convention (D-024): ego-centred, ego facing UP. Row 0 is the far front edge, column 0 the left
edge. The ego's reference point (bbox centre) sits at row `ego_row` = H - back_m / res (a small rear margin so
vehicles approaching from behind are visible for lane changes) and column W / 2.

CARLA's world frame is left-handed (y points right), so with yaw ψ the ego-frame coordinates of a world offset
(dx, dy) are:    forward f =  cos ψ · dx + sin ψ · dy,     right r = −sin ψ · dx + cos ψ · dy
(the same rotation as control/pure_pursuit.py). Then  row = ego_row − f / res,  col = W/2 + r / res.
A point 10 m ahead is 20 rows above the ego at 0.5 m/cell; a point 2 m to the RIGHT is 4 columns to the right.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GridSpec:
    res: float = 0.5  # [m / cell]
    height: int = 160  # cells along the ego's forward axis (80 m)
    width: int = 96  # cells across (48 m, ±24 m)
    back_m: float = 16.0  # metres visible behind the ego reference point (→ 64 m ahead)

    @property
    def ego_row(self) -> float:
        return self.height - self.back_m / self.res

    @property
    def ego_col(self) -> float:
        return self.width / 2.0

    @property
    def radius_m(self) -> float:
        """Distance from the ego to the farthest grid corner: anything beyond can be culled before drawing."""
        front = self.ego_row * self.res
        return float(np.hypot(max(front, self.back_m), self.width * self.res / 2.0))


def world_to_ego(xy: np.ndarray, ego_x: float, ego_y: float, ego_yaw: float) -> np.ndarray:
    """(N, 2) world → (N, 2) ego frame [forward, right] in metres."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    d = xy - (ego_x, ego_y)
    c, s = np.cos(ego_yaw), np.sin(ego_yaw)
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], axis=1)


def ego_to_grid(fr: np.ndarray, spec: GridSpec) -> np.ndarray:
    """(N, 2) ego [forward, right] metres → (N, 2) continuous grid [row, col]."""
    fr = np.asarray(fr, dtype=float).reshape(-1, 2)
    return np.stack([spec.ego_row - fr[:, 0] / spec.res, spec.ego_col + fr[:, 1] / spec.res], axis=1)


def world_to_grid(xy: np.ndarray, ego_x: float, ego_y: float, ego_yaw: float, spec: GridSpec) -> np.ndarray:
    return ego_to_grid(world_to_ego(xy, ego_x, ego_y, ego_yaw), spec)


def grid_to_ego(rc: np.ndarray, spec: GridSpec) -> np.ndarray:
    """Inverse of ego_to_grid (cell centres are at integer + 0.5)."""
    rc = np.asarray(rc, dtype=float).reshape(-1, 2)
    return np.stack([(spec.ego_row - rc[:, 0]) * spec.res, (rc[:, 1] - spec.ego_col) * spec.res], axis=1)


def box_corners(x: float, y: float, yaw: float, half_length: float, half_width: float) -> np.ndarray:
    """(4, 2) world corners of an oriented box (CARLA frame: +y is to the right of +x)."""
    c, s = np.cos(yaw), np.sin(yaw)
    loc = np.array([[half_length, half_width], [half_length, -half_width],
                    [-half_length, -half_width], [-half_length, half_width]])
    return np.stack([x + c * loc[:, 0] - s * loc[:, 1], y + s * loc[:, 0] + c * loc[:, 1]], axis=1)


def fill_convex(ch: np.ndarray, polys_rc: list[np.ndarray], value: float = 1.0) -> None:
    """Fill CONVEX polygons (continuous [row, col] grid coords) into `ch` (H, W) in place.

    A cell is filled iff its CENTRE (i + 0.5, j + 0.5) lies inside the polygon. Why not cv2.fillPoly: it always
    includes the boundary row/column on both sides, inflating every box by up to one cell (0.5 m), which would
    bias collision checks and the learned-BEV IoU (measured: a 4 × 2 m box became 4.5 × 2.5 m).
    Everything we draw is convex (oriented boxes, lane-segment quads, line-segment quads).
    """
    H, W = ch.shape
    for p in polys_rc:
        p = np.asarray(p, dtype=float)
        if len(p) < 3:
            continue
        r0, r1 = max(0, int(np.floor(p[:, 0].min()))), min(H, int(np.ceil(p[:, 0].max())))
        c0, c1 = max(0, int(np.floor(p[:, 1].min()))), min(W, int(np.ceil(p[:, 1].max())))
        if r0 >= r1 or c0 >= c1:
            continue
        rr, cc = np.mgrid[r0:r1, c0:c1]
        pr, pc = rr + 0.5, cc + 0.5
        e = np.roll(p, -1, axis=0) - p  # edge vectors
        cross = e[:, 0, None, None] * (pc[None] - p[:, 1, None, None]) - e[:, 1, None, None] * (pr[None] - p[:, 0, None, None])
        inside = np.all(cross >= 0, axis=0) | np.all(cross <= 0, axis=0)
        ch[r0:r1, c0:c1][inside] = value


def segment_quads(line_rc: np.ndarray, width_cells: float) -> list[np.ndarray]:
    """A polyline as one thin rectangle per segment (so lines use the same exact centre rule)."""
    line_rc = np.asarray(line_rc, dtype=float)
    quads = []
    for a, b in itertools.pairwise(line_rc):
        d = b - a
        n = np.hypot(*d)
        if n < 1e-9:
            continue
        perp = np.array([-d[1], d[0]]) / n * (width_cells / 2.0)
        quads.append(np.array([a + perp, b + perp, b - perp, a - perp]))
    return quads


def draw_polylines(ch: np.ndarray, lines_rc: list[np.ndarray], width_cells: float = 1.0, value: float = 1.0) -> None:
    fill_convex(ch, [q for line in lines_rc for q in segment_quads(line, width_cells)], value)
