"""Lane-following prediction of other vehicles (D-032; a deliberate departure from the spec's constant velocity).

Why: constant-velocity (CV) extrapolation is a straight line. On curves it leaves the road, and at junctions it
crosses lanes the car will never use. In the B1 smoke tests an unprotected left turn (route 334, Town07) never
found a gap: every oncoming car's straight line passed through the spot where the ego waited.

Method (per moving vehicle, every tick):
  1. Snap: nearest driving-lane waypoint (real z, D-014) whose direction matches the vehicle's heading within
     `max_heading_err`; the opposite-direction neighbour lanes are tried too. No match → None (caller uses CV).
  2. Propagate: walk the lane centre line with `wp.next(step)` for v · horizon metres; at junctions `next()` returns
     several successors → one branch per successor (breadth-first, at most `max_branches` in total).
  3. Each branch is a polyline that starts at the vehicle's CURRENT position and joins the centre line at the first
     waypoint ahead, with cumulative arc length; the vehicle is placed at distance v · t along it.

Uses only the map + the object's pose and speed, so the same function serves the oracle (B1–B3) and, with the HD map,
a tracker (B4/B5). Privileged under the `oracle_bev` label as long as the map is.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import carla
import numpy as np


@dataclass(frozen=True)
class PredictionConfig:
    step: float = 2.0  # [m] waypoint spacing along lanes
    max_heading_err: float = math.radians(45.0)
    max_lateral_err: float = 2.5  # [m] vehicle centre to lane centre
    max_branches: int = 4
    min_length: float = 10.0  # [m] always predict at least this far (slow vehicles still occupy the lane ahead)


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def snap(cmap: carla.Map, x: float, y: float, z: float, yaw: float, cfg: PredictionConfig) -> carla.Waypoint | None:
    wp = cmap.get_waypoint(carla.Location(x=x, y=y, z=z), project_to_road=True, lane_type=carla.LaneType.Driving)
    if wp is None:
        return None
    cands = [wp]
    for nb in (wp.get_left_lane(), wp.get_right_lane()):
        if nb is not None and nb.lane_type == carla.LaneType.Driving:
            cands.append(nb)
    best, best_err = None, None
    for c in cands:
        loc = c.transform.location
        lat = math.hypot(loc.x - x, loc.y - y)
        err = abs(_wrap(math.radians(c.transform.rotation.yaw) - yaw))
        if err <= cfg.max_heading_err and lat <= cfg.max_lateral_err and (best_err is None or lat < best_err):
            best, best_err = c, lat
    return best


def lane_paths(cmap: carla.Map, x: float, y: float, z: float, yaw: float, speed: float, horizon_s: float,
               cfg: PredictionConfig | None = None) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """Branches as (xy (N, 2), cumulative arc length s (N,)) starting at the vehicle; None → use CV."""
    cfg = cfg or PredictionConfig()
    wp = snap(cmap, x, y, z, yaw, cfg)
    if wp is None:
        return None
    length = max(speed * horizon_s, cfg.min_length) + cfg.step
    # first point ahead on the centre line (don't start "behind" the car on its own lane)
    nxt = wp.next(cfg.step)
    if not nxt:
        return None
    frontier = [([(x, y)], n, 0.0) for n in nxt[: cfg.max_branches]]
    done: list[list[tuple[float, float]]] = []
    while frontier:
        pts, w, dist = frontier.pop(0)
        loc = w.transform.location
        dist += math.hypot(loc.x - pts[-1][0], loc.y - pts[-1][1])
        pts = [*pts, (loc.x, loc.y)]
        if dist >= length:
            done.append(pts)
            continue
        succ = w.next(cfg.step)
        if not succ:
            done.append(pts)
            continue
        room = cfg.max_branches - len(done) - len(frontier)
        for i, n in enumerate(succ[: max(1, room)]):
            frontier.append((pts if i == 0 else list(pts), n, dist))
    out = []
    for pts in done:
        xy = np.asarray(pts, float)
        s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
        out.append((xy, s))
    return out


def positions_at(path: tuple[np.ndarray, np.ndarray], dist: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """x, y, yaw at arc distances `dist` (any shape) along a branch; beyond the end: held at the end."""
    xy, s = path
    d = np.clip(dist, 0.0, s[-1])
    x, y = np.interp(d, s, xy[:, 0]), np.interp(d, s, xy[:, 1])
    seg_yaw = np.arctan2(np.diff(xy[:, 1]), np.diff(xy[:, 0])) if len(xy) > 1 else np.zeros(1)
    idx = np.clip(np.searchsorted(s, d, side="right") - 1, 0, len(seg_yaw) - 1)
    return x, y, seg_yaw[idx]
