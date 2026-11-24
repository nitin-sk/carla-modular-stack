"""B0 "planner": follow the route centre line with a curvature- and decel-aware speed profile.

No obstacles, no lane changes, no BEV. B0 is the baseline that only knows the route.
The speed profile is the part worth understanding, because the lattice planner (Phase 2) reuses it:

  1. cap:      v_i <= v_cap                                   (speed limit / config)
  2. curves:   v_i <= sqrt(a_lat_max / |kappa_i|)               (lateral accel a = v^2 * kappa)
  3. backward: v_i <= sqrt(v_{i+1}^2 + 2 * a_dec * ds)         (be able to slow down in time)

Step 3 is a backward pass: it propagates "you must be slow HERE" backwards, so braking
starts before the curve instead of inside it. Worked example: a curve with R = 15 m and
a_lat_max = 2 m/s^2 allows sqrt(2 * 15) = 5.5 m/s. Coming from 13.9 m/s (50 km/h) with
a_dec = 2.5 m/s^2, braking must start (13.9^2 - 5.5^2) / (2 * 2.5) = 32.6 m before it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.types import BEV, EgoState, Route, Trajectory
from planning.route import project


@dataclass
class RouteFollowConfig:
    horizon_m: float = 60.0  # how much path ahead to hand the controller
    behind_m: float = 2.0  # keep a little path behind the projection (the rear axle is behind the centre)
    v_max: float = 8.33  # [m/s] cap when no speed limit is known (30 km/h)
    v_hard_max: float = 20.0  # [m/s] never exceed, whatever the speed limit says (72 km/h)
    use_speed_limit: bool = True
    a_lat_max: float = 2.0  # [m/s^2] comfortable lateral acceleration
    a_dec: float = 2.5  # [m/s^2] comfortable deceleration for the backward pass
    search_window: int = 60  # [route points ≈ m] how far ahead to look when tracking progress


def speed_profile(s: np.ndarray, kappa: np.ndarray, v_cap: float, a_lat_max: float, a_dec: float,
                  stop_at_end: bool = False) -> np.ndarray:
    """Steps 1–3 of the module docstring. Shared with the lattice planner (its speed reference), so B0 → B1
    changes the planner, not the speed policy."""
    v = np.minimum(v_cap, np.sqrt(a_lat_max / np.maximum(np.abs(kappa), 1e-4)))
    if stop_at_end:
        v[-1] = 0.0  # the route ends inside the horizon: plan to stop at the goal
    ds = np.diff(s)
    for i in range(len(v) - 2, -1, -1):  # backward pass
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2.0 * a_dec * ds[i]))
    return v


class RouteFollower:
    """Implements the Planner protocol. Stateful: remembers progress along the route."""

    def __init__(self, cfg: RouteFollowConfig):
        self.cfg = cfg
        self._idx: int | None = None  # last projected segment index on the route

    def plan(self, bev: BEV | None, ego: EgoState, route: Route) -> Trajectory:
        c = self.cfg
        # First tick: global search (ego spawns at the route start). Afterwards: windowed,
        # so an overlapping later part of the route can't capture us (tests/test_route.py).
        if self._idx is None:
            proj = project(route.xy, route.s, (ego.x, ego.y))
        else:
            proj = project(route.xy, route.s, (ego.x, ego.y), start=max(self._idx - 2, 0), window=c.search_window)
        self._idx = proj.index

        s0 = max(proj.s - c.behind_m, 0.0)
        s1 = min(proj.s + c.horizon_m, route.length)
        i0 = int(np.searchsorted(route.s, s0, side="right")) - 1
        i1 = int(np.searchsorted(route.s, s1, side="left"))
        i0, i1 = max(i0, 0), min(max(i1, i0 + 1), len(route.s) - 1)
        xy = route.xy[i0:i1 + 1]
        s = route.s[i0:i1 + 1] - route.s[i0]
        kappa = route.kappa[i0:i1 + 1]

        v_cap = c.v_max
        if c.use_speed_limit and ego.speed_limit is not None and ego.speed_limit > 0:
            v_cap = ego.speed_limit
        v_cap = min(v_cap, c.v_hard_max)
        v = speed_profile(s, kappa, v_cap, c.a_lat_max, c.a_dec, stop_at_end=(i1 == len(route.s) - 1))

        return Trajectory(xy=xy, s=s, v=v, id=0,
                          info={"route_s": proj.s, "route_len": route.length, "cte": proj.cte, "v_cap": v_cap})
