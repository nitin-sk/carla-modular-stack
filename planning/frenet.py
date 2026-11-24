"""Frenet frame along the route centre line (docs/concepts/frenet_lattice.md).

Frenet coordinates describe a position by
  s  arc length along the reference line (the route), and
  d  signed lateral offset from it, POSITIVE TO THE RIGHT (CARLA's y-right frame; same sign as the route CTE).
Planning in (s, d) turns "follow the road" into "keep d ≈ 0" and "change lane" into "move d by one lane width",
on any road shape. The price is the conversion back to x/y, and the curvature term below.

Key relations (θ(s) = route heading, κ(s) = route curvature, positive = turning right; n(s) = right normal):
  position:   p(s, d) = r(s) + d · n(s),    n = (−sin θ, cos θ)
  speeds:     ṡ = v cos Δψ / (1 − κ d),     ḋ = v sin Δψ,     Δψ = ψ_vehicle − θ(s)
The factor 1/(1 − κ d): on a right-hand bend (κ > 0) a car offset to the right (d > 0) is on the inside and
covers less route arc length per metre driven… so ṡ is larger than v cos Δψ. Example: R = 50 m bend, d = 2 m →
1 − κd = 0.96, so 10 m/s of travel advances s by 10.4 m/s.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.types import Route
from planning.route import project


@dataclass(frozen=True)
class FrenetState:
    s: float
    s_d: float  # ṡ [m/s]
    s_dd: float  # s̈ [m/s²]
    d: float
    d_d: float  # ḋ [m/s]
    d_dd: float  # d̈ [m/s²]


class ReferenceLine:
    """The route as a Frenet reference: position, heading and curvature as functions of s."""

    def __init__(self, route: Route):
        self.route = route
        dx = np.gradient(route.xy[:, 0], route.s)
        dy = np.gradient(route.xy[:, 1], route.s)
        self.theta = np.unwrap(np.arctan2(dy, dx))  # CARLA yaw convention (clockwise from +x)

    @property
    def length(self) -> float:
        return self.route.length

    def heading(self, s):
        return np.interp(s, self.route.s, self.theta)

    def kappa(self, s):
        return np.interp(s, self.route.s, self.route.kappa)

    def to_cartesian(self, s, d) -> np.ndarray:
        """(N,) s, d → (N, 2) world xy. s is clamped to [0, length] (extrapolated straight beyond the end)."""
        s, d = np.atleast_1d(np.asarray(s, float)), np.atleast_1d(np.asarray(d, float))
        L = self.length
        sc = np.clip(s, 0.0, L)
        x = np.interp(sc, self.route.s, self.route.xy[:, 0])
        y = np.interp(sc, self.route.s, self.route.xy[:, 1])
        th = self.heading(sc)
        extra = s - sc  # beyond either end: continue along the end heading
        x, y = x + extra * np.cos(th), y + extra * np.sin(th)
        return np.stack([x - d * np.sin(th), y + d * np.cos(th)], axis=1)

    def from_cartesian(self, x: float, y: float, yaw: float, v: float, a: float = 0.0,
                       start: int = 0, window: int | None = None) -> tuple[FrenetState, int]:
        """Vehicle state → Frenet state (+ the route segment index, to seed the next search window).
        Accelerations use the small-angle approximation (s̈ ≈ a cos Δψ, d̈ ≈ a sin Δψ): good enough to seed a
        replan every 50 ms; the planner never integrates them forward."""
        pr = project(self.route.xy, self.route.s, (x, y), start=start, window=window)
        th, k = float(self.heading(pr.s)), float(self.kappa(pr.s))
        dpsi = yaw - th
        dpsi = (dpsi + np.pi) % (2 * np.pi) - np.pi
        denom = max(1.0 - k * pr.cte, 0.1)  # guard: |κd| → 1 means the car is at the centre of curvature
        return FrenetState(s=pr.s, s_d=v * np.cos(dpsi) / denom, s_dd=a * np.cos(dpsi),
                           d=pr.cte, d_d=v * np.sin(dpsi), d_dd=a * np.sin(dpsi)), pr.index


def path_kinematics(xy: np.ndarray, t: np.ndarray) -> dict[str, np.ndarray]:
    """Heading, speed, curvature and acceleration of a sampled Cartesian trajectory (finite differences).

    Curvature κ = (ẋ ÿ − ẏ ẍ) / v³ (sign: positive = turning right in CARLA's frame)."""
    vx, vy = np.gradient(xy[:, 0], t), np.gradient(xy[:, 1], t)
    ax, ay = np.gradient(vx, t), np.gradient(vy, t)
    v = np.hypot(vx, vy)
    kappa = (vx * ay - vy * ax) / np.maximum(v, 0.1) ** 3
    return {"yaw": np.arctan2(vy, vx), "v": v, "kappa": np.where(v > 0.1, kappa, 0.0), "a": np.gradient(v, t)}
