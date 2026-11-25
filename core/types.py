"""Shared data types and the four fixed module interfaces.

Every module talks through these types, so implementations can be swapped via config
(e.g. oracle vs learned BEV, pure pursuit vs MPC) without touching anything else.

Frame convention everywhere: CARLA world frame (left-handed: x forward/east, **y right/south**,
z up; yaw in radians measured from +x towards +y, i.e. clockwise seen from above).
Positive steer = right. See docs/concepts/carla_basics.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class EgoState:
    """Ego vehicle state at one simulation tick (ground truth pose; see D-008)."""

    x: float  # [m] CARLA world, actor (bounding-box) centre
    y: float  # [m]
    yaw: float  # [rad]
    speed: float  # [m/s] signed forward speed (negative = reversing)
    t: float  # [s] simulation time
    frame: int = 0
    speed_limit: float | None = None  # [m/s] posted limit at the ego's position, if known


@dataclass
class Route:
    """The global route as a dense, uniformly resampled polyline (see planning/route.py)."""

    xy: np.ndarray  # (N, 2) float64 [m]
    s: np.ndarray  # (N,) arc length from the start [m], strictly increasing
    kappa: np.ndarray  # (N,) signed curvature [1/m], positive = turning right (CARLA frame)
    # the dense plan as received, before resampling: lane changes are still visible there as one ~3.5 m sideways
    # step (GlobalRoutePlanner), which resampling would smear into a diagonal (D-036)
    raw_xy: np.ndarray | None = None

    @property
    def length(self) -> float:
        return float(self.s[-1])


@dataclass
class Trajectory:
    """What the planner hands the controller: a path with a target speed at every point."""

    xy: np.ndarray  # (M, 2) [m]
    s: np.ndarray  # (M,) arc length along this trajectory [m], s[0] = 0 at the first point
    v: np.ndarray  # (M,) target speed [m/s]
    id: int = 0  # candidate id (the lattice planner logs which candidate was chosen)
    info: dict[str, Any] = field(default_factory=dict)  # debugging: cost terms, overrides, …


@dataclass(frozen=True)
class Control:
    """Actuator command in CARLA's ranges."""

    steer: float  # [-1, 1], positive = right
    throttle: float  # [0, 1]
    brake: float  # [0, 1]


@dataclass
class SensorFrame:
    """Raw sensor data for one tick: {sensor_id: payload} as delivered by the leaderboard."""

    data: dict[str, Any]
    frame: int
    t: float


@dataclass
class BEV:
    """Bird's-eye-view grid, ego-centred, ego at bottom-centre facing up (Phase 2, bev.md)."""

    grid: np.ndarray  # (C, H, W) float32 in [0, 1]
    resolution: float  # [m / cell]
    channels: tuple[str, ...]
    # Other actors with velocity, for constant-velocity prediction (D-024): simulator truth for the oracle (B1–B3),
    # tracker output from the grid for the learned BEV (B4/B5, Phase 3). World frame.
    objects: list[Track] = field(default_factory=list)


@dataclass(frozen=True)
class Track:
    """A tracked object with estimated velocity (Phase 3, planning/tracking.py)."""

    id: int
    x: float
    y: float
    vx: float
    vy: float
    length: float
    width: float
    kind: str  # "vehicle" | "pedestrian" | "cyclist" | "static"
    yaw: float = 0.0  # [rad] heading (CARLA frame), for oriented-box prediction (D-024)
    # Lane-following prediction (D-032): branches as (xy (N, 2), cumulative arc length (N,)) starting at the object.
    # Empty → constant-velocity prediction.
    paths: tuple = ()


# ---- The four fixed interfaces (structural typing: any class with this method fits) ----

class BEVProvider(Protocol):
    def get(self, sensors: SensorFrame, ego: EgoState) -> BEV: ...


class Planner(Protocol):
    def plan(self, bev: BEV | None, ego: EgoState, route: Route) -> Trajectory: ...


class SafetyLayer(Protocol):
    def check(self, traj: Trajectory, bev: BEV | None, tracks: list[Track], ego: EgoState) -> Trajectory: ...


class Controller(Protocol):
    def step(self, traj: Trajectory, ego: EgoState) -> Control: ...
