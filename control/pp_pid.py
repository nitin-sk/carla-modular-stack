"""Pure pursuit (lateral) + PID (longitudinal) controller: the B0/B1 Controller.

The steering geometry itself is Nitin's `control.pure_pursuit.pure_pursuit_steer`. This module
does everything around it: where the rear axle is, which look-ahead point to chase, how to turn
a wheel angle into CARLA's [-1, 1] steer, and how to turn the PID output into throttle/brake.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from control import pure_pursuit  # module import (not `from … import fn`), so tests can substitute it
from control.pid import PID, PIDConfig
from core.types import Control, EgoState, Trajectory
from planning.route import point_at, project


@dataclass(frozen=True)
class VehicleGeometry:
    wheelbase: float  # [m] front-to-rear axle
    rear_offset: float  # [m] rear axle position along the forward axis, relative to the actor location (< 0)
    max_steer: float  # [rad] max front-wheel angle (steer = 1.0 ↔ this angle)


@dataclass
class PPPIDConfig:
    lookahead_gain: float = 0.8  # [s] L_d = gain * speed ("time headway" look-ahead)
    lookahead_min: float = 4.0  # [m]
    lookahead_max: float = 20.0  # [m]
    pid: PIDConfig = field(default_factory=lambda: PIDConfig(kp=0.25, ki=0.05, kd=0.02, i_limit=0.3))
    throttle_max: float = 0.75
    brake_gain: float = 1.0  # brake = gain * (-u)
    brake_deadband: float = 0.05  # -deadband < u < 0 → coast (stops throttle/brake flicker)
    stop_speed: float = 0.3  # [m/s] below this with target ≈ 0: hold the brake
    hold_brake: float = 0.6
    dt: float = 0.05  # [s] simulation step
    # D-041 (B2): when a stop is commanded (v_target < 0.05) while still rolling, never throttle: drop any positive
    # integral (wound up during a slow approach, it outweighed the small negative P term: D-038's creep) and brake
    # at least stop_brake_min. Off by default so B0/B1 stay byte-identical.
    no_throttle_when_stopping: bool = False
    stop_brake_min: float = 0.2

    def __post_init__(self):
        if isinstance(self.pid, dict):  # from YAML
            self.pid = PIDConfig(**self.pid)


class LongitudinalPID:
    """Speed PID → throttle/brake (deadband, hold brake at standstill). Shared by pure pursuit (B0/B1) and the MPC
    (B2), which feeds it the speed its own plan reaches shortly ahead, so B1 → B2 changes nothing here."""

    def __init__(self, cfg: PPPIDConfig):
        self.cfg = cfg
        self.pid = PID(cfg.pid)

    def __call__(self, v_target: float, speed: float) -> tuple[float, float]:
        c = self.cfg
        if v_target < 0.05 and abs(speed) < c.stop_speed:
            self.pid.reset()  # standing still on purpose: don't let the integrator wind up
            return 0.0, c.hold_brake
        if c.no_throttle_when_stopping and v_target < 0.05:
            self.pid._i = min(self.pid._i, 0.0)
            u = self.pid.step(v_target, speed, c.dt)
            return 0.0, float(min(max(c.brake_gain * -u, c.stop_brake_min), 1.0))
        u = self.pid.step(v_target, speed, c.dt)
        if u >= 0.0:
            return min(u, c.throttle_max), 0.0
        if u > -c.brake_deadband:
            return 0.0, 0.0
        return 0.0, float(min(c.brake_gain * -u, 1.0))


class PurePursuitPID:
    """Implements the Controller protocol."""

    def __init__(self, cfg: PPPIDConfig, geom: VehicleGeometry):
        self.cfg = cfg
        self.geom = geom
        self._lon = LongitudinalPID(cfg)
        self.pid = self._lon.pid  # kept for tests/inspection
        self.debug: dict[str, float] = {}

    def step(self, traj: Trajectory, ego: EgoState) -> Control:
        c, g = self.cfg, self.geom
        # Pure pursuit's arc geometry is about the REAR axle; CARLA reports the actor centre.
        rear = (ego.x + g.rear_offset * math.cos(ego.yaw), ego.y + g.rear_offset * math.sin(ego.yaw))
        proj = project(traj.xy, traj.s, rear)
        v_target = float(np.interp(proj.s, traj.s, traj.v))

        lookahead = float(np.clip(c.lookahead_gain * abs(ego.speed), c.lookahead_min, c.lookahead_max))
        # Measured ALONG the path from the projection, so the target is always ahead of us.
        target = point_at(traj.xy, traj.s, proj.s + lookahead)
        delta = pure_pursuit.pure_pursuit_steer(rear, ego.yaw, (float(target[0]), float(target[1])), g.wheelbase)
        steer = float(np.clip(delta / g.max_steer, -1.0, 1.0))

        throttle, brake = self._longitudinal(v_target, ego.speed)
        self.debug = {"v_target": v_target, "lookahead": lookahead, "delta": delta,
                      "target_x": float(target[0]), "target_y": float(target[1]), "cte_rear": proj.cte}
        return Control(steer=steer, throttle=throttle, brake=brake)

    def _longitudinal(self, v_target: float, speed: float) -> tuple[float, float]:
        return self._lon(v_target, speed)
