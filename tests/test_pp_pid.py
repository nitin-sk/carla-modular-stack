"""Integration tests for control/pp_pid.py.

The steering geometry (`pure_pursuit_steer`) is the Phase 1 exercise function and has its own tests. Here a
stand-in is monkeypatched in for each test, so these tests check only the code AROUND it:
rear-axle position, look-ahead point, steer normalisation, throttle/brake mapping.
"""

import math

import numpy as np
import pytest

from control import pure_pursuit
from control.pid import PIDConfig
from control.pp_pid import PPPIDConfig, PurePursuitPID, VehicleGeometry
from core.types import EgoState, Trajectory

GEOM = VehicleGeometry(wheelbase=2.9, rear_offset=-1.4, max_steer=math.radians(70))


class FakeSteer:
    """Records every call and returns a settable steering angle."""

    def __init__(self):
        self.calls: list[tuple] = []
        self.delta = 0.0

    def __call__(self, rear, yaw, target, wheelbase):
        self.calls.append((rear, yaw, target, wheelbase))
        return self.delta

    def __getitem__(self, i):
        return self.calls[i]


@pytest.fixture
def calls(monkeypatch):
    fake = FakeSteer()
    monkeypatch.setattr(pure_pursuit, "pure_pursuit_steer", fake)  # undone automatically after the test
    return fake


def straight_traj(v=8.0, n=60):
    s = np.arange(n + 1, dtype=float)
    return Trajectory(xy=np.column_stack([s, np.zeros_like(s)]), s=s, v=np.full_like(s, v))


def ego(speed=0.0, x=10.0, yaw=0.0):
    return EgoState(x=x, y=0.0, yaw=yaw, speed=speed, t=0.0)


def test_uses_rear_axle_and_speed_scaled_lookahead_along_path(calls):
    ctl = PurePursuitPID(PPPIDConfig(lookahead_gain=0.8, lookahead_min=4.0, lookahead_max=20.0), GEOM)
    ctl.step(straight_traj(), ego(speed=10.0, x=10.0))
    rear, _yaw, target, L = calls[-1]
    assert rear == pytest.approx((8.6, 0.0))  # 10 − 1.4
    assert target == pytest.approx((8.6 + 8.0, 0.0))  # L_d = 0.8 * 10 = 8 m ahead of the rear axle
    assert L == 2.9


def test_lookahead_clamped(calls):
    ctl = PurePursuitPID(PPPIDConfig(lookahead_min=4.0, lookahead_max=20.0), GEOM)
    ctl.step(straight_traj(), ego(speed=0.0))
    assert ctl.debug["lookahead"] == 4.0
    ctl.step(straight_traj(), ego(speed=50.0))
    assert ctl.debug["lookahead"] == 20.0


def test_steer_normalised_by_max_steer_and_clipped(calls):
    ctl = PurePursuitPID(PPPIDConfig(), GEOM)
    calls.delta = math.radians(35)  # half of max steer
    assert ctl.step(straight_traj(), ego(speed=5)).steer == pytest.approx(0.5)
    calls.delta = math.radians(-200)
    assert ctl.step(straight_traj(), ego(speed=5)).steer == -1.0


def test_accelerates_when_slow_brakes_when_fast(calls):
    cfg = PPPIDConfig(pid=PIDConfig(kp=0.5, out_min=-1, out_max=1), throttle_max=0.75)
    c = PurePursuitPID(cfg, GEOM).step(straight_traj(v=8.0), ego(speed=2.0))
    assert c.throttle == pytest.approx(0.75) and c.brake == 0.0  # 0.5*6 = 3 → saturates, capped at 0.75
    c = PurePursuitPID(cfg, GEOM).step(straight_traj(v=8.0), ego(speed=10.0))
    assert c.throttle == 0.0 and c.brake == pytest.approx(1.0)


def test_coast_in_deadband(calls):
    cfg = PPPIDConfig(pid=PIDConfig(kp=0.1, out_min=-1, out_max=1), brake_deadband=0.05)
    c = PurePursuitPID(cfg, GEOM).step(straight_traj(v=8.0), ego(speed=8.3))  # u = -0.03
    assert c.throttle == 0.0 and c.brake == 0.0


def test_holds_brake_when_stopped_at_goal(calls):
    c = PurePursuitPID(PPPIDConfig(hold_brake=0.6), GEOM).step(straight_traj(v=0.0), ego(speed=0.1))
    assert c.brake == 0.6 and c.throttle == 0.0
