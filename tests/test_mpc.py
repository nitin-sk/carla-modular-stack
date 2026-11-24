"""MPC on a toy straight and a toy curve, closed loop with a kinematic bicycle (control/mpc.py). CARLA frame:
+y right, yaw clockwise, positive steer = right."""

import math

import numpy as np
import pytest

from control.mpc import MPCConfig, MPCController
from control.pp_pid import VehicleGeometry
from core.types import EgoState, Trajectory

GEOM = VehicleGeometry(wheelbase=2.9, rear_offset=-1.45, max_steer=math.radians(35))


def traj_from(xy, v):
    seg = np.hypot(*np.diff(xy, axis=0).T)
    return Trajectory(xy=xy, s=np.r_[0.0, np.cumsum(seg)], v=np.full(len(xy), v))


def straight(v=8.0):
    x = np.arange(-5.0, 300.0, 0.5)
    return traj_from(np.stack([x, np.zeros_like(x)], axis=1), v)


def right_circle(R=30.0, v=6.0):
    a = np.linspace(-0.2, 3.0, 800)
    return traj_from(np.stack([R * np.sin(a), R - R * np.cos(a)], axis=1), v), R


def simulate(mpc, traj, x, y, yaw, v, steps=200, dt=0.05):
    """Kinematic bicycle about the rear axle; speed follows a first-order response to the PID throttle/brake."""
    L = GEOM.wheelbase
    out = []
    for _ in range(steps):
        ego = EgoState(x=x, y=y, yaw=yaw, speed=v, t=0.0)
        u = mpc.step(traj, ego)
        delta = u.steer * GEOM.max_steer
        rx, ry = x + GEOM.rear_offset * math.cos(yaw), y + GEOM.rear_offset * math.sin(yaw)
        rx += v * math.cos(yaw) * dt
        ry += v * math.sin(yaw) * dt
        yaw += v / L * math.tan(delta) * dt
        x, y = rx - GEOM.rear_offset * math.cos(yaw), ry - GEOM.rear_offset * math.sin(yaw)
        v = max(0.0, v + (4.0 * u.throttle - 6.0 * u.brake - 0.1) * dt)
        out.append((x, y, yaw, v, delta, mpc.debug["solve_ms"], mpc.debug["status"]))
    return np.array([o[:6] for o in out]), [o[6] for o in out]


def test_offset_to_the_right_steers_left_and_converges():
    mpc = MPCController(MPCConfig(), GEOM)
    log, status = simulate(mpc, straight(), x=0.0, y=1.0, yaw=0.0, v=8.0)
    assert log[0, 4] < 0  # first command: steer left (negative) towards y = 0
    assert abs(log[-1, 1]) < 0.05  # converged within 5 cm after 10 s
    assert all(s.startswith("solved") for s in status)


def test_curve_steady_state_matches_feedforward_and_tracks():
    traj, R = right_circle()
    mpc = MPCController(MPCConfig(), GEOM)
    log, _ = simulate(mpc, traj, x=0.0, y=0.0, yaw=0.0, v=6.0, steps=200)
    # lateral error from the circle (rear axle radius differs slightly; use the actor point within a margin)
    r = np.hypot(log[100:, 0], log[100:, 1] - R)
    assert np.max(np.abs(r - R)) < 0.3
    assert np.median(log[100:, 4]) == pytest.approx(math.atan(GEOM.wheelbase / R), abs=0.02)  # right = positive


def test_steering_rate_limit_is_respected():
    cfg = MPCConfig(steer_rate_max=0.6)
    mpc = MPCController(cfg, GEOM)
    log, _ = simulate(mpc, straight(), x=0.0, y=3.0, yaw=0.0, v=8.0, steps=60)
    rate = np.abs(np.diff(np.r_[0.0, log[:, 4]])) / 0.05
    assert np.max(rate) <= cfg.steer_rate_max * cfg.dt / 0.05 + 1e-3  # per-MPC-step limit at the 20 Hz tick


def test_solve_time_budget():
    mpc = MPCController(MPCConfig(), GEOM)
    log, _ = simulate(mpc, straight(), x=0.0, y=0.5, yaw=0.0, v=8.0, steps=60)
    assert np.percentile(log[5:, 5], 95) < 20.0  # [ms] p95 (planner + MPC within the 50 ms tick)
