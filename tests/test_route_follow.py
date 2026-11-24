"""Tests for planning/route_follow.py (speed profile + progress tracking)."""

import math

import numpy as np
import pytest

from core.types import EgoState
from planning.route import build_route, resample_polyline
from planning.route_follow import RouteFollowConfig, RouteFollower


def ego(x=0.0, y=0.0, speed=0.0, limit=None):
    return EgoState(x=x, y=y, yaw=0.0, speed=speed, t=0.0, speed_limit=limit)


def straight(n=200.0):
    return build_route(np.array([[0.0, 0.0], [n, 0.0]]))


def test_straight_uses_speed_limit_and_hard_cap():
    p = RouteFollower(RouteFollowConfig(v_hard_max=20.0))
    tr = p.plan(None, ego(limit=13.9), straight())
    assert tr.v[0] == pytest.approx(13.9)
    tr = RouteFollower(RouteFollowConfig(v_hard_max=20.0)).plan(None, ego(limit=33.3), straight())
    assert tr.v.max() == pytest.approx(20.0)


def test_no_speed_limit_falls_back_to_v_max():
    tr = RouteFollower(RouteFollowConfig(v_max=8.33)).plan(None, ego(limit=None), straight())
    assert tr.v[0] == pytest.approx(8.33)


def test_curve_speed_and_braking_before_the_curve():
    # 100 m straight, then a right curve of R = 15 m. Curve limit = sqrt(2 * 15) = 5.48 m/s.
    R = 15.0
    th = np.linspace(0, math.pi / 2, 200)
    curve = np.column_stack([100 + R * np.sin(th), R - R * np.cos(th)])
    xy, _ = resample_polyline(np.vstack([[[0.0, 0.0]], curve]), 0.5)
    route = build_route(xy)
    cfg = RouteFollowConfig(horizon_m=150, a_lat_max=2.0, a_dec=2.5, v_hard_max=20)
    tr = RouteFollower(cfg).plan(None, ego(limit=13.9), route)
    in_curve = (tr.s > 110) & (tr.s < 115)
    assert tr.v[in_curve].max() == pytest.approx(math.sqrt(2 * R), rel=0.1)
    # Backward pass: braking from 13.9 to 5.48 m/s at 2.5 m/s^2 takes 32.6 m, and the smoothed
    # curvature reaches 1/R at ~102.5 m, so braking starts around s ≈ 70 m. Check one point
    # clearly inside the braking zone and one clearly before it (not braking absurdly early).
    def v_at(s):
        return tr.v[int(np.argmin(np.abs(tr.s - s)))]

    assert v_at(90) < 0.8 * 13.9
    assert v_at(60) == pytest.approx(13.9)
    # ...and the profile never asks for more than a_dec of deceleration.
    dv2 = np.diff(tr.v ** 2) / np.diff(tr.s)
    assert dv2.min() >= -2 * cfg.a_dec - 1e-6


def test_stop_at_goal_when_route_end_in_horizon():
    tr = RouteFollower(RouteFollowConfig(horizon_m=60)).plan(None, ego(x=170.0, limit=10.0), straight(200))
    assert tr.v[-1] == 0.0 and tr.v[0] > 0


def test_progress_and_cross_track_reported():
    p = RouteFollower(RouteFollowConfig())
    tr = p.plan(None, ego(x=50.0, y=0.8), straight())
    assert tr.info["route_s"] == pytest.approx(50.0) and tr.info["cte"] == pytest.approx(0.8)
    assert tr.s[0] == 0 and tr.xy[0, 0] == pytest.approx(48.0)  # 2 m kept behind
