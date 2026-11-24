"""Frenet ↔ Cartesian along the route (planning/frenet.py). CARLA frame: d > 0 is to the RIGHT."""

import math

import numpy as np
import pytest

from planning.frenet import ReferenceLine, path_kinematics
from planning.route import build_route


def straight():
    return ReferenceLine(build_route(np.array([[0.0, 0.0], [100.0, 0.0]]), step=1.0))


def right_circle(R=50.0, deg=90):
    # CARLA's y points right, so a RIGHT turn from heading +x bends towards +y: centre at (0, R)
    a = np.radians(np.linspace(0, deg, 400))
    return ReferenceLine(build_route(np.stack([R * np.sin(a), R - R * np.cos(a)], axis=1), step=1.0)), R


def test_straight_right_is_positive_d():
    ref = straight()
    fs, _ = ref.from_cartesian(20.0, 1.5, 0.0, 10.0)   # +y is to the right of +x
    assert fs.s == pytest.approx(20.0) and fs.d == pytest.approx(1.5)
    assert fs.s_d == pytest.approx(10.0) and fs.d_d == pytest.approx(0.0, abs=1e-9)
    xy = ref.to_cartesian([20.0], [1.5])
    assert xy[0] == pytest.approx((20.0, 1.5))


def test_heading_offset_gives_lateral_speed():
    fs, _ = straight().from_cartesian(10.0, 0.0, math.radians(10), 10.0)  # yawed 10° to the right
    assert fs.d_d == pytest.approx(10 * math.sin(math.radians(10)))
    assert fs.d_d > 0


def test_round_trip_on_a_curve():
    ref, _ = right_circle()
    s = np.linspace(5, 70, 14)
    d = np.linspace(-2.0, 2.0, 14)
    xy = ref.to_cartesian(s, d)
    for (x, y), si, di in zip(xy, s, d):
        fs, _ = ref.from_cartesian(x, y, float(ref.heading(si)), 5.0)
        assert fs.s == pytest.approx(si, abs=0.05) and fs.d == pytest.approx(di, abs=0.05)


def test_inside_of_a_right_bend_advances_s_faster():
    ref, R = right_circle()
    s0 = 30.0
    x, y = ref.to_cartesian([s0], [2.0])[0]
    fs, _ = ref.from_cartesian(x, y, float(ref.heading(s0)), 10.0)
    assert fs.s_d == pytest.approx(10.0 / (1 - 2.0 / R), rel=0.02)   # 10.4 m/s (docstring example)


def test_path_kinematics_on_a_circle():
    R, v = 20.0, 5.0
    t = np.linspace(0, 4, 401)
    a = v * t / R
    xy = np.stack([R * np.sin(a), R - R * np.cos(a)], axis=1)   # right turn in CARLA's frame
    k = path_kinematics(xy, t)
    assert np.median(k["v"]) == pytest.approx(v, rel=1e-3)
    assert np.median(k["kappa"]) == pytest.approx(1 / R, rel=1e-2)   # positive = right
