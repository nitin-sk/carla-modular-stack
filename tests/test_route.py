"""Tests for planning/route.py. CARLA frame: +y is to the RIGHT of +x."""

import math

import numpy as np
import pytest

from planning.route import build_route, curvature, point_at, project, resample_polyline


def test_resample_uniform_spacing_and_endpoints():
    xy = np.array([[0, 0], [3.0, 0], [3.0, 4.0]])  # L-shape, length 7.0
    pts, s = resample_polyline(xy, step=1.0)
    assert s[0] == 0 and s[-1] == pytest.approx(7.0)
    assert np.allclose(np.diff(s), 1.0)
    assert np.allclose(pts[0], [0, 0]) and np.allclose(pts[-1], [3, 4])


def test_resample_keeps_exact_goal_when_length_not_multiple_of_step():
    pts, s = resample_polyline(np.array([[0, 0], [10.5, 0]]), step=1.0)
    assert s[-1] == pytest.approx(10.5) and np.allclose(pts[-1], [10.5, 0])
    assert np.diff(s)[-1] == pytest.approx(0.5)


def test_resample_drops_duplicate_join_points():
    # GlobalRoutePlanner traces repeat the join point between consecutive segments.
    xy = np.array([[0, 0], [1, 0], [2, 0], [2, 0], [3, 0]], dtype=float)
    pts, s = resample_polyline(xy, step=1.0)
    assert len(pts) == 4 and np.all(np.diff(s) > 0)


def test_resample_rejects_degenerate():
    with pytest.raises(ValueError):
        resample_polyline(np.array([[1.0, 1.0], [1.0, 1.0]]))


def test_curvature_of_right_turning_circle_is_plus_one_over_r():
    # Circle of radius 20 turning RIGHT in CARLA's frame: heading increases (towards +y).
    R = 20.0
    th = np.linspace(0, math.pi / 2, 400)
    xy = np.column_stack([R * np.sin(th), R - R * np.cos(th)])  # starts at origin heading +x
    pts, s = resample_polyline(xy, 0.5)
    k = curvature(pts, s)
    assert np.median(k) == pytest.approx(1 / R, rel=0.02)
    # Left turn (mirror) gives negative curvature.
    k_left = curvature(pts * [1, -1], s)
    assert np.median(k_left) == pytest.approx(-1 / R, rel=0.02)


def test_curvature_straight_is_zero():
    pts, s = resample_polyline(np.array([[0, 0], [50.0, 0]]), 1.0)
    assert np.allclose(curvature(pts, s), 0.0)


def test_project_cross_track_sign_left_handed():
    pts, s = resample_polyline(np.array([[0, 0], [20.0, 0]]), 1.0)
    right = project(pts, s, (5.3, 1.5))  # +y = RIGHT of a path heading +x
    left = project(pts, s, (5.3, -1.5))
    assert right.cte == pytest.approx(1.5) and left.cte == pytest.approx(-1.5)
    assert right.s == pytest.approx(5.3) and right.dist == pytest.approx(1.5)


def test_project_window_prevents_jumping_to_later_overlapping_part():
    # Out along y=0 to x=20, U-turn, and back along y=-0.5 (very close to the outbound leg).
    out = np.column_stack([np.linspace(0, 20, 21), np.zeros(21)])
    back = np.column_stack([np.linspace(20, 0, 21), np.full(21, -0.5)])
    pts, s = resample_polyline(np.vstack([out, back]), 1.0)
    p = (5.0, -0.4)  # actually on the outbound leg (we're 5 m into the route), 0.4 m left of it
    glob = project(pts, s, p)  # global search picks the return leg (0.1 m away), which is wrong
    assert glob.s > 30
    local = project(pts, s, p, start=3, window=10)  # tracking from where we were: correct
    assert local.s == pytest.approx(5.0) and local.cte == pytest.approx(-0.4)


def test_point_at_interpolates_and_clamps():
    pts, s = resample_polyline(np.array([[0, 0], [10.0, 0]]), 1.0)
    assert np.allclose(point_at(pts, s, 2.5), [2.5, 0])
    assert np.allclose(point_at(pts, s, 99.0), [10, 0])


def test_build_route_fields():
    r = build_route(np.array([[0, 0], [30.0, 0]]))
    assert r.length == pytest.approx(30.0) and r.xy.shape == (31, 2) and r.kappa.shape == (31,)
