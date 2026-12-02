"""Tests for control.pure_pursuit.pure_pursuit_steer (the Phase 1 exercise function).

Conventions: CARLA world frame (left-handed: +y is to the RIGHT of +x), positive steer = right.
Expected values are derived from geometry, not from the formula under test.
"""

import math

import pytest

from control.pure_pursuit import pure_pursuit_steer

L = 2.9  # wheelbase [m], roughly a Lincoln MKZ


def test_target_straight_ahead_gives_zero():
    assert pure_pursuit_steer((0.0, 0.0), 0.0, (10.0, 0.0), L) == pytest.approx(0.0, abs=1e-12)


def test_target_on_the_right_steers_positive():
    # In CARLA +y is to the RIGHT of a car facing +x, so this needs a right turn = positive steer.
    assert pure_pursuit_steer((0.0, 0.0), 0.0, (10.0, 2.0), L) > 0


def test_left_right_symmetry():
    right = pure_pursuit_steer((0.0, 0.0), 0.0, (10.0, 2.0), L)
    left = pure_pursuit_steer((0.0, 0.0), 0.0, (10.0, -2.0), L)
    assert left == pytest.approx(-right, abs=1e-12)


def test_target_on_circle_gives_exact_arc_steering():
    # Geometry, independent of any formula: a kinematic bicycle driving a circle of radius R
    # needs steering atan(L / R). Put the target on a circle of R = 20 m that is tangent to the
    # heading (centre 20 m to the right), 30 degrees of arc ahead: (R sin30, R - R cos30).
    R = 20.0
    target = (R * math.sin(math.radians(30)), R - R * math.cos(math.radians(30)))  # (10.0, 2.679…)
    assert pure_pursuit_steer((0.0, 0.0), 0.0, target, L) == pytest.approx(0.143996421708892, abs=1e-9)


def test_rotation_and_translation_invariance():
    # Same relative geometry as the circle test, but the car sits at (100, -50) facing yaw = 40°.
    # Steering depends only on where the target is *relative to the car*.
    R, yaw = 20.0, math.radians(40)
    lx, ly = R * math.sin(math.radians(30)), R - R * math.cos(math.radians(30))  # local (fwd, right)
    wx = 100.0 + lx * math.cos(yaw) - ly * math.sin(yaw)
    wy = -50.0 + lx * math.sin(yaw) + ly * math.cos(yaw)
    assert pure_pursuit_steer((100.0, -50.0), yaw, (wx, wy), L) == pytest.approx(0.143996421708892, abs=1e-9)


def test_left_handed_frame_trap():
    # Car faces +y (yaw = +90°). In CARLA's left-handed frame its RIGHT-hand side is -x.
    # (In a right-handed textbook frame you'd think -x is on the left: that's the trap.)
    assert pure_pursuit_steer((0.0, 0.0), math.radians(90), (0.0, 10.0), L) == pytest.approx(0.0, abs=1e-9)
    assert pure_pursuit_steer((0.0, 0.0), math.radians(90), (-2.0, 10.0), L) > 0


def test_target_behind_lies_on_same_arc_as_its_mirror_ahead():
    # The circle tangent to the heading through (x, y) has radius R = (x² + y²) / (2y): symmetric
    # in x. So a target 5 m BEHIND-right lies on the same circle as one 5 m AHEAD-right, and pure
    # pursuit commands the same (gentle) right turn. It "reaches" the point behind by driving
    # most of the way round the circle. Lesson: always pick the look-ahead point AHEAD of the car.
    behind = pure_pursuit_steer((0.0, 0.0), 0.0, (-5.0, 1.0), L)
    ahead = pure_pursuit_steer((0.0, 0.0), 0.0, (5.0, 1.0), L)
    assert behind > 0
    assert behind == pytest.approx(ahead, abs=1e-12)


def test_degenerate_target_raises():
    with pytest.raises(ValueError):
        pure_pursuit_steer((3.0, 4.0), 0.3, (3.0, 4.0), L)
