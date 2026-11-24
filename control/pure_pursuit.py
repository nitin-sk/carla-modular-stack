"""Pure pursuit lateral control. See docs/concepts/pure_pursuit_pid.md.

YOUR TURN (Phase 1 exercise): implement `pure_pursuit_steer`. Tests: tests/test_pure_pursuit.py
    pytest tests/test_pure_pursuit.py -v
"""

from __future__ import annotations


def pure_pursuit_steer(
    rear_axle_xy: tuple[float, float],
    yaw_rad: float,
    target_xy: tuple[float, float],
    wheelbase: float,
) -> float:
    """Front-wheel steering angle that drives the rear axle along a circular arc through `target_xy`.

    All inputs are in CARLA **world** coordinates, which are left-handed: x forward/east,
    **y to the right/south**, yaw measured from +x towards +y (i.e. clockwise seen from above).
    The returned angle follows CARLA's convention: **positive = steer right**.

    Args:
        rear_axle_xy: position of the rear-axle centre [m]. Pure pursuit's geometry assumes the
            rear axle is the point that moves along the arc (kinematic bicycle model).
        yaw_rad: vehicle heading [rad].
        target_xy: the look-ahead point on the path [m]. Its distance from the rear axle is
            the look-ahead distance L_d (it is *not* a separate parameter here).
        wheelbase: distance between front and rear axles L [m].

    Returns:
        Steering angle delta [rad] (not normalised; the caller maps it to CARLA's [-1, 1]).

    Raises:
        ValueError: if the target coincides with the rear axle (L_d ≈ 0: direction undefined).

    Hint: express the target in the vehicle's own frame first (rotate by -yaw), get the angle
    alpha between the heading and the line to the target, then use the arc geometry from the
    concept note.
    """
    raise NotImplementedError("Your turn! See docs/concepts/pure_pursuit_pid.md")
