"""Pure pursuit lateral control. See docs/concepts/pure_pursuit_pid.md.

Phase 1 "your turn" exercise: Nitin chose to skip it, so this was implemented with a
line-by-line explanation (the frame rotation, step 2, is the part to study). Tests:
    pytest tests/test_pure_pursuit.py -v
"""

from __future__ import annotations

import math

MIN_LOOKAHEAD = 1e-6  # [m] below this the target sits on the rear axle and the direction is undefined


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
    """
    # 1) Vector from the rear axle to the target, still in WORLD coordinates.
    dx = target_xy[0] - rear_axle_xy[0]
    dy = target_xy[1] - rear_axle_xy[1]

    # 2) Rotate that vector by -yaw into the CAR's frame: x_l = metres ahead, y_l = metres to the RIGHT.
    #    This is the standard 2-D rotation R(-ψ) = [[cos ψ, sin ψ], [-sin ψ, cos ψ]].
    #    Why it works in CARLA without any sign flip: CARLA's yaw turns +x towards +y, and +y is
    #    "right", so the rotation that maps world → car frame here also maps "right" to +y_l.
    #    Check with the frame-trap test: yaw = 90° (car faces world +y), target (-2, 10):
    #      x_l = -2·cos90 + 10·sin90 = 10   (10 m ahead)
    #      y_l = +2·sin90 + 10·cos90 = +2   (2 m to the RIGHT) → steer right, as the test demands.
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    x_l = c * dx + s * dy
    y_l = -s * dx + c * dy

    # 3) Look-ahead distance L_d and the angle alpha between the heading and the line to the target.
    #    Rotation preserves length, so L_d is just the distance; atan2 handles all four quadrants
    #    (a target behind the car gives |alpha| > 90°, see the "target behind" test).
    l_d = math.hypot(x_l, y_l)
    if l_d < MIN_LOOKAHEAD:
        raise ValueError(f"target coincides with the rear axle (L_d = {l_d:.2e} m): steering undefined")
    alpha = math.atan2(y_l, x_l)

    # 4) Arc geometry (concept note): the circle tangent to the heading through the target has
    #    curvature kappa = 2 sin(alpha) / L_d; the kinematic bicycle needs tan(delta) = L * kappa.
    #    sin(alpha) > 0 exactly when the target is on the right → delta > 0 = steer right (CARLA).
    kappa = 2.0 * math.sin(alpha) / l_d
    return math.atan(wheelbase * kappa)
