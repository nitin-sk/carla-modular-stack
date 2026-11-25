"""Rear-object filter vs lane changes (D-036 follow-up). `_collision` ignores objects behind the ego for candidates that
'keep their lane' (|d_target − d| < 1). After D-036 a route lane change lives in the smoothed reference, so a d = 0
candidate physically changes lanes; a faster car closing from behind in the TARGET lane must still be checked, exactly
as it is for the equivalent lattice lane change on an unsmoothed reference.

Geometry (CARLA frame, +y right): lane A centred on y = 0, lane B (target, LEFT) on y = −3.5, road along +x.
Ego in lane A at x = 20, 6 m/s. Car in lane B 12 m behind the ego's centre, 11 m/s.
"""

import numpy as np
import pytest

from bev.channels import CHANNELS
from bev.rasterize import GridSpec
from core.types import BEV, EgoState, Track
from planning.lattice import LatticeConfig, LatticePlanner
from planning.route import build_route

SPEC = GridSpec()
W = -3.5


def objects_only_bev(objects):
    # no map channels: isolates the collision logic (drivable / same_direction checks are skipped when absent)
    ch = ["vehicles"]
    assert ch[0] in CHANNELS
    return BEV(grid=np.zeros((1, SPEC.height, SPEC.width), np.float32), resolution=SPEC.res, channels=ch,
               objects=list(objects))


def route_with_lane_change(x_jump=40.0, length=300.0):
    """GlobalRoutePlanner style: 1 m hops in lane A, ONE hop to lane B, then lane B."""
    a = np.column_stack([np.arange(0.0, x_jump + 0.5), np.zeros(int(x_jump) + 1)])
    b = np.column_stack([np.arange(x_jump + 4.0, length + 0.5), np.full(int(length - x_jump - 4) + 1, W)])
    return build_route(np.vstack([a, b]), step=1.0)


def fast_car_behind():
    return Track(id=42, x=8.0, y=W, vx=11.0, vy=0.0, length=4.6, width=2.0, kind="vehicle", yaw=0.0)


EGO = EgoState(x=20.0, y=0.0, yaw=0.0, speed=6.0, t=0.0, speed_limit=8.33)


def plan_world_xy(p: LatticePlanner, tr):
    return p._ref.to_cartesian(tr.info["s_plan"], tr.info["d_plan"]), np.asarray(tr.info["t_plan"])


def overlaps_cv_car(xy, t, car: Track, half_len=2.45, half_w=1.05):
    """Ego footprint vs the car moved at constant velocity, as axis-aligned boxes (road along +x; the plan's heading
    stays within a few degrees of it). True if they overlap at any planned time."""
    cx, cy = car.x + car.vx * t, car.y + car.vy * t
    ox = np.abs(xy[:, 0] - cx) < half_len + car.length / 2
    oy = np.abs(xy[:, 1] - cy) < half_w + car.width / 2
    return bool(np.any(ox & oy))


def test_unsmoothed_lattice_lane_change_checks_the_car_behind():
    # reference stays in lane A; changing to lane B is a lattice candidate with d_target = W → rear car is checked
    straight = build_route(np.column_stack([np.arange(0.0, 300.5), np.zeros(301)]), step=1.0)
    p = LatticePlanner(LatticeConfig(lazy_collision=False))
    tr = p.plan(objects_only_bev([fast_car_behind()]), EGO, straight)
    assert any(b[0] == 42 for b in tr.info["blockers"]), "lane-change candidates should be blocked by car 42"


@pytest.mark.parametrize("lazy", [False, True])
def test_smoothed_route_lane_change_still_checks_the_car_behind(lazy):
    route = route_with_lane_change()
    p = LatticePlanner(LatticeConfig(lazy_collision=lazy))
    car = fast_car_behind()
    tr = p.plan(objects_only_bev([car]), EGO, route)
    assert p.lane_changes, "D-036 should have smoothed the hop"
    xy, t = plan_world_xy(p, tr)
    # the chosen plan must not overlap the faster car (before the fix: d = 0, straight into lane B in front of it)
    assert not overlaps_cv_car(xy, t, car), (tr.info["chosen_kind"], tr.info["chosen_d"], tr.info["blockers"])
    if not lazy:  # every candidate checked: the car behind must have blocked something (it was ignored before the fix)
        assert any(b[0] == 42 for b in tr.info["blockers"])


def test_after_the_change_a_follower_in_our_own_lane_is_still_ignored():
    # ego already in lane B past the smoothing window; a faster car 12 m behind in lane B must avoid US (old rule kept)
    route = route_with_lane_change()
    p = LatticePlanner(LatticeConfig(lazy_collision=False))
    ego = EgoState(x=90.0, y=W, yaw=0.0, speed=6.0, t=0.0, speed_limit=8.33)
    follower = Track(id=43, x=78.0, y=W, vx=11.0, vy=0.0, length=4.6, width=2.0, kind="vehicle", yaw=0.0)
    tr = p.plan(objects_only_bev([follower]), ego, route)
    assert tr.info["chosen_kind"] == "keep" and abs(tr.info["chosen_d"]) < 0.6
