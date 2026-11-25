"""Lane-following prediction (bev/prediction.py, D-032), offline on Town05's OpenDRIVE (no CARLA server)."""

import math
import os
from pathlib import Path

import numpy as np
import pytest

carla = pytest.importorskip("carla")

from bev.prediction import PredictionConfig, lane_paths, positions_at, snap

XODR = Path(os.environ.get("CARLA_ROOT", Path.home() / "av/carla")) / "CarlaUE4/Content/Carla/Maps/OpenDrive/Town05.xodr"


@pytest.fixture(scope="module")
def town05():
    if not XODR.exists():
        pytest.skip(f"no {XODR}")
    return carla.Map("Town05", XODR.read_text())


def _curving_waypoint(m, min_turn_deg=30.0):
    """A non-junction driving waypoint whose lane turns ≥ min_turn_deg over the next 30 m without a junction."""
    for w in m.generate_waypoints(5.0):
        if w.is_junction:
            continue
        cur, ok = w, True
        for _ in range(15):
            nx = cur.next(2.0)
            if len(nx) != 1 or nx[0].is_junction:
                ok = False
                break
            cur = nx[0]
        if ok and abs(((cur.transform.rotation.yaw - w.transform.rotation.yaw + 180) % 360) - 180) >= min_turn_deg:
            return w
    pytest.skip("no curved lane found")


def test_curved_road_prediction_stays_on_the_lane_where_cv_leaves_it(town05):
    w = _curving_waypoint(town05)
    t = w.transform
    yaw, v = math.radians(t.rotation.yaw), 10.0
    paths = lane_paths(town05, t.location.x, t.location.y, t.location.z, yaw, v, 3.0)
    assert paths and len(paths) == 1
    x, y, _ = positions_at(paths[0], np.array([30.0]))  # 3 s at 10 m/s
    on_lane = town05.get_waypoint(carla.Location(x=float(x[0]), y=float(y[0]), z=t.location.z))
    lane_err = math.hypot(on_lane.transform.location.x - x[0], on_lane.transform.location.y - y[0])
    # where the car really is after driving 30 m along ITS lane. Note waypoint.next(d) advances d along the ROAD's
    # reference line, not the lane's own arc length (inner lanes on a curve are shorter), so walk in 0.5 m steps and
    # accumulate the real distance instead of calling next(30).
    cur, walked = w, 0.0
    while walked < 30.0:
        nxt = cur.next(0.5)[0]
        walked += cur.transform.location.distance(nxt.transform.location)
        cur = nxt
    truth = cur.transform.location
    cx, cy = t.location.x + v * 3.0 * math.cos(yaw), t.location.y + v * 3.0 * math.sin(yaw)
    assert lane_err < 0.5
    assert math.hypot(x[0] - truth.x, y[0] - truth.y) < 1.0  # lane prediction: within 1 m of the true position
    assert math.hypot(cx - truth.x, cy - truth.y) > 3.0  # straight line: metres off (curve ≥ 30°)


def test_prediction_branches_at_a_junction(town05):
    # a waypoint 15 m before a junction entry with several successors inside the junction
    for w in town05.generate_waypoints(5.0):
        if w.is_junction:
            continue
        ahead = w.next(15.0)
        if len(ahead) >= 2 and all(a.is_junction for a in ahead):
            break
    else:
        pytest.skip("no junction approach found")
    t = w.transform
    paths = lane_paths(town05, t.location.x, t.location.y, t.location.z, math.radians(t.rotation.yaw), 10.0, 5.0)
    assert paths is not None and 2 <= len(paths) <= PredictionConfig().max_branches
    assert all(s[-1] >= 50.0 for _, s in paths)  # each branch long enough for 5 s at 10 m/s


def test_no_lane_match_falls_back_to_constant_velocity(town05):
    w = _curving_waypoint(town05)
    t = w.transform
    # heading perpendicular to the lane: no lane runs that way here → None (the caller uses CV)
    assert snap(town05, t.location.x, t.location.y, t.location.z, math.radians(t.rotation.yaw + 90), PredictionConfig()) is None
