"""Lattice planner on real map geometry, offline (OpenDRIVE + GlobalRoutePlanner; no CARLA server).

Reproduces two B1 smoke-test failures:
  - route 334 (Town07): unprotected left turn with oncoming traffic. With constant-velocity prediction, every
    candidate (even waiting) collided with straight-line extrapolations, so the car never moved (D-032);
  - route 18868-like: a cone line on the lane boundary blocked the adjacent lane's centre with the vehicle margin.
"""

import itertools
import math
import os
import re
from pathlib import Path

import numpy as np
import pytest

carla = pytest.importorskip("carla")

from bev.channels import CHANNELS
from bev.map_layer import MapLayer, build_segments
from bev.prediction import lane_paths
from bev.rasterize import GridSpec, box_corners, draw_polylines, fill_convex, world_to_grid
from core.types import BEV, EgoState, Track
from planning.lattice import LatticeConfig, LatticePlanner
from planning.route import build_route

ROOT = Path(os.environ.get("CARLA_ROOT", Path.home() / "av/carla"))
ROUTES = Path.home() / "av/Bench2Drive/leaderboard/data/bench2drive_0.0.4_val.xml"
SPEC = GridSpec()


def _map(town):
    f = ROOT / f"CarlaUE4/Content/Carla/Maps/OpenDrive/{town}.xodr"
    if not f.exists():
        pytest.skip(f"no {f}")
    return carla.Map(town, f.read_text())


def _bev(ml, route, ego, objects):
    grid = np.zeros((len(CHANNELS), SPEC.height, SPEC.width), np.float32)
    grid[0], grid[1], grid[7] = ml.render(ego.x, ego.y, ego.yaw)
    draw_polylines(grid[2], [world_to_grid(route.xy, ego.x, ego.y, ego.yaw, SPEC)], width_cells=2)
    for o in objects:
        ch = 3 if o.kind in ("vehicle", "static") else 4
        fill_convex(grid[ch], [world_to_grid(box_corners(o.x, o.y, o.yaw, o.length / 2, o.width / 2),
                                             ego.x, ego.y, ego.yaw, SPEC)])
    return BEV(grid=grid, resolution=SPEC.res, channels=CHANNELS, objects=list(objects))


@pytest.fixture(scope="module")
def route334():
    from agents.navigation.global_route_planner import GlobalRoutePlanner
    if not ROUTES.exists():
        pytest.skip("no Bench2Drive route file")
    m = _map("Town07")
    blk = re.search(r'<route id="334".*?</route>', ROUTES.read_text(), re.DOTALL).group(0)
    pts = [carla.Location(float(a), float(b), float(c))
           for a, b, c in re.findall(r'<position x="([-0-9.]+)" y="([-0-9.]+)" z="([-0-9.]+)"', blk)]
    grp = GlobalRoutePlanner(m, 1.0)
    wps = [wp for a, b in itertools.pairwise(pts) for wp, _ in grp.trace_route(a, b)]
    xy = np.array([[w.transform.location.x, w.transform.location.y] for w in wps])
    j = next(i for i, w in enumerate(wps) if w.is_junction)
    return m, MapLayer(build_segments(m), SPEC), build_route(xy, step=1.0), wps, j


def _turning_car(m, wps, j, frac=0.7, speed=8.0, with_paths=True):
    """A car 70 % of the way through a junction lane that ends in OUR road's opposite lane: mid-turn, its heading is
    diagonal (≈150° to ours), so a straight-line extrapolation cuts across the spot where the ego waits, while in
    reality it finishes the turn and passes beside us. This is the B1 smoke-test failure on route 334."""
    opp = wps[j - 1].get_left_lane()
    junction = wps[j].get_junction()
    for e, x in junction.get_waypoints(carla.LaneType.Driving):
        nx = x.next(3.0)
        tgt = nx[0] if nx else x
        if (tgt.road_id, tgt.lane_id) == (opp.road_id, opp.lane_id) or (x.road_id, x.lane_id) == (opp.road_id, opp.lane_id):
            break
    w = e.next(max(e.transform.location.distance(x.transform.location) * frac, 0.5))[0]
    t = w.transform
    yaw = math.radians(t.rotation.yaw)
    paths = lane_paths(m, t.location.x, t.location.y, t.location.z, yaw, speed, 5.5) if with_paths else None
    return Track(id=9, x=t.location.x, y=t.location.y, vx=speed * math.cos(yaw), vy=speed * math.sin(yaw),
                 length=4.6, width=2.0, kind="vehicle", yaw=yaw, paths=tuple(paths) if paths else ())


def _ego_before_junction(wps, j, back=4):
    w = wps[j - back].transform
    return EgoState(x=w.location.x, y=w.location.y, yaw=math.radians(w.rotation.yaw), speed=0.0, t=0.0,
                    speed_limit=30 / 3.6)


def test_waiting_at_the_junction_is_feasible_with_lane_prediction_but_not_with_cv(route334):
    m, ml, route, wps, j = route334
    ego = _ego_before_junction(wps, j)
    results = {}
    for mode in (True, False):
        car = _turning_car(m, wps, j, with_paths=mode)
        p = LatticePlanner(LatticeConfig(lazy_collision=False))  # every candidate's collision status is needed here
        tr = p.plan(_bev(ml, route, ego, [car]), ego, route)
        waiting = [k for k in p.last if k.kind == "emergency" and abs(k.d_target) < 0.6]
        results[mode] = (tr.info["fallback"], any(k.feasible for k in waiting))
    assert results[True] == (False, True)  # lane-following: the car passes beside us, waiting is safe
    assert results[False] == (True, False)  # constant velocity: the old failure (every option "collides")


def test_unprotected_left_turn_goes_when_the_road_is_clear(route334):
    _, ml, route, wps, j = route334
    ego = _ego_before_junction(wps, j)
    p = LatticePlanner(LatticeConfig())
    tr = p.plan(_bev(ml, route, ego, []), ego, route)
    s_junction = float(route.s[np.argmin(np.hypot(*(route.xy - [wps[j].transform.location.x,
                                                                   wps[j].transform.location.y]).T))])
    assert float(np.max(tr.info["s_plan"])) > s_junction + 5.0  # enters the junction


def test_cone_line_on_the_lane_boundary_can_be_driven_past_in_the_adjacent_lane():
    """18868-like: cones every 2 m on the boundary between our lane (d = 0) and the left lane (d = −3.5), our lane
    closed at x = 55. A left-lane candidate must be able to drive past the closure alongside the cones (not just stop):
    centre spacing 1.75 m vs ego radius 1.22 + cone radius 0.31 → clearance 0.225 m: fine with the static margin
    (0.2 m), blocked with the vehicle margin (0.4 m)."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_lattice import ROUTE, ego_at, make_bev
    # cones start at x = 50 so the 3.5 s lane change (the 2 s one exceeds 4 m/s² lateral) is complete before them:
    # the test is about driving ALONGSIDE a boundary cone line, not about cutting in front of the first cone
    cones = [Track(id=100 + i, x=50.0 + 2 * i, y=-1.75, vx=0.0, vy=0.0, length=0.6, width=0.6, kind="static")
             for i in range(10)]
    blocker = Track(id=99, x=55.0, y=0.0, vx=0.0, vy=0.0, length=1.0, width=3.0, kind="static")
    ego = ego_at(20.0, 8.0)

    def passes(margin):
        p = LatticePlanner(LatticeConfig(margin_static=margin))
        p.plan(make_bev(ego, objects=[*cones, blocker]), ego, ROUTE)
        return any(k.feasible and k.d_target == -3.5 and float(np.max(k.s_t)) > 57.0 for k in p.last)  # past the closure, alongside the cones

    assert passes(LatticeConfig().margin_static)
    assert not passes(0.4)  # the old (vehicle) margin: the diagnosis for 18868
