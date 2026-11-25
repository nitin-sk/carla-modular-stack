"""Lattice planner behaviour on hand-built BEVs (planning/lattice.py). Straight road along +x; CARLA frame (+y right).

Lanes: ego lane centred on y = 0 (the route), a second lane on the LEFT centred on y = −3.5 when `two_lanes`.
"""

import math

import numpy as np
import pytest

from bev.channels import CHANNELS
from bev.rasterize import GridSpec, box_corners, fill_convex, world_to_grid
from core.types import BEV, EgoState, Track
from planning.lattice import LatticeConfig, LatticePlanner
from planning.route import build_route

SPEC = GridSpec()
ROUTE = build_route(np.array([[0.0, 0.0], [400.0, 0.0]]), step=1.0)


def make_bev(ego: EgoState, two_lanes=True, tl_line_x=None, stop_sign_x=None, objects=(), left_oncoming=False):
    grid = np.zeros((len(CHANNELS), SPEC.height, SPEC.width), np.float32)

    def rect(ch, x0, x1, y0, y1):
        poly = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        fill_convex(grid[CHANNELS.index(ch)], [world_to_grid(poly, ego.x, ego.y, ego.yaw, SPEC)])

    rect("drivable", ego.x - 100, ego.x + 200, -5.25 if two_lanes else -1.75, 1.75)
    rect("same_direction", ego.x - 100, ego.x + 200, -1.75 if left_oncoming or not two_lanes else -5.25, 1.75)
    if tl_line_x is not None:
        rect("tl_stop", tl_line_x, tl_line_x + 1.0, -1.75, 1.75)
    if stop_sign_x is not None:
        rect("stop_sign", stop_sign_x, stop_sign_x + 1.0, -1.75, 1.75)
    for o in objects:
        ch = "pedestrians" if o.kind == "pedestrian" else "vehicles"
        fill_convex(grid[CHANNELS.index(ch)],
                    [world_to_grid(box_corners(o.x, o.y, o.yaw, o.length / 2, o.width / 2), ego.x, ego.y, ego.yaw, SPEC)])
    return BEV(grid=grid, resolution=SPEC.res, channels=CHANNELS, objects=list(objects))


def ego_at(x, v, y=0.0, limit_kmh=50.0):
    return EgoState(x=x, y=y, yaw=0.0, speed=v, t=0.0, speed_limit=limit_kmh / 3.6)


def plan(ego, **kw):
    p = LatticePlanner(LatticeConfig())
    return p, p.plan(make_bev(ego, **kw), ego, ROUTE)


def test_empty_road_accelerates_in_lane():
    _, tr = plan(ego_at(20.0, 0.0))
    assert tr.info["n_feasible"] > 0 and not tr.info["fallback"]
    assert tr.info["chosen_d"] == 0.0
    assert tr.v[5] > 0.5  # the speed handed to the controller (0.5 s preview) is above the current 0 m/s
    assert np.all(np.diff(tr.s) > 0)


def test_goes_around_a_stopped_car_when_the_left_lane_is_free():
    blocker = Track(id=1, x=50.0, y=0.0, vx=0.0, vy=0.0, length=4.6, width=2.0, kind="vehicle")
    _, tr = plan(ego_at(20.0, 8.0), objects=[blocker])
    assert tr.info["chosen_d"] == pytest.approx(-3.5)  # left lane (CARLA: −y is left)
    assert not tr.info["fallback"]


def test_stops_behind_a_stopped_car_when_there_is_no_other_lane():
    blocker = Track(id=1, x=50.0, y=0.0, vx=0.0, vy=0.0, length=4.6, width=2.0, kind="vehicle")
    _, tr = plan(ego_at(20.0, 8.0), two_lanes=False, objects=[blocker])
    assert tr.info["chosen_kind"] == "stop:obstacle"
    front_at_end = float(np.max(tr.info["s_plan"])) + LatticeConfig().ego_half_length
    assert front_at_end <= 50.0 - 2.3 - 1.0  # stops before the blocker's rear bumper with a gap


def test_stops_for_a_red_light_it_can_stop_for():
    cfg = LatticeConfig()
    _, tr = plan(ego_at(20.0, 8.0), tl_line_x=45.0)
    assert tr.info["chosen_kind"] == "stop:red_light"
    assert float(np.max(tr.info["s_plan"])) + cfg.ego_half_length <= 45.0 - cfg.stop_gap + 1e-6


def test_does_not_slam_on_the_brakes_for_a_red_line_it_cannot_stop_for():
    # 14 m/s with the line 3 m ahead of the front bumper: stopping needs 14²/(2·6) = 16 m > 3 m → proceed
    _, tr = plan(ego_at(20.0, 14.0), tl_line_x=20.0 + 2.45 + 3.0)
    assert not tr.info["chosen_kind"].startswith("stop:red")
    assert tr.info["n_feasible"] > 0


@pytest.mark.parametrize("bumper_gap, v", [(0.1, 0.3), (0.1, 0.0), (0.6, 0.9)])
def test_does_not_go_through_a_red_light_after_creeping_past_the_stop_point(bumper_gap, v):
    # B1 v2 route 11658, all 3 seeds: the controller rolled the car ~0.9 m past the stop point (stop_gap = 1 m before
    # the line), so the bumper was ~0.1 m BEFORE the line, slow enough to stop. The old "can I still stop?" test was
    # measured to the stop point, said no, dropped the red light, and the car drove through on red (D-038).
    cfg = LatticeConfig()
    line = 45.0
    x = line - bumper_gap - cfg.ego_half_length
    _, tr = plan(ego_at(x, v), tl_line_x=line)
    assert tr.info["chosen_kind"] not in ("keep", "follow")
    assert float(np.max(tr.info["s_plan"])) + cfg.ego_half_length <= line + 1e-6  # never past the line


def test_yields_to_a_crossing_pedestrian():
    # walker 20 m ahead, 4 m to the right, crossing leftwards at 1.5 m/s: in our lane in ~2.7 s, when a car at
    # 8 m/s would be there (20 m / 8 m/s = 2.5 s)
    ped = Track(id=7, x=40.0, y=4.0, vx=0.0, vy=-1.5, length=0.6, width=0.6, kind="pedestrian", yaw=-math.pi / 2)
    _, tr = plan(ego_at(20.0, 8.0), objects=[ped])
    v_plan = tr.info["v_plan"]
    assert tr.info["reject_counts"].get("collision", 0) > 0
    assert v_plan[25] < 6.0  # slower than the 8 m/s it would otherwise keep at t = 2.5 s


def test_stop_sign_stop_then_go():
    p = LatticePlanner(LatticeConfig())
    cfg = p.cfg
    line = 30.0
    stop_point = line - cfg.stop_gap - cfg.ego_half_length
    # approaching: must plan to stop
    ego = ego_at(15.0, 6.0)
    tr = p.plan(make_bev(ego, stop_sign_x=line), ego, ROUTE)
    assert tr.info["chosen_kind"] == "stop:stop_sign"
    # standing at the stop point: the stop is "served" …
    ego = ego_at(stop_point, 0.0)
    p.plan(make_bev(ego, stop_sign_x=line), ego, ROUTE)
    # … so on the next tick it may go
    tr = p.plan(make_bev(ego, stop_sign_x=line), ego, ROUTE)
    assert not tr.info["chosen_kind"].startswith("stop:stop_sign")
    assert tr.v[5] > 0.3


def test_output_includes_path_behind_the_ego_and_a_tail():
    _, tr = plan(ego_at(20.0, 5.0))
    assert tr.xy[0, 0] == pytest.approx(18.0, abs=0.01)  # 2 m behind
    assert tr.s[-1] > 30.0


def test_two_way_road_still_goes_around_a_stopped_car_through_the_oncoming_lane():
    blocker = Track(id=1, x=50.0, y=0.0, vx=0.0, vy=0.0, length=4.6, width=2.0, kind="vehicle")
    _, tr = plan(ego_at(20.0, 8.0), objects=[blocker], left_oncoming=True)
    assert tr.info["chosen_d"] == pytest.approx(-3.5)  # Bench2Drive's "TwoWays" scenarios need exactly this
    assert tr.info["chosen_terms"]["oncoming"] > 0


def test_two_way_road_follows_a_slow_car_instead_of_pulling_into_oncoming_traffic():
    lead = Track(id=1, x=45.0, y=0.0, vx=4.0, vy=0.0, length=4.6, width=2.0, kind="vehicle")
    _, tr = plan(ego_at(20.0, 6.0), objects=[lead], left_oncoming=True)
    assert abs(tr.info["chosen_d"]) < 1.0
    assert tr.info["chosen_terms"]["oncoming"] == 0.0


def test_multi_lane_road_changes_into_a_free_same_direction_lane_to_pass_slow_traffic():
    lead = Track(id=1, x=45.0, y=0.0, vx=4.0, vy=0.0, length=4.6, width=2.0, kind="vehicle")
    _, tr = plan(ego_at(20.0, 6.0), objects=[lead], left_oncoming=False)
    assert tr.info["chosen_d"] == pytest.approx(-3.5)
    assert tr.info["chosen_terms"]["oncoming"] == 0.0


def test_urban_road_stays_behind_moderately_slower_traffic_instead_of_weaving():
    lead = Track(id=1, x=45.0, y=0.0, vx=6.0, vy=0.0, length=4.6, width=2.0, kind="vehicle")
    _, tr = plan(ego_at(20.0, 6.0, limit_kmh=30.0), objects=[lead], left_oncoming=False)
    assert abs(tr.info["chosen_d"]) < 1.0


# ---- standstill cases from the B1 smoke test (results/scratch/b1smoke): the car must not freeze -----------------

def test_pulls_away_from_standstill_closed_loop():
    """Ideal tracking of each tick's plan for 3 s. Before the fix: target ≈ 0.3 m/s forever (no acceleration build-up,
    every faster profile violating 3 m/s² with fixed durations)."""
    p = LatticePlanner(LatticeConfig())
    x, v, t = 20.0, 0.0, 0.0
    for _ in range(60):
        ego = EgoState(x=x, y=0.3, yaw=0.0, speed=v, t=t, speed_limit=30 / 3.6)
        tr = p.plan(make_bev(ego), ego, ROUTE)
        assert not tr.info["fallback"] and tr.info["chosen_kind"] != "emergency"
        v_next = float(np.interp(0.05, tr.info["t_plan"], tr.info["v_plan"]))
        x, v, t = x + 0.5 * (v + v_next) * 0.05, v_next, t + 0.05
    assert v > 4.0


def test_creeps_up_to_a_stopped_car_far_ahead_from_standstill_and_stops_behind_it():
    """Closed loop with ideal tracking. Before the fix: no forward candidate was feasible from standstill (every
    stop profile with T ≤ 5 s needed > 3 m/s²), so the car stood still 25 m behind and was declared blocked."""
    blocker = Track(id=1, x=50.0, y=0.0, vx=0.0, vy=0.0, length=4.6, width=2.0, kind="vehicle")
    p = LatticePlanner(LatticeConfig())
    x, v, t = 20.0, 0.0, 0.0
    for _ in range(400):  # 20 s
        ego = EgoState(x=x, y=0.0, yaw=0.0, speed=v, t=t, speed_limit=30 / 3.6)
        tr = p.plan(make_bev(ego, two_lanes=False, objects=[blocker]), ego, ROUTE)
        assert not tr.info["fallback"]
        v_next = float(np.interp(0.05, tr.info["t_plan"], tr.info["v_plan"]))
        x, v, t = x + 0.5 * (v + v_next) * 0.05, v_next, t + 0.05
    front, rear_of_blocker = x + p.cfg.ego_half_length, 50.0 - 2.3
    assert v < 0.1 and rear_of_blocker - 10.0 < front < rear_of_blocker - 1.0


def test_steers_around_a_blocker_from_standstill_with_the_stopping_gap():
    # stopped 7 m (follow_gap) behind a parked car, left lane free: pulls out via a distance-based lane change
    blocker = Track(id=1, x=20.0 + 2.45 + 7.0 + 2.3, y=0.0, vx=0.0, vy=0.0, length=4.6, width=2.0, kind="vehicle")
    _, tr = plan(ego_at(20.0, 0.0), objects=[blocker])
    assert tr.info["chosen_d"] == pytest.approx(-3.5)


def test_crawling_on_a_kinked_polyline_route_is_not_rejected_for_curvature():
    """Gentle R = 60 m bend given as 1 m segments (heading kinks at vertices), car crawling at 0.3 m/s. Before the fix
    curvature was Δheading / (cm-sized step) per time sample, which rejected every candidate (B1 smoke, route 24519)."""
    a = np.linspace(0, 1.2, 73)
    route = build_route(np.stack([60 * np.sin(a), 60 - 60 * np.cos(a)], axis=1), step=1.0)
    x, y = 60 * np.sin(0.3), 60 - 60 * np.cos(0.3)
    ego = EgoState(x=x, y=y, yaw=0.3, speed=0.3, t=0.0, speed_limit=30 / 3.6)
    grid = np.zeros((len(CHANNELS), SPEC.height, SPEC.width), np.float32)
    grid[CHANNELS.index("drivable")] = 1.0
    grid[CHANNELS.index("same_direction")] = 1.0
    p = LatticePlanner(LatticeConfig())
    tr = p.plan(BEV(grid=grid, resolution=SPEC.res, channels=CHANNELS), ego, route)
    assert tr.info["chosen_kind"] != "emergency" and tr.info["reject_counts"].get("curvature", 0) < tr.info["n_candidates"] / 2


def _side_road_case(connects: bool):
    ego = ego_at(20.0, 8.0)
    bev = make_bev(ego)
    poly = np.array([[40.0, -30.0], [44.0, -30.0], [44.0, -5.25 if connects else -12.0], [40.0, -5.25 if connects else -12.0]])
    fill_convex(bev.grid[CHANNELS.index("drivable")], [world_to_grid(poly, ego.x, ego.y, ego.yaw, SPEC)])
    # a car on the side road heading towards our road at 10 m/s: straight-line, it reaches our lane in ≈ 2.2 s
    car = Track(id=5, x=42.0, y=-25.0, vx=0.0, vy=10.0, length=4.6, width=2.0, kind="vehicle", yaw=math.pi / 2)
    bev.objects = [car]
    p = LatticePlanner(LatticeConfig())
    return p.plan(bev, ego, ROUTE)


def test_prediction_stops_where_the_road_ends():
    tr = _side_road_case(connects=False)
    assert tr.info["reject_counts"].get("collision", 0) == 0  # held at the dead end, 7 m short of our road


def test_prediction_still_crosses_when_the_roads_connect():
    tr = _side_road_case(connects=True)
    assert tr.info["reject_counts"].get("collision", 0) > 0


def test_passing_an_oncoming_car_on_narrow_3_m_lanes_is_not_a_collision():
    """Town07-like two-lane road, 3.0 m lanes. With 3 circles per body the inflated widths + 0.4 m margin needed
    ≈ 3.0 m between centrelines, so every oncoming car "collided" and the car stalled (B1 smoke 4, route 334)."""
    ego = ego_at(20.0, 8.0)
    oncoming = Track(id=3, x=60.0, y=-3.0, vx=-8.0, vy=0.0, length=4.6, width=2.0, kind="vehicle", yaw=math.pi)
    p = LatticePlanner(LatticeConfig())
    tr = p.plan(make_bev(ego, objects=[oncoming], left_oncoming=True), ego, ROUTE)
    keep = [k for k in p.last if k.kind == "keep" and k.d_target == 0.0]
    assert any(k.feasible for k in keep)
    # it keeps driving in its lane; a small nudge away from the oncoming car (proximity cost) is fine
    assert tr.info["chosen_kind"] in ("keep", "follow") and abs(tr.info["chosen_d"]) <= 0.5



def _scenes():
    blocker = Track(id=1, x=50.0, y=0.0, vx=0.0, vy=0.0, length=4.6, width=2.0, kind="vehicle")
    lead = Track(id=2, x=45.0, y=0.0, vx=4.0, vy=0.0, length=4.6, width=2.0, kind="vehicle")
    ped = Track(id=7, x=40.0, y=4.0, vx=0.0, vy=-1.5, length=0.6, width=0.6, kind="pedestrian", yaw=-math.pi / 2)
    traffic = [Track(id=10 + i, x=30 + 10 * i, y=(-3.5 if i % 2 else 0.0) + 0.1, vx=3.0 * (i % 3), vy=0.0,
                     length=4.6, width=2.0, kind="vehicle") for i in range(8)]
    return [(ego_at(20.0, 0.0), {}), (ego_at(20.0, 8.0), {"objects": [blocker]}),
            (ego_at(20.0, 6.0), {"objects": [lead]}), (ego_at(20.0, 6.0), {"objects": [lead], "left_oncoming": True}),
            (ego_at(20.0, 8.0), {"objects": [ped]}), (ego_at(20.0, 8.0), {"objects": [*traffic, ped]}),
            (ego_at(20.0, 0.0), {"objects": traffic}), (ego_at(20.0, 8.0), {"tl_line_x": 45.0})]


@pytest.mark.parametrize("i", range(8))
def test_lazy_collision_checking_picks_exactly_what_checking_everything_picks(i):
    ego, kw = _scenes()[i]
    lazy, full = LatticePlanner(LatticeConfig()), LatticePlanner(LatticeConfig(lazy_collision=False))
    a, b = lazy.plan(make_bev(ego, **kw), ego, ROUTE), full.plan(make_bev(ego, **kw), ego, ROUTE)
    assert a.id == b.id and a.info["chosen_cost"] == pytest.approx(b.info["chosen_cost"])
    assert a.info["fallback"] == b.info["fallback"]



def test_batched_cost_equals_reference_cost():
    """The planner computes costs batched; planning/costs.candidate_cost documents them. They must agree."""
    from planning.costs import candidate_cost
    lead = Track(id=2, x=45.0, y=0.0, vx=4.0, vy=0.0, length=4.6, width=2.0, kind="vehicle")
    ego = ego_at(20.0, 6.0)
    p = LatticePlanner(LatticeConfig(lazy_collision=False))
    p.plan(make_bev(ego, objects=[lead]), ego, ROUTE)
    checked = [k for k in p.last if k.feasible]
    assert checked
    for k in checked[:20]:
        v_des = np.full_like(k.s_t, 50 / 3.6)  # straight road: reference = speed limit
        cap = 4.0 if abs(k.d_target) < LatticeConfig().lane_half_width else float("inf")
        cost, _ = candidate_cost(k, np.minimum(v_des, cap), k.terms["proximity"], 0.0, 0.0, p.cfg.weights,
                                     p.cfg.dt, k.terms["oncoming"], v_des, cap)
        assert cost == pytest.approx(k.cost, rel=1e-6, abs=1e-6)


def _parked_patrol(x, sideways):
    """Leaderboard parked Nissan Patrol in a 2.5 m parking lane right of our 3.5 m lane (centre 0.1 m inside the
    parking-lane centre, as measured for the 10791 slots). sideways=True: the box the oracle drew before D-034 from
    CARLA's mesh extent (x 1.51 as half-length, y 2.28 as half-width)."""
    hl, hw = (1.51, 2.28) if sideways else (2.50, 0.97)
    return Track(id=77, x=x, y=1.75 + 1.25 - 0.1, vx=0.0, vy=0.0, length=2 * hl, width=2 * hw, kind="vehicle")


def test_drives_past_a_parked_car_in_the_parking_lane_with_the_vehicle_margin():
    """Route 10791 (D-034): with the true box, keeping the lane past a parked car is feasible at the VEHICLE margin;
    with the old sideways box the car poked ~1 m into our lane and every in-lane candidate was blocked."""
    def passes(sideways):
        ego = ego_at(20.0, 6.0)
        p = LatticePlanner(LatticeConfig(lazy_collision=False))
        p.plan(make_bev(ego, objects=[_parked_patrol(40.0, sideways)]), ego, ROUTE)
        return any(k.feasible and abs(k.d_target) < 0.6 and float(np.max(k.s_t)) > 45.0 for k in p.last)

    assert passes(sideways=False)
    assert not passes(sideways=True)
