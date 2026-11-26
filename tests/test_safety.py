"""TTC safety layer (D-048, with Nitin's two changes): a space-time conflict check of the planner's path over a few
speed profiles. Written before planning/safety.py.

Frame: CARLA (left-handed, +y = right of +x). The ego starts at the origin heading +x unless stated.
"""

import math

import numpy as np
import pytest

from bev.rasterize import GridSpec, grid_to_ego
from core.types import BEV, EgoState, Track, Trajectory
from planning.lattice import LatticeConfig, LatticePlanner
from planning.route import build_route, project
from planning.safety import PROFILES, SafetyConfig, TTCSafetyLayer, choose_profile, in_path_pedestrian

H_EGO, W_EGO = 2.45, 1.05  # lattice ego half length / half width
REAR = -1.43  # rear-axle offset (pure pursuit reads traj.v there, D-042)


def straight_traj(v0: float, length: float = 150.0, plan_v=None) -> Trajectory:
    """A lattice-like output on the x axis: geometry from 2 m behind the ego, speed sampled 0.5 s ahead (D-042)."""
    t = np.arange(0.0, 5.0 + 1e-9, 0.1)
    vp = np.full_like(t, v0) if plan_v is None else np.asarray(plan_v(t), float)
    sp = np.r_[0.0, np.cumsum(0.5 * (vp[1:] + vp[:-1]) * 0.1)]
    xs = np.arange(-2.0, length, 0.5)
    t_of_s = np.interp(xs.clip(0), sp, t, right=t[-1])
    v = np.interp(t_of_s + 0.5, t, vp)
    return Trajectory(xy=np.column_stack([xs, np.zeros_like(xs)]), s=xs - xs[0], v=v,
                      info={"t_plan": t, "v_plan": vp, "s_plan": sp})


def bev(objects, road_half: float | None = None) -> BEV:
    """BEV with only the objects, or also a drivable channel |y| < road_half (sidewalks beyond)."""
    if road_half is None:
        return BEV(grid=np.zeros((1, 10, 10), np.float32), resolution=0.5, channels=("vehicles",), objects=objects)
    spec = GridSpec()
    rr, cc = np.meshgrid(np.arange(spec.height) + 0.5, np.arange(spec.width) + 0.5, indexing="ij")
    ego_xy = grid_to_ego(np.stack([rr.ravel(), cc.ravel()], axis=1), spec)
    drv = (np.abs(ego_xy[:, 1]) < road_half).reshape(spec.height, spec.width).astype(np.float32)
    return BEV(grid=drv[None], resolution=spec.res, channels=("drivable",), objects=objects)


def ego(v: float, x: float = 0.0, y: float = 0.0, yaw: float = 0.0) -> EgoState:
    return EgoState(x=x, y=y, yaw=yaw, speed=v, t=0.0, speed_limit=13.9)


def car(id_, x, y, v=0.0, yaw=0.0, paths=()):
    return Track(id=id_, x=x, y=y, vx=v * math.cos(yaw), vy=v * math.sin(yaw), length=4.9, width=2.1,
                 kind="vehicle", yaw=yaw, paths=paths)


def ped(id_, x, y, vx=0.0, vy=0.0):
    return Track(id=id_, x=x, y=y, vx=vx, vy=vy, length=1.0, width=1.0, kind="pedestrian")  # MIN_PED_HALF 0.5


def run(layer, traj, objs, e, b=None):
    b = b if b is not None else bev(objs)
    return layer.check(traj, b, objs, e)


def assert_no_override(out, traj, layer):
    assert layer.debug["safety_active"] is False
    assert layer.debug["safety_profile"] == "plan" and layer.debug["safety_reason"] == ""
    assert out is traj  # passed through untouched


# ---- choice rule (pure) ---------------------------------------------------------------------------------------------
def test_profile_order_is_gentlest_first():
    assert PROFILES == ("plan", "hold", "yield", "comfort", "emergency")


def test_choice_gentlest_conflict_free_else_latest_conflict():
    inf = math.inf
    assert choose_profile([inf, inf, inf, inf, inf]) == 0
    assert choose_profile([1.0, 2.0, inf, inf, inf]) == 2  # gentlest conflict-free
    assert choose_profile([1.0, 1.2, 1.5, 1.4, 1.1]) == 2  # none free: latest first conflict
    assert choose_profile([1.0, 1.5, 1.5, 1.2, 1.0]) == 1  # tie → gentler
    assert choose_profile([inf, inf, inf, inf, inf], min_index=3) == 3  # pedestrian-in-path floor
    assert choose_profile([1.0, 1.0, 1.0, 1.1, 1.3], min_index=3) == 4


# ---- front / crossing -----------------------------------------------------------------------------------------------
def test_stopped_lead_ahead_brakes_and_stops_short():
    layer = TTCSafetyLayer(SafetyConfig())
    traj, objs = straight_traj(8.0), [car(1, 15.0, 0.0)]  # stopped car 15 m ahead; plan ignores it
    out = run(layer, traj, objs, ego(8.0))
    d = layer.debug
    assert d["safety_active"] and d["safety_profile"] in ("comfort", "emergency") and d["safety_reason"] == "front"
    assert d["safety_obj"] == 1 and d["ttc_planned"] < 2.0 and d["ttc_chosen"] == math.inf
    # the rewritten speeds reach 0 before the lead's rear bumper (12.55 m) minus the ego's front half (2.45 m)
    stop_x = float(out.xy[np.argmax(out.v <= 1e-6), 0])
    assert stop_x < 12.55 - H_EGO + 2.0  # (geometry points carry the speed 0.5 s ahead → index is a little early)


def test_crossing_pedestrian_makes_it_brake_enough_to_let_them_cross():
    layer = TTCSafetyLayer(SafetyConfig())
    objs = [ped(5, 14.0, 4.0, vy=-1.4)]  # walks from the right side across our lane, reaches y = 0 at ~2.9 s
    run(layer, straight_traj(6.0), objs, ego(6.0), bev(objs, road_half=5.25))
    d = layer.debug
    assert d["safety_active"] and d["safety_reason"] == "pedestrian" and d["safety_obj"] == 5
    # gentlest conflict-free: −2 m/s² from 6 m/s already stops in 9 m, short of the crossing line at x = 14 m
    assert d["safety_profile"] in ("yield", "comfort", "emergency") and d["ttc_chosen"] == math.inf


def test_oncoming_car_in_its_own_lane_on_a_curve_is_not_a_threat():
    """CV extrapolation of an oncoming car on a curve cuts across our lane; its lane-following path does not."""
    R = 40.0  # left curve: centre at (0, -R) in CARLA's frame (left = −y)
    th = np.linspace(0.0, 1.5, 300)
    ego_xy = np.column_stack([R * np.sin(th), -R + R * np.cos(th)])
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(ego_xy, axis=0).T))]
    t = np.arange(0.0, 5.0 + 1e-9, 0.1)
    traj = Trajectory(xy=ego_xy, s=s, v=np.full(len(s), 8.0),
                      info={"t_plan": t, "v_plan": np.full_like(t, 8.0), "s_plan": 8.0 * t})
    Ro = R - 3.5  # oncoming lane = the one on our left, i.e. nearer the curve's centre (right-hand traffic)
    th_o = np.linspace(1.2, 0.0, 200)  # it starts ahead (θ = 1.2) and drives back towards θ = 0
    oxy = np.column_stack([Ro * np.sin(th_o), -R + Ro * np.cos(th_o)])
    os_ = np.r_[0.0, np.cumsum(np.hypot(*np.diff(oxy, axis=0).T))]
    yaw0 = math.atan2(oxy[1, 1] - oxy[0, 1], oxy[1, 0] - oxy[0, 0])
    oncoming = car(9, oxy[0, 0], oxy[0, 1], v=8.0, yaw=yaw0, paths=((oxy, os_),))
    layer = TTCSafetyLayer(SafetyConfig())
    out = run(layer, traj, [oncoming], ego(8.0))
    assert_no_override(out, traj, layer)


# ---- rear objects (Nitin's change 1) --------------------------------------------------------------------------------
def test_faster_follower_in_our_lane_on_a_free_road_is_ignored():
    """CV puts a faster follower into our back bumper within the horizon under EVERY profile; it must avoid us."""
    layer = TTCSafetyLayer(SafetyConfig())
    traj, objs = straight_traj(6.0), [car(2, -9.0, 0.2, v=11.0)]
    out = run(layer, traj, objs, ego(6.0))
    assert_no_override(out, traj, layer)


def test_faster_follower_in_our_lane_is_ignored_with_the_planners_lane_reference():
    """Same, through the real lattice (its physical lane reference, D-036) and several ticks: nothing logged."""
    route = build_route(np.column_stack([np.arange(-50.0, 400.5), np.zeros(451)]), step=1.0)
    planner, layer = LatticePlanner(LatticeConfig()), TTCSafetyLayer(SafetyConfig())
    for k in range(5):
        e = ego(6.0, x=0.3 * k)
        objs = [car(2, -9.0 + 0.55 * k, 0.2, v=11.0)]
        traj = planner.plan(bev(objs), e, route)
        assert "lane_ref" in traj.info
        out = layer.check(traj, bev(objs), objs, e)
        assert_no_override(out, traj, layer)


def test_car_merging_from_behind_left_makes_us_yield():
    """36792 seed 0 geometry (D-048): 10 m/s, 10 m behind, 4.6 m to the left, angled 5° towards our lane; ego 6.9 m/s.
    The planner's rear filter ignores it for lane-keeping candidates; the safety layer must not."""
    layer = TTCSafetyLayer(SafetyConfig())
    objs = [car(3, -10.0, -4.6, v=10.0, yaw=math.radians(5.0))]
    run(layer, straight_traj(6.9), objs, ego(6.9))
    d = layer.debug
    assert d["safety_active"] and d["safety_reason"] == "merge_side" and d["safety_obj"] == 3
    assert d["safety_profile"] in ("hold", "yield", "comfort")  # yield to it, no emergency stop
    assert d["ttc_chosen"] == math.inf


def test_rear_car_in_another_lane_that_stays_in_its_lane_is_not_a_threat():
    xy = np.column_stack([np.arange(-12.0, 80.0, 1.0), np.full(92, -3.5)])
    path = (xy, np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    layer = TTCSafetyLayer(SafetyConfig())
    traj, objs = straight_traj(6.0), [car(4, -12.0, -3.5, v=12.0, paths=(path,))]
    assert_no_override(run(layer, traj, objs, ego(6.0)), traj, layer)


def test_follower_ignored_but_stopped_lead_still_braked_for_only_as_hard_as_needed():
    layer = TTCSafetyLayer(SafetyConfig())
    objs = [car(1, 30.0, 0.0), car(2, -8.0, 0.0, v=9.0)]  # stopped lead 30 m ahead, faster follower in our lane
    run(layer, straight_traj(8.0), objs, ego(8.0))
    d = layer.debug
    assert d["safety_obj"] == 1 and d["safety_reason"] == "front"
    assert d["safety_profile"] in ("yield", "comfort")  # 8²/(2·2) = 16 m < 30 − 4.9: no emergency needed


# ---- pedestrian-in-path rule (Nitin's change 2) ---------------------------------------------------------------------
def test_pedestrian_on_the_road_walking_out_of_our_path_still_forces_a_stop():
    """CV says it clears our corridor before we arrive; a pedestrian standing on the road in our path is not a bet."""
    layer = TTCSafetyLayer(SafetyConfig())
    objs = [ped(6, 8.0, 0.5, vy=1.5)]
    run(layer, straight_traj(5.0), objs, ego(5.0), bev(objs, road_half=5.25))
    d = layer.debug
    assert d["safety_active"] and d["safety_reason"] == "pedestrian_in_path"
    assert d["safety_profile"] in ("comfort", "emergency")


def test_stationary_pedestrian_on_the_sidewalk_is_not_an_override():
    """1.5 m between the car's side and the pedestrian (centre 2.55 m from our path), on a sidewalk cell."""
    layer = TTCSafetyLayer(SafetyConfig())
    objs = [ped(7, 10.0, W_EGO + 1.5)]
    traj = straight_traj(6.0)
    out = run(layer, traj, objs, ego(6.0), bev(objs, road_half=1.75))
    assert_no_override(out, traj, layer)


def test_in_path_rule_counts_drivable_cells_not_the_kerb():
    """Inside the 1.85 m rule corridor but outside the car's own footprint (+0.3 m): only on drivable cells."""
    cfg, traj = SafetyConfig(), straight_traj(6.0)
    p = ped(8, 8.0, 1.6)
    assert not in_path_pedestrian(p, traj, ego(6.0), bev([p], road_half=1.5), cfg)  # sidewalk (kerb at 1.5 m)
    assert in_path_pedestrian(p, traj, ego(6.0), bev([p], road_half=3.0), cfg)  # on the road
    q = ped(9, 8.0, 0.8)  # inside our footprint corridor: counts even on a non-drivable cell
    assert in_path_pedestrian(q, traj, ego(6.0), bev([q], road_half=0.5), cfg)
    far = ped(10, 60.0, 0.0)  # beyond the stopping distance (6²/8 + 2.45 + 3 ≈ 10 m)
    assert not in_path_pedestrian(far, traj, ego(6.0), bev([far], road_half=3.0), cfg)


# ---- hysteresis and output ------------------------------------------------------------------------------------------
def test_override_held_for_half_a_second_after_the_threat_clears():
    cfg = SafetyConfig()
    layer = TTCSafetyLayer(cfg)
    run(layer, straight_traj(8.0), [car(1, 15.0, 0.0)], ego(8.0))
    held = layer.debug["safety_profile"]
    assert held != "plan"
    for k in range(cfg.hold_ticks - 1):  # threat gone: still held
        run(layer, straight_traj(8.0), [], ego(8.0))
        assert layer.debug["safety_active"] and layer.debug["safety_profile"] == held, k
        assert layer.debug["safety_reason"] == "hold"
    traj = straight_traj(8.0)
    assert_no_override(run(layer, traj, [], ego(8.0)), traj, layer)


def test_rewritten_speed_follows_the_lattice_preview_convention():
    """Pure pursuit's PID reads traj.v at the rear-axle projection = the chosen profile's speed 0.5 s ahead."""
    layer = TTCSafetyLayer(SafetyConfig())
    out = run(layer, straight_traj(8.0), [car(1, 15.0, 0.0)], ego(8.0))
    prof = layer.debug["safety_profile"]
    a = {"yield": 2.0, "comfort": 4.0, "emergency": 8.0}[prof]
    v_rear = float(np.interp(project(out.xy, out.s, (REAR, 0.0)).s, out.s, out.v))
    assert v_rear == pytest.approx(8.0 - a * 0.5, abs=0.05)
    assert np.all(np.diff(out.info["v_plan"]) <= 1e-9)  # monotone braking profile in the plan info
    assert out.info["t_plan"] is not None and len(out.info["v_plan"]) == len(out.info["t_plan"])


def test_no_objects_passes_through_and_is_fast():
    layer = TTCSafetyLayer(SafetyConfig())
    traj = straight_traj(8.0)
    assert_no_override(run(layer, traj, [], ego(8.0)), traj, layer)
    assert layer.debug["ttc_planned"] == math.inf


def test_safety_only_ever_slows_down():
    """Every profile is min(plan, profile): the layer never asks for more speed than the planner."""
    layer = TTCSafetyLayer(SafetyConfig())
    traj = straight_traj(4.0, plan_v=lambda t: np.minimum(4.0 + 2.0 * t, 10.0))  # plan accelerates
    out = run(layer, traj, [car(1, 25.0, 0.0)], ego(4.0))
    assert layer.debug["safety_active"]
    plan_on_grid = np.interp(out.info["t_plan"], traj.info["t_plan"], traj.info["v_plan"])
    assert np.all(out.info["v_plan"] <= plan_on_grid + 1e-9)
    assert np.all(out.v <= traj.v + 1e-9)
