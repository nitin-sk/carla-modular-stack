"""Effective speed preview of each controller (D-042).

The lattice samples each output point's speed `preview_s` (0.5 s) ahead in time, so pure pursuit's PID tracks the plan
0.5 s ahead (D-028). The MPC reads the same traj.v and hands its PID its own planned speed `speed_preview` (3 × 0.1 s)
ahead, which looked like a double preview (0.8 s). Measured: it is NOT. The MPC's reference starts at the rear-axle
projection (1.38 m behind the centre, where the trajectory carries the plan's t = 0 + 0.5 s speed), and its
acceleration-rate cost makes its planned speed lag the reference, so its effective preview is ≈ 0.3–0.45 s, i.e. close
to pure pursuit's. This test keeps it that way: B1 → B2 must not change how far ahead the speed is tracked.

τ is the plan time at which the planned speed equals what the controller passes to its PID.
"""

import math

import numpy as np
import pytest

from control.mpc import MPCConfig, MPCController
from control.pp_pid import PPPIDConfig, PurePursuitPID, VehicleGeometry
from core.types import BEV, EgoState, Track
from planning.lattice import LatticeConfig, LatticePlanner
from planning.route import build_route, project

GEOM = VehicleGeometry(wheelbase=2.86, rear_offset=-1.38, max_steer=math.radians(70))  # measured (Phase 1, D-011)
ROUTE = build_route(np.column_stack([np.arange(0.0, 400.5), np.zeros(401)]), step=1.0)


def _bev(objects):
    return BEV(grid=np.zeros((1, 10, 10), np.float32), resolution=0.5, channels=["vehicles"], objects=objects)


def _wall(x):
    return [Track(id=1, x=x, y=0.0, vx=0.0, vy=0.0, length=4.6, width=14.0, kind="vehicle", yaw=0.0)]


def _tau(v_cmd, t_plan, v_plan):
    tt = np.linspace(0.0, float(t_plan[-1]), 5001)
    return float(tt[np.argmin(np.abs(np.interp(tt, t_plan, v_plan) - v_cmd))])


CASES = [(2.0, []), (5.0, []), (6.0, _wall(40.0)), (8.0, _wall(50.0)), (2.0, _wall(25.0))]  # accelerate / brake


@pytest.mark.parametrize("v0,objects", CASES)
def test_mpc_effective_speed_preview_matches_pure_pursuit_not_double(v0, objects):
    ego = EgoState(x=10.0, y=0.0, yaw=0.0, speed=v0, t=0.0, speed_limit=8.33)
    tr = LatticePlanner(LatticeConfig()).plan(_bev(objects), ego, ROUTE)
    tp, vp = np.asarray(tr.info["t_plan"]), np.asarray(tr.info["v_plan"])
    pp, mpc = PurePursuitPID(PPPIDConfig(), GEOM), MPCController(MPCConfig(pid_target="mpc"), GEOM)
    pp.step(tr, ego)
    mpc.step(tr, ego)
    tau_pp, tau_mpc = _tau(pp.debug["v_target"], tp, vp), _tau(mpc.debug["v_target"], tp, vp)
    assert tau_pp == pytest.approx(0.5, abs=0.02)
    assert 0.25 <= tau_mpc <= 0.6, tau_mpc  # measured 0.38–0.46 s (D-043); a double preview would be ≈ 0.8 s


@pytest.mark.parametrize("v0", [0.3, 0.9, 2.0])
def test_mpc_asks_for_the_plans_acceleration_at_low_speed(v0):
    """b2smoke1 (D-043): at low speed the MPC's path-marched reference never got past the car's centre within its 2 s
    horizon, so it saw a flat speed profile and the car crawled at ~0.9 m/s for whole routes. Its PID target must
    move away from the current speed about as much as pure pursuit's does (same plan)."""
    ego = EgoState(x=10.0, y=0.0, yaw=0.0, speed=v0, t=0.0, speed_limit=8.33)
    tr = LatticePlanner(LatticeConfig()).plan(_bev([]), ego, ROUTE)
    pp, mpc = PurePursuitPID(PPPIDConfig(), GEOM), MPCController(MPCConfig(pid_target="mpc"), GEOM)
    pp.step(tr, ego)
    mpc.step(tr, ego)
    tp, vp = np.asarray(tr.info["t_plan"]), np.asarray(tr.info["v_plan"])
    s0 = project(tr.xy, tr.s, (ego.x + GEOM.rear_offset, ego.y)).s
    _, v_ref, _, _ = mpc._reference(tr, s0, v0)
    # the reference follows the plan in time: step 3 (0.3 s) + offset 0.2 s = the plan at 0.5 s, like pure pursuit
    assert v_ref[3] == pytest.approx(float(np.interp(0.5, tp, vp)), abs=1e-6)
    assert v_ref[-1] > v_ref[0] + 1.0  # not flat (b2smoke1: flat at 0.64 m/s over the whole horizon at 0.3 m/s)
    gain_pp, gain_mpc = pp.debug["v_target"] - v0, mpc.debug["v_target"] - v0
    assert gain_pp > 0.3
    # first tick from a_prev = 0: the acceleration-rate cost smooths the MPC's own speed (measured 0.62–0.77 × PP at 0.3–5 m/s)
    assert gain_mpc >= 0.6 * gain_pp, (gain_mpc, gain_pp)


@pytest.mark.parametrize("v0,objects", CASES + [(0.1, []), (0.9, [])])
def test_mpc_pid_target_is_the_plan_half_a_second_ahead_like_pure_pursuit(v0, objects):
    """D-044: with pid_target = "reference" the MPC hands its PID the same speed B1's pure pursuit does (the plan
    0.5 s ahead), so B1 → B2 changes steering, not the longitudinal target. b2smoke2: the MPC's own lagging speed
    kept the throttle below CARLA's breakaway from standstill."""
    ego = EgoState(x=10.0, y=0.0, yaw=0.0, speed=v0, t=0.0, speed_limit=8.33)
    tr = LatticePlanner(LatticeConfig()).plan(_bev(objects), ego, ROUTE)
    pp, mpc = PurePursuitPID(PPPIDConfig(), GEOM), MPCController(MPCConfig(), GEOM)
    pp.step(tr, ego)
    mpc.step(tr, ego)
    tp, vp = np.asarray(tr.info["t_plan"]), np.asarray(tr.info["v_plan"])
    assert mpc.debug["v_target"] == pytest.approx(float(np.interp(0.5, tp, vp)), abs=1e-6)
    assert mpc.debug["v_target"] == pytest.approx(pp.debug["v_target"], abs=0.05)


def _plan_traj(t_plan, v_plan, length=60.0):
    from core.types import Trajectory

    xs = np.arange(-2.0, length, 0.5)
    v = np.interp(xs.clip(0), np.cumsum(np.r_[0.0, np.diff(t_plan) * v_plan[:-1]]), v_plan)
    return Trajectory(xy=np.column_stack([xs, np.zeros_like(xs)]), s=xs - xs[0], v=v,
                      info={"t_plan": np.asarray(t_plan), "v_plan": np.asarray(v_plan)})


@pytest.mark.parametrize("fix", [False, True])
def test_a_slow_first_sample_does_not_zero_the_speed_target(fix):
    """smoke 4 (D-045): the MPC set v_target = 0 whenever the plan's speed at t = 0.2 s was ≤ 0.05, although the plan
    accelerated right after; at standstill that applied the hold brake and reset the integral every such tick (both
    B2 configs; with the stop fix also while rolling). Pure pursuit has no such gate. Same target as B1: plan(0.5 s)."""
    t = np.arange(0.0, 5.01, 0.1)
    v = np.clip(1.2 * (t - 0.18), 0.0, 6.0)  # starts slowly: v(0.2) ≈ 0.02, v(0.5) ≈ 0.38
    tr = _plan_traj(t, v)
    mpc = MPCController(MPCConfig(no_throttle_when_stopping=fix), GEOM)
    ctrl = mpc.step(tr, EgoState(x=0.0, y=0.0, yaw=0.0, speed=0.0, t=0.0, speed_limit=8.33))
    assert mpc.debug["v_target"] == pytest.approx(float(np.interp(0.5, t, v)), abs=1e-6)
    assert ctrl.brake == 0.0 and ctrl.throttle > 0.0


@pytest.mark.parametrize("fix", [False, True])
def test_a_plan_that_really_stops_still_holds_the_brake(fix):
    t = np.arange(0.0, 5.01, 0.1)
    v = np.clip(0.04 - 0.5 * t, 0.0, None)  # already ~stopped, stays stopped
    mpc = MPCController(MPCConfig(no_throttle_when_stopping=fix), GEOM)
    ctrl = mpc.step(_plan_traj(t, v), EgoState(x=0.0, y=0.0, yaw=0.0, speed=0.0, t=0.0, speed_limit=8.33))
    assert mpc.debug["v_target"] < 0.05 and ctrl.throttle == 0.0 and ctrl.brake > 0.0
