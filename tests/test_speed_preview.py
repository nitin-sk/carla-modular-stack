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
from planning.route import build_route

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
    pp, mpc = PurePursuitPID(PPPIDConfig(), GEOM), MPCController(MPCConfig(), GEOM)
    pp.step(tr, ego)
    mpc.step(tr, ego)
    tau_pp, tau_mpc = _tau(pp.debug["v_target"], tp, vp), _tau(mpc.debug["v_target"], tp, vp)
    assert tau_pp == pytest.approx(0.5, abs=0.02)
    assert 0.25 <= tau_mpc <= 0.6, tau_mpc  # measured 0.32–0.43 s; a double preview would be ≈ 0.8 s
