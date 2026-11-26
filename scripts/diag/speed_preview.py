"""Effective speed preview (τ) of pure pursuit vs MPC on real lattice plans: the table in D-042.

τ = the plan time at which the planned speed equals the speed the controller hands its PID. Offline, no CARLA.
`tests/test_speed_preview.py` guards the ranges.  Usage: python scripts/diag/speed_preview.py
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from control.mpc import MPCConfig, MPCController
from control.pp_pid import PPPIDConfig, PurePursuitPID, VehicleGeometry
from core.types import BEV, EgoState, Track
from planning.lattice import LatticeConfig, LatticePlanner
from planning.route import build_route, project

GEOM = VehicleGeometry(wheelbase=2.86, rear_offset=-1.38, max_steer=math.radians(70))
ROUTE = build_route(np.column_stack([np.arange(0.0, 400.5), np.zeros(401)]), step=1.0)


def bev(objs):
    return BEV(grid=np.zeros((1, 10, 10), np.float32), resolution=0.5, channels=["vehicles"], objects=objs)


def wall(x):
    return [Track(id=1, x=x, y=0.0, vx=0.0, vy=0.0, length=4.6, width=14.0, kind="vehicle", yaw=0.0)]


def tau(v_cmd, tp, vp):
    tt = np.linspace(0, tp[-1], 5001)
    return float(tt[np.argmin(np.abs(np.interp(tt, tp, vp) - v_cmd))])


def main() -> int:
    print(f"{'case':<22}{'preview_s':>10}{'v0':>5}{'PP tau':>9}{'MPC tau':>9}{'MPC v_ref[3] tau':>18}"
          f"{'MPC tau (pid_target=reference, D-044)':>40}")
    cases = [("accelerate", 2.0, []), ("accelerate", 5.0, []), ("brake (stopped car)", 6.0, wall(40.0)),
             ("brake (stopped car)", 8.0, wall(50.0)), ("brake (stopped car)", 2.0, wall(25.0))]
    for case, v0, objs in cases:
        for ps in (0.5, 0.0):
            ego = EgoState(x=10.0, y=0.0, yaw=0.0, speed=v0, t=0.0, speed_limit=8.33)
            tr = LatticePlanner(LatticeConfig(preview_s=ps)).plan(bev(objs), ego, ROUTE)
            tp, vp = np.asarray(tr.info["t_plan"]), np.asarray(tr.info["v_plan"])
            # "MPC tau" = the MPC's own planned speed (pid_target="mpc", D-042/D-043 numbers)
            pp, m = PurePursuitPID(PPPIDConfig(), GEOM), MPCController(MPCConfig(pid_target="mpc"), GEOM)
            mr = MPCController(MPCConfig(), GEOM)
            pp.step(tr, ego)
            m.step(tr, ego)
            mr.step(tr, ego)
            _, vref, _, _ = m._reference(tr, project(tr.xy, tr.s, (ego.x + GEOM.rear_offset, ego.y)).s, v0)
            print(f"{case:<22}{ps:>10}{v0:>5}{tau(pp.debug['v_target'], tp, vp):9.2f}"
                  f"{tau(m.debug['v_target'], tp, vp):9.2f}{tau(vref[3], tp, vp):18.2f}"
                  f"{tau(mr.debug['v_target'], tp, vp):40.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
