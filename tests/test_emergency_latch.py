"""Emergency lock-in (D-040, found in b1_dev_v3 route 26023 seed 2).

The planner starts each plan from the previous plan's acceleration (lattice.py, change C). After an emergency plan
(−a_emergency = −8 m/s²) that start value is below −a_decel_max (−6 m/s²), so every normal candidate violates the
`accel` limit at t = 0 and emergency is chosen again, tick after tick, even once the hazard has gone. In the run it
braked from 7.2 m/s to ~0 in front of a faster car (ticks 194–202).
"""

import numpy as np

from bev.channels import CHANNELS
from bev.rasterize import GridSpec
from core.types import BEV, EgoState, Track
from planning.lattice import LatticeConfig, LatticePlanner
from planning.route import build_route

SPEC = GridSpec()
ROUTE = build_route(np.column_stack([np.arange(0.0, 300.5), np.zeros(301)]), step=1.0)
V0 = 7.2  # [m/s] speed at the start of the 26023 episode


def objects_only_bev(objects):
    assert "vehicles" in CHANNELS
    return BEV(grid=np.zeros((1, SPEC.height, SPEC.width), np.float32), resolution=SPEC.res, channels=["vehicles"],
               objects=list(objects))


def wall_ahead():
    # a stationary block across every lane 6 m ahead: no candidate can stop or steer around it at 7.2 m/s
    return Track(id=7, x=26.0, y=0.0, vx=0.0, vy=0.0, length=2.0, width=14.0, kind="vehicle", yaw=0.0)


def test_normal_candidates_are_feasible_again_on_the_tick_after_an_emergency_plan():
    c = LatticeConfig()
    p = LatticePlanner(c)
    first = p.plan(objects_only_bev([wall_ahead()]), EgoState(x=20.0, y=0.0, yaw=0.0, speed=V0, t=0.0,
                                                               speed_limit=8.33), ROUTE)
    assert first.info["chosen_kind"] == "emergency"  # precondition: the previous plan brakes at −a_emergency
    # next tick: the hazard is gone; the car has followed the emergency plan for one tick (speed within 1.5 m/s of
    # the plan, so its acceleration is carried over)
    dt = 0.05
    ego = EgoState(x=20.0 + V0 * dt - 0.5 * c.a_emergency * dt**2, y=0.0, yaw=0.0, speed=V0 - c.a_emergency * dt,
                   t=dt, speed_limit=8.33)
    nxt = p.plan(objects_only_bev([]), ego, ROUTE)
    assert nxt.info["chosen_kind"] != "emergency", nxt.info["reject_counts"]
    assert nxt.info["reject_counts"].get("accel", 0) < nxt.info["n_candidates"] // 2, nxt.info["reject_counts"]
