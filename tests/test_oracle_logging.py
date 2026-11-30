"""B4's oracle comparison is logging only (D-051 section 7, D-053): same pattern as the lead columns (test_safety.py).
Written before bev/compare.py."""

import copy
import math

import numpy as np

from bev.channels import CHANNELS
from bev.compare import compare_to_oracle
from control.pp_pid import PPPIDConfig, PurePursuitPID, VehicleGeometry
from core.types import BEV, EgoState
from planning.lattice import LatticeConfig, LatticePlanner
from planning.route import build_route
from planning.safety import SafetyConfig, TTCSafetyLayer
from tests.test_safety import car, ped


def _bev(objs, cells=()):
    g = np.zeros((len(CHANNELS), 160, 96), np.float32)
    for ch, r, c in cells:
        g[CHANNELS.index(ch), r, c] = 1.0
    g[CHANNELS.index("drivable")] = 1.0
    return BEV(grid=g, resolution=0.5, channels=CHANNELS, objects=objs)


def test_iou_cells_and_ghost_flag():
    learned = _bev([ped(5, 10.0, 0.0), car(6, 20.0, 0.0)],
                   [("vehicles", 10, 10), ("vehicles", 10, 11), ("pedestrians", 20, 20)])
    oracle = _bev([car(100, 20.5, 0.3)], [("vehicles", 10, 11), ("vehicles", 10, 12)])
    out = compare_to_oracle(learned, oracle, 5)
    assert (out["iou_veh_inter"], out["iou_veh_union"]) == (1, 3)
    assert (out["iou_ped_inter"], out["iou_ped_union"]) == (0, 1)
    assert out["safety_obj_kind"] == "pedestrian" and out["safety_obj_ghost"] == 1  # nothing real within 2 m
    out = compare_to_oracle(learned, oracle, 6)
    assert out["safety_obj_ghost"] == 0 and math.isclose(out["safety_obj_oracle_m"], math.hypot(0.5, 0.3))
    out = compare_to_oracle(learned, oracle, None)
    assert out["safety_obj_kind"] == "" and out["safety_obj_ghost"] == 0


def test_oracle_comparison_does_not_change_behaviour():
    """Planner -> safety -> controller over 30 ticks, with and without the comparison after each control: identical
    controls and trajectories, and the learned BEV it read is unchanged."""
    route = build_route(np.column_stack([np.arange(-50.0, 400.5), np.zeros(451)]), step=1.0)
    geom = VehicleGeometry(wheelbase=2.86, rear_offset=-1.43, max_steer=math.radians(70))

    def run_loop(log):
        planner, layer, ctrl = LatticePlanner(LatticeConfig()), TTCSafetyLayer(SafetyConfig()), \
            PurePursuitPID(PPPIDConfig(), geom)
        out, x, v = [], 0.0, 8.0
        for k in range(30):
            objs = [car(1, 25.0 - 3.0 * k * 0.05, 0.0, v=5.0), ped(2, 30.0, 2.5, vy=-1.2)]
            b = _bev(objs, [("vehicles", 60, 48)])
            e = EgoState(x=x, y=0.0, yaw=0.0, speed=v, t=k * 0.05, speed_limit=13.9)
            traj = layer.check(planner.plan(b, e, route), b, objs, e)
            c = ctrl.step(traj, e)
            if log:
                snap = copy.deepcopy((b.grid, b.objects, traj.v))
                compare_to_oracle(b, _bev([car(9, 24.0, 0.0)]), layer.debug["safety_obj"])
                assert np.array_equal(snap[0], b.grid) and snap[1] == b.objects and np.array_equal(snap[2], traj.v)
            out.append((c.steer, c.throttle, c.brake, traj.v.tobytes()))
            v = max(v + (2.0 * c.throttle - 6.0 * c.brake) * 0.05, 0.0)
            x += v * 0.05
        return out

    assert run_loop(True) == run_loop(False)
