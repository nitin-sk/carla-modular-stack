"""Lane changes in the dense route (D-036): GlobalRoutePlanner encodes them as one ~3.5 m sideways step, which as a
Frenet reference is a ~40° kink that made every lattice candidate fail the curvature check (B1 v2: 26023, 36792).

The two route fixtures are the evaluator's dense plans rebuilt offline (scripts/diag/rebuild_route.py: OpenDRIVE +
GlobalRoutePlanner(1 m), bench2drive_0.0.4_val.xml), and the stall pose is where B1 v2 seed 0 stopped for good.
"""

from pathlib import Path

import numpy as np
import pytest

from core.types import EgoState
from planning.lattice import LatticeConfig, LatticePlanner
from planning.route import build_route, lane_change_length, smooth_lane_changes

DATA = Path(__file__).parent / "data"


def chord_kappa(xy: np.ndarray) -> np.ndarray:
    """|heading change| per 1 m chord: what the lattice's curvature check measures."""
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    sa = np.arange(0.0, s[-1], 1.0)
    px, py = np.interp(sa, s, xy[:, 0]), np.interp(sa, s, xy[:, 1])
    return np.abs(np.diff(np.unwrap(np.arctan2(np.diff(py), np.diff(px)))))


def jump_route(w=-3.5, x_jump=40.0, length=200.0):
    """1 m hops along +x in lane y = 0, then ONE GRP-style hop to lane y = w (4 m forward), then lane y = w."""
    a = np.column_stack([np.arange(0.0, x_jump + 0.5), np.zeros(int(x_jump) + 1)])
    b = np.column_stack([np.arange(x_jump + 4.0, length + 0.5), np.full(int(length - x_jump - 4) + 1, w)])
    return np.vstack([a, b])


def test_quintic_length_bounds_lateral_acceleration():
    v, w, a_lat = 8.33, 3.5, 1.0
    L = lane_change_length(w, v, a_lat)
    assert 35.0 < L < 39.0  # ≈ 37 m at 30 km/h (worked example in the docstring)
    u = np.linspace(0, 1, 10001)
    d = w * u ** 3 * (10 - 15 * u + 6 * u ** 2)
    dd = np.gradient(np.gradient(d, u * L), u * L)
    assert v ** 2 * np.abs(dd).max() == pytest.approx(a_lat, rel=0.01)
    assert lane_change_length(w, 1.0, a_lat) == 10.0  # floor at walking pace
    assert lane_change_length(w, 13.9, a_lat) > lane_change_length(w, 8.33, a_lat)  # longer when faster


def test_synthetic_jump_becomes_smooth_and_ends_in_the_new_lane():
    raw = jump_route()
    assert chord_kappa(raw).max() > 0.25  # the bug: a kink
    xy, info = smooth_lane_changes(raw, v=8.33)
    assert len(info) == 1 and info[0]["w"] == pytest.approx(-3.5, abs=0.01)
    assert chord_kappa(xy).max() < 0.05
    L, s0 = info[0]["L"], info[0]["s"] - info[0]["L"] / 2
    before, after = xy[:, 0] < s0 - 0.5, xy[:, 0] > s0 + L + 4.5
    assert np.allclose(xy[before, 1], 0.0) and np.allclose(xy[after, 1], -3.5)  # untouched outside the window
    assert np.all(np.diff(xy[:, 0]) > 0)  # still monotonic along the road


def test_no_jump_is_a_no_op_including_a_tight_curve():
    th = np.linspace(0, np.pi / 2, 80)  # 90° turn, radius 50 m, 1 m hops: no sideways step > 1.5 m
    curve = np.column_stack([50 * np.sin(th), 50 * (1 - np.cos(th))])
    xy, info = smooth_lane_changes(curve, v=8.33)
    assert info == [] and np.allclose(xy, curve)


# final pose of B1 v2 seed 0 (tick CSV: x, y, yaw [rad]; stopped from tick ~250 to the 4000-tick timeout)
STALLS = {"26023": (60.2331, 241.018, -0.000731837), "36792": (-1765.74, -2353.66, 0.6685)}


@pytest.mark.parametrize("rid", sorted(STALLS))
def test_real_route_stall_is_reproduced_and_fixed(rid):
    raw = np.load(DATA / f"route_{rid}_dense_xy.npy")
    route = build_route(raw, step=1.0)
    x, y, yaw = STALLS[rid]
    ego = EgoState(x=x, y=y, yaw=yaw, speed=0.0, t=0.0, speed_limit=8.33)
    off = LatticePlanner(LatticeConfig(smooth_lane_changes=False)).plan(None, ego, route)
    driving = {"keep", "follow"}
    assert off.info["chosen_kind"] not in driving  # B1 v2: parked on an emergency/stop candidate
    on_p = LatticePlanner(LatticeConfig())
    on = on_p.plan(None, ego, route)
    assert on_p.lane_changes, "the lane change(s) should be detected"
    assert on.info["chosen_kind"] in driving and on.v[5] > 0.3  # drives off


def test_back_to_back_changes_share_one_window_and_keep_lateral_acceleration():
    # 36792-like: two left changes in quick succession (lane 0 → −3.5 → −7.0)
    a = np.column_stack([np.arange(0.0, 41.0), np.zeros(41)])
    mid = np.array([[44.0, -3.5], [45.0, -3.5]])
    b = np.column_stack([np.arange(48.0, 201.0), np.full(153, -7.0)])
    raw = np.vstack([a, mid, b])
    v, a_lat = 8.33, 1.0
    xy, info = smooth_lane_changes(raw, v=v, a_lat=a_lat)
    assert len(info) == 2 and info[0]["group_s"] == info[1]["group_s"]
    assert info[0]["L"] == pytest.approx(lane_change_length(7.0, v, a_lat))
    assert v ** 2 * chord_kappa(xy).max() < 1.15 * a_lat  # one window for 7 m; two separate ones would give ~2 a_lat
    assert np.allclose(xy[xy[:, 0] > 120, 1], -7.0)
