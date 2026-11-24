"""Static BEV map layers (bev/map_layer.py), offline from Town05's OpenDRIVE (no CARLA server needed)."""

import math
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

carla = pytest.importorskip("carla")

from bev.map_layer import HEADING_WARP_FLAGS, SS, MapLayer, _cover, build_segments, heading_code
from bev.rasterize import GridSpec, world_to_grid

XODR = Path(os.environ.get("CARLA_ROOT", Path.home() / "av/carla")) / "CarlaUE4/Content/Carla/Maps/OpenDrive/Town05.xodr"
SPEC = GridSpec()


@pytest.fixture(scope="module")
def town05():
    if not XODR.exists():
        pytest.skip(f"no {XODR}")
    m = carla.Map("Town05", XODR.read_text())
    return m, MapLayer(build_segments(m), SPEC)


def _straight_pose(m, k=3):
    w = [w for w in m.generate_waypoints(10.0) if not w.is_junction][len(m.generate_waypoints(10.0)) // k]
    t = w.transform
    return w, t.location.x, t.location.y, math.radians(t.rotation.yaw)


def test_ego_on_drivable_and_lane_lines_half_a_lane_away(town05):
    m, ml = town05
    w, ex, ey, eyaw = _straight_pose(m)
    drv, lanes, _ = ml.render(ex, ey, eyaw)
    row, col = int(SPEC.ego_row), int(SPEC.ego_col)
    assert drv[row, col] == 1.0
    cols = np.nonzero(lanes[row])[0]
    left = (col - max(c for c in cols if c < col) - 0.5) * SPEC.res
    right = (min(c for c in cols if c >= col) + 0.5 - col) * SPEC.res
    assert left == pytest.approx(w.lane_width / 2, abs=SPEC.res) and right == pytest.approx(w.lane_width / 2, abs=SPEC.res)


def test_tiled_render_matches_direct_drawing(town05):
    m, ml = town05
    rng = np.random.default_rng(0)
    wps = m.generate_waypoints(25.0)
    for k in rng.choice(len(wps), 5, replace=False):
        t = wps[k].transform
        ex, ey, eyaw = t.location.x, t.location.y, math.radians(t.rotation.yaw) + rng.uniform(-0.3, 0.3)
        drv, _, _ = ml.render(ex, ey, eyaw)
        polys = [ml.segs.quads[i] for i in ml.tree.query_ball_point([ex, ey], SPEC.radius_m + 5)]
        polys += [ml.segs.junction_hulls[j] for j in ml.jtree.query_ball_point([ex, ey], SPEC.radius_m + 60)]
        c = np.zeros((SPEC.height * SS, SPEC.width * SS), np.uint8)
        for p in polys:
            rc = world_to_grid(p, ex, ey, eyaw, SPEC)
            cv2.fillConvexPoly(c, np.round((rc[:, ::-1] * SS - 0.5) * 16).astype(np.int32), 255, shift=4)
        direct = _cover(c, SPEC, 0.5)
        assert (drv != direct).sum() <= 0.02 * max(direct.sum(), 1)


def test_junction_interior_is_drivable(town05):
    _, ml = town05
    hull = ml.segs.junction_hulls[0]
    cx, cy = hull.mean(axis=0)
    drv, _, same = ml.render(cx, cy, 0.0)
    assert drv[int(SPEC.ego_row), int(SPEC.ego_col)] == 1.0
    assert same[int(SPEC.ego_row), int(SPEC.ego_col)] == 1.0  # junctions have no "oncoming" side


def test_same_direction_marks_own_lane_but_not_the_oncoming_one(town05):
    m, ml = town05
    # a two-way road: a driving waypoint whose left neighbour lane runs the opposite way
    for w in m.generate_waypoints(10.0):
        lft = w.get_left_lane()
        if (not w.is_junction and lft is not None and lft.lane_type == carla.LaneType.Driving
                and lft.lane_id * w.lane_id < 0):
            break
    t = w.transform
    drv, _, same = ml.render(t.location.x, t.location.y, math.radians(t.rotation.yaw))
    row, col = int(SPEC.ego_row), int(SPEC.ego_col)
    assert same[row, col] == 1.0
    left_col = col - round(w.lane_width / SPEC.res)  # one lane to the left
    assert drv[row, left_col] == 1.0 and same[row, left_col] == 0.0


def test_one_fillpoly_call_over_overlapping_polygons_leaves_a_hole():
    """Regression note for D-025: why map_layer fills each polygon separately."""
    a = np.zeros((40, 40), np.uint8)
    polys = [np.array([[5, 5], [25, 5], [25, 25], [5, 25]], np.int32), np.array([[15, 15], [35, 15], [35, 35], [15, 35]], np.int32)]
    cv2.fillPoly(a, polys, 255)
    assert a[20, 20] == 0  # OpenCV's even-odd behaviour; if this ever changes, the workaround is harmless


def test_heading_codes_wrap_around_and_are_warped_nearest():
    # decode exactly as MapLayer.render's lookup table does: angle = (code − 1) / 253 · 2π
    for yaw in (0.0, 0.01, -0.01, 2 * math.pi - 0.001, math.radians(359.5)):
        angle = (heading_code(yaw) - 1) / 253 * 2 * math.pi
        assert math.cos(angle - yaw) > math.cos(2 * math.pi / 253)  # within one code step (≈1.4°) of the truth
    assert 1 <= heading_code(-0.01) <= 254 and 1 <= heading_code(0.0) <= 254  # never 0 (no lane) or 255 (junction)
    assert HEADING_WARP_FLAGS & 0b111 == cv2.INTER_NEAREST  # interpolation bits: nearest, never linear


@pytest.mark.parametrize("dyaw_deg", [-25, -5, 0, 5, 25])
def test_own_lane_is_same_direction_on_a_road_heading_near_0_360_deg(town05, dyaw_deg):
    """Wrap-around case: lane codes near 1 (≈0°) and 254 (≈359°) side by side; any blending would give ≈127 (180°)."""
    m, ml = town05
    w = min((w for w in m.generate_waypoints(5.0) if not w.is_junction),
            key=lambda w: abs(((w.transform.rotation.yaw + 180) % 360) - 180))
    assert abs(((w.transform.rotation.yaw + 180) % 360) - 180) < 2.0  # found a lane heading within 2° of 0°
    t = w.transform
    _, _, same = ml.render(t.location.x, t.location.y, math.radians(t.rotation.yaw + dyaw_deg))
    row, col = int(SPEC.ego_row), int(SPEC.ego_col)
    assert same[row - 4:row + 5, col - 1:col + 2].min() == 1.0  # ±2 m along the lane around the ego, own lane only
