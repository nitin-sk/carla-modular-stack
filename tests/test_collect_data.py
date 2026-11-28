"""perception/collect_data.py (Phase 4 step 1, D-051): the pure parts of the data collector. Written before the code.

Frames: CARLA world (left-handed, +y right of +x); ego / sensor frame = (forward, right, up), the same rotation as
bev/rasterize.py: forward f = cos ψ dx + sin ψ dy, right r = −sin ψ dx + cos ψ dy.
"""

import math

import numpy as np
import pytest

from core.config import PRIVILEGED, AgentConfig
from perception.collect_data import (
    CollectConfig,
    decode_frame,
    encode_frame,
    light_for_route,
    merge_half_sweeps,
    points_in_boxes,
    sensor_specs,
)


# ---- sensors: opt-in, B3 unchanged ----------------------------------------------------------------------------------
def test_without_collect_the_sensor_list_is_exactly_b3s():
    assert sensor_specs(None) == [{"type": "sensor.speedometer", "reading_frequency": 20, "id": "SPEED"}]


def test_collect_adds_one_lidar_and_one_narrow_front_camera_within_the_leaderboard_limits():
    specs = sensor_specs(CollectConfig())
    kinds = [s["type"] for s in specs]
    assert kinds.count("sensor.lidar.ray_cast") == 1 and kinds.count("sensor.camera.rgb") == 1
    assert "sensor.speedometer" in kinds
    for s in specs:
        if "x" in s:
            assert math.sqrt(s["x"] ** 2 + s["y"] ** 2 + s["z"] ** 2) <= 3.0  # MAX_ALLOWED_RADIUS_SENSOR (non-B2D)
    cam = next(s for s in specs if s["type"] == "sensor.camera.rgb")
    assert cam["fov"] == 60 and (cam["width"], cam["height"]) == (960, 480)


def test_hd_map_is_in_the_privileged_vocabulary():
    assert "hd_map" in PRIVILEGED
    AgentConfig(name="b4", privileged=["gt_ego_pose", "dense_route", "speed_limit", "hd_map"])


# ---- LiDAR: merge the two half sweeps (10 Hz rotation, 20 Hz ticks) --------------------------------------------------
def test_static_world_point_seen_in_both_half_sweeps_lands_in_the_same_place():
    """A world point at (20, 3) seen from two poses must end up at the same ego-frame coordinates."""
    mount = (0.0, 0.0, 2.5)
    p_world = np.array([20.0, 3.0])

    def seen_from(pose):
        x, y, yaw = pose
        dx, dy = p_world - (x, y)
        f, r = math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy
        return np.array([[f - mount[0], r - mount[1], -1.0, 0.5]], np.float32)  # sensor frame (x fwd, y right, z up)

    prev_pose, cur_pose = (0.0, 0.0, 0.0), (0.7, 0.05, math.radians(4.0))
    pts = merge_half_sweeps(seen_from(prev_pose), prev_pose, seen_from(cur_pose), cur_pose, mount)
    assert pts.shape == (2, 4)
    np.testing.assert_allclose(pts[0, :2], pts[1, :2], atol=1e-4)  # both copies agree
    cur_f = math.cos(cur_pose[2]) * (20.0 - 0.7) + math.sin(cur_pose[2]) * (3.0 - 0.05)
    assert pts[1, 0] == pytest.approx(cur_f, abs=1e-4)  # in the CURRENT ego frame (mount added back)
    assert pts[1, 2] == pytest.approx(-1.0 + 2.5)  # z relative to the ego origin (ground ≈ 0)


def test_first_tick_without_a_previous_sweep_returns_the_current_one():
    cur = np.array([[5.0, 0.0, -2.0, 0.1]], np.float32)
    out = merge_half_sweeps(None, None, cur, (1.0, 2.0, 0.3), (0.0, 0.0, 2.5))
    np.testing.assert_allclose(out, [[5.0, 0.0, 0.5, 0.1]])


# ---- visibility: LiDAR points inside each object's footprint ---------------------------------------------------------
def test_points_are_counted_inside_oriented_footprints_above_the_ground():
    # boxes in the ego frame: (f, r, yaw, half_length, half_width)
    boxes = np.array([[10.0, 0.0, 0.0, 2.0, 1.0], [10.0, 5.0, math.pi / 2, 2.0, 1.0]])
    pts = np.array([[11.5, 0.5, 0.8, 0], [11.5, 0.5, 0.05, 0],  # box 0: one above ground, one ground hit
                    [10.5, 6.5, 0.8, 0], [12.5, 5.0, 0.8, 0],  # box 1 (rotated): inside along its length; outside
                    [30.0, 0.0, 1.0, 0]], np.float32)
    assert points_in_boxes(pts, boxes, min_z=0.2).tolist() == [1, 1]
    assert points_in_boxes(np.zeros((0, 4), np.float32), boxes).tolist() == [0, 0]


# ---- traffic light affecting our lane (via the HD map) --------------------------------------------------------------
def _straight_route():
    xy = np.column_stack([np.arange(0.0, 200.0, 1.0), np.zeros(200)])
    return xy, xy[:, 0].copy()


def test_light_for_route_picks_the_nearest_stop_line_on_our_route_ahead():
    xy, s = _straight_route()
    stops = [(7, 40.0, 0.3, 0.0),  # on our route, 40 m ahead: the one
             (8, 25.0, 3.6, 0.0),  # next lane over (3.6 m to the side): not ours
             (9, 15.0, 0.0, math.pi),  # on our line but facing the other way (oncoming lane's light)
             (10, 5.0, 0.0, 0.0),  # behind us (ego at s = 10)
             (11, 90.0, 0.0, 0.0)]  # on route but beyond the range
    assert light_for_route(stops, xy, s, ego_s=10.0, max_ahead=60.0) == (7, pytest.approx(30.0))
    assert light_for_route([], xy, s, ego_s=10.0) == (None, math.inf)


# ---- frame encoding: lossless where it matters ----------------------------------------------------------------------
def test_frame_round_trip_keeps_grid_objects_and_light_label():
    rng = np.random.default_rng(0)
    grid = (rng.random((8, 160, 96)) > 0.9).astype(np.float32)
    objs = np.array([(5, 1, 12.0, -1.0, 0.1, 4.9, 2.1, 3.0, 0.0, 37)],
                    dtype=[("id", "i4"), ("kind", "i1"), ("f", "f4"), ("r", "f4"), ("yaw", "f4"), ("length", "f4"),
                           ("width", "f4"), ("vf", "f4"), ("vr", "f4"), ("n_points", "i4")])
    lidar = rng.normal(size=(1000, 4)).astype(np.float32)
    jpeg = np.frombuffer(b"\xff\xd8fakejpeg\xff\xd9", np.uint8)
    blob = encode_frame(grid=grid, objects=objs, lidar=lidar, jpeg=jpeg,
                        light={"id": 7, "state": "red", "dist": 30.0}, meta={"town": "Town12", "tick": 40})
    d = decode_frame(blob)
    np.testing.assert_array_equal(d["grid"], grid)
    assert d["objects"].tolist() == objs.tolist()
    np.testing.assert_allclose(d["lidar"], lidar, atol=2e-2, rtol=1e-3)  # float16 storage
    assert bytes(d["jpeg"]) == bytes(jpeg)
    assert d["light"] == {"id": 7, "state": "red", "dist": 30.0} and d["meta"]["town"] == "Town12"


def test_b3_config_has_no_collect_block_so_its_sensors_stay_speedometer_only():
    from core.config import load_config

    cfg = load_config("configs/b3.yaml")
    assert cfg.collect is None and sensor_specs(None) == [{"type": "sensor.speedometer", "reading_frequency": 20,
                                                           "id": "SPEED"}]
