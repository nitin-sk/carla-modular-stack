"""perception/collect_autopilot.py (Phase 4, source B, D-051): the pure parts. Written before the code."""

import math

import numpy as np
import pytest

from perception.collect_autopilot import (
    LIDAR_ATTRIBUTES,
    WEATHERS,
    bgra_array,
    lidar_array,
    pseudo_route_xy,
    random_episode,
    town_targets,
    walker_heading,
)


def test_lidar_attributes_are_the_leaderboards_fixed_values():
    """Source B must see the same LiDAR as sources A/C (Bench2Drive agent_wrapper.py fixes these)."""
    assert LIDAR_ATTRIBUTES == {"range": "85", "rotation_frequency": "10", "channels": "64", "upper_fov": "10",
                                "lower_fov": "-30", "points_per_second": "600000",
                                "atmosphere_attenuation_rate": "0.004", "dropoff_general_rate": "0.45",
                                "dropoff_intensity_limit": "0.8", "dropoff_zero_intensity": "0.4"}


def test_raw_sensor_buffers_decode_like_the_leaderboards_sensor_interface():
    pts = np.array([[1.0, -2.0, 0.5, 0.9], [3.0, 4.0, -1.0, 0.1]], np.float32)
    np.testing.assert_array_equal(lidar_array(pts.tobytes()), pts)
    img = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
    np.testing.assert_array_equal(bgra_array(img.tobytes(), 2, 3), img)


def test_pseudo_route_starts_at_the_ego_and_drops_near_duplicates():
    path = np.array([[0.2, 0.0], [1.0, 0.0], [1.1, 0.0], [2.0, 0.0], [3.0, 0.5]])
    xy, length = pseudo_route_xy((0.0, 0.0), path)
    np.testing.assert_allclose(xy[0], [0.0, 0.0])
    assert len(xy) == 4  # 0.2 (< 0.5 m from the ego) and 1.1 (< 0.5 m from 1.0) dropped
    assert length == pytest.approx(1.0 + 1.0 + math.hypot(1.0, 0.5))
    xy, length = pseudo_route_xy((5.0, 5.0), np.zeros((0, 2)))
    assert xy.shape == (1, 2) and length == 0.0


def test_town_targets_weight_town12_and_sum_to_the_total():
    towns = ["Town12", "Town01", "Town02", "Town03"]
    t = town_targets(28000, towns, town12_share=0.25)
    assert sum(t.values()) == 28000 and t["Town12"] == 7000
    assert t["Town01"] == t["Town02"] == t["Town03"] == 7000
    t = town_targets(28000, ["Town12"] + [f"Town{i:02d}" for i in (1, 2, 3, 4, 5, 6, 7, 11, 15)] + ["Town10HD"])
    assert sum(t.values()) == 28000 and t["Town12"] == 7000 and min(t.values()) >= 2100


def test_random_episode_is_reproducible_and_in_range():
    a, b = random_episode(np.random.default_rng(3)), random_episode(np.random.default_rng(3))
    assert a == b
    for k in range(50):
        e = random_episode(np.random.default_rng(k))
        assert e["weather"] in WEATHERS and 20 <= e["n_vehicles"] <= 80 and 10 <= e["n_walkers"] <= 60
        assert 0.3 <= e["walker_cross_share"] <= 0.6  # (c): more pedestrians near/on the road


def test_walker_heading_points_at_the_target_and_reports_arrival():
    """Walkers are steered by us (carla.WalkerControl), not CARLA's AI controller: AI-controlled walkers are
    invisible to the LiDAR and report zero velocity (D-051, diagnosed with a semantic LiDAR)."""
    dx, dy, arrived = walker_heading((0.0, 0.0), (3.0, 4.0))
    assert (dx, dy) == pytest.approx((0.6, 0.8)) and not arrived
    assert walker_heading((0.0, 0.0), (0.3, 0.4), arrive_m=1.0)[2]
    assert walker_heading((1.0, 1.0), (1.0, 1.0))[:2] == (0.0, 0.0)
