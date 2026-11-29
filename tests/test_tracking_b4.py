"""Step 6 (D-051 section 6, D-053): detections from the learned grid + the tracker's three fixes. Written before the code.

(1) No two-point velocity: start at 0 with a large covariance, output velocity only after `velocity_after_hits`.
(2) Lane-following paths for tracked vehicles via the same lane_paths as the oracle (same speed rule, >= 0.5 m/s).
(3) Constant-acceleration model that follows CARLA's near-instant stops (KI-5) without lagging seconds behind.
Defaults of TrackerConfig stay B3-era (tests/test_tracking.py unchanged); B4 turns the fixes on.
"""

import math

import numpy as np
import pytest

from bev.rasterize import GridSpec, box_corners, fill_convex, world_to_grid
from core.types import Track
from perception.detect import attach_paths, detections_from_grid
from planning.tracking import Detection, MultiObjectTracker, TrackerConfig

B4 = {"motion": "ca", "init_velocity": "zero", "velocity_after_hits": 3, "no_reverse": True}
DT = 0.05


def _det(x, y, kind="vehicle"):
    return Detection(x=x, y=y, yaw=0.0, length=4.5, width=1.9, kind=kind)


def _run(cfg, xs, ys=None, t0=0.0):
    trk, out = MultiObjectTracker(cfg), []
    ys = np.zeros(len(xs)) if ys is None else ys
    for k, (x, y) in enumerate(zip(xs, ys)):
        out.append(trk.update([_det(x, y)], t0 + k * DT))
    return out


def _rms(e):
    return math.sqrt(np.mean(np.square(e)))


# ---- (1) velocity initialisation ------------------------------------------------------------------------------------
def test_new_tracks_report_zero_velocity_until_enough_hits():
    rng = np.random.default_rng(0)
    xs = 10.0 * DT * np.arange(6) + rng.normal(0, 0.15, 6)
    out = _run(TrackerConfig(**B4), xs)
    assert out[0] == []  # tentative
    assert out[1][0].vx == 0.0 and out[1][0].vy == 0.0  # confirmed, but velocity not yet trusted: static
    assert out[2][0].vx != 0.0  # third hit: velocity output


def test_first_output_velocity_is_less_noisy_than_the_two_point_difference():
    rng = np.random.default_rng(1)
    err_old, err_new, err_late = [], [], []
    for _ in range(300):
        xs = 10.0 * DT * np.arange(12) + rng.normal(0, 0.15, 12)
        old = _run(TrackerConfig(), xs)  # B3-era: two-point velocity at the second hit
        new = _run(TrackerConfig(**B4), xs)
        err_old.append(old[1][0].vx - 10.0)
        err_new.append(new[2][0].vx - 10.0)
        err_late.append(new[11][0].vx - 10.0)
    assert _rms(err_new) < 0.6 * _rms(err_old)  # σ two-point ≈ 2·0.15/0.05 ≈ 4 m/s
    assert _rms(err_late) < 1.5  # after 12 hits (0.55 s)


# ---- (3) constant acceleration: follow a −20 m/s² stop, stay calm at constant speed --------------------------------
def _stop_profile(v0=6.0, a=-20.0, n=40, k_stop=10):
    v, x, xs, vs = v0, 0.0, [], []
    for k in range(n):
        xs.append(x)
        vs.append(v)
        if k >= k_stop:
            v = max(0.0, v + a * DT)
        x += v * DT
    return np.array(xs), np.array(vs)


def test_ca_tracker_follows_a_near_instant_stop():
    rng = np.random.default_rng(2)
    lags_ca, lags_cv = [], []
    for _ in range(100):
        xs, _ = _stop_profile()
        noisy = xs + rng.normal(0, 0.15, len(xs))
        for cfg, lags in ((TrackerConfig(**B4), lags_ca), (TrackerConfig(), lags_cv)):
            out = _run(cfg, noisy)
            speed = np.array([o[0].vx if o else np.nan for o in out])
            # first tick (after the true stop, which completes at tick 10 + 6) where the estimate is below 1 m/s
            k = next((i for i in range(16, len(speed)) if speed[i] < 1.0), len(speed))
            lags.append((k - 16) * DT)
    assert np.median(lags_ca) <= 0.35  # within ~7 ticks of the real stop
    assert np.median(lags_ca) < np.median(lags_cv)


def test_a_stopping_vehicle_does_not_turn_into_a_reversing_one():
    """The CA filter overshoots a hard stop (it keeps braking): without a constraint the lead 'reverses towards us'
    at 2-3 m/s, a phantom closing speed for the TTC check. Vehicles don't reverse against their direction of travel."""
    rng = np.random.default_rng(4)
    mins = []
    for _ in range(100):
        xs, _ = _stop_profile()
        out = _run(TrackerConfig(**B4), xs + rng.normal(0, 0.15, len(xs)))
        mins.append(min(o[0].vx for o in out[16:]))
    assert np.median(mins) > -0.3


def test_ca_tracker_speed_stays_calm_at_constant_speed():
    rng = np.random.default_rng(3)
    stds = []
    for _ in range(50):
        xs = 8.0 * DT * np.arange(60) + rng.normal(0, 0.15, 60)
        out = _run(TrackerConfig(**B4), xs)
        stds.append(np.std([o[0].vx for o in out[20:]]))
    assert np.median(stds) < 1.0  # speed jitter after convergence, m/s


# ---- (2) lane-following paths ---------------------------------------------------------------------------------------
def test_attach_paths_uses_the_oracles_function_and_speed_rule():
    calls = []

    def fake_lane_paths(x, y, yaw, speed):
        calls.append((x, y, yaw, speed))
        return [(np.zeros((2, 2)), np.zeros(2))]

    tracks = [Track(1, 0.0, 0.0, 3.0, 4.0, 4.5, 1.9, "vehicle", yaw=0.0),  # moving: paths, yaw from velocity
              Track(2, 9.0, 0.0, 0.2, 0.0, 4.5, 1.9, "vehicle"),  # < 0.5 m/s: none (oracle rule)
              Track(3, 5.0, 5.0, 1.4, 0.0, 1.0, 1.0, "pedestrian")]  # pedestrians: none
    out = attach_paths(tracks, fake_lane_paths)
    assert len(out[0].paths) == 1 and out[1].paths == () and out[2].paths == ()
    assert calls == [(0.0, 0.0, pytest.approx(math.atan2(4.0, 3.0)), pytest.approx(5.0))]
    assert out[0].yaw == pytest.approx(math.atan2(4.0, 3.0))  # the box turns with the motion (no 180° ambiguity)


# ---- detections from the learned grid -------------------------------------------------------------------------------
def _grid_with(boxes, peds, pose, spec):
    g = np.zeros((2, spec.height, spec.width), np.float32)
    for x, y, yaw, L, W in boxes:
        fill_convex(g[0], [world_to_grid(box_corners(x, y, yaw, L / 2, W / 2), *pose, spec)])
    for x, y in peds:
        fill_convex(g[1], [world_to_grid(box_corners(x, y, 0.0, 0.5, 0.5), *pose, spec)])
    return g


def test_vehicle_blob_becomes_an_oriented_box_in_the_world_frame():
    spec = GridSpec()
    pose = (100.0, 50.0, math.radians(30))  # ego x, y, yaw
    car = (100 + 15 * math.cos(pose[2]), 50 + 15 * math.sin(pose[2]), pose[2] + math.radians(20), 4.6, 1.9)
    g = _grid_with([car], [(100 + 8 * math.cos(pose[2]) - 3 * math.sin(pose[2]),
                            50 + 8 * math.sin(pose[2]) + 3 * math.cos(pose[2]))], pose, spec)
    dets = detections_from_grid(g, pose, spec)
    veh = [d for d in dets if d.kind == "vehicle"]
    ped = [d for d in dets if d.kind == "pedestrian"]
    assert len(veh) == 1 and len(ped) == 1
    v = veh[0]
    assert math.hypot(v.x - car[0], v.y - car[1]) < 0.4
    dyaw = abs((v.yaw - car[2] + math.pi / 2) % math.pi - math.pi / 2)  # heading is ambiguous by 180°
    assert dyaw < math.radians(10)
    assert 4.0 <= v.length <= 5.2 and 1.6 <= v.width <= 2.3
    assert ped[0].length == ped[0].width == 1.0


def test_tiny_vehicle_specks_are_dropped_and_sizes_clamped():
    spec = GridSpec()
    pose = (0.0, 0.0, 0.0)
    g = np.zeros((2, spec.height, spec.width), np.float32)
    g[0, 60, 40] = 1.0  # a single-cell speck in the vehicle channel
    fill_convex(g[0], [world_to_grid(box_corners(20.0, 6.0, 0.0, 0.8, 0.5), *pose, spec)])  # 1.6 x 1.0 m blob
    dets = detections_from_grid(g, pose, spec)
    assert len(dets) == 1  # the speck is gone
    assert dets[0].length >= 3.6 and dets[0].width >= 1.7  # clamped up to a small car
