"""Multi-object tracker (Phase 3 task 1, D-048): detections without velocity → Tracks with velocity.

In B3 the planner and safety layer use the oracle's true velocities; the tracker enters the loop in B4, where the
learned BEV gives positions only. These tests pin its behaviour on synthetic data.
"""

import math

import numpy as np
import pytest

from planning.tracking import Detection, MultiObjectTracker, TrackerConfig

DT = 0.05


def det(x, y, kind="vehicle", yaw=0.0, length=4.9, width=2.1):
    return Detection(x=x, y=y, yaw=yaw, length=length, width=width, kind=kind)


def run_straight(v=(8.0, 0.0), n=40, noise=0.0, seed=0, start=(0.0, 0.0), tracker=None):
    rng = np.random.default_rng(seed)
    tr = tracker or MultiObjectTracker(TrackerConfig())
    out = []
    for k in range(n):
        x = start[0] + v[0] * k * DT + rng.normal(0, noise)
        y = start[1] + v[1] * k * DT + rng.normal(0, noise)
        out = tr.update([det(x, y)], k * DT)
    return tr, out


def test_constant_velocity_is_recovered_from_noisy_positions():
    _, tracks = run_straight(v=(8.0, 1.0), n=40, noise=0.1)  # 2 s, σ = 0.1 m position noise
    assert len(tracks) == 1
    t = tracks[0]
    assert t.vx == pytest.approx(8.0, abs=0.3) and t.vy == pytest.approx(1.0, abs=0.3)


def test_stationary_object_does_not_drift():
    _, tracks = run_straight(v=(0.0, 0.0), n=40, noise=0.1)
    assert math.hypot(tracks[0].vx, tracks[0].vy) < 0.3


def test_new_track_needs_two_hits_before_it_is_output():
    tr = MultiObjectTracker(TrackerConfig())
    assert tr.update([det(10.0, 0.0)], 0.0) == []  # tentative
    out = tr.update([det(10.4, 0.0)], DT)
    assert len(out) == 1 and out[0].vx == pytest.approx(8.0, abs=0.5)  # 0.4 m in 0.05 s


def test_track_survives_short_dropout_with_same_id_and_dies_after_max_misses():
    cfg = TrackerConfig()
    tr, out = run_straight(n=10)
    tid = out[0].id
    t_now = 9 * DT
    for k in range(3):  # 3 missed detections: predicted, still output
        t_now += DT
        out = tr.update([], t_now)
        assert len(out) == 1 and out[0].id == tid
    t_now += DT
    x_back = 8.0 * t_now
    out = tr.update([det(x_back, 0.0)], t_now)  # re-associated to the same track
    assert len(out) == 1 and out[0].id == tid
    for _ in range(cfg.max_misses + 1):
        t_now += DT
        out = tr.update([], t_now)
    assert out == []


def test_two_crossing_objects_keep_their_ids():
    tr = MultiObjectTracker(TrackerConfig())
    ids_a, ids_b = set(), set()
    for k in range(60):
        t = k * DT
        a = det(-15.0 + 10.0 * t, 0.0)  # along x
        b = det(0.0, -15.0 + 10.0 * t, yaw=math.pi / 2)  # along y; they cross at the origin at t = 1.5 s
        out = tr.update([a, b], t)
        for o in out:
            (ids_a if abs(o.vx) > abs(o.vy) else ids_b).add(o.id)
    assert len(ids_a) == 1 and len(ids_b) == 1 and ids_a != ids_b


def test_kinds_are_not_mixed_and_far_detections_start_new_tracks():
    tr = MultiObjectTracker(TrackerConfig())
    tr.update([det(0.0, 0.0)], 0.0)
    tr.update([det(0.4, 0.0)], DT)
    out = tr.update([det(0.8, 0.0, kind="pedestrian", length=1.0, width=1.0), det(30.0, 0.0)], 2 * DT)
    # the vehicle track is predicted (missed); the pedestrian and the far car are new tentative tracks
    assert [o.kind for o in out] == ["vehicle"]
    out = tr.update([det(1.2, 0.0), det(0.8, 0.0, kind="pedestrian", length=1.0, width=1.0), det(30.0, 0.0)],
                    3 * DT)
    assert sorted(o.kind for o in out) == ["pedestrian", "vehicle", "vehicle"]
    assert len({o.id for o in out}) == 3


def test_output_tracks_carry_box_and_kind():
    _, out = run_straight(n=5)
    t = out[0]
    assert (t.length, t.width, t.kind) == (4.9, 2.1, "vehicle") and t.paths == ()
