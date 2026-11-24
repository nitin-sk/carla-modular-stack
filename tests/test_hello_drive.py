"""Tests for collision de-duplication in scripts/hello_drive.py (needs the `carla` module importable)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hello_drive import collision_events


def test_continuous_push_is_one_event():
    # 60 s of contact with one car, a callback every frame -> exactly one event lasting 60 s.
    raw = [(f, 7, "vehicle.audi.tt") for f in range(1000, 2201)]
    ev = collision_events(raw)
    assert len(ev) == 1
    assert ev[0].duration_s == 60.0


def test_same_actor_after_gap_is_new_event():
    raw = [(100, 7, "vehicle.a"), (101, 7, "vehicle.a"), (150, 7, "vehicle.a")]  # 49-frame gap > 20
    assert len(collision_events(raw)) == 2


def test_small_gap_is_same_event():
    raw = [(100, 7, "vehicle.a"), (115, 7, "vehicle.a")]  # 15 frames <= 20
    assert len(collision_events(raw)) == 1


def test_different_actors_are_separate_even_if_simultaneous():
    raw = [(100, 7, "vehicle.a"), (100, 8, "vehicle.b"), (101, 7, "vehicle.a")]
    ev = collision_events(raw)
    assert [e.actor_id for e in ev] == [7, 8]


def test_empty():
    assert collision_events([]) == []
