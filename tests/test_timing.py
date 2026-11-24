"""Tests for eval/timing.py (per-town extrapolation of wall-clock time)."""

import json
from collections import Counter

import pytest

from eval.b2d import load_routes
from eval.timing import estimate_run_hours, load_events, per_town, route_set_ids, town_seconds


def test_town_extrapolation_uses_same_map_kind():
    measured = {"Town03": [10.0, 12.0], "Town12": [100.0, 120.0]}
    assert town_seconds("Town03", measured) == (11.0, False)
    assert town_seconds("Town13", measured) == (110.0, True)  # large map → large-map median
    assert town_seconds("Town01", measured) == (11.0, True)  # small map → small-map median


def test_full_set_estimate_is_town_weighted(tmp_path):
    # 10 s per small-map route, 100 s per large-map route, 30 s startup.
    measured = {"Town03": [10.0], "Town12": [100.0]}
    towns = Counter(r.town for r in load_routes())
    n_large = sum(v for t, v in towns.items() if t in {"Town11", "Town12", "Town13", "Town15"})
    h, ex = estimate_run_hours("all", measured, startup_s=30.0)
    assert h == pytest.approx((n_large * 100 + (220 - n_large) * 10 + 30) / 3600)
    assert "Town13" in ex and "Town03" not in ex


def test_route_sets():
    assert len(route_set_ids("dev")) == 20 and len(route_set_ids("heldout")) == 200 and len(route_set_ids("all")) == 220


def test_load_events(tmp_path):
    d = tmp_path / "run" / "seed0"
    d.mkdir(parents=True)
    (d / "route_timing.jsonl").write_text(
        json.dumps({"event": "startup", "wall_s": 40.0}) + "\n"
        + json.dumps({"event": "route", "route": "RouteScenario_1", "town": "Town03", "wall_s": 12.5}) + "\n")
    ev = load_events(tmp_path / "run")
    assert len(ev) == 2 and per_town(ev) == {"Town03": [12.5]}
