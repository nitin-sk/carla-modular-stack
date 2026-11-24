"""Parity tests: eval/analyze.py must reproduce Bench2Drive's OFFICIAL tools on the full 220-route set.

Synthetic results (seeded) are scored by
  - tools/merge_route_json.py   → Driving Score, Success Rate
  - tools/ability_benchmark.py  → 5 abilities + mean (incl. Traffic_Signs junction partial credit)
and by our analyze.py; every number must match.
"""

import copy
import importlib.util
import json
import random
from argparse import Namespace
from pathlib import Path

import pytest

from eval.analyze import analyze, is_success
from eval.b2d import B2D_ROOT, EVAL_ROUTES, _ability_module, load_routes, official_ability_map

INFRACTION_KEYS = ['collisions_layout', 'collisions_pedestrian', 'collisions_vehicle', 'min_speed_infractions',
                   'outside_route_lanes', 'red_light', 'route_dev', 'route_timeout', 'scenario_timeouts',
                   'stop_infraction', 'vehicle_blocked', 'yield_emergency_vehicle_infractions']
LARGE_MAPS = {"Town11", "Town12", "Town13", "Town15"}  # offline map loading is slow; keep their TS routes successful


def synth_records(n_keep: int | None = None, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    ts = set(official_ability_map()["Traffic_Signs"])
    routes = load_routes(EVAL_ROUTES)
    if n_keep is not None:
        routes = rng.sample(routes, n_keep)
    recs = []
    for i, r in enumerate(routes):
        inf = {k: [] for k in INFRACTION_KEYS}
        force_ok = r.scenario in ts and r.town in LARGE_MAPS
        rc = 100.0 if force_ok else rng.choice([100.0, 100.0, 73.5, 41.2, 12.0, 0.0])
        if not force_ok:
            for k in rng.sample(INFRACTION_KEYS, rng.choice([0, 0, 1, 2])):
                inf[k] = [f"synthetic {k}"]
        if rng.random() < 0.3:
            inf["min_speed_infractions"] = ["ignored by the official tools"]
        pen = 1.0
        for k in ("collisions_vehicle", "red_light", "stop_infraction", "collisions_layout"):
            if inf[k]:
                pen *= {"collisions_vehicle": 0.6, "red_light": 0.7, "stop_infraction": 0.8, "collisions_layout": 0.65}[k]
        status = "Perfect" if rc == 100 and not any(v for k, v in inf.items() if k != "min_speed_infractions") else (
            "Completed" if rc == 100 else rng.choice(["Failed - Agent got blocked", "Failed - Agent deviated from the route", "Failed"]))
        recs.append({"index": i, "route_id": f"RouteScenario_{r.id}_rep0", "status": status,
                     "infractions": inf, "scores": {"score_route": rc, "score_penalty": pen, "score_composed": rc * pen},
                     "meta": {"route_length": 100.0 + i, "duration_game": 60.0, "duration_system": 10.0}})
    return recs


def write_results(dirpath: Path, recs: list[dict]) -> Path:
    dirpath.mkdir(parents=True, exist_ok=True)
    p = dirpath / "results.json"
    p.write_text(json.dumps({"_checkpoint": {"records": recs}}))
    return p


def official_merge(tmp: Path, recs: list[dict]) -> dict:
    spec = importlib.util.spec_from_file_location("b2d_merge", B2D_ROOT / "tools/merge_route_json.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    d = tmp / "merge_in"
    write_results(d, copy.deepcopy(recs))  # the official tool mutates records (pops 'index')
    mod.merge_route_json(str(d))
    return json.loads((d / "merged.json").read_text())


@pytest.mark.parametrize("n_keep", [None, 150])  # full set, and 70 routes "crashed"/missing
def test_driving_score_and_success_rate_match_official(tmp_path, n_keep):
    recs = synth_records(n_keep)
    write_results(tmp_path / "ours", recs)
    ours = analyze([tmp_path / "ours"])["subsets"]["all"]
    off = official_merge(tmp_path, recs)
    assert ours["driving_score"] == pytest.approx(off["driving score"], abs=1e-9)
    assert ours["success_rate"] == pytest.approx(off["success rate"], abs=1e-12)
    assert ours["n_evaluated"] == off["eval num"]


def test_success_ignores_min_speed_only():
    r = {"status": "Completed", "infractions": {"min_speed_infractions": ["x"], "red_light": []}}
    assert is_success(r)
    r["infractions"]["red_light"] = ["y"]
    assert not is_success(r)


def test_abilities_match_official_including_traffic_sign_partial_credit(tmp_path):
    recs = synth_records(None, seed=1)
    res_file = write_results(tmp_path / "ours", recs)
    ours = analyze([tmp_path / "ours"])["subsets"]["all"]["abilities"]
    _ability_module().main(Namespace(file=str(EVAL_ROUTES), result_file=str(res_file)))
    off = json.loads((tmp_path / "ours" / "results_ability.json").read_text())
    for k in ("Overtaking", "Merging", "Emergency_Brake", "Give_Way", "Traffic_Signs", "mean"):
        assert ours[k] == pytest.approx(off[k], abs=1e-12), k


def test_subsets_partition_and_heldout_denominator(tmp_path):
    recs = synth_records(None, seed=2)
    write_results(tmp_path / "r", recs)
    s = analyze([tmp_path / "r"])["subsets"]
    assert s["all"]["n_routes"] == 220 and s["dev"]["n_routes"] == 20 and s["heldout"]["n_routes"] == 200
    # DS is additive over a partition when each part divides by its own size:
    assert s["all"]["driving_score"] * 220 == pytest.approx(
        s["heldout"]["driving_score"] * 200 + s["dev"]["driving_score"] * 20)
