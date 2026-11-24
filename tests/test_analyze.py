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


def synth_records(n_keep: int | None = None, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    routes = load_routes(EVAL_ROUTES)
    if n_keep is not None:
        routes = rng.sample(routes, n_keep)
    recs = []
    for i, r in enumerate(routes):
        inf = {k: [] for k in INFRACTION_KEYS}
        rc = rng.choice([100.0, 100.0, 73.5, 41.2, 12.0, 0.0])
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


def _failed_ts_file(tmp: Path, name: str, eps: float) -> tuple[Path, list[str]]:
    """Every Traffic_Signs route FAILS with RC = threshold + eps (no stop/red-light), plus one successful
    route per non-TS ability so the official tool has no empty ability (it divides by the count)."""
    from eval.analyze import JunctionThresholds

    th = JunctionThresholds(EVAL_ROUTES)
    amap = official_ability_map()
    ts = set(amap["Traffic_Signs"])
    routes = load_routes(EVAL_ROUTES)
    ts_routes = [r for r in routes if r.scenario in ts]
    recs = []
    for i, r in enumerate(ts_routes):
        inf = {k: [] for k in INFRACTION_KEYS}
        inf["collisions_vehicle"] = ["synthetic"]  # makes it a failure, but not a stop/red-light one
        rc = 100.0 * (th.get(r.id) + eps)
        recs.append({"index": i, "route_id": f"RouteScenario_{r.id}_rep0", "status": "Failed - Agent got blocked",
                     "infractions": inf, "scores": {"score_route": rc, "score_penalty": 0.6, "score_composed": rc * 0.6},
                     "meta": {"route_length": 100.0}})
    for ability in ("Overtaking", "Give_Way"):
        r = next(x for x in routes if x.scenario in amap[ability] and x.scenario not in ts)
        recs.append({"index": len(recs), "route_id": f"RouteScenario_{r.id}_rep0", "status": "Perfect",
                     "infractions": {k: [] for k in INFRACTION_KEYS},
                     "scores": {"score_route": 100.0, "score_penalty": 1.0, "score_composed": 100.0},
                     "meta": {"route_length": 100.0}})
    return write_results(tmp / name, recs), [r.town for r in ts_routes]


@pytest.mark.parametrize("eps,expected", [(1e-6, 1.0), (-1e-6, 0.0)])
def test_every_cached_traffic_sign_threshold_matches_official_incl_large_maps(tmp_path, eps, expected):
    """Review note: the partial-credit path must run on Town11/12/13/15 too. All 86 TS routes fail with RC a
    hair above (→ all credited) or below (→ none) our cached threshold; the official tool recomputes every
    threshold from scratch. Passing both cases pins every cached value to within 1e-6 of the official one."""
    res_file, towns = _failed_ts_file(tmp_path, f"eps{eps}", eps)
    assert {"Town11", "Town12", "Town13", "Town15"} <= set(towns)  # precondition: large maps are covered
    _ability_module().main(Namespace(file=str(EVAL_ROUTES), result_file=str(res_file)))
    off = json.loads(res_file.with_name("results_ability.json").read_text())
    ours = analyze([res_file.parent])["subsets"]["all"]["abilities"]
    assert off["Traffic_Signs"] == pytest.approx(expected, abs=1e-12)
    assert ours["Traffic_Signs"] == pytest.approx(off["Traffic_Signs"], abs=1e-12)


def test_privileged_label_from_config_copy(tmp_path):
    import shutil

    d = tmp_path / "run"
    write_results(d, synth_records(10, seed=3))
    no_cfg = analyze([d])
    assert no_cfg["privileged"] is None and "UNKNOWN" in no_cfg["privileged_label"]
    shutil.copy(Path(__file__).resolve().parents[1] / "configs/b0.yaml", d / "b0.yaml")
    res = analyze([d])
    assert res["run"] == "b0" and res["privileged"] == ["gt_ego_pose", "dense_route", "speed_limit"]
    assert "PRIVILEGED" in res["privileged_label"] and "sensor-only" in res["privileged_label"]
    from eval.analyze import to_markdown
    assert to_markdown(res).splitlines()[1].startswith("**PRIVILEGED:**")  # label sits right under the title


def test_config_without_privileged_declaration_is_rejected(tmp_path):
    from core.config import load_config

    p = tmp_path / "x.yaml"
    p.write_text("name: x\nplanner: {type: route_follow}\n")
    with pytest.raises(ValueError, match="privileged"):
        load_config(p)
    p.write_text("name: x\nprivileged: [gt_ego_pose]\nbev: {type: oracle}\n")
    with pytest.raises(ValueError, match="oracle_bev"):
        load_config(p)


# ---- D-021: one retry of "Simulation crashed" routes, both attempts kept ----------------------------

def _crash(rec: dict, status: str) -> dict:
    r = copy.deepcopy(rec)
    r["status"] = status
    r["scores"] = {"score_route": 0.0, "score_penalty": 1.0, "score_composed": 0.0}
    return r


def test_retry_replaces_only_simulation_crashes_and_is_reported(tmp_path):
    recs = synth_records(n_keep=6, seed=3)
    first = list(recs)
    first[0] = _crash(recs[0], "Failed - Simulation crashed")   # retried → retry record used
    first[1] = _crash(recs[1], "Failed - Agent crashed")        # our fault → never replaced
    first[2] = _crash(recs[2], "Failed - Simulation crashed")   # retried, crashes again → stays 0
    seed = tmp_path / "seed0"
    write_results(seed, first)
    retry = [recs[0], recs[1], _crash(recs[2], "Failed - Simulation crashed")]
    write_results(seed / "retry1", retry)
    res = analyze([seed])
    ids = [r["route_id"].split("_")[1] for r in recs]
    expect = [recs[0]] + first[1:]
    want_ds = sum(r["scores"]["score_composed"] for r in expect) / 220
    assert res["subsets"]["all"]["driving_score"] == pytest.approx(want_ds)
    assert res["retries"]["retried"] == sorted([ids[0], ids[2]], key=int)
    assert res["retries"]["crashed_after_retry"] == [ids[2]]
    # the first attempt's file is untouched
    assert json.loads((seed / "results.json").read_text())["_checkpoint"]["records"][0]["status"].endswith("Simulation crashed")


def test_unrecorded_crash_rerun_detected_from_evaluator_log(tmp_path):
    seed = tmp_path / "seed2"
    write_results(seed, synth_records(n_keep=3, seed=1))
    (seed / "evaluator.log").write_text(
        "========= Preparing RouteScenario_24906 (repetition 0) =========\nSignal 11 caught.\n"
        "========= Preparing RouteScenario_24906 (repetition 0) =========\n"
        "========= Preparing RouteScenario_334 (repetition 0) =========\n")
    assert analyze([seed])["retries"]["unrecorded_crash_reruns"] == ["24906"]
