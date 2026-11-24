"""Tests for eval/aggregate_seeds.py (per-seed analysis → mean ± spread)."""

import json
import shutil
from pathlib import Path

import pytest

from eval.aggregate_seeds import aggregate, to_markdown
from eval.analyze import analyze
from eval.b2d import load_routes
from tests.test_analyze import synth_records, write_results

ROOT = Path(__file__).resolve().parents[1]


def make_seed(run: Path, k: int, recs: list[dict], tm_seed: int, route_set: list[str] | None = None):
    d = run / f"seed{k}"
    write_results(d, recs)
    if route_set is not None:
        (d / "route_set.json").write_text(json.dumps({"set": "test", "ids": route_set}))
    shutil.copy(ROOT / "configs/b0.yaml", d / "b0.yaml")
    (d / "provenance.txt").write_text(f"tm_seed: {tm_seed}\nscenario_rng_applied: {2000 + tm_seed} (eval/run_evaluator.py)\n")
    (d / "analysis.json").write_text(json.dumps(analyze([d])))


def test_mean_std_range_over_full_seeds(tmp_path):
    run = tmp_path / "b0"
    for k in range(3):
        make_seed(run, k, synth_records(None, seed=10 + k), tm_seed=k)
    agg = aggregate(run)
    ds = [json.loads((run / f"seed{k}/analysis.json").read_text())["subsets"]["all"]["driving_score"] for k in range(3)]
    m = agg["subsets"]["all"]["metrics"]["driving_score"]
    assert m["values"] == pytest.approx(ds)
    assert m["mean"] == pytest.approx(sum(ds) / 3)
    mu = sum(ds) / 3
    assert m["std"] == pytest.approx((sum((x - mu) ** 2 for x in ds) / 2) ** 0.5)  # sample std, ddof = 1
    assert m["min"] == min(ds) and m["max"] == max(ds)
    assert agg["privileged"] == ["gt_ego_pose", "dense_route", "speed_limit"]
    md = to_markdown(agg)
    assert "PRIVILEGED" in md and "tm_seed=0" in md and "scenario_rng_applied=2000" in md
    assert "scenario_rng_applied=2002" in md
    # Seed-0 table shows exactly seed 0's own number (the official-protocol run):
    off = md.split("### Official protocol")[1].split("### Robustness")[0]
    assert f"| **Driving Score** | {ds[0]:.2f} |" in off


def test_dev_only_run_does_not_fake_full_set_numbers(tmp_path):
    run = tmp_path / "b0_dev"
    dev = json.loads((ROOT / "eval/dev20.json").read_text())["subset"].split(",")
    for k in range(2):
        recs = [r for r in synth_records(None, seed=20 + k) if r["route_id"].split("_")[1] in set(dev)]
        make_seed(run, k, recs, tm_seed=k, route_set=dev)
    agg = aggregate(run)
    assert agg["subsets"]["dev"]["status"] == "ok"
    assert agg["subsets"]["all"]["status"] == "not run in full"
    assert agg["subsets"]["heldout"]["status"] == "not run"
    assert "metrics" not in agg["subsets"]["all"] and "metrics" not in agg["subsets"]["heldout"]


def test_attempted_with_missing_and_crashed_routes_reports_official_rule(tmp_path):
    """Review note: 'attempted but N routes missing after retries' must still produce numbers
    (missing = 0, official rule) plus a note listing the routes, unlike 'not run'."""
    run = tmp_path / "b0_dev_crashy"
    dev = json.loads((ROOT / "eval/dev20.json").read_text())["subset"].split(",")
    base = [r for r in synth_records(None, seed=30) if r["route_id"].split("_")[1] in set(dev)]
    make_seed(run, 0, base, tm_seed=0, route_set=dev)
    gone = {dev[3], dev[7]}
    crashed_id = dev[11]
    recs1 = []
    for r in synth_records(None, seed=31):
        rid = r["route_id"].split("_")[1]
        if rid not in set(dev) or rid in gone:
            continue
        if rid == crashed_id:
            r = {**r, "status": "Failed - Simulation crashed",
                 "scores": {"score_route": 0.0, "score_penalty": 1.0, "score_composed": 0.0}}
        recs1.append(r)
    make_seed(run, 1, recs1, tm_seed=1, route_set=dev)
    seed1 = json.loads((run / "seed1/analysis.json").read_text())["subsets"]["dev"]
    assert seed1["status"] == "attempted, 2 missing"
    assert seed1["crashed"] == [crashed_id]
    # Official rule: DS divides by all 20 dev routes; missing ones contribute 0.
    assert seed1["driving_score"] == pytest.approx(sum(r["scores"]["score_composed"] for r in recs1) / 20)
    agg = aggregate(run)
    e = agg["subsets"]["dev"]
    assert e["status"] == "ok, routes missing" and "metrics" in e
    assert sorted(e["missing_per_seed"]["seed1"], key=int) == sorted(gone, key=int)
    assert e["crashed_per_seed"]["seed1"] == [crashed_id]
    md = to_markdown(agg)
    assert "2 route(s) missing after retries" in md and crashed_id in md


def test_seeds_must_agree_on_privilege(tmp_path):
    run = tmp_path / "mixed"
    make_seed(run, 0, synth_records(30, seed=1), tm_seed=0)
    d = run / "seed1"
    write_results(d, synth_records(30, seed=2))
    (d / "analysis.json").write_text(json.dumps(analyze([d])))  # no config copy → privileged None
    with pytest.raises(ValueError, match="disagree"):
        aggregate(run)


def test_route_count_sanity():
    assert len(load_routes()) == 220
