"""D-021: continuing a seed in part folders + one retry, without Bench2Drive's rewinding --resume."""

import json

from eval.b2d import load_routes
from eval.seed_progress import attempts, recorded, remaining, simcrash


def _rec(rid, status="Completed"):
    return {"route_id": f"RouteScenario_{rid}_rep0", "status": status, "infractions": {},
            "scores": {"score_route": 100.0, "score_penalty": 1.0, "score_composed": 100.0},
            "meta": {"route_length": 100.0}}


def _part(seed, name, recs, log=""):
    d = seed / name
    d.mkdir(parents=True)
    (d / "results.json").write_text(json.dumps({"_checkpoint": {"records": recs}}))
    (d / "evaluator.log").write_text(log)


def _seed(tmp_path, n=5):
    ids = [r.id for r in load_routes()][:n]  # route-file order
    seed = tmp_path / "seed0"
    seed.mkdir()
    (seed / "route_set.json").write_text(json.dumps({"set": "ids", "ids": list(reversed(ids))}))
    return seed, ids


def prep(*ids):
    return "".join(f"========= Preparing RouteScenario_{i} (repetition 0) =========\n" for i in ids)


def test_remaining_is_in_route_file_order_and_chunked(tmp_path):
    seed, ids = _seed(tmp_path)
    _part(seed, "part01", [_rec(ids[0]), _rec(ids[1], "Failed - Simulation crashed")], prep(ids[0], ids[1]))
    assert remaining(seed) == ids[2:]
    assert remaining(seed, chunk=2) == ids[2:4]
    assert recorded(seed) == 2
    assert simcrash(seed) == [ids[1]]


def test_unrecorded_crash_gets_exactly_one_more_attempt(tmp_path):
    seed, ids = _seed(tmp_path, 3)
    # part01: route 0 recorded, route 1 started, then the evaluator process died before recording it
    _part(seed, "part01", [_rec(ids[0])], prep(ids[0], ids[1]))
    assert remaining(seed) == ids[1:]                 # first unrecorded crash → offered once more
    _part(seed, "part02", [], prep(ids[1]))           # it died again without a record
    assert attempts(seed)[ids[1]] == 2
    assert remaining(seed) == [ids[2]]                # not offered a third time: stays missing (0)


def test_retry_folder_does_not_count_as_a_first_attempt(tmp_path):
    seed, ids = _seed(tmp_path, 2)
    _part(seed, "part01", [_rec(ids[0], "Failed - Simulation crashed"), _rec(ids[1])], prep(*ids))
    _part(seed, "retry1", [_rec(ids[0])], prep(ids[0]))
    assert simcrash(seed) == [ids[0]]                 # first attempt is what decides retry candidacy
    assert attempts(seed)[ids[0]] == 1
