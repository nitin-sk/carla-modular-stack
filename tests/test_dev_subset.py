"""Guard: the dev subset is FROZEN (D-012). If this test fails, someone changed eval/dev20.json."""

import hashlib
import json
from pathlib import Path

from eval.b2d import EVAL_ROUTES, load_routes

DEV = Path(__file__).resolve().parents[1] / "eval/dev20.json"
FROZEN_SHA256 = "b1819d2afabc7b57c65cdccb043f47adf5d54046be1f708e383c9cb7f73136fc"


def test_dev_subset_is_frozen():
    d = json.loads(DEV.read_text())
    ids = d["subset"].split(",")
    assert hashlib.sha256(",".join(sorted(ids, key=int)).encode()).hexdigest() == FROZEN_SHA256
    assert d["ids_sha256"] == FROZEN_SHA256


def test_dev_subset_valid():
    d = json.loads(DEV.read_text())
    ids = d["subset"].split(",")
    all_routes = {r.id: r for r in load_routes(EVAL_ROUTES)}
    assert len(ids) == 20 == len(set(ids))
    assert all(i in all_routes for i in ids)
    assert len({all_routes[i].scenario for i in ids}) == 20  # 20 distinct scenario types
