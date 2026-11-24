"""Guards for eval/baselines.json (D-019: compare only like with like)."""

import json
from pathlib import Path

BL = json.loads((Path(__file__).resolve().parents[1] / "eval/baselines.json").read_text())
ROUTE_FILES = {"bench2drive220.xml", "bench2drive_0.0.4_val.xml"}


def test_every_baseline_is_fully_tagged():
    for b in BL["baselines"]:
        assert b["route_file"] in ROUTE_FILES, b
        assert b["evidence"] in BL["evidence_levels"], b
        assert b["source"] in BL["sources"] and BL["sources"][b["source"]].startswith("https://"), b
        assert b.get("privileged"), b
        assert 0 <= b["ds"] <= 100 and 0 <= b["sr"] <= 100, b


def test_comparable_rows_are_exactly_those_on_our_route_file():
    ours = BL["our_route_file"]
    assert ours == "bench2drive_0.0.4_val.xml"  # D-012
    comparable = [b for b in BL["baselines"] if b["route_file"] == ours]
    assert len(comparable) == 10  # the v0.0.4 table
    assert all(b["source"] == "b2d_v004" for b in comparable)


def test_old_file_numbers_never_dated_after_new_file_release():
    # 'inferred_from_date' only makes sense for the old file.
    for b in BL["baselines"]:
        if b["evidence"] == "inferred_from_date":
            assert b["route_file"] == "bench2drive220.xml", b
