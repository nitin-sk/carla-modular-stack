"""Does agent wall time per tick change outcomes? Compare a delayed run with a reference run, per route, split by
large vs small maps, and set the effect against seed-to-seed variation (D-031).

Same-seed runs are deterministic (b0_dev vs b0_dev_v2: identical per route except a crashed route), so any
same-seed difference between REF and DELAYED is caused by the delay. "Seed noise" = |DS(seed i) − DS(seed j)| for
the same route within REF.

Usage: python eval/compare_timing.py results/b0_dev_v2 results/scratch/b0_sleep40 [--out <json>]
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.analyze import apply_retries, is_crash, load_records
from eval.b2d import load_routes
from eval.timing import LARGE_MAPS


def per_seed(run: Path) -> dict[str, dict[str, dict]]:
    out = {}
    for sd in sorted(glob.glob(str(run / "seed*"))):
        recs, _ = apply_retries(load_records([sd]), [sd])
        out[Path(sd).name] = recs
    return out


def summarize(diffs: list[float]) -> dict:
    a = np.asarray(diffs, float)
    return {"n": int(a.size), "mean_abs": float(np.mean(np.abs(a))) if a.size else None,
            "changed": int(np.sum(np.abs(a) > 1e-6)), "max_abs": float(np.max(np.abs(a))) if a.size else None}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("delayed")
    ap.add_argument("--out")
    a = ap.parse_args()
    town = {r.id: r.town for r in load_routes()}
    ref, dly = per_seed(Path(a.ref)), per_seed(Path(a.delayed))
    res: dict = {"timing": {}, "seed_noise": {}, "per_route": [], "aggregate": {}}
    for kind in ("large", "small"):
        is_kind = (lambda r: town[r] in LARGE_MAPS) if kind == "large" else (lambda r: town[r] not in LARGE_MAPS)
        t_d, n_d = [], []
        for seed in sorted(set(ref) & set(dly)):
            for rid in sorted(set(ref[seed]) & set(dly[seed]), key=int):
                if not is_kind(rid) or is_crash(ref[seed][rid]) or is_crash(dly[seed][rid]):
                    continue
                d = dly[seed][rid]["scores"]["score_composed"] - ref[seed][rid]["scores"]["score_composed"]
                t_d.append(d)
                res["per_route"].append({"seed": seed, "route": rid, "town": town[rid], "map": kind,
                                         "ref_ds": ref[seed][rid]["scores"]["score_composed"],
                                         "delayed_ds": dly[seed][rid]["scores"]["score_composed"], "diff": d})
        for s1, s2 in itertools.combinations(sorted(ref), 2):
            for rid in sorted(set(ref[s1]) & set(ref[s2]), key=int):
                if is_kind(rid) and not is_crash(ref[s1][rid]) and not is_crash(ref[s2][rid]):
                    n_d.append(ref[s1][rid]["scores"]["score_composed"] - ref[s2][rid]["scores"]["score_composed"])
        res["timing"][kind], res["seed_noise"][kind] = summarize(t_d), summarize(n_d)
    for name, run in (("ref", ref), ("delayed", dly)):
        res["aggregate"][name] = {s: float(np.sum([r["scores"]["score_composed"] for r in recs.values()]) / 20)
                                  for s, recs in run.items()}
    print(json.dumps({k: v for k, v in res.items() if k != "per_route"}, indent=1))
    for r in res["per_route"]:
        if abs(r["diff"]) > 1e-6:
            print(f'{r["seed"]} {r["route"]:>6} {r["town"]:9} {r["map"]:5} {r["ref_ds"]:6.2f} → {r["delayed_ds"]:6.2f}')
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
