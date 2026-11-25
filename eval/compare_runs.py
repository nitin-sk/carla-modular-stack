"""Per-route comparison of finalized runs (e.g. B0 vs B1 v0 vs B1 v2), including min-speed events.

Bench2Drive records a MinimumSpeedRouteTest event at 20 route checkpoints ("Average speed is X% of the surrounding
traffic's one") but does NOT score them (penalty type 'unused', leaderboard/utils/statistics_manager.py:37). Stalled
or sluggish routes lose only route completion. We report them anyway (Nitin's request):
  minspd_n<100   checkpoints where the ego was slower than surrounding traffic
  minspd_mean    mean of min(X, 100) over the route's checkpoints [%]
  DS_lb2         NON-OFFICIAL counterfactual: DS if min-speed were scored as in the original Leaderboard 2.0
                 (penalty ×(1 − 0.3·(1 − X/100)) per checkpoint with X < 100)
Official DS is unchanged everywhere; DS_lb2 is only a diagnostic for "is the car too slow".

Usage: python eval/compare_runs.py results/b0_dev_v2 results/b1_dev results/b1_dev_v2 [--out file.md]
"""

from __future__ import annotations

import argparse
import glob
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.analyze import apply_retries, load_records
from eval.b2d import load_routes

PCT = re.compile(r"Average speed is ([0-9.]+)%")


def min_speed(rec: dict) -> tuple[int, float, float]:
    vals = [float(m.group(1)) for e in rec["infractions"].get("min_speed_infractions", []) if (m := PCT.search(e))]
    if not vals:
        return 0, float("nan"), 1.0
    clipped = np.minimum(vals, 100.0)
    factor = float(np.prod([1 - 0.3 * (1 - v / 100.0) for v in clipped if v < 100.0]))
    return int(np.sum(np.asarray(vals) < 100.0)), float(np.mean(clipped)), factor


def run_table(run: Path) -> dict[str, dict[str, dict]]:
    """{seed: {route id: row}}"""
    out = {}
    for sd in sorted(glob.glob(str(run / "seed*"))):
        recs, _ = apply_retries(load_records([sd]), [sd])
        rows = {}
        for rid, r in recs.items():
            n, mean_pct, f = min_speed(r)
            inf = {k: len(v) for k, v in r["infractions"].items() if v and k != "min_speed_infractions"}
            ds = r["scores"]["score_composed"]
            rows[rid] = {"ds": ds, "rc": r["scores"]["score_route"], "status": r["status"], "inf": inf,
                         "minspd_n": n, "minspd_mean": mean_pct, "ds_lb2": ds * f}
        out[Path(sd).name] = rows
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    runs = {Path(r).name: run_table(Path(r)) for r in a.runs}
    from eval.aggregate_seeds import read_route_files
    files = {Path(r).name: read_route_files(Path(r)) for r in a.runs}
    if len({tuple(f) for f in files.values()}) != 1 or len(next(iter(files.values()))) != 1:
        sys.exit(f"refusing to compare runs on different / mixed route files (D-019: compare like with like): {files}")
    meta = {r.id: r for r in load_routes()}
    rids = sorted({rid for t in runs.values() for s in t.values() for rid in s}, key=int)
    names = list(runs)
    L = [f"Route file: `{next(iter(files.values()))[0]}` (all runs); per-route cells: mean over seeds, then per-seed DS", "",
         "| Route | Town | Scenario | " + " | ".join(f"{n} DS (RC) [min-spd n<100, mean%]" for n in names) + " |",
         "|---|---|---|" + "---|" * len(names)]
    for rid in rids:
        cells = []
        for n in names:
            per = [s[rid] for s in runs[n].values() if rid in s]
            if not per:
                cells.append("—")
                continue
            ds = np.mean([p["ds"] for p in per])
            rc = np.mean([p["rc"] for p in per])
            mn = np.mean([p["minspd_n"] for p in per])
            mp = np.nanmean([p["minspd_mean"] for p in per])
            seeds = "/".join(f'{p["ds"]:.0f}' for p in per)
            cells.append(f"{ds:.1f} ({rc:.0f}) [{mn:.1f}, {mp:.0f}%] · {seeds}")
        L.append(f"| {rid} | {meta[rid].town} | {meta[rid].scenario} | " + " | ".join(cells) + " |")
    L += ["", "| Run | DS (official) | DS_lb2 (non-official) | RC | min-spd checkpoints <100 % per route |", "|---|---|---|---|---|"]
    for n in names:
        per_seed = [(np.mean([r["ds"] for r in s.values()]), np.mean([r["ds_lb2"] for r in s.values()]),
                     np.mean([r["rc"] for r in s.values()]), np.mean([r["minspd_n"] for r in s.values()]))
                    for s in runs[n].values()]
        m = np.mean(per_seed, axis=0)
        sd = np.std(per_seed, axis=0, ddof=1) if len(per_seed) > 1 else np.zeros(4)
        L.append(f"| {n} | {m[0]:.2f} ± {sd[0]:.2f} | {m[1]:.2f} ± {sd[1]:.2f} | {m[2]:.1f} | {m[3]:.1f} |")
    text = "\n".join(L)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
