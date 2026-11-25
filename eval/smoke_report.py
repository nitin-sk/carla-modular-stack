"""Per-route latency and tracking report from tick CSVs (smoke tests, D-033 / D-028 update).

Latency: planner p50/p95, stack p95 (lat_total_ms: BEV + planner + controller, excludes video/logging), compute p95 (BEV + planner + controller + logging, before any D-031 padding),
tick wall p95 and budget overruns. Tracking: |track_err| (controller cross-track error to the PLANNED path) over all
moving ticks and over moving ticks with a static prop within --near m (does margin_static cover it?).

Usage: python eval/smoke_report.py results/scratch/b1smoke6 [--near 6]
"""

from __future__ import annotations

import argparse
import csv
import glob
import re
import sys
from pathlib import Path

import numpy as np


def pct(a, q):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(np.percentile(a, q)) if a.size else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--near", type=float, default=6.0, help="static prop within this centre distance [m]")
    a = ap.parse_args()
    rows, near_all, mov_all, compute_all, stack_all = [], [], [], [], []
    for f in sorted(glob.glob(str(Path(a.run) / "**/ticks/RouteScenario_*.csv"), recursive=True)):
        rid = re.search(r"RouteScenario_(\d+)", f).group(1)
        with open(f) as fh:
            rec = list(csv.DictReader(fh))

        def col(name, r=rec):
            return np.array([float(x[name]) if x.get(name) not in (None, "") else np.nan for x in r])
        speed = col("speed")
        mv = speed > 0.5
        te = np.abs(col("track_err"))[mv] if "track_err" in rec[0] else np.array([])
        near = (te[col("near_static_m")[mv] < a.near] if "near_static_m" in rec[0] else np.array([]))
        near_all += list(near)
        mov_all += list(te)
        compute_all += list(col("compute_ms"))
        stack_all += list(col("lat_total_ms"))
        pl = col("lat_planner_ms")
        rows.append(f"| {rid} | {len(rec)} | {pct(pl, 50):.1f} / {pct(pl, 95):.1f} | "
                    f"{pct(col('lat_total_ms'), 95):.1f} | {pct(col('compute_ms'), 95):.1f} | {pct(col('tick_wall_ms'), 95):.1f} | "
                    f"{int(np.nansum(col('budget_overrun')))} | "
                    f"{pct(te, 95):.2f} | {len(near)} | {pct(near, 95):.2f} / {pct(near, 99):.2f} | "
                    f"{100 * np.nanmean(col('fallback')):.1f} | {col('route_s')[-1]:.0f}/{col('route_len')[-1]:.0f} |")
    hdr = [("| Route | ticks | planner p50 / p95 ms | stack p95 ms | compute p95 ms | tick wall p95 ms | overruns | "
           f"track_err p95 m (moving) | n near static (<{a.near:g} m) | track_err p95 / p99 near static | "
           "fallback % | route_s / len |"),
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    print("\n".join(hdr + rows))
    print(f"\nall routes: stack p95 {pct(stack_all, 95):.1f} ms; compute p95 {pct(compute_all, 95):.1f} ms; track_err (moving) p95 {pct(mov_all, 95):.2f} m, "
          f"near static n={len(near_all)} p95 {pct(near_all, 95):.2f} p99 {pct(near_all, 99):.2f} m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
