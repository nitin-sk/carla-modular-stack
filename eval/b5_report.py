"""B5 vs B4 (Phase 5, D-056): the pre-fixed equivalence rule, rates, and latency next to CARLA from the tick logs.

  PYTHONPATH=$HOME/av/carla/PythonAPI/carla:$PYTHONPATH python -m eval.b5_report \
      --b4 results/b4_heldout --b5 results/b5_heldout --seeds 0 --out results/analysis/b5_heldout

Rule (D-056, fixed before any B5 run): paired ΔDS = B5 − B4 per route (mean over seeds), bootstrap 95 % CI over
routes. CI inside [−3, +3] -> "B5 ≈ B4"; CI excludes 0 -> "differs"; otherwise "inconclusive".
Latency: every tick of every route, both runs, same routes; p50 / p95 per module.
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import Counter
from pathlib import Path

import numpy as np

from eval.failure_analysis import _rows, records
from eval.paired_bootstrap import paired_bootstrap

TOL = 3.0
LAT = ("lat_total_ms", "lat_bev_ms", "lat_unet_ms", "lat_light_ms", "lat_pillars_ms", "lat_track_ms", "lat_map_ms")
CK = ("collisions_vehicle", "collisions_pedestrian", "collisions_layout")


def verdict(ci) -> str:
    lo, hi = ci
    if -TOL <= lo and hi <= TOL:
        return "B5 ≈ B4"
    if lo > 0 or hi < 0:
        return "differs"
    return "inconclusive"


def lat(run: str, seeds) -> dict:
    v = {k: [] for k in LAT}
    for s in seeds:
        for f in glob.glob(f"{run}/seed{s}/part*/ticks/RouteScenario_*.csv"):
            if f.endswith("_candidates.csv"):
                continue
            rows = _rows(f)[1:]  # tick 0 includes lazy init (map build, engine warm-up): not steady state
            for k in LAT:
                v[k] += [float(r[k]) for r in rows if r.get(k) not in (None, "", "nan")]
    return {k: {"n": len(x), "p50": round(float(np.percentile(x, 50)), 2), "p95": round(float(np.percentile(x, 95)), 2)}
            for k, x in v.items() if x}


def rates(R: dict) -> dict:
    km = sum(r["meta"]["route_length"] * r["scores"]["score_route"] / 1e5 for r in R.values())
    coll = sum(len(r["infractions"][k]) for r in R.values() for k in CK)
    props = sum(1 for r in R.values() for k in CK for m in r["infractions"][k] if "static.prop" in m)
    red = sum(len(r["infractions"]["red_light"]) for r in R.values())
    return {"km": round(km, 2), "collisions": coll, "collisions_per_km": round(coll / km, 3),
            "collisions_per_km_excl_props": round((coll - props) / km, 3), "red_lights": red,
            "status": dict(Counter(r["status"] for r in R.values())),
            "mean_RC": round(float(np.mean([r["scores"]["score_route"] for r in R.values()])), 2),
            "mean_DS": round(float(np.mean([r["scores"]["score_composed"] for r in R.values()])), 2)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b4", required=True)
    ap.add_argument("--b5", required=True)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seeds = a.seeds.split(",")
    R4 = {s: records(a.b4, s) for s in seeds}
    R5 = {s: records(a.b5, s) for s in seeds}
    ids = sorted(set.intersection(*[set(R4[s]) & set(R5[s]) for s in seeds]))
    ds4 = {i: float(np.mean([R4[s][i]["scores"]["score_composed"] for s in seeds])) for i in ids}
    ds5 = {i: float(np.mean([R5[s][i]["scores"]["score_composed"] for s in seeds])) for i in ids}
    pb = paired_bootstrap(ds4, ds5)
    rep = {"rule": f"CI inside [-{TOL}, +{TOL}]", "n_routes": len(ids), "B4_DS": round(float(np.mean(list(ds4.values()))), 2),
           "B5_DS": round(float(np.mean(list(ds5.values()))), 2), "delta": round(pb["mean_delta"], 2),
           "ci95": [round(x, 2) for x in pb["ci95"]], "better_worse_equal": [pb["n_better"], pb["n_worse"], pb["n_equal"]],
           "verdict": verdict(pb["ci95"]),
           "per_seed_DS": {s: {"B4": rates({i: R4[s][i] for i in ids})["mean_DS"],
                               "B5": rates({i: R5[s][i] for i in ids})["mean_DS"]} for s in seeds},
           "rates": {"B4": rates({f"{s}/{i}": R4[s][i] for s in seeds for i in ids}),
                     "B5": rates({f"{s}/{i}": R5[s][i] for s in seeds for i in ids})},
           "latency_ms": {"B4": lat(a.b4, seeds), "B5": lat(a.b5, seeds)}}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "b5_report.json").write_text(json.dumps(rep, indent=1))
    L4, L5 = rep["latency_ms"]["B4"], rep["latency_ms"]["B5"]
    md = [(f"Paired ΔDS B5 − B4 over {len(ids)} routes (seeds {a.seeds}): {rep['B4_DS']} → {rep['B5_DS']}, "
          f"Δ {rep['delta']} [{rep['ci95'][0]}, {rep['ci95'][1]}], better/worse/equal {rep['better_worse_equal']}: "
          f"**{rep['verdict']}** (rule: {rep['rule']})"), "",
          "| | B4 | B5 |", "|---|---|---|",
          *[f"| {k} | {rep['rates']['B4'][k]} | {rep['rates']['B5'][k]} |" for k in rep["rates"]["B4"]], "",
          "| latency next to CARLA (ms, all ticks after the first) | B4 p50 / p95 | B5 p50 / p95 |", "|---|---|---|",
          *[f"| {k[4:-3]} | {L4[k]['p50']} / {L4[k]['p95']} | {L5[k]['p50']} / {L5[k]['p95']} |" for k in LAT
            if k in L4 and k in L5]]
    (out / "b5_report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
