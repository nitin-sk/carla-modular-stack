"""README results table B0–B5 (Phase 6): every number recomputed from the finalized run folders.

  PYTHONPATH=$HOME/av/carla/PythonAPI/carla:$PYTHONPATH python -m eval.final_table --out results/analysis/final

Held-out: 200 routes of bench2drive_0.0.4_val.xml, seed 0. DS mean with a bootstrap 95 % CI over routes, and the
paired ΔDS against the row each run changes one thing from (the experiment matrix). All 220 at seed 0 (held-out +
dev seed 0) is what published baselines report. Dev: 20 routes × 3 seeds,
DS mean ± std over seeds. Collision rates count unique collision infractions per km driven (route length × RC),
with and without static props (construction cones/warnings, never a training target: D-051).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eval.failure_analysis import records
from eval.paired_bootstrap import paired_bootstrap

# row -> (dev run, held-out run, reference row for the paired ΔDS, what changed)
ROWS = {
    "B0": ("b0_dev_v2", "b0_heldout", None, "route following, pure pursuit + PID"),
    "B1": ("b1_dev_v4", "b1_heldout", "B0", "+ oracle BEV + lattice planner"),
    "B2": ("b2_dev_mpc_only", "b2_heldout", "B1", "B1 with MPC steering (side branch, D-047)"),
    "B3": ("b3_dev", "b3_heldout", "B1", "B1 + tracker + TTC safety layer"),
    "B4": ("b4_dev", "b4_heldout", "B3", "B3 with learned LiDAR BEV + camera lights"),
    "B5": ("b5_dev", "b5_heldout", "B4", "B4 with TensorRT FP16 engines"),
}
CK = ("collisions_vehicle", "collisions_pedestrian", "collisions_layout")


def boot_mean(x, n=10000, seed=0):
    x = np.asarray(x)
    b = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return [float(v) for v in np.percentile(b, [2.5, 97.5])]


def rates(R: dict) -> dict:
    km = sum(r["meta"]["route_length"] * r["scores"]["score_route"] / 1e5 for r in R.values())
    coll = sum(len(r["infractions"][k]) for r in R.values() for k in CK)
    props = sum(1 for r in R.values() for k in CK for m in r["infractions"][k] if "static.prop" in m)
    ds = [r["scores"]["score_composed"] for r in R.values()]
    return {"n": len(R), "DS": float(np.mean(ds)), "SR": 100 * float(np.mean([r["status"] == "Completed" for r in R.values()])),
            "RC": float(np.mean([r["scores"]["score_route"] for r in R.values()])), "km": km,
            "coll_per_km": coll / km, "coll_per_km_excl_props": (coll - props) / km, "collisions": coll, "props": props,
            "red_lights": sum(len(r["infractions"]["red_light"]) for r in R.values())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/analysis/final")
    a = ap.parse_args()
    out = {}
    for row, (dev, ho, ref, what) in ROWS.items():
        H = records(f"results/{ho}", "0")
        h = rates(H)
        h["DS_ci95"] = boot_mean([r["scores"]["score_composed"] for r in H.values()])
        if ref:
            Hr = records(f"results/{ROWS[ref][1]}", "0")
            pb = paired_bootstrap({i: r["scores"]["score_composed"] for i, r in Hr.items()},
                                  {i: r["scores"]["score_composed"] for i, r in H.items()})
            h["dDS_vs_ref"] = {"ref": ref, "mean": pb["mean_delta"], "ci95": list(pb["ci95"]), "n": pb["n_routes"]}
        seeds = [rates(records(f"results/{dev}", s)) for s in ("0", "1", "2")]
        pooled = {"coll_per_km": sum(s["collisions"] for s in seeds) / sum(s["km"] for s in seeds),
                  "coll_per_km_excl_props": sum(s["collisions"] - s["props"] for s in seeds) / sum(s["km"] for s in seeds)}
        d = {"DS_mean": float(np.mean([s["DS"] for s in seeds])), "DS_std": float(np.std([s["DS"] for s in seeds], ddof=1)),
             "SR_mean": float(np.mean([s["SR"] for s in seeds])), **pooled, "per_seed_DS": [s["DS"] for s in seeds]}
        # all 220 routes at seed 0 (official protocol): held-out 200 + dev 20 seed 0; the published baselines use 220
        A = {**H, **records(f"results/{dev}", "0")}
        all220 = {"n": len(A), "DS": float(np.mean([r["scores"]["score_composed"] for r in A.values()])),
                  "SR": 100 * float(np.mean([r["status"] == "Completed" for r in A.values()]))}
        out[row] = {"what": what, "all220_seed0": all220, "dev_run": f"results/{dev}", "heldout_run": f"results/{ho}", "heldout": h, "dev": d}
    p = Path(a.out)
    p.mkdir(parents=True, exist_ok=True)
    (p / "final_table.json").write_text(json.dumps(out, indent=1))
    md = [("| Run | What changes | Held-out DS [95 % CI] | ΔDS vs ref [95 % CI] | SR % | RC % | coll/km (excl. props) "
           "| red lights | Dev DS (3 seeds) | Dev coll/km |"), "|---|---|---|---|---|---|---|---|---|---|"]
    for row, v in out.items():
        h, d = v["heldout"], v["dev"]
        dd = (f"{h['dDS_vs_ref']['mean']:+.2f} [{h['dDS_vs_ref']['ci95'][0]:+.2f}, {h['dDS_vs_ref']['ci95'][1]:+.2f}] "
              f"vs {h['dDS_vs_ref']['ref']}") if "dDS_vs_ref" in h else "–"
        md.append(f"| {row} | {v['what']} | {h['DS']:.2f} [{h['DS_ci95'][0]:.1f}, {h['DS_ci95'][1]:.1f}] | {dd} | "
                  f"{h['SR']:.1f} | {h['RC']:.1f} | {h['coll_per_km']:.2f} ({h['coll_per_km_excl_props']:.2f}) | "
                  f"{h['red_lights']} | {d['DS_mean']:.2f} ± {d['DS_std']:.2f} | {d['coll_per_km']:.2f} |")
    (p / "final_table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
