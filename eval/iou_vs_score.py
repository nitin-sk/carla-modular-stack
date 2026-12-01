"""Research question 3 (Phase 4 gate): does per-route perception quality predict the closed-loop drop?

Only one learned model was run closed-loop, so the offline per-channel IoU is a single number, not a predictor.
The testable version: per route, B4's online IoU against the oracle (the same metric as offline, summed over the
route's ticks: sum of intersections / sum of unions) vs that route's paired ΔDS = DS(B4) − DS(B3).
Spearman rank correlation, because ΔDS is heavy-tailed (penalties multiply).

Caveat built into the metric: oracle "vehicles" include static props (D-051), which B4 never predicts, so
construction routes get a lower vehicle IoU by construction. They are marked separately.

  PYTHONPATH=$HOME/av/carla/PythonAPI/carla:$PYTHONPATH python -m eval.iou_vs_score \
      --b3 results/b3_heldout --b4 results/b4_heldout --out results/analysis/b4_heldout
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from eval.failure_analysis import _rows, records

CONSTRUCTION = ("ConstructionObstacle", "ConstructionObstacleTwoWays")
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"  # dataviz reference palette, slots 1-2


def route_iou(run: str, rid: str) -> dict[str, float]:
    f = [x for x in glob.glob(f"{run}/seed0/part*/ticks/RouteScenario_{rid}*.csv") if "cand" not in x]
    rows = _rows(f[0])
    out = {}
    for c in ("veh", "ped"):
        u = sum(float(r[f"iou_{c}_union"]) for r in rows)
        out[c] = sum(float(r[f"iou_{c}_inter"]) for r in rows) / u if u > 0 else np.nan
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b3", required=True)
    ap.add_argument("--b4", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R3, R4 = records(a.b3, "0"), records(a.b4, "0")
    ids = sorted(set(R3) & set(R4))
    d = np.array([R4[i]["scores"]["score_composed"] - R3[i]["scores"]["score_composed"] for i in ids])
    con = np.array([R4[i]["scenario_name"].rsplit("_", 1)[0] in CONSTRUCTION for i in ids])
    iou = {i: route_iou(a.b4, i) for i in ids}
    res = {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, c, name in zip(axes, ("veh", "ped"), ("vehicles", "pedestrians")):
        x = np.array([iou[i][c] for i in ids])
        ok = np.isfinite(x)
        r_all = spearmanr(x[ok], d[ok])
        r_nc = spearmanr(x[ok & ~con], d[ok & ~con])
        res[name] = {"n": int(ok.sum()), "spearman_all": [round(float(r_all.statistic), 3), round(float(r_all.pvalue), 4)],
                     "n_excl_construction": int((ok & ~con).sum()),
                     "spearman_excl_construction": [round(float(r_nc.statistic), 3), round(float(r_nc.pvalue), 4)]}
        ax.axhline(0, color=MUTED, lw=0.8, zorder=0)
        ax.scatter(x[ok & ~con], d[ok & ~con], s=22, color=BLUE, marker="o", edgecolor="white", lw=0.8,
                   label="other routes")
        ax.scatter(x[ok & con], d[ok & con], s=30, color=ORANGE, marker="^", edgecolor="white", lw=0.8,
                   label="construction routes")
        ax.set_title(f"{name}: Spearman ρ = {r_all.statistic:.2f} (n = {ok.sum()}); "
                     f"excl. construction {r_nc.statistic:.2f}", fontsize=9, color=INK)
        ax.set_xlabel(f"B4 online {name} IoU vs oracle (per route)", color=MUTED)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color="#e6e5e0", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("ΔDS = B4 − B3 (held-out, seed 0)", color=MUTED)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Per-route perception quality vs closed-loop change (200 held-out routes)", fontsize=11, color=INK)
    fig.tight_layout()
    out = Path(a.out)
    fig.savefig(out / "iou_vs_ds.png", dpi=150)
    (out / "iou_vs_ds.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
