"""README figures (Phase 6), drawn only from results/analysis/final/final_table.json (eval/final_table.py).

  python -m eval.plots.final_plots --table results/analysis/final/final_table.json --out docs/img

Palette: reference categorical slots 1 (blue) and 2 (orange); recessive grid; one y-axis per chart; linear axis for the
stacked bars (a log axis distorts stacked segments).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, INK, INK2, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def ds_plot(T: dict, out: Path):
    rows = list(T)
    x = range(len(rows))
    fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=150)
    _style(ax)
    h = [T[r]["heldout"]["DS"] for r in rows]
    lo = [T[r]["heldout"]["DS"] - T[r]["heldout"]["DS_ci95"][0] for r in rows]
    hi = [T[r]["heldout"]["DS_ci95"][1] - T[r]["heldout"]["DS"] for r in rows]
    d = [T[r]["dev"]["DS_mean"] for r in rows]
    sd = [T[r]["dev"]["DS_std"] for r in rows]
    ax.errorbar([i - 0.12 for i in x], h, yerr=[lo, hi], fmt="o", color=BLUE, ms=8, lw=2, capsize=0,
                mec="white", mew=1.5, label="held-out 200 routes, seed 0 (95 % CI)")
    ax.errorbar([i + 0.12 for i in x], d, yerr=sd, fmt="s", color=ORANGE, ms=7, lw=2, capsize=0,
                mec="white", mew=1.5, label="dev 20 routes × 3 seeds (± std)")
    for i, v in enumerate(h):
        ax.annotate(f"{v:.1f}", (i - 0.12, v), xytext=(-8, 0), textcoords="offset points", ha="right",
                    va="center", fontsize=8, color=INK)
    short = {"B0": "route only", "B1": "+ planner", "B2": "MPC steer", "B3": "+ safety", "B4": "learned BEV",
             "B5": "TensorRT"}
    ax.set_xticks(list(x), [f"{r}\n{short.get(r, '')}" for r in rows], fontsize=8)
    ax.set_ylabel("Driving Score", color=INK2, fontsize=9)
    ax.set_ylim(35, 75)
    ax.set_title("Driving Score by run (PRIVILEGED, bench2drive_0.0.4_val.xml)", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "ds_by_run.png")
    plt.close(fig)


def coll_plot(T: dict, out: Path):
    rows = list(T)
    fig, ax = plt.subplots(figsize=(7.5, 3.4), dpi=150)
    _style(ax)
    non = [T[r]["heldout"]["coll_per_km_excl_props"] for r in rows]
    tot = [T[r]["heldout"]["coll_per_km"] for r in rows]
    props = [t - n for t, n in zip(tot, non, strict=True)]
    ax.bar(rows, non, width=0.55, color=BLUE, label="vehicles, pedestrians, layout", edgecolor="white", lw=2)
    ax.bar(rows, props, bottom=non, width=0.55, color=ORANGE, label="static construction props",
           edgecolor="white", lw=2)
    for i, t in enumerate(tot):
        ax.annotate(f"{t:.2f}", (i, t), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=INK)
    ax.set_ylim(0, 15)
    ax.set_ylabel("collisions per km", color=INK2, fontsize=9)
    ax.set_title("Held-out collisions per km (200 routes, seed 0)", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "collisions_by_run.png")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="results/analysis/final/final_table.json")
    ap.add_argument("--out", default="docs/img")
    a = ap.parse_args()
    T = json.loads(Path(a.table).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ds_plot(T, out)
    coll_plot(T, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
