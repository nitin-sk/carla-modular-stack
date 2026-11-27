"""Paired per-route ΔDS between two runs, with a bootstrap 95 % CI over routes (single-seed held-out runs).

Pairs routes by id within one seed (retries applied, as eval/analyze.py), so each route is its own control. The CI
resamples ROUTES with replacement: it describes route-to-route variation, not seed noise (one seed can't).

Usage:
  python eval/paired_bootstrap.py results/b0_heldout:results/b1_heldout results/b1_heldout:results/b3_heldout [--seed 0]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.analyze import apply_retries, load_records


def route_ds(run: str, seed: str = "0") -> dict[str, float]:
    sd = str(Path(run) / f"seed{seed}")
    recs, _ = apply_retries(load_records([sd]), [sd])
    return {rid: float(r["scores"]["score_composed"]) for rid, r in recs.items()}


def paired_bootstrap(a: dict[str, float], b: dict[str, float], n_boot: int = 10000, rng_seed: int = 0) -> dict:
    """Mean of b − a over common routes, percentile 95 % CI from n_boot resamples of the routes."""
    ids = sorted(set(a) & set(b))
    d = np.array([b[i] - a[i] for i in ids])
    rng = np.random.default_rng(rng_seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n_routes": len(ids), "mean_delta": float(d.mean()), "ci95": (float(lo), float(hi)),
            "n_better": int((d > 0).sum()), "n_worse": int((d < 0).sum()), "n_equal": int((d == 0).sum())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", nargs="+", help="base:other (ΔDS = other − base)")
    ap.add_argument("--seed", default="0")
    a = ap.parse_args()
    print("| pair | routes | mean ΔDS | 95 % CI (bootstrap over routes) | better / worse / equal |\n|---|---|---|---|---|")
    for p in a.pairs:
        base, other = p.split(":")
        r = paired_bootstrap(route_ds(base, a.seed), route_ds(other, a.seed))
        print(f"| {Path(other).name} − {Path(base).name} | {r['n_routes']} | {r['mean_delta']:+.2f} | "
              f"[{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | {r['n_better']} / {r['n_worse']} / {r['n_equal']} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
