"""Combine per-seed analyses (eval/analyze.py output) into mean ± spread.

Layout (made by eval/run_matrix.sh):
    results/<run>/seed<k>/analysis.json      one per seed, each analysed on its own
    results/<run>/summary.{json,md}          ← this script

Why per seed: a route appears once per seed, so seeds can't be pooled into one analysis (analyze.py
rejects duplicate route ids). Each seed gets the official metrics on its own, and we then report, per
metric and subset: mean, sample std (ddof = 1), min–max, and every per-seed value.

A subset is aggregated only if EVERY seed covered it completely; otherwise it's shown as
"not run"/"incomplete". So a dev-only run never produces a fake all-220 number padded with zeros.

Seed semantics (D-016): seed k → Traffic Manager seed k and scenario RNG 2000 + k (applied by
eval/run_evaluator.py and recorded in each seed's provenance.txt as `scenario_rng_applied`).
Seed 0 is exactly the official protocol, so it gets its own table ("official protocol"); mean ± spread
over seeds is the robustness number.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.config import privileged_label

SUBSETS = ("all", "heldout", "dev")
METRICS = [  # (key path, label, scale, decimals)
    (("driving_score",), "**Driving Score**", 1, 2),
    (("success_rate",), "**Success Rate (%)**", 100, 2),
    (("mean_route_completion",), "Mean route completion (%)", 1, 2),
    (("mean_infraction_penalty",), "Mean infraction penalty", 1, 3),
    (("infractions_per_km_total",), "Infractions / km (all types)", 1, 2),
    (("abilities", "Overtaking"), "Ability: Overtaking (%)", 100, 2),
    (("abilities", "Merging"), "Ability: Merging (%)", 100, 2),
    (("abilities", "Emergency_Brake"), "Ability: Emergency_Brake (%)", 100, 2),
    (("abilities", "Give_Way"), "Ability: Give_Way (%)", 100, 2),
    (("abilities", "Traffic_Signs"), "Ability: Traffic_Signs (%)", 100, 2),
    (("abilities", "mean"), "Ability: mean (%)", 100, 2),
    (("mean_abs_cte_m",), "Mean abs CTE (m)", 1, 3),
]


def _get(d: dict, path: tuple[str, ...]):
    for k in path:
        if d is None:
            return None
        d = d.get(k)
    return d


def stats(values: list[float]) -> dict:
    v = np.asarray(values, dtype=float)
    return {"n": int(v.size), "mean": float(v.mean()), "std": float(v.std(ddof=1)) if v.size > 1 else None,
            "min": float(v.min()), "max": float(v.max()), "values": [float(x) for x in v]}


def read_seed_semantics(seed_dir: Path) -> dict[str, str]:
    p = seed_dir / "provenance.txt"
    out = {}
    if p.exists():
        for key in ("tm_seed", "scenario_rng_applied"):
            m = re.findall(rf"^{key}: (.*)$", p.read_text(), flags=re.MULTILINE)
            if m:
                out[key] = m[-1].strip()  # last attempt (provenance is appended per attempt)
    return out


def aggregate(run_dir: Path) -> dict:
    seed_dirs = sorted((p for p in run_dir.glob("seed*") if (p / "analysis.json").exists()),
                       key=lambda p: int(re.sub(r"\D", "", p.name) or 0))
    if not seed_dirs:
        raise FileNotFoundError(f"no seed*/analysis.json under {run_dir}")
    analyses = {p.name: json.loads((p / "analysis.json").read_text()) for p in seed_dirs}

    runs = {(a.get("run"), tuple(a["privileged"]) if a.get("privileged") is not None else None)
            for a in analyses.values()}
    if len(runs) != 1:
        raise ValueError(f"seeds disagree on run/privileged declaration: {runs}")
    run_name, priv = runs.pop()
    priv = list(priv) if priv is not None else None

    out: dict = {"run": run_name, "privileged": priv, "privileged_label": privileged_label(priv),
                 "seeds": list(analyses), "seed_semantics": {k: read_seed_semantics(run_dir / k) for k in analyses},
                 "subsets": {}}
    for sub in SUBSETS:
        per = [a["subsets"][sub] for a in analyses.values()]
        complete = [x["n_evaluated"] == x["n_routes"] for x in per]
        entry: dict = {"n_routes": per[0]["n_routes"], "seeds_complete": int(sum(complete)), "n_seeds": len(per)}
        if any(x["n_evaluated"] for x in per) is False:
            entry["status"] = "not run"
        elif not all(complete):
            entry["status"] = "incomplete"
            entry["missing_per_seed"] = {s: a["subsets"][sub]["missing"] for s, a in analyses.items()}
        else:
            entry["status"] = "ok"
            entry["metrics"] = {}
            for path, _, _, _ in METRICS:
                vals = [_get(x, path) for x in per]
                if all(v is not None for v in vals):
                    entry["metrics"][".".join(path)] = stats(vals)
        out["subsets"][sub] = entry
    return out


def to_markdown(agg: dict) -> str:
    subs = agg["subsets"]
    lines = [f'Run: **{agg["run"] or "unknown"}**, seeds: {", ".join(agg["seeds"])}  ',
             agg["privileged_label"] + "  ",
             "Seed semantics: " + "; ".join(f"{s}: " + ", ".join(f"{k}={v}" for k, v in sorted(d.items()))
                                            for s, d in agg["seed_semantics"].items())]
    header = ["| Metric | " + " | ".join(f'{s.capitalize()} ({subs[s]["n_routes"]})' for s in SUBSETS) + " |",
              "|---|" + "---:|" * len(SUBSETS)]

    def status_text(e: dict) -> str:
        if e["status"] == "incomplete":
            return f'incomplete ({e["seeds_complete"]}/{e["n_seeds"]} seeds complete)'
        return "not run"

    def seed0_cell(sub: str, path: tuple[str, ...], scale: float, nd: int) -> str:
        e = subs[sub]
        if e["status"] != "ok":
            return status_text(e)
        m = e["metrics"].get(".".join(path))
        if m is None:
            return "TBD"
        return f'{scale * m["values"][agg["seeds"].index("seed0")]:.{nd}f}'

    def spread_cell(sub: str, path: tuple[str, ...], scale: float, nd: int) -> str:
        e = subs[sub]
        if e["status"] != "ok":
            return status_text(e)
        m = e["metrics"].get(".".join(path))
        if m is None:
            return "TBD"
        sd = "n/a" if m["std"] is None else f'{scale * m["std"]:.{nd}f}'
        return f'{scale * m["mean"]:.{nd}f} ± {sd} [{scale * m["min"]:.{nd}f}–{scale * m["max"]:.{nd}f}]'

    if "seed0" in agg["seeds"]:
        lines += ["", "### Official protocol (seed 0: TM seed 0, scenario RNG 2000)", "", *header]
        lines += [f"| {lab} | " + " | ".join(seed0_cell(s, p, sc, nd) for s in SUBSETS) + " |" for p, lab, sc, nd in METRICS]
    lines += ["", f'### Robustness over {len(agg["seeds"])} seeds: mean ± std [min–max]', "", *header]
    lines += [f"| {lab} | " + " | ".join(spread_cell(s, p, sc, nd) for s in SUBSETS) + " |" for p, lab, sc, nd in METRICS]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    agg = aggregate(run_dir)
    (run_dir / "summary.json").write_text(json.dumps(agg, indent=2))
    md = to_markdown(agg)
    (run_dir / "summary.md").write_text(md + "\n")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
