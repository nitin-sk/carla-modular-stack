"""Wall-clock timing per route (incl. map loading) and an estimate for the full experiment matrix (D-017).

Reads <run>/seed*/route_timing.jsonl written by eval/run_evaluator.py:
  {"event": "route",   "route": "RouteScenario_<id>", "town": ..., "wall_s": ...}   load + scenario + agent + drive + cleanup
  {"event": "startup", "wall_s": ...}                                                CARLA launch + evaluator's 30 s sleep

Extrapolation is PER TOWN: the dev subset is 45 % large-map routes vs 78 % in the full set, and large maps
load more slowly, so "dev mean × 220" would be biased low. For each town in the target route set we use that
town's measured median; towns never measured fall back to the median of measured towns of the same kind
(large map vs small map), flagged in the output.

Usage:
  python eval/timing.py results/b0_dev                       # per-route stats for a run
  python eval/timing.py results/b0_dev --plan "b0:dev:3,b0:all:1,b3:all:3" [--factor b4=3.0 --factor b5=2.5]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.b2d import load_routes

LARGE_MAPS = {"Town11", "Town12", "Town13", "Town15"}
DEV_FILE = Path(__file__).resolve().parent / "dev20.json"


def load_events(run_dir: Path) -> list[dict]:
    ev = []
    for f in sorted(Path(run_dir).glob("seed*/**/route_timing.jsonl")):  # seed dir or its part/retry dirs
        for line in f.read_text().splitlines():
            if line.strip():
                ev.append({**json.loads(line), "seed_dir": next(q.name for q in [f.parent, *f.parents] if q.name.startswith("seed"))})
    return ev


def per_town(events: list[dict]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = defaultdict(list)
    for e in events:
        if e["event"] == "route":
            out[e["town"]].append(float(e["wall_s"]))
    return dict(out)


def town_seconds(town: str, measured: dict[str, list[float]]) -> tuple[float, bool]:
    """Median seconds per route for `town`; (value, extrapolated?)."""
    if measured.get(town):
        return float(np.median(measured[town])), False
    same_kind = [v for t, vs in measured.items() if (t in LARGE_MAPS) == (town in LARGE_MAPS) for v in vs]
    pool = same_kind or [v for vs in measured.values() for v in vs]
    return float(np.median(pool)), True


def route_set_ids(name: str) -> list[str]:
    dev = json.loads(DEV_FILE.read_text())["subset"].split(",")
    routes = load_routes()
    if name == "dev":
        return dev
    if name == "heldout":
        return [r.id for r in routes if r.id not in set(dev)]
    if name == "all":
        return [r.id for r in routes]
    raise ValueError(f"unknown route set {name}")


def estimate_run_hours(route_set: str, measured: dict[str, list[float]], startup_s: float,
                       factor: float = 1.0) -> tuple[float, list[str]]:
    town_of = {r.id: r.town for r in load_routes()}
    secs, extrapolated = 0.0, set()
    for rid in route_set_ids(route_set):
        t, ex = town_seconds(town_of[rid], measured)
        secs += t * factor
        if ex:
            extrapolated.add(town_of[rid])
    return (secs + startup_s) / 3600.0, sorted(extrapolated)


def summarize(events: list[dict]) -> dict:
    routes = [e for e in events if e["event"] == "route"]
    starts = [e["wall_s"] for e in events if e["event"] == "startup"]
    w = np.array([e["wall_s"] for e in routes]) if routes else np.array([])
    return {
        "n_route_runs": int(w.size),
        "route_wall_s": {"mean": float(w.mean()), "median": float(np.median(w)), "p95": float(np.percentile(w, 95)),
                         "max": float(w.max()), "total_h": float(w.sum() / 3600)} if w.size else None,
        "startup_s": {"n": len(starts), "median": float(np.median(starts))} if starts else None,
        "per_town_median_s": {t: float(np.median(v)) for t, v in sorted(per_town(events).items())},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--plan", default="", help="comma list of config:routeset:seeds, e.g. b0:dev:3,b3:all:3")
    ap.add_argument("--factor", action="append", default=[],
                    help="per-config slowdown vs the measured run, e.g. b4=3.0 (default 1.0 = UNKNOWN, flagged)")
    args = ap.parse_args()
    events = [e for d in args.run_dirs for e in load_events(Path(d))]
    if not events:
        print("no route_timing.jsonl found")
        return 1
    s = summarize(events)
    print(json.dumps(s, indent=2))
    if not args.plan:
        return 0
    measured = per_town(events)
    startup = s["startup_s"]["median"] if s["startup_s"] else 0.0
    factors = {k: float(v) for k, v in (f.split("=") for f in args.factor)}
    total = 0.0
    print("\n| Config | Route set | Seeds | Hours / seed | Hours | Notes |\n|---|---|---:|---:|---:|---|")
    for item in args.plan.split(","):
        cfg, rset, seeds = item.split(":")
        h, ex = estimate_run_hours(rset, measured, startup, factors.get(cfg, 1.0))
        notes = []
        if cfg not in factors and cfg != "b0":
            notes.append("slowdown vs measured run UNKNOWN (factor 1.0 assumed)")
        if ex:
            notes.append(f"towns extrapolated: {', '.join(ex)}")
        total += h * int(seeds)
        print(f"| {cfg} | {rset} | {seeds} | {h:.2f} | {h * int(seeds):.2f} | {'; '.join(notes)} |")
    print(f"\n**Total: {total:.1f} h** (one CARLA at a time; excludes crash retries)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
