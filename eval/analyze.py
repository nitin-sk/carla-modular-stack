"""Results analysis: official Bench2Drive metrics on all 220 routes, the 200 held out from tuning,
and the 20-route dev subset, side by side (D-012).

Official definitions (tools/merge_route_json.py and tools/ability_benchmark.py, Bench2Drive 55831bf):
  Driving Score  = Σ score_composed / N           (missing routes count as 0; N = 220 for the full set)
  Success Rate   = #(status ∈ {Completed, Perfect} and no infraction except min_speed) / N
  Ability_a      = success fraction over EVALUATED routes whose scenario belongs to ability a
                   (missing routes are skipped, NOT counted as failures, unlike DS/SR).
                   Traffic_Signs partial credit: a failed route still counts if it got 8 waypoints past
                   the first junction with no stop/red-light infraction.
  Ability mean   = mean of the 5 abilities.
For a subset S the same formulas are used with N = |S|. On the full set this reproduces the official
tools exactly (tests/test_analyze.py runs both on the same synthetic results).

Our additions (not official):
  coverage, mean RC / penalty over evaluated routes, infractions per km driven
  (km driven = Σ route_length × RC / 100), mean |cross-track error| from our tick summaries.

Usage:
  python eval/analyze.py results/b0 [more result dirs …] [--out results/b0/analysis.json]
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.config import load_config, privileged_label
from eval.b2d import EVAL_ROUTES, _ability_module, load_routes, official_ability_map
from eval.immutability import assert_writable

DEV_FILE = Path(__file__).resolve().parent / "dev20.json"
CACHE_DIR = Path(__file__).resolve().parent / "cache"
IGNORED_INFRACTIONS = {"min_speed_infractions"}  # penalty marked 'unused' in Bench2Drive
JUNCTION_MARGIN = 8  # waypoints past the first junction (official ability_benchmark.py)


# ---- loading ---------------------------------------------------------------------------------

def route_id_of(record: dict) -> str:
    return record["route_id"].split("_")[1]  # "RouteScenario_<id>_rep0" (official parsing)


RETRY_PREFIX = "retry"  # seed<k>/retry<n>/: one retry of "Simulation crashed" routes on a fresh CARLA (D-021)


def _is_retry_file(f: str | Path, root: str | Path) -> bool:
    return any(part.startswith(RETRY_PREFIX) for part in Path(f).relative_to(root).parts[:-1])


def load_records(dirs: list[str | Path]) -> dict[str, dict]:
    """All FIRST-attempt route records from every results.json under `dirs` (retry folders excluded), keyed by
    route id. Retries are applied separately by `apply_retries` so both attempts stay on disk (D-021)."""
    out: dict[str, dict] = {}
    for d in dirs:
        for f in sorted(glob.glob(str(Path(d) / "**" / "results.json"), recursive=True)):
            if _is_retry_file(f, d):
                continue
            for rec in json.loads(Path(f).read_text())["_checkpoint"]["records"]:
                rid = route_id_of(rec)
                if rid in out and out[rid] != rec:
                    raise ValueError(
                        f"route {rid} appears in several results files with different records ({f}). "
                        "Multiple seeds/repetitions must be analysed one seed folder at a time and then "
                        "combined with eval/aggregate_seeds.py (eval/run_matrix.sh does this).")
                out[rid] = rec
    return out


SIM_CRASH = "Simulation crashed"


def apply_retries(records: dict[str, dict], dirs: list[str | Path]) -> tuple[dict[str, dict], dict]:
    """D-021: a first-attempt record with status '... Simulation crashed' is replaced by the record of the same
    route in a retry folder (seed<k>/retry<n>/results.json, latest n wins). Nothing else is ever replaced:
    'Agent crashed' and every driving outcome stay as recorded. Returns (records, info) where info lists
    retried routes, routes still crashed after their retry, and crashes the evaluator never recorded
    (process aborted before writing; the route was re-run by resume), found as repeated 'Preparing' lines."""
    retry_recs: dict[str, tuple[str, dict]] = {}
    unrecorded: set[str] = set()
    for d in dirs:
        for f in sorted(glob.glob(str(Path(d) / "**" / "results.json"), recursive=True)):
            if not _is_retry_file(f, d):
                continue
            tag = Path(f).parent.name
            for rec in json.loads(Path(f).read_text())["_checkpoint"]["records"]:
                rid = route_id_of(rec)
                if rid not in retry_recs or tag > retry_recs[rid][0]:
                    retry_recs[rid] = (tag, rec)
        seen: list[str] = []  # across all first-attempt logs of this folder (a seed may span several parts)
        for log in glob.glob(str(Path(d) / "**" / "evaluator.log"), recursive=True):
            if not _is_retry_file(log, d):
                seen += re.findall(r"Preparing RouteScenario_(\d+) ", Path(log).read_text(errors="replace"))
        unrecorded |= {r for r in set(seen) if seen.count(r) > 1}
    out, retried, still = dict(records), [], []
    for rid, rec in records.items():
        if SIM_CRASH in rec["status"] and rid in retry_recs:
            out[rid] = retry_recs[rid][1]
            retried.append(rid)
            if is_crash(out[rid]):
                still.append(rid)
    key = int
    return out, {"retried": sorted(retried, key=key), "crashed_after_retry": sorted(still, key=key),
                 "unrecorded_crash_reruns": sorted(unrecorded, key=key)}


def load_cte(dirs: list[str | Path]) -> dict[str, float]:
    """Mean |CTE| per route from our agent's tick summaries (ticks/<save_name>_summary.json)."""
    out = {}
    for d in dirs:
        for f in glob.glob(str(Path(d) / "**" / "ticks" / "*_summary.json"), recursive=True):
            rid = Path(f).name.split("_")[1]
            out[rid] = float(json.loads(Path(f).read_text())["mean_abs_cte_m"])
    return out


# ---- official success / ability logic ---------------------------------------------------------

CRASH_MARKERS = ("Simulation crashed", "Agent crashed", "Agent couldn't be set up", "sensors were invalid")


def is_crash(rec: dict) -> bool:
    """Route ended by a simulator/agent crash (the evaluator still writes a record, usually scoring 0)."""
    return any(m in rec["status"] for m in CRASH_MARKERS)


def load_route_set(dirs: list[str | Path]) -> set[str] | None:
    """Route ids the run INTENDED to evaluate (route_set.json written by run_matrix.sh before running).

    Needed to tell 'missing after retries' (intended, no record → counts 0, official rule) from
    'not run' (never part of this run's route set). None if no folder has a route_set.json.
    """
    ids: set[str] = set()
    found = False
    for d in dirs:
        p = Path(d) / "route_set.json"
        if p.exists():
            found = True
            ids |= set(json.loads(p.read_text())["ids"])
    return ids if found else None


def is_success(rec: dict) -> bool:
    if rec["status"] not in ("Completed", "Perfect"):
        return False
    return not any(v for k, v in rec["infractions"].items() if k not in IGNORED_INFRACTIONS)


class JunctionThresholds:
    """Official Traffic_Signs threshold (first junction index + 8) / route length, cached on disk.

    Computed with Bench2Drive's own functions (offline map from the .xodr + GlobalRoutePlanner at 1 m),
    so it matches ability_benchmark.py by construction. Only needed for FAILED Traffic_Signs routes.
    """

    def __init__(self, routes_xml: Path):
        self.xml = Path(routes_xml)
        sha = hashlib.sha256(self.xml.read_bytes()).hexdigest()[:12]
        self.cache_path = CACHE_DIR / f"ts_junction_thresholds_{sha}.json"
        self.cache = json.loads(self.cache_path.read_text()) if self.cache_path.exists() else {}
        self._maps: dict = {}

    def get(self, route_id: str) -> float:
        if route_id not in self.cache:
            self.cache[route_id] = self._compute(route_id)
            CACHE_DIR.mkdir(exist_ok=True)
            self.cache_path.write_text(json.dumps(self.cache, indent=1, sort_keys=True))
        return self.cache[route_id]

    def _compute(self, route_id: str) -> float:
        import os
        import xml.etree.ElementTree as ET

        from agents.navigation.global_route_planner import GlobalRoutePlanner

        m = _ability_module()
        route = next(r for r in ET.parse(self.xml).getroot().findall("route") if r.get("id") == route_id)
        town = route.get("town")
        if town not in self._maps:
            map_root = os.path.join(os.environ.get("CARLA_ROOT", "."), "CarlaUE4/Content/Carla/Maps")
            self._maps = {town: GlobalRoutePlanner(m.load_offline_map(town, map_root), 1.0)}  # one town at a time
        wps = m.get_waypoint_route(m.get_position(route), self._maps[town])
        count = 0
        for wp in wps:
            count += 1
            if wp.is_junction:
                break
        if not wp.is_junction:
            raise RuntimeError(f"No junction found in route {route_id}")
        return float(count + JUNCTION_MARGIN) / len(wps)

    def precompute_all(self) -> dict[str, float]:
        """Thresholds for EVERY Traffic_Signs route, town by town (each map loaded once).

        Large maps (Town11/12/13/15) are slow to load offline, so doing this once up front keeps
        analysis fast and makes sure the large-map path has actually run (review note, D-016).
        """
        import time

        ts = set(official_ability_map()["Traffic_Signs"])
        todo = sorted((r for r in load_routes(self.xml) if r.scenario in ts and r.id not in self.cache),
                      key=lambda r: (r.town, int(r.id)))
        t_town, town = time.perf_counter(), None
        for r in todo:
            if r.town != town:
                if town is not None:
                    print(f"  {town}: done in {time.perf_counter() - t_town:.1f} s", flush=True)
                town, t_town = r.town, time.perf_counter()
            self.get(r.id)
        if town is not None:
            print(f"  {town}: done in {time.perf_counter() - t_town:.1f} s", flush=True)
        return dict(self.cache)


def ability_scores(rids: list[str], records: dict[str, dict], scenario_of: dict[str, str],
                   thresholds: JunctionThresholds) -> dict[str, float | None]:
    amap = official_ability_map()
    stat = {a: [0, 0] for a in amap}
    for rid in rids:
        rec = records.get(rid)
        if rec is None:
            continue  # official: crashed/missing routes are skipped for abilities
        sc, ok = scenario_of[rid], is_success(rec)
        for a, scs in amap.items():
            if sc in scs:
                stat[a][1] += 1
                stat[a][0] += int(ok)
        if sc in amap["Traffic_Signs"] and not ok:
            inf = rec["infractions"]
            if (rec["scores"]["score_route"] / 100.0 > thresholds.get(rid)
                    and not inf["stop_infraction"] and not inf["red_light"]):
                stat["Traffic_Signs"][0] += 1
    res: dict[str, float | None] = {a: (s / n if n else None) for a, (s, n) in stat.items()}
    vals = [v for v in res.values() if v is not None]
    res["mean"] = sum(vals) / len(vals) if len(vals) == len(amap) else None  # undefined if an ability is empty
    return res


# ---- aggregation -----------------------------------------------------------------------------

def subset_status(rids: list[str], records: dict, intended: set[str] | None) -> str:
    """'complete' | 'attempted, N missing' | 'not run' | 'partial route set' | 'unknown route set'."""
    missing = [r for r in rids if r not in records]
    if intended is None:
        return "complete" if not missing else "unknown route set"
    want = set(rids) & intended
    if not want:
        return "not run"
    if want != set(rids):
        return "partial route set"
    return "complete" if not missing else f"attempted, {len(missing)} missing"


def summarize(rids: list[str], records: dict, scenario_of: dict, thresholds: JunctionThresholds,
              cte: dict[str, float], intended: set[str] | None = None) -> dict:
    n = len(rids)
    ev = [records[r] for r in rids if r in records]
    km = sum(r["meta"]["route_length"] * r["scores"]["score_route"] / 100.0 for r in ev) / 1000.0
    inf = Counter()
    for r in ev:
        for k, v in r["infractions"].items():
            if k not in IGNORED_INFRACTIONS:
                inf[k] += len(v)
    ctes = [cte[r] for r in rids if r in cte]
    return {
        "status": subset_status(rids, records, intended),
        "n_routes": n,
        "n_evaluated": len(ev),
        "missing": sorted((r for r in rids if r not in records), key=int),
        "crashed": sorted((r for r in rids if r in records and is_crash(records[r])), key=int),
        "driving_score": sum(r["scores"]["score_composed"] for r in ev) / n if n else None,
        "success_rate": sum(is_success(r) for r in ev) / n if n else None,
        "mean_route_completion": float(np.mean([r["scores"]["score_route"] for r in ev])) if ev else None,
        "mean_infraction_penalty": float(np.mean([r["scores"]["score_penalty"] for r in ev])) if ev else None,
        "km_driven": km,
        "infractions": dict(inf),
        "infractions_per_km": {k: v / km for k, v in inf.items()} if km > 0 else {},
        "infractions_per_km_total": (sum(inf.values()) / km) if km > 0 else None,
        "abilities": ability_scores(rids, records, scenario_of, thresholds),
        "mean_abs_cte_m": float(np.mean(ctes)) if ctes else None,
        "n_with_cte": len(ctes),
    }


def load_privileged(dirs: list[str | Path]) -> tuple[str | None, list[str] | None]:
    """Run name + privileged declaration from the config copy run_b2d.sh puts in each results folder.

    All folders must agree. Folders without a config (e.g. diagnostics) give None → "UNKNOWN" label.
    """
    found: set[tuple[str, tuple[str, ...]]] = set()
    for d in dirs:
        for y in sorted(Path(d).rglob("*.yaml")):  # config copy per evaluator folder (seed or part)
            cfg = load_config(y)
            found.add((cfg.name, tuple(cfg.privileged)))
    if len(found) > 1:
        raise ValueError(f"results folders use different configs/privilege declarations: {sorted(found)}")
    if not found:
        return None, None
    name, priv = found.pop()
    return name, list(priv)


def analyze(dirs: list[str | Path], routes_xml: Path = EVAL_ROUTES, dev_file: Path = DEV_FILE) -> dict:
    routes = load_routes(routes_xml)
    all_ids = [r.id for r in routes]
    scenario_of = {r.id: r.scenario for r in routes}
    dev = set(json.loads(Path(dev_file).read_text())["subset"].split(","))
    records, retry_info = apply_retries(load_records(dirs), dirs)
    extra = sorted(set(records) - set(all_ids))
    th = JunctionThresholds(routes_xml)
    cte = load_cte(dirs)
    intended = load_route_set(dirs)
    subsets = {
        "all": all_ids,
        "heldout": [r for r in all_ids if r not in dev],
        "dev": [r for r in all_ids if r in dev],
    }
    run_name, priv = load_privileged(dirs)
    return {"run": run_name, "privileged": priv, "privileged_label": privileged_label(priv),
            "routes_xml": str(routes_xml), "result_dirs": [str(d) for d in dirs],
            "ignored_extra_routes": extra,
            "route_set_known": intended is not None,
            "retries": retry_info,
            "subsets": {name: summarize(ids, records, scenario_of, th, cte, intended) for name, ids in subsets.items()}}


def _fmt(v, pct=False, nd=2):
    if v is None:
        return "TBD"
    return f"{100 * v:.{nd}f}" if pct else f"{v:.{nd}f}"


REPORTABLE = ("complete", "unknown route set")  # + any "attempted, N missing"


def reportable(status: str) -> bool:
    """Numbers are shown for attempted subsets (missing routes count 0, official rule), never for
    subsets this run didn't (fully) include."""
    return status in REPORTABLE or status.startswith("attempted")


def to_markdown(res: dict) -> str:
    s = res["subsets"]
    cols = [("all", "All"), ("heldout", "Held-out"), ("dev", "Dev")]
    title = f'Run: **{res.get("run") or "unknown"}**  \n{res["privileged_label"]}'
    head = "| Metric | " + " | ".join(f'{t} ({s[k]["n_routes"]})' for k, t in cols) + " |"
    lines = [title, "", head, "|---|" + "---:|" * len(cols)]

    def row(name, f, always=False):
        cells = [f(s[k]) if (always or reportable(s[k]["status"])) else "—" for k, _ in cols]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    row("Status", lambda x: x["status"], always=True)
    row("Evaluated routes", lambda x: f'{x["n_evaluated"]}/{x["n_routes"]}', always=True)
    row("**Driving Score**", lambda x: _fmt(x["driving_score"]))
    row("**Success Rate (%)**", lambda x: _fmt(x["success_rate"], pct=True))
    row("Mean route completion (%)", lambda x: _fmt(x["mean_route_completion"]))
    row("Mean infraction penalty", lambda x: _fmt(x["mean_infraction_penalty"], nd=3))
    row("Infractions / km (all types)", lambda x: _fmt(x["infractions_per_km_total"]))
    for a in ("Overtaking", "Merging", "Emergency_Brake", "Give_Way", "Traffic_Signs", "mean"):
        row(f"Ability: {a} (%)", lambda x, a=a: _fmt(x["abilities"][a], pct=True))
    row("Mean abs CTE (m)", lambda x: _fmt(x["mean_abs_cte_m"], nd=3))
    kinds = sorted({k for v in s.values() for k in v["infractions"]})
    for k in kinds:
        row(f"  {k} / km", lambda x, k=k: _fmt(x["infractions_per_km"].get(k, 0.0) if x["km_driven"] > 0 else None, nd=3))

    note = []
    for k, t in cols:
        x = s[k]
        if not reportable(x["status"]):
            continue
        if x["missing"]:
            note.append(f'> **{t}: {len(x["missing"])} route(s) missing after retries** (count as 0 in DS/SR, '
                        f'official rule; skipped for abilities): {", ".join(x["missing"])}')
        if x["crashed"]:
            note.append(f'> {t}: {len(x["crashed"])} route(s) ended in a simulator/agent crash (scored as recorded): '
                        f'{", ".join(x["crashed"])}')
    r = res.get("retries") or {}
    if r.get("retried"):
        note.append(f'> **Retries (D-021): {len(r["retried"])} route(s) crashed the simulator and were re-run once on a '
                    f'fresh CARLA** (both attempts kept on disk): {", ".join(r["retried"])}'
                    + (f'; still crashed after retry (scored 0): {", ".join(r["crashed_after_retry"])}'
                       if r["crashed_after_retry"] else ""))
    if r.get("unrecorded_crash_reruns"):
        note.append(f'> Unrecorded crashes re-run by resume (D-021): {", ".join(r["unrecorded_crash_reruns"])}')
    if not res.get("route_set_known", False):
        note.append("> Route set unknown (no route_set.json): cannot tell 'missing' from 'not run'.")
    if res["ignored_extra_routes"]:
        note.append(f'> Ignored {len(res["ignored_extra_routes"])} records not in the route file.')
    return "\n".join(lines + ([""] + note if note else []))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--precompute-thresholds", action="store_true",
                    help="compute + cache the Traffic_Signs junction threshold for every TS route, then exit")
    ap.add_argument("--routes", default=str(EVAL_ROUTES))
    ap.add_argument("--dev", default=str(DEV_FILE))
    ap.add_argument("--out", default=None, help="write full JSON here (default: <first dir>/analysis.json)")
    args = ap.parse_args()
    if args.precompute_thresholds:
        th = JunctionThresholds(Path(args.routes))
        allth = th.precompute_all()
        print(f"{len(allth)} thresholds cached in {th.cache_path}")
        return 0
    if not args.dirs:
        ap.error("give at least one results directory")
    res = analyze(args.dirs, Path(args.routes), Path(args.dev))
    out = Path(args.out or Path(args.dirs[0]) / "analysis.json")
    assert_writable(out)  # finalized runs are immutable (D-018)
    out.write_text(json.dumps(res, indent=2))
    md = to_markdown(res)
    out.with_suffix(".md").write_text(md + "\n")
    print(md)
    print(f"\nwrote {out} and {out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
