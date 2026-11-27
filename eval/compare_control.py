"""Controller-level comparison of runs from their tick CSVs (D-041, D-042, B2): stop overshoot, PID creep, tracking
error, comfort (D-020, moving-only headline) and latency, per route-run and aggregated.

Only route-runs present in EVERY run are compared (paired by route id and seed), so a config that crashed or was
not run on a route doesn't shift the aggregate. Aggregates: median over route-runs of the per-route p95s (each route
counts once), pooled percentiles for latency, and the list of stop overshoots.

Definitions (per route-run):
  creep ticks      v_target < 0.05 and speed ≥ 0.3 m/s and throttle > 0 (the planner says stop, the PID throttles; D-038)
  stop overshoot   for each red-light / stop-sign stop episode (consecutive ticks whose stop target is < 3 m ahead,
                   starting while it is still ahead, i.e. ≥ 0 m; a light that first appears behind the car is skipped), how
                   far past the planner's stop point the car came to rest (max over standstill ticks, v < 0.05);
                   + = past the stop point. Needs the lattice's `stops` column (not in B0 logs → no episodes).
  track_err p95    |cross-track error of the rear axle to the commanded trajectory|, ticks with speed > 1 m/s
  comfort          eval/comfort.py: whole-route p95 (D-020) and moving-only p95 (speed > 1 m/s, the headline)
  latency          lat_controller_ms (MPC: QP build + solve), lat_total_ms (BEV + planner + controller)
  km driven        route_length × RC / 100 from the evaluator's record (as eval/analyze.py)
  collisions / km  the evaluator's vehicle + pedestrian + layout collisions over km driven
  override events  safety layer (D-048): each NEW override counts once (a rising edge of safety_active; the hold
                   ticks that follow belong to the same event); per km next to collisions / km; plus the share of
                   moving ticks (speed > 1 m/s) under override and events by reason. Runs without a safety layer: 0.
                   Merged count (B3 review): events that start less than 0.5 s after the previous one ended count
                   as one, so an override flickering on and off (26023 s1, D-049) is one episode. Reported next to
                   the raw count.

Usage:
  python eval/compare_control.py results/b1_dev_v4 results/scratch/b2smoke1 [--routes 11658,334] [--seeds 0]
  python eval/compare_control.py results/b0_dev_v2 results/b1_dev_v4 --seeds 0,1,2 \
      --out results/analysis/b1_dev_v4/a1_compare_control_b0v2
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.comfort import summary as comfort_summary

STOP_REASONS = ("red_light", "stop_sign")
EPISODE_AHEAD_M = 3.0
MOVING = 1.0  # m/s


# ---- per route-run metrics (pure functions; tested) --------------------------------------------------------------
def creep_ticks(v_target, speed, throttle) -> int:
    v_target, speed, throttle = (np.asarray(x, float) for x in (v_target, speed, throttle))
    return int(np.sum((v_target < 0.05) & (speed >= 0.3) & (throttle > 0)))


def stop_overshoots(stops_json: list[str], speed) -> list[float]:
    """stops_json: the per-tick `stops` column ([[reason, metres ahead of the ego], ...])."""
    out: list[float] = []
    cur: list[tuple[float, float]] = []

    def close():
        rest = [-rel for v, rel in cur if v < 0.05]
        if rest:
            out.append(max(rest))

    for js, v in zip(stops_json, speed):
        rel = None
        for reason, ahead in json.loads(js or "[]"):
            if reason in STOP_REASONS:
                rel = float(ahead)
                break
        if rel is not None and rel < EPISODE_AHEAD_M and (cur or rel >= 0.0):
            # an episode must begin with the stop line still ahead: a light already behind the car when it first
            # shows up (crossed on green, then queued inside the junction) is not a stop (b2_dev 34183: "+3.9 m")
            cur.append((float(v), rel))
        elif cur:
            close()
            cur = []
    if cur:
        close()
    return out


MERGE_GAP_S = 0.5


def merged_override_count(active, t, gap_s: float = MERGE_GAP_S) -> int:
    """Number of override episodes: rising edges of safety_active, where an edge less than gap_s after the end
    of the previous override (its last active tick) continues that episode instead of starting a new one."""
    n, prev, last_on = 0, False, -math.inf
    for a, ti in zip(active, t):
        a = bool(int(a))
        if a and not prev and ti - last_on >= gap_s:
            n += 1
        if a:
            last_on = ti
        prev = a
    return n


def override_events(active, reasons) -> list[str]:
    """Reason of each new override: ticks where safety_active turns on."""
    out, prev = [], False
    for a, r in zip(active, reasons):
        a = bool(int(a))
        if a and not prev:
            out.append(r)
        prev = a
    return out


COLLISION_KEYS = ("collisions_vehicle", "collisions_pedestrian", "collisions_layout")


def route_record(tick_csv: str | Path) -> dict | None:
    """The evaluator's record for this route-run: results.json next to the ticks/ folder."""
    p = Path(tick_csv)
    rid = p.name.split("RouteScenario_")[1].split("_")[0]
    res = p.parent.parent / "results.json"
    if not res.exists():
        return None
    for r in json.loads(res.read_text())["_checkpoint"]["records"]:
        if r["route_id"].split("_")[1] == rid:
            return r
    return None


def _col(rows, key):
    if not rows or key not in rows[0]:
        return None
    return np.array([float(r[key]) if r[key] not in ("", "nan") else math.nan for r in rows])


def route_metrics(path: str | Path) -> dict:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    v, vt, th = _col(rows, "speed"), _col(rows, "v_target"), _col(rows, "throttle")
    moving = v > MOVING
    te = _col(rows, "track_err")
    te = np.abs(te[moving & np.isfinite(te)]) if te is not None else np.array([])
    com = comfort_summary(_col(rows, "t"), v, _col(rows, "yaw"))
    ctrl, total = _col(rows, "lat_controller_ms"), _col(rows, "lat_total_ms")
    rec = route_record(path)
    km = rec["meta"]["route_length"] * rec["scores"]["score_route"] / 100.0 / 1000.0 if rec else math.nan
    coll = sum(len(rec["infractions"].get(k, [])) for k in COLLISION_KEYS) if rec else 0
    if "safety_active" in rows[0]:
        act = np.array([int(r["safety_active"]) for r in rows], bool)
        events = override_events(act, [r["safety_reason"] for r in rows])
        merged = merged_override_count(act, _col(rows, "t"))
        ov_moving = float(np.sum(act & moving) / max(np.sum(moving), 1))
        lat_s = _col(rows, "lat_safety_ms")
    else:
        events, merged, ov_moving, lat_s = [], 0, 0.0, None
    return {
        "km": km, "collisions": coll, "override_events": events, "override_events_merged": merged,
        "override_moving_share": ov_moving,
        "_safety_ms": lat_s,
        "ticks": len(rows), "route_s": float(rows[-1]["route_s"]) if "route_s" in rows[0] else math.nan,
        "moving_fraction": com["moving_fraction"],
        "creep_ticks": creep_ticks(vt, v, th),
        "stop_overshoots": stop_overshoots([r["stops"] for r in rows], v) if "stops" in rows[0] else [],
        "track_err_p95": float(np.percentile(te, 95)) if len(te) else math.nan,
        **{k: com[k] for k in ("p95_abs_a_lat", "p95_abs_j_lon", "p95_abs_j_lat",
                               "p95_moving_abs_a_lat", "p95_moving_abs_j_lon", "p95_moving_abs_j_lat")},
        "_ctrl_ms": ctrl, "_total_ms": total,
    }


# ---- runs ----------------------------------------------------------------------------------------------------------
def tick_files(run: str, seeds: list[str], routes: set[str]) -> dict[tuple[str, str], str]:
    """(route id, seed) → tick CSV. Real runs: <run>/seed<k>/part*/ticks (retries in retry1/ are not used: the
    original attempt is the result, D-021); scratch runs without seed folders count as seed 0."""
    out: dict[tuple[str, str], str] = {}
    for s in seeds:
        files = glob.glob(f"{run}/seed{s}/part*/ticks/*.csv")
        if not files and s == "0":
            files = glob.glob(f"{run}/ticks/*.csv")
        for f in files:
            rid = Path(f).name.split("RouteScenario_")[1].split("_")[0]
            if not routes or rid in routes:
                out[(rid, s)] = f
    return out


def aggregate(ms: list[dict]) -> dict:
    def med(k):
        x = [m[k] for m in ms if not math.isnan(m[k])]
        return float(np.median(x)) if x else math.nan

    ov = [o for m in ms for o in m["stop_overshoots"]]
    km = float(np.nansum([m["km"] for m in ms]))
    events = [e for m in ms for e in m["override_events"]]
    reasons: dict[str, int] = {}
    for e in events:
        reasons[e] = reasons.get(e, 0) + 1
    saf = [m["_safety_ms"] for m in ms if m["_safety_ms"] is not None]
    saf = np.concatenate(saf) if saf else np.array([])
    ctrl = np.concatenate([m["_ctrl_ms"] for m in ms if m["_ctrl_ms"] is not None])
    tot = np.concatenate([m["_total_ms"] for m in ms if m["_total_ms"] is not None])
    return {
        "route_runs": len(ms), "km_driven": km,
        "collisions_per_km": float(sum(m["collisions"] for m in ms) / km) if km > 0 else math.nan,
        "override_events": len(events),
        "override_events_per_km": float(len(events) / km) if km > 0 else math.nan,
        "override_events_merged": int(sum(m["override_events_merged"] for m in ms)),
        "override_events_merged_per_km": float(sum(m["override_events_merged"] for m in ms) / km) if km > 0
        else math.nan,
        "override_moving_share": float(np.mean([m["override_moving_share"] for m in ms])),
        "override_reasons": json.dumps(dict(sorted(reasons.items()))),
        "safety_ms_p95": float(np.nanpercentile(saf, 95)) if len(saf) else math.nan,
        "creep_ticks": int(sum(m["creep_ticks"] for m in ms)),
        "stops": len(ov), "overshoot_mean": float(np.mean(ov)) if ov else math.nan,
        "overshoot_max": float(np.max(ov)) if ov else math.nan,
        **{f"median_{k}": med(k) for k in ("track_err_p95", "p95_moving_abs_a_lat", "p95_moving_abs_j_lon",
                                           "p95_moving_abs_j_lat", "p95_abs_a_lat", "p95_abs_j_lon", "p95_abs_j_lat",
                                           "moving_fraction")},
        "ctrl_ms_p50": float(np.percentile(ctrl, 50)), "ctrl_ms_p95": float(np.percentile(ctrl, 95)),
        "stack_ms_p50": float(np.percentile(tot, 50)), "stack_ms_p95": float(np.percentile(tot, 95)),
    }


def report(runs: list[str], seeds: list[str], routes: set[str]) -> tuple[str, dict]:
    files = [tick_files(r, seeds, routes) for r in runs]
    keys = sorted(set.intersection(*(set(f) for f in files)), key=lambda k: (int(k[0]), k[1]))
    per = [{k: route_metrics(f[k]) for k in keys} for f in files]
    names = [Path(r).name for r in runs]
    sl = " / ".join(names)
    lines = [f"Runs (A / B / …): {sl}; seeds {','.join(seeds)}; {len(keys)} paired route-runs", "",
             ("| route | seed | creep ticks | stop overshoot m (per stop) | track_err p95 m | a_lat p95 moving (whole) "
              "| j_lon p95 moving (whole) | j_lat p95 moving (whole) | route_s | km | collisions | override events (merged) |"),
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def j(fn):
        return " / ".join(fn(p) for p in per)

    def cell(k, key, fmt="{:.2f}"):
        return j(lambda p: fmt.format(p[k][key]))

    def comf(k, q):
        return j(lambda p: f"{p[k]['p95_moving_abs_' + q]:.2f} ({p[k]['p95_abs_' + q]:.2f})")

    def overs(k):
        return j(lambda p: ", ".join(f"{o:+.2f}" for o in p[k]["stop_overshoots"]) or "–")

    def events(k):
        return j(lambda p: f'{len(p[k]["override_events"])} ({p[k]["override_events_merged"]})')

    for k in keys:
        lines.append(f"| {k[0]} | {k[1]} | {cell(k, 'creep_ticks', '{}')} | {overs(k)} | {cell(k, 'track_err_p95')} | "
                     f"{comf(k, 'a_lat')} | {comf(k, 'j_lon')} | {comf(k, 'j_lat')} | {cell(k, 'route_s', '{:.0f}')} | "
                     f"{cell(k, 'km', '{:.3f}')} | {cell(k, 'collisions', '{}')} | "
                     f"{events(k)} |")
    agg = {n: aggregate(list(p.values())) for n, p in zip(names, per)}
    lines += ["", "| aggregate | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for key in next(iter(agg.values())):
        lines.append(f"| {key} | " + " | ".join(
            (f"{a[key]:.3f}" if isinstance(a[key], float) else str(a[key])) for a in agg.values()) + " |")
    lines += ["", ("km driven = route_length × RC / 100 (eval/analyze.py); override events count each new override "
                   "once (D-048); merged: events < 0.5 s after the previous one ended count as one; "
                   "override_moving_share = mean over route-runs of the share of moving ticks under "
                   "override.")]
    return "\n".join(lines), {"runs": runs, "seeds": seeds, "routes": sorted(routes), "aggregate": agg}


def _source(runs, argv) -> dict:
    def sha(p):
        m = Path(p) / "MANIFEST.sha256"
        return hashlib.sha256(m.read_bytes()).hexdigest() if m.exists() else None

    commit = subprocess.run(["git", "rev-parse", "HEAD"], check=False, capture_output=True, text=True).stdout.strip()
    return {"runs": [{"path": r, "manifest_sha256": sha(r)} for r in runs], "analysis_commit": commit,
            "command": "python eval/compare_control.py " + " ".join(argv)}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--routes", default="")
    ap.add_argument("--out", help="analysis folder (D-023): writes report.md, aggregate.json, SOURCE.json")
    a = ap.parse_args(argv)
    md, js = report(a.runs, a.seeds.split(","), set(filter(None, a.routes.split(","))))
    print(md)
    if a.out:
        out = Path(a.out)
        if out.exists():
            sys.exit(f"refusing to overwrite {out} (analysis outputs are versioned, D-023)")
        out.mkdir(parents=True)
        (out / "report.md").write_text(md + "\n")
        (out / "aggregate.json").write_text(json.dumps(js, indent=1))
        (out / "SOURCE.json").write_text(json.dumps(_source(a.runs, argv), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
