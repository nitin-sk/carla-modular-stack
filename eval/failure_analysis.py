"""B4 vs B3: paired ΔDS, safety and override rates, town slices, and a cause label for every B4 infraction and stall
(Phase 4 step 10, D-055).

  python -m eval.failure_analysis --b3 results/b3_dev --b4 results/b4_dev --seeds 0,1,2 --out results/analysis/b4_dev

Cause labels come from B4's logging-only oracle columns (D-053) in the 3 s before the event, so they are heuristic and
limited to what was logged: the in-lane lead (learned vs oracle), the overriding object's oracle match, the light
(true vs used), the planner's stop targets, fallback and rejects. Objects off our lane (side and crossing impacts) are
not compared object by object; such events get "unattributed (off-lane)" unless another rule fires. Order:
  1. same as B3        B3 has the same infraction type (or a stall) on the same route and seed
  2. light error       red-light infraction with a tick where the light was red/yellow and the logic said go
     light timing      red-light infraction where the light was green (or unassociated) at every logged tick
  3. missed object     the oracle has an in-lane lead within 25 m and the learned stack has none, or one > 3 m farther
  4. braking lead not seen  the oracle lead brakes (< -3.5 m/s² over 0.25 s) and the learned lead speed is > 2 m/s higher
  5. wrong velocity    learned lead speed differs from the oracle's by > 2 m/s (no braking)
  6. false/oversized object  stall: learned lead/blocker without an oracle lead within 3 m of it
  7. planner limit/deadlock  stall dominated by the planner's emergency fallback with collision rejects
  8. unattributed (off-lane) / other
Stall = longest standstill >= 30 s that doesn't end the route, or a "vehicle blocked" infraction.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from eval.analyze import apply_retries, load_records
from eval.compare_control import route_metrics, tick_files
from eval.paired_bootstrap import paired_bootstrap

KEYS = {"collisions_vehicle": "collision vehicle", "collisions_pedestrian": "collision pedestrian",
        "collisions_layout": "collision layout", "red_light": "red light", "stop_infraction": "stop sign",
        "vehicle_blocked": "blocked"}
WIN_S, STALL_S = 3.0, 30.0


def records(run: str, seed: str) -> dict:
    sd = str(Path(run) / f"seed{seed}")
    recs, _ = apply_retries(load_records([sd]), [sd])
    return recs


def _rows(f):
    with open(f) as fh:
        return list(csv.DictReader(fh))


def _fl(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def _loc(msg: str):
    try:
        part = msg.split("(x=")[1]
        return float(part.split(",")[0]), float(part.split("y=")[1].split(",")[0])
    except (IndexError, ValueError):
        return None


def event_tick(rows, xy) -> int:
    """The tick whose ego position is closest to the infraction's location."""
    if xy is None:
        return len(rows) - 1
    d = [(float(r["x"]) - xy[0]) ** 2 + (float(r["y"]) - xy[1]) ** 2 for r in rows]
    return int(np.argmin(d))


def stall_of(rows):
    v, t = np.array([_fl(r["speed"]) for r in rows]), np.array([_fl(r["t"]) for r in rows])
    best, k = (0.0, 0, 0), 0
    while k < len(v):
        if v[k] < 0.1:
            j = k
            while j + 1 < len(v) and v[j + 1] < 0.1:
                j += 1
            if t[j] - t[k] > best[0]:
                best = (t[j] - t[k], k, j)
            k = j + 1
        else:
            k += 1
    return best


def label(rows, i0, i1, kind, b3_kinds) -> str:
    if kind in b3_kinds:
        return "same as B3"
    win = rows[max(i0, 0):i1 + 1]
    if kind == "red light":
        if any(r["light_true"] in ("red", "yellow") and r["light_state"] == "go" for r in win):
            return "light error"
        return "light timing"
    lg, og = np.array([_fl(r["lead_gap_m"]) for r in win]), np.array([_fl(r["oracle_lead_gap_m"]) for r in win])
    ls, os_ = np.array([_fl(r["lead_speed"]) for r in win]), np.array([_fl(r["oracle_lead_speed"]) for r in win])
    t = np.array([_fl(r["t"]) for r in win])
    if kind != "stall":
        has_o = np.isfinite(og) & (og < 25)
        miss = has_o & (~np.isfinite(lg) | (lg > og + 3))
        if has_o.sum() and miss.sum() >= 0.5 * has_o.sum():
            return "missed object"
        both = np.isfinite(ls) & np.isfinite(os_)
        acc = [(os_[k] - os_[k - 5]) / (t[k] - t[k - 5]) for k in range(5, len(win)) if both[k] and both[k - 5]
               and t[k] > t[k - 5]]
        if acc and min(acc) < -3.5 and np.any(both & (ls - os_ > 2.0)):
            return "braking lead not seen"
        if both.sum() and np.median(np.abs(ls[both] - os_[both])) > 2.0:
            return "wrong velocity"
        return "unattributed (off-lane)"
    false_obj = np.isfinite(lg) & (~np.isfinite(og) | (og > lg + 3))
    if len(win) and false_obj.mean() > 0.5:
        return "false/oversized object"
    fb = np.mean([r["fallback"] == "1" for r in win]) if win else 0
    rej = np.mean(['"collision"' in r["rejects"] for r in win]) if win else 0
    if fb > 0.5 and rej > 0.5:
        return "planner limit/deadlock"
    if np.mean([r.get("safety_active") == "1" for r in win]) > 0.5:
        return "override hold"
    return "other"


def events(rec, rows):
    """(kind, i0, i1) for each infraction and the stall, if any."""
    out = []
    for k, name in KEYS.items():
        for msg in rec["infractions"].get(k, []):
            i = event_tick(rows, _loc(msg))
            out.append((name, i - int(WIN_S / 0.05), i))
    dur, a, b = stall_of(rows)
    ends_route = float(rows[-1]["route_s"]) >= float(rows[-1]["route_len"]) - 5 and b == len(rows) - 1
    if (dur >= STALL_S and not ends_route) and not any(e[0] == "blocked" for e in out):
        out.append(("stall", a, b))
    return [("stall" if n == "blocked" else n, i0, i1) for n, i0, i1 in out]


def kinds_b3(rec, rows) -> set:
    return {n for n, _, _ in events(rec, rows)} if rec is not None and rows else set()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b3", required=True)
    ap.add_argument("--b4", required=True)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seeds = a.seeds.split(",")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R3 = {s: records(a.b3, s) for s in seeds}
    R4 = {s: records(a.b4, s) for s in seeds}
    T3, T4 = tick_files(a.b3, seeds, set()), tick_files(a.b4, seeds, set())
    town = {rid: r["town_name"] for s in seeds for rid, r in R4[s].items()}
    # ---- paired ΔDS (per-route mean over seeds, bootstrap over routes), overall and by town ----
    ds = {}
    for name, keep in (("all", lambda r: True), ("Town12", lambda r: town.get(r) == "Town12"),
                       ("Town13 (unseen)", lambda r: town.get(r) == "Town13"),
                       ("other towns", lambda r: town.get(r) not in ("Town12", "Town13"))):
        a3 = {r: np.mean([R3[s][r]["scores"]["score_composed"] for s in seeds if r in R3[s]])
              for r in R4[seeds[0]] if keep(r) and all(r in R3[s] and r in R4[s] for s in seeds)}
        a4 = {r: np.mean([R4[s][r]["scores"]["score_composed"] for s in seeds]) for r in a3}
        if a3:
            ds[name] = {"B3_DS": round(float(np.mean(list(a3.values()))), 2),
                        "B4_DS": round(float(np.mean(list(a4.values()))), 2), **paired_bootstrap(a3, a4)}
    # ---- per-seed DS, rates ----
    per_seed = {s: {"B3": round(float(np.mean([r["scores"]["score_composed"] for r in R3[s].values()])), 2),
                    "B4": round(float(np.mean([r["scores"]["score_composed"] for r in R4[s].values()])), 2)}
                for s in seeds}
    rates = {}
    for name, T, R in (("B3", T3, R3), ("B4", T4, R4)):
        km = coll = red = ov = ovm = 0.0
        by_town = defaultdict(lambda: [0.0, 0, 0])
        reasons = Counter()
        for (rid, s), f in T.items():
            if rid not in R[s]:
                continue
            m = route_metrics(f)
            rec = R[s][rid]
            n_red = len(rec["infractions"]["red_light"])
            km += m["km"]
            coll += m["collisions"]
            red += n_red
            ov += len(m["override_events"])
            ovm += m["override_events_merged"]
            reasons.update(m["override_events"])
            bt = by_town[town.get(rid, "?")]
            bt[0] += m["km"]
            bt[1] += m["collisions"]
            bt[2] += n_red
        rates[name] = {"km": round(km, 2), "collisions": int(coll), "collisions_per_km": round(coll / km, 3),
                       "red_lights": int(red), "red_per_km": round(red / km, 3), "overrides_raw_per_km":
                       round(ov / km, 1), "overrides_merged_per_km": round(ovm / km, 1),
                       "override_reasons": dict(reasons.most_common()),
                       "by_town": {k: {"km": round(v[0], 2), "collisions_per_km": round(v[1] / max(v[0], 1e-9), 3),
                                       "red_lights": v[2]} for k, v in sorted(by_town.items())}}
    # ---- cause labels ----
    labels, table = [], Counter()
    for (rid, s), f in sorted(T4.items()):
        rec = R4[s].get(rid)
        if rec is None:
            continue
        rows = _rows(f)
        if not rows or "light_true" not in rows[0]:
            continue
        r3 = R3[s].get(rid)
        f3 = T3.get((rid, s))
        b3k = kinds_b3(r3, _rows(f3) if f3 else [])
        for kind, i0, i1 in events(rec, rows):
            lab = label(rows, i0, i1, kind, b3k)
            labels.append({"route": rid, "seed": s, "town": town.get(rid), "event": kind,
                           "t": round(_fl(rows[i1]["t"]), 1), "cause": lab})
            table[(kind, lab)] += 1
    kinds = sorted({k for k, _ in table})
    causes = sorted({c for _, c in table})
    md = ["## Paired ΔDS B4 − B3 (per-route mean over seeds; bootstrap 95 % CI over routes)", "",
          "| slice | routes | B3 DS | B4 DS | ΔDS [95 % CI] | better / worse / equal |", "|---|---|---|---|---|---|"]
    for k, v in ds.items():
        md.append(f"| {k} | {v['n_routes']} | {v['B3_DS']} | {v['B4_DS']} | {v['mean_delta']:+.2f} "
                  f"[{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}] | {v['n_better']} / {v['n_worse']} / {v['n_equal']} |")
    md += ["", "per-seed mean DS: " + json.dumps(per_seed), "", "| | B3 | B4 |", "|---|---|---|"]
    for k in ("km", "collisions", "collisions_per_km", "red_lights", "red_per_km", "overrides_raw_per_km",
              "overrides_merged_per_km"):
        md.append(f"| {k} | {rates['B3'][k]} | {rates['B4'][k]} |")
    md += ["", "override reasons B3: " + json.dumps(rates["B3"]["override_reasons"]),
           "override reasons B4: " + json.dumps(rates["B4"]["override_reasons"]),
           "by town B3: " + json.dumps(rates["B3"]["by_town"]), "by town B4: " + json.dumps(rates["B4"]["by_town"]),
           "", "## B4 infractions and stalls by cause", "", "| event | " + " | ".join(causes) + " | total |",
           "|---" * (len(causes) + 2) + "|"]
    for k in kinds:
        md.append(f"| {k} | " + " | ".join(str(table.get((k, c), 0)) for c in causes) +
                  f" | {sum(table.get((k, c), 0) for c in causes)} |")
    md.append("| total | " + " | ".join(str(sum(table.get((k, c), 0) for k in kinds)) for c in causes) +
              f" | {sum(table.values())} |")
    (out / "report.md").write_text("\n".join(md) + "\n")
    (out / "report.json").write_text(json.dumps({"delta_ds": ds, "per_seed": per_seed, "rates": rates,
                                                 "events": labels}, indent=1, default=str))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
