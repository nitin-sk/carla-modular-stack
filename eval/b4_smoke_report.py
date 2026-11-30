"""B4 smoke vs B3 smoke 3, per route (Phase 4 step 7, D-053).

  python eval/b4_smoke_report.py results/scratch/b3smoke3 results/scratch/b4smoke1 --out results/scratch/b4smoke1/report.md

Per route: DS, RC, status, collisions, red-light infractions, longest standstill (and what held it), override
events raw / merged by reason. Pooled: in-lane lead_accel shares (the safety layer's own estimate), latency.
B4 only: online IoU vs the oracle (sum of intersections / sum of unions), ghost overrides (the overriding object
has no oracle object within 2 m), and light ticks (true state vs the smoothed state the grid used).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from eval.compare_control import merged_override_count, override_events, route_record

BINS = (("-1 to -3.5", -3.5, -1.0), ("below -3.5", -math.inf, -3.5), ("below -10", -math.inf, -10.0))
STILL = 0.1  # m/s


def _rows(f):
    with open(f) as fh:
        return list(csv.DictReader(fh))


def _f(rows, k):
    return np.array([float(r[k]) if r.get(k) not in (None, "", "nan") else math.nan for r in rows])


def longest_still(rows) -> tuple[float, str]:
    """Longest standstill [s] and what dominated it: override / red light (planner stop at a tl line) / other."""
    v, t = _f(rows, "speed"), _f(rows, "t")
    best, why, k = 0.0, "", 0
    while k < len(v):
        if v[k] < STILL:
            j = k
            while j + 1 < len(v) and v[j + 1] < STILL:
                j += 1
            dur = t[j] - t[k]
            if dur > best:
                seg = rows[k:j + 1]
                ov = np.mean([int(r.get("safety_active", 0) or 0) for r in seg])
                st = [x for x in json.loads(seg[len(seg) // 2].get("stops") or "[]") if x[1] >= -3.0]
                best, why = dur, "override" if ov > 0.5 else min(st, key=lambda x: x[1])[0] if st else "other"
            k = j + 1
        else:
            k += 1
    return best, why


def route_table(run: str) -> dict:
    out = {}
    for f in sorted(glob.glob(str(Path(run) / "ticks" / "RouteScenario_*.csv"))):
        if f.endswith("_candidates.csv"):
            continue
        rid = re.search(r"RouteScenario_(\d+)", f).group(1)
        rows, rec = _rows(f), route_record(f)
        act = np.array([int(r["safety_active"]) for r in rows], bool)
        ev = override_events(act, [r["safety_reason"] for r in rows])
        still, why = longest_still(rows)
        info = {"DS": rec["scores"]["score_composed"], "RC": rec["scores"]["score_route"], "status": rec["status"],
                "coll": {k.split("_")[1]: len(rec["infractions"][k]) for k in
                         ("collisions_vehicle", "collisions_pedestrian", "collisions_layout") if rec["infractions"][k]},
                "red": len(rec["infractions"]["red_light"]), "stop_inf": len(rec["infractions"]["stop_infraction"]),
                "blocked": len(rec["infractions"]["vehicle_blocked"]),
                "km": rec["meta"]["route_length"] * rec["scores"]["score_route"] / 1e5,
                "still_s": round(still, 1), "still_why": why, "ov_raw": len(ev),
                "ov_merged": merged_override_count(act, _f(rows, "t")), "ov_by_reason": dict(Counter(ev)),
                "lead_accel": _f(rows, "lead_accel"), "lat_total": _f(rows, "lat_total_ms"),
                "lat_bev": _f(rows, "lat_bev_ms")}
        if "iou_veh_inter" in rows[0]:
            info["iou"] = {c: (_f(rows, f"iou_{c}_inter").sum(), _f(rows, f"iou_{c}_union").sum()) for c in ("veh", "ped")}
            starts = [i for i in range(len(rows)) if act[i] and (i == 0 or not act[i - 1])]
            info["ghost"] = [(rows[i]["safety_reason"], rows[i]["safety_obj_kind"], round(float(rows[i]["t"]), 1))
                             for i in starts if rows[i]["safety_obj_ghost"] == "1"]
            lt = [(r["light_true"], r["light_state"]) for r in rows if r["light_id"] != "-1"]
            info["light"] = Counter(lt)
            info["lat_parts"] = {k: _f(rows, k) for k in ("lat_map_ms", "lat_pillars_ms", "lat_unet_ms",
                                                          "lat_track_ms", "lat_light_ms", "lat_oracle_log_ms")}
        out[rid] = info
    return out


def shares(a):
    a = a[np.isfinite(a)]
    return len(a), {n: round(100 * float(np.mean((a >= lo) & (a < hi))), 2) if len(a) else None for n, lo, hi in BINS}


def pc(a, q):
    a = a[np.isfinite(a)]
    return round(float(np.percentile(a, q)), 1) if len(a) else math.nan


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("b3")
    ap.add_argument("b4")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    B3, B4 = route_table(a.b3), route_table(a.b4)
    rids = [r for r in B3 if r in B4]
    md = [("| route | B3 DS (RC) | B4 DS (RC) | B4 status | collisions B3 / B4 | red B3 / B4 | longest still B3 / B4 [s] |"
           " overrides raw/merged B3 → B4 | B4 by reason | IoU veh / ped |"), "|---" * 10 + "|"]
    for r in rids:
        x, y = B3[r], B4[r]
        iou = " / ".join(f"{i / max(u, 1):.2f}" for i, u in y["iou"].values()) if "iou" in y else ""
        md.append(f"| {r} | {x['DS']:.1f} ({x['RC']:.0f}) | {y['DS']:.1f} ({y['RC']:.0f}) | {y['status']} | "
                  f"{x['coll'] or 0} / {y['coll'] or 0} | {x['red']} / {y['red']} | "
                  f"{x['still_s']} {x['still_why']} / {y['still_s']} {y['still_why']} | "
                  f"{x['ov_raw']}/{x['ov_merged']} → {y['ov_raw']}/{y['ov_merged']} | {y['ov_by_reason'] or ''} | {iou} |")

    def tot(T, k):
        return sum(T[r][k] for r in rids)

    km3, km4 = tot(B3, "km"), tot(B4, "km")
    c3 = sum(sum(B3[r]["coll"].values()) for r in rids)
    c4 = sum(sum(B4[r]["coll"].values()) for r in rids)
    md += ["", (f"mean DS B3 {np.mean([B3[r]['DS'] for r in rids]):.2f}, B4 {np.mean([B4[r]['DS'] for r in rids]):.2f};"
           f" km B3 {km3:.2f}, B4 {km4:.2f}; collisions {c3} ({c3 / km3:.2f}/km) → {c4} ({c4 / km4:.2f}/km);"
           f" red lights {tot(B3, 'red')} → {tot(B4, 'red')}; overrides raw {tot(B3, 'ov_raw')} → {tot(B4, 'ov_raw')}"
           f" ({tot(B3, 'ov_raw') / km3:.1f} → {tot(B4, 'ov_raw') / km4:.1f}/km), merged {tot(B3, 'ov_merged')} →"
           f" {tot(B4, 'ov_merged')} ({tot(B3, 'ov_merged') / km3:.1f} → {tot(B4, 'ov_merged') / km4:.1f}/km)")]
    for name, T in (("B3", B3), ("B4", B4)):
        n, s = shares(np.concatenate([T[r]["lead_accel"] for r in rids]))
        md.append(f"in-lane lead_accel {name}: ticks with an estimate {n}, shares % {s}")
    for name, T in (("B3", B3), ("B4", B4)):
        lt, lb = np.concatenate([T[r]["lat_total"] for r in rids]), np.concatenate([T[r]["lat_bev"] for r in rids])
        md.append(f"latency {name}: stack p50 {pc(lt, 50)} / p95 {pc(lt, 95)} ms; bev p50 {pc(lb, 50)} / p95 {pc(lb, 95)} ms")
    parts = {k: np.concatenate([B4[r]["lat_parts"][k] for r in rids]) for k in B4[rids[0]]["lat_parts"]}
    md.append("B4 bev parts p50/p95 ms: " + ", ".join(f"{k[4:-3]} {pc(v, 50)}/{pc(v, 95)}" for k, v in parts.items()))
    iou = {c: (sum(B4[r]["iou"][c][0] for r in rids), sum(B4[r]["iou"][c][1] for r in rids)) for c in ("veh", "ped")}
    md.append("B4 online IoU vs oracle (all 8 routes): " + ", ".join(f"{c} {i / max(u, 1):.3f}" for c, (i, u) in iou.items()))
    md.append("B4 ghost overrides (reason, object kind, t): " + json.dumps({r: B4[r]["ghost"] for r in rids if B4[r]["ghost"]}))
    lc = sum((B4[r]["light"] for r in rids), Counter())
    md.append("B4 light ticks (true, used): " + json.dumps({f"{k[0]}->{k[1]}": v for k, v in sorted(lc.items())}))
    Path(a.out).write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
