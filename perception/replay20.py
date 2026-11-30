"""20 Hz tracker replay on dumped closed-loop grids (Phase 4 step 7, D-053; diagnostics, dev routes only).

Input: a scratch run made with LearnedBEVConfig.dump_dir and dump_every 1, which holds the learned probabilities,
the oracle objects and the ego pose of every tick. Detections + tracker variants are replayed offline and scored
against the oracle on the same ticks:
  stationary cars (truth < 0.1 m/s): share reported >= 0.5 m/s (that triggers lane-following prediction, D-032)
  moving cars (truth > 1 m/s): speed error
  in-lane lead: lead_accel shares, the safety layer's slope over 0.25 s (6 ticks), truth vs tracked
  box size: width / length error of matched vehicles
  python -m perception.replay20 results/scratch/b4diag20/dump
"""

from __future__ import annotations

import glob
import math
import re
import sys
from collections import defaultdict

import numpy as np

from bev.rasterize import GridSpec
from perception.detect import detections_from_grid
from planning.tracking import MultiObjectTracker, TrackerConfig

B4 = {"motion": "ca", "init_velocity": "zero", "velocity_after_hits": 3, "no_reverse": True}
BINS = (("-1 to -3.5", -3.5, -1.0), ("below -3.5", -math.inf, -3.5), ("below -10", -math.inf, -10.0))


def _ego(x, y, pose):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    dx, dy = x - pose[0], y - pose[1]
    return c * dx + s * dy, -s * dx + c * dy


def lead(items, pose):
    best = None
    c, s = math.cos(pose[2]), math.sin(pose[2])
    for i, x, y, vx, vy in items:
        f, r = _ego(x, y, pose)
        if f > 2.45 and abs(r) < 1.75 and (best is None or f < best[1]):
            best = (i, f, c * vx + s * vy)
    return best


def load(dump: str):
    eps = defaultdict(list)
    for f in sorted(glob.glob(f"{dump}/*.npz")):
        eps[re.search(r"RouteScenario_(\d+)", f).group(1)].append(f)
    return eps


def replay(eps, cfg: dict, detect_kw: dict | None = None) -> dict:
    spec = GridSpec()
    still, mov, dW, dL = [], [], [], []
    acc = {"truth": [], "tracked": []}
    for files in eps.values():
        trk = MultiObjectTracker(TrackerConfig(**cfg))
        hist = {"truth": [], "tracked": []}  # per tick: (lead id, speed, t)
        for f in files:
            z = np.load(f)
            pose, O = tuple(z["pose"][:3]), z["oracle_objs"]
            t = float(z["pose"][4])
            tracks = trk.update(detections_from_grid(z["prob"], pose, spec, **(detect_kw or {})), t)
            veh = [tr for tr in tracks if tr.kind == "vehicle"]
            truth = [(int(o[0]), o[1], o[2], o[3], o[4]) for o in O if int(o[8]) == 0]
            for o in O:
                if int(o[8]) != 0 or not veh:
                    continue
                m = min(veh, key=lambda tr: math.hypot(tr.x - o[1], tr.y - o[2]))
                if math.hypot(m.x - o[1], m.y - o[2]) > 1.5:
                    continue
                vt, vl = math.hypot(o[3], o[4]), math.hypot(m.vx, m.vy)
                if vt < 0.1:
                    still.append(vl)
                elif vt > 1.0:
                    mov.append(vl - vt)
                dW.append(m.width - o[6])
                dL.append(m.length - o[5])
            for name, items in (("truth", truth), ("tracked", [(tr.id, tr.x, tr.y, tr.vx, tr.vy) for tr in veh])):
                ld = lead(items, pose)
                h = hist[name]
                h.append((ld[0], ld[2], t) if ld else (None, math.nan, t))
                if len(h) >= 6 and ld and all(x[0] == ld[0] for x in h[-6:]):
                    acc[name].append((h[-1][1] - h[-6][1]) / (h[-1][2] - h[-6][2]))
    still, mov = np.array(still), np.array(mov)

    def sh(a):
        a = np.array(a)
        return {"n": len(a), **{k: round(100 * float(np.mean((a >= lo) & (a < hi))), 2) for k, lo, hi in BINS}}

    return {"still_n": len(still), "still_over_0.5_pct": round(100 * float(np.mean(still >= 0.5)), 1),
            "still_p90": round(float(np.percentile(still, 90)), 2),
            "moving_abs_err_p50_p90": np.percentile(np.abs(mov), [50, 90]).round(2).tolist(),
            "moving_bias": round(float(np.median(mov)), 2),
            "W_err_p50_p90": np.percentile(dW, [50, 90]).round(2).tolist(),
            "L_err_p50": round(float(np.median(dL)), 2),
            "lead_accel_truth": sh(acc["truth"]), "lead_accel_tracked": sh(acc["tracked"])}


def main() -> int:
    eps = load(sys.argv[1])
    variants = {
        "B4 now (CA, sigma_z 0.15)": B4,
        "CA, sigma_z 0.3": {**B4, "sigma_z": 0.3},
        "CA, sigma_z 0.5": {**B4, "sigma_z": 0.5},
        "CV (sigma_a 3), zero init, 3 hits": {**B4, "motion": "cv"},
        "CV, sigma_z 0.3": {**B4, "motion": "cv", "sigma_z": 0.3},
    }
    for name, cfg in variants.items():
        print(name, replay(eps, cfg), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
