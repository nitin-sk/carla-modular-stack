"""Offline replay: learned grid -> detections -> B4 tracker, on C's frame sequences (Phase 4 step 6, D-053).

Compares the tracked in-lane lead with the oracle's (truth) lead: velocity error, and the lead-acceleration
distribution in the safety layer's bins (−1 to −3.5, below −3.5, below −10 m/s²).

Caveat: C was saved at 2 Hz (every 10th tick), the stack runs at 20 Hz. So this replays at dt ≈ 0.5 s with a wider
association gate (6 m; a car at 10 m/s moves 5 m), and acceleration is a 0.5 s difference of speeds, not the safety
layer's 0.25 s slope at 20 Hz. It checks detection -> tracking -> velocity end to end; the 20 Hz lead_accel
comparison with B3 is repeated on step 7's smoke run.
  python -m perception.replay_tracker --bev results/phase4/<run> --out results/phase4/<eval>/replay.json
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from bev.rasterize import GridSpec
from perception.detect import detections_from_grid
from perception.model import PillarUNet
from planning.tracking import MultiObjectTracker, TrackerConfig

B4_TRACKER = {"motion": "ca", "init_velocity": "zero", "velocity_after_hits": 3, "no_reverse": True}
LANE_HALF_WIDTH, EGO_HALF_LENGTH = 1.75, 2.45
BINS = (("-1 to -3.5", -3.5, -1.0), ("below -3.5", -math.inf, -3.5), ("below -10", -math.inf, -10.0))


def _ego(wx, wy, pose):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = wx - x, wy - y
    return c * dx + s * dy, -s * dx + c * dy


def _ang180(d: float) -> float:
    """|angle| folded to [0, 90] degrees: a box's heading is ambiguous by 180°."""
    d = abs(math.degrees(d)) % 180.0
    return min(d, 180.0 - d)


def _lane_snapper(town: str):
    """Optional (D-053): a stationary vehicle's yaw snapped to the HD-map lane direction at its position, only when
    it lies in a driving lane (within half a lane width of the centre). Map from the OpenDRIVE file, no server."""
    import os

    import carla

    maps = Path(os.environ.get("CARLA_ROOT", str(Path.home() / "av/carla"))) / "CarlaUE4/Content/Carla/Maps"
    xodr = next(p for p in (maps / "OpenDrive" / f"{town}.xodr", maps / town / "OpenDrive" / f"{town}.xodr")
                if p.exists())  # large maps (Town12/13) keep theirs in their own folder
    cmap = carla.Map(town, xodr.read_text())

    def snap(track, _truth_yaw) -> float:
        wp = cmap.get_waypoint(carla.Location(x=track.x, y=track.y), project_to_road=False,
                               lane_type=carla.LaneType.Driving)
        if wp is None or wp.transform.location.distance(carla.Location(x=track.x, y=track.y)) > wp.lane_width / 2:
            return track.yaw
        return math.radians(wp.transform.rotation.yaw)

    return snap


def lead_of(items, pose):
    """Nearest object ahead within the lane (straight-lane approximation in the ego frame): (id, gap, speed along
    the ego heading). items: (id, world x, world y, world vx, world vy)."""
    best = None
    c, s = math.cos(pose[2]), math.sin(pose[2])
    for i, x, y, vx, vy in items:
        f, r = _ego(x, y, pose)
        if f > EGO_HALF_LENGTH and abs(r) < LANE_HALF_WIDTH and (best is None or f < best[1]):
            best = (i, f, c * vx + s * vy)
    return best


def accel_shares(acc: list[float]) -> dict:
    a = np.asarray(acc)
    return {"n": len(a), **{name: round(100 * float(np.mean((a >= lo) & (a < hi))), 2) if len(a) else None
                            for name, lo, hi in BINS}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bev", required=True)
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--out", required=True)
    ap.add_argument("--snap-town", default=None, help="snap stationary vehicles' yaw to the lane (e.g. Town13)")
    a = ap.parse_args()
    dev, spec = torch.device("cuda"), GridSpec()
    d = Path(a.cache) / "val"
    index = json.loads((d / "index.json").read_text())
    feats = np.load(d / "feats.npy", mmap_mode="r")
    objs = np.load(d / "objects.npy", allow_pickle=True)
    model = PillarUNet().to(dev).eval()
    model.load_state_dict(torch.load(Path(a.bev) / "best.pt", map_location=dev))
    episodes = defaultdict(list)
    for i, r in enumerate(index):
        episodes[str(Path(r["path"]).parent)].append(i)
    vel_err, yaw_err = defaultdict(list), defaultdict(list)
    snap = _lane_snapper(a.snap_town) if a.snap_town else None
    acc_true, acc_trk, lead_speed_err, lead_found = [], [], [], [0, 0]
    for rows in episodes.values():
        trk = MultiObjectTracker(TrackerConfig(**B4_TRACKER, gate_m=6.0))
        prev_true, prev_trk = None, None
        for i in rows:
            meta = json.loads(str(np.load(index[i]["path"])["meta"]))
            pose, t = tuple(meta["pose"]), meta["t"]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                prob = torch.sigmoid(model(torch.from_numpy(np.asarray(feats[i:i + 1], np.float32)).to(dev)).float())
            tracks = trk.update(detections_from_grid(prob[0].cpu().numpy(), pose, spec), t)
            c, s = math.cos(pose[2]), math.sin(pose[2])
            truth, truth_yaw = [], {}
            for o in objs[i]:
                if int(o["kind"]) != 0:
                    continue
                wx, wy = pose[0] + c * o["f"] - s * o["r"], pose[1] + s * o["f"] + c * o["r"]
                truth.append((int(o["id"]), wx, wy, c * o["vf"] - s * o["vr"], s * o["vf"] + c * o["vr"]))
                truth_yaw[int(o["id"])] = float(o["yaw"]) + pose[2]
            veh = [tr for tr in tracks if tr.kind == "vehicle"]
            for oid, wx, wy, vx, vy in truth:  # matched tracks (centre within 1.5 m)
                m = min(veh, key=lambda tr: math.hypot(tr.x - wx, tr.y - wy), default=None)
                if m is not None and math.hypot(m.x - wx, m.y - wy) < 1.5:
                    dist = math.hypot(*_ego(wx, wy, pose))
                    band = "0-20" if dist < 20 else "20-40" if dist < 40 else "40+"
                    vel_err[band].append(math.hypot(m.vx - vx, m.vy - vy))
                    ty = truth_yaw[oid]
                    moving = math.hypot(vx, vy) >= 0.5
                    yaw = snap(m, ty) if (snap is not None and not moving) else m.yaw
                    yaw_err["moving" if moving else "stationary"].append(_ang180(yaw - ty))
                    if moving and math.hypot(m.vx, m.vy) >= 0.5:  # B4's yaw for moving vehicles (attach_paths)
                        yaw_err["moving, velocity heading"].append(_ang180(math.atan2(m.vy, m.vx) - ty))
            lt = lead_of(truth, pose)
            lk = lead_of([(tr.id, tr.x, tr.y, tr.vx, tr.vy) for tr in veh], pose)
            if lt is not None:
                lead_found[1] += 1
                if lk is not None and abs(lk[1] - lt[1]) < 2.0:
                    lead_found[0] += 1
                    lead_speed_err.append(lk[2] - lt[2])
            for lead, prev, acc in ((lt, prev_true, acc_true), (lk, prev_trk, acc_trk)):
                if lead is not None and prev is not None and lead[0] == prev[0] and t > prev[3]:
                    acc.append((lead[2] - prev[2]) / (t - prev[3]))
            prev_true = (*lt, t) if lt is not None else None
            prev_trk = (*lk, t) if lk is not None else None
    e = np.asarray(lead_speed_err)
    report = {
        "frames": len(index), "episodes": len(episodes),
        "velocity_error_mps": {b: {"n": len(v), "p50": round(float(np.median(v)), 2),
                                   "p90": round(float(np.percentile(v, 90)), 2)} for b, v in sorted(vel_err.items())},
        "heading_error_deg_mod180": {k: {"n": len(v), "p50": round(float(np.median(v)), 1),
                                         "p90": round(float(np.percentile(v, 90)), 1),
                                         "pct_over_45": round(100 * float(np.mean(np.asarray(v) > 45)), 1)}
                                     for k, v in sorted(yaw_err.items())},
        "stationary_yaw_snapped_to_lane": bool(snap),
        "lead_found": {"tracked_matches_true_lead": lead_found[0], "frames_with_true_lead": lead_found[1]},
        "lead_speed_error_mps": {"p50_abs": round(float(np.median(np.abs(e))), 2) if len(e) else None,
                                 "p90_abs": round(float(np.percentile(np.abs(e), 90)), 2) if len(e) else None,
                                 "mean": round(float(e.mean()), 2) if len(e) else None},
        "lead_accel_pct_truth": accel_shares(acc_true), "lead_accel_pct_tracked": accel_shares(acc_trk),
        "note": "2 Hz replay (dt 0.5 s, gate 6 m); the 20 Hz comparison with B3 follows in step 7's smoke run"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
