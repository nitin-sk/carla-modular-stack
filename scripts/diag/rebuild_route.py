"""Rebuild a Bench2Drive route's dense plan OFFLINE (no CARLA server) and scan it for kinks (D-036).

Mirrors leaderboard/utils/route_manipulation.interpolate_trajectory: GlobalRoutePlanner(map, 1.0).trace_route between
consecutive XML waypoints, on a carla.Map built from the town's .xodr. Then our build_route() (1 m resampling) and a
heading-change scan over 1 m chords, i.e. exactly what the lattice's curvature check sees for a d = 0 candidate.

Usage: python scripts/diag/rebuild_route.py 26023 [--s0 0 --s1 60] [--out results/scratch/route_26023.npz]
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

CARLA_ROOT = Path(os.environ.get("CARLA_ROOT", Path.home() / "av/carla"))
sys.path.insert(0, str(CARLA_ROOT / "PythonAPI/carla"))  # agents.navigation.global_route_planner
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
ROUTES = Path.home() / "av/Bench2Drive/leaderboard/data/bench2drive_0.0.4_val.xml"


def xodr_path(town: str) -> Path:
    hits = list((CARLA_ROOT / "CarlaUE4/Content").rglob(f"{town}.xodr"))
    if not hits:
        raise FileNotFoundError(town)
    return hits[0]


def dense_route(route_id: str):
    import carla
    from agents.navigation.global_route_planner import GlobalRoutePlanner

    r = next(x for x in ET.parse(ROUTES).getroot().iter("route") if x.get("id") == route_id)
    town = r.get("town")
    m = carla.Map(town, xodr_path(town).read_text())
    wps = [carla.Location(float(p.get("x")), float(p.get("y")), float(p.get("z"))) for p in r.find("waypoints")]
    grp = GlobalRoutePlanner(m, 1.0)
    trace = []
    for a, b in itertools.pairwise(wps):
        trace += grp.trace_route(a, b)
    xy = np.array([[w.transform.location.x, w.transform.location.y] for w, _ in trace])
    opt = [str(c).split(".")[-1] for _, c in trace]
    lane = [(w.road_id, w.section_id, w.lane_id) for w, _ in trace]
    return town, xy, opt, lane


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("route_id")
    ap.add_argument("--s0", type=float, default=0.0)
    ap.add_argument("--s1", type=float, default=80.0)
    ap.add_argument("--kappa", type=float, default=0.25)
    ap.add_argument("--out")
    a = ap.parse_args()
    from planning.route import build_route

    town, xy, opt, lane = dense_route(a.route_id)
    raw_s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    print(f"route {a.route_id} ({town}): {len(xy)} dense points, {raw_s[-1]:.0f} m")
    # raw consecutive steps: lateral jumps show up as steps far from 1 m or big heading changes
    step = np.diff(xy, axis=0)
    h = np.unwrap(np.arctan2(step[:, 1], step[:, 0]))
    for i in np.nonzero((raw_s[:-1] >= a.s0) & (raw_s[:-1] <= a.s1))[0]:
        dh = np.degrees(h[i] - h[i - 1]) if i else 0.0
        flag = " <<<" if abs(dh) > np.degrees(a.kappa) or abs(np.hypot(*step[i]) - 1) > 0.5 else ""
        if flag or opt[i] != opt[i - 1] or lane[i] != lane[i - 1]:
            print(f"  i={i:4d} s={raw_s[i]:6.1f} step={np.hypot(*step[i]):5.2f} m dheading={dh:7.1f} deg "
                  f"{opt[i]:<16} road/sec/lane={lane[i]} -> {lane[i + 1]}{flag}")
    route = build_route(xy, step=1.0)
    rxy = np.asarray(route.xy)
    seg = np.diff(rxy, axis=0)
    kap = np.abs(np.diff(np.unwrap(np.arctan2(seg[:, 1], seg[:, 0]))))  # per 1 m chord ≈ 1/m
    rs = np.asarray(route.s)
    bad = np.nonzero(kap > a.kappa)[0]
    print(f"resampled reference: chord curvature > {a.kappa} 1/m at s = {[round(float(rs[i + 1]), 1) for i in bad]}")
    if a.out:
        np.savez(a.out, xy=xy, opt=np.array(opt), lane=np.array(lane), rxy=rxy, rs=rs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
