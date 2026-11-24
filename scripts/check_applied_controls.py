"""Runtime check (D-019): does the ego receive exactly the VehicleControl our agent sent?

For each route of a run: decompress the CARLA recorder log into a scratch dir, ask a running CARLA server for
show_recorder_file_info(show_all=True), parse the hero's per-frame "Vehicle animations" (steer/throttle/brake),
and compare with our tick CSV (what run_step returned). Finds the frame lag that best aligns the two sequences.

Usage (CARLA server on localhost:2000; reads the finalized run read-only, writes only to --scratch):
  python scripts/check_applied_controls.py <run_seed_dir> --scratch results/scratch/<dir> [--port 2000]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

CREATE = re.compile(r"Create (\d+): (\S+)")
ROLE = re.compile(r"role_name\s*=\s*(\S+)")
FRAME = re.compile(r"^Frame (\d+) at ([0-9.]+) seconds")
ANIM = re.compile(r"Id:\s*(\d+)\s+Steering:\s*(-?[0-9.eE+-]+)\s+Throttle:\s*(-?[0-9.eE+-]+)\s+Brake:?\s*(-?[0-9.eE+-]+)")


def parse_info(text: str) -> tuple[int | None, list[tuple[int, float, float, float, float]]]:
    hero, last_create, frame, t = None, None, None, None
    rows = []
    for line in text.splitlines():
        m = FRAME.match(line.strip())
        if m:
            frame, t = int(m.group(1)), float(m.group(2))
            continue
        m = CREATE.search(line)
        if m:
            last_create = (int(m.group(1)), m.group(2))
            continue
        m = ROLE.search(line)
        if m and last_create and m.group(1) == "hero" and last_create[1].startswith("vehicle."):
            hero = last_create[0]
            continue
        m = ANIM.search(line)
        if m:
            rows.append((int(m.group(1)), frame, t, float(m.group(2)), float(m.group(3)), float(m.group(4))))
    hero_rows = [(f, tt, st, th, br) for (aid, f, tt, st, th, br) in rows if aid == hero]
    return hero, hero_rows


def compare(sent: np.ndarray, got: np.ndarray, margin: int = 5) -> dict:
    """sent/got: (N,3) steer, throttle, brake. Best lag = most exact matches (|diff| < 1e-4 on all three).

    The recorder starts before the agent's first tick, so it has a lead-in of extra frames (measured: 11–12).
    Search lags from -margin to (len(got) - len(sent)) + margin, so the true offset is always inside.
    """
    best = None
    for lag in range(-margin, max(len(got) - len(sent), 0) + margin + 1):
        a = sent[max(0, -lag): len(sent) - max(0, lag)]
        b = got[max(0, lag): max(0, lag) + len(a)]
        n = min(len(a), len(b))
        if n < 20:
            continue
        a, b = a[:n], b[:n]
        match = np.all(np.abs(a - b) < 1e-4, axis=1)
        cand = {"lag": lag, "n": int(n), "exact_frac": float(match.mean()),
                "max_abs_diff": [float(x) for x in np.abs(a - b).max(axis=0)],
                "mismatch_idx": np.where(~match)[0].tolist()}
        if best is None or cand["exact_frac"] > best["exact_frac"]:
            best = cand
    return best or {"lag": None, "n": 0, "exact_frac": float("nan")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("seed_dir")
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--port", type=int, default=2000)
    args = ap.parse_args()
    import carla

    client = carla.Client("localhost", args.port)
    client.set_timeout(120)
    seed_dir, scratch = Path(args.seed_dir), Path(args.scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    out = {}
    for zst in sorted(seed_dir.rglob("recorder/*.log.zst")):  # seed dir or part<NN>/ (D-021)
        rid = zst.name.split("_")[1]
        log = scratch / zst.name[:-4]
        subprocess.run(["zstd", "-q", "-d", "-f", str(zst), "-o", str(log)], check=True)
        info = client.show_recorder_file_info(str(log.resolve()), True)
        hero, rows = parse_info(info)
        ticks = sorted((zst.parent.parent / "ticks").glob(f"RouteScenario_{rid}_rep0_*[0-9].csv"))
        if hero is None or not rows or not ticks:
            out[rid] = {"error": f"hero={hero} anim_rows={len(rows)} tick_files={len(ticks)}",
                        "info_head": info[:600]}
            continue
        with open(ticks[0]) as f:
            sent = np.array([[float(r["steer"]), float(r["throttle"]), float(r["brake"])] for r in csv.DictReader(f)])
        got = np.array([[st, th, br] for (_, _, st, th, br) in rows])
        np.savez_compressed(scratch / f"{rid}_controls.npz", sent=sent, got=got)  # re-analysable without CARLA
        out[rid] = {"hero": hero, "n_sent": len(sent), "n_recorded": len(got), **compare(sent, got)}
        out[rid]["n_mismatch"] = len(out[rid].get("mismatch_idx", []))
        out[rid]["mismatch_idx"] = out[rid].get("mismatch_idx", [])[:50]
        log.unlink()  # decompressed copy in scratch only
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
