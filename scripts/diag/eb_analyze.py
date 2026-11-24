"""Stage 2: what happened on each Emergency_Brake route-run of b0_dev (from recorder info dumps).

For every scenario actor (role_name = scenario) that moves > 1 m:
  start_t      first time it is > 0.3 m from its spawn position
  conflict pt  the point of the actor's path closest to the ego's path (distance = path_gap_m)
  t_ego/t_adv  when each was closest to that conflict point  -> gap = t_adv - t_ego
               (gap > 0: the actor reached the conflict point AFTER the ego had passed it)
  min_dist_m   minimum centre-to-centre ego-actor distance and the ego speed then
Collisions are taken from results.json (the official record).
Recorder locations are in centimetres; converted to metres here.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

FRAME = re.compile(r"^Frame (\d+) at ([0-9.eE+-]+) seconds")
CREATE = re.compile(r"^ Create (\d+): (\S+)")
ROLE = re.compile(r"role_name = (\S+)")
POS = re.compile(r"^  Id: (\d+) Location: \(([-0-9.eE+]+), ([-0-9.eE+]+), ([-0-9.eE+]+)\)")


def parse(text: str):
    roles, kinds, last = {}, {}, None
    traj: dict[int, list[tuple[float, float, float]]] = {}
    t = 0.0
    in_pos = False
    for line in text.splitlines():
        m = FRAME.match(line)
        if m:
            t = float(m.group(2)); in_pos = False
            continue
        m = CREATE.match(line)
        if m:
            last = int(m.group(1)); kinds[last] = m.group(2)
            continue
        m = ROLE.search(line)
        if m and last is not None and last not in roles:
            roles[last] = m.group(1)
            continue
        if line.startswith(" Positions:"):
            in_pos = True
            continue
        if in_pos:
            m = POS.match(line)
            if m:
                if float(m.group(4)) / 100 > -50:  # hidden spawn spot ~100 m below the map: not a real position
                    traj.setdefault(int(m.group(1)), []).append((t, float(m.group(2)) / 100, float(m.group(3)) / 100))
            elif not line.startswith("  "):
                in_pos = False
    return roles, kinds, {k: np.array(v) for k, v in traj.items()}


def analyse(info_zst: Path) -> dict:
    text = subprocess.run(["zstd", "-dc", str(info_zst)], capture_output=True, text=True).stdout
    roles, kinds, traj = parse(text)
    hero = next(k for k, r in roles.items() if r == "hero" and kinds[k].startswith("vehicle."))
    E = traj[hero]
    ev = np.r_[0, np.hypot(np.diff(E[:, 1]), np.diff(E[:, 2])) / np.maximum(np.diff(E[:, 0]), 1e-6)]
    out = {"hero_speed_max": round(float(ev.max()), 1), "ego_end_t": round(float(E[-1, 0]), 1),
           "ego_end_xy": [round(float(E[-1, 1]), 1), round(float(E[-1, 2]), 1)], "actors": []}
    for aid, r in roles.items():
        if r != "scenario" or aid not in traj:
            continue
        A = traj[aid]
        disp = np.hypot(A[:, 1] - A[0, 1], A[:, 2] - A[0, 2])
        info = {"id": aid, "kind": kinds[aid], "moved_m": round(float(disp.max()), 1), "first_seen_t": round(float(A[0, 0]), 2),
                "spawn_xy": [round(float(A[0, 1]), 1), round(float(A[0, 2]), 1)],
                "dist_ego_end_to_spawn_m": round(float(np.hypot(E[-1, 1] - A[0, 1], E[-1, 2] - A[0, 2])), 1)}
        # distance ego-actor on common timestamps
        common, ie, ia = np.intersect1d(E[:, 0], A[:, 0], return_indices=True)
        d = np.hypot(E[ie, 1] - A[ia, 1], E[ie, 2] - A[ia, 2])
        k = int(np.argmin(d))
        info.update(min_dist_m=round(float(d[k]), 2), t_min=round(float(common[k]), 2),
                    ego_speed_at_min=round(float(ev[ie[k]]), 1))
        if disp.max() > 1.0:
            info["start_t"] = round(float(A[np.argmax(disp > 0.3), 0]), 2)
            # conflict point: closest pair of points between the two paths (subsampled)
            Es, As = E[::2], A[::2]
            D = np.hypot(Es[:, None, 1] - As[None, :, 1], Es[:, None, 2] - As[None, :, 2])
            i, j = np.unravel_index(np.argmin(D), D.shape)
            info.update(path_gap_m=round(float(D[i, j]), 2), t_ego_at_conflict=round(float(Es[i, 0]), 2),
                        t_adv_at_conflict=round(float(As[j, 0]), 2),
                        gap_s=round(float(As[j, 0] - Es[i, 0]), 2))
        out["actors"].append(info)
    return out


def main() -> None:
    d = Path(sys.argv[1])
    res = {}
    for f in sorted(d.glob("seed*_RouteScenario_*.info.txt.zst")):
        seed, rid = f.name.split("_")[0], f.name.split("_")[2]
        res[f"{seed}/{rid}"] = analyse(f)
        print(seed, rid, json.dumps(res[f"{seed}/{rid}"]), flush=True)
    (d / "eb_analysis.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
