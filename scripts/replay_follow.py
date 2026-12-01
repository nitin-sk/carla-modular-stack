"""Replay one CARLA recorder log with the spectator following the hero (used by scripts/view_replay.sh).

The recorder stores every actor's creation with its blueprint attributes, so the hero is the vehicle whose
role_name is "hero". replay_file(..., follow_id) then makes the spectator camera chase that recorded id.
The finalized run is read-only: the .log.zst is decompressed into results/scratch/replay/ first.

  python scripts/replay_follow.py <run_dir> <route_id> [--speed 1.0] [--seed 0] [--port 2000]
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path


def hero_id(info: str) -> int:
    """Recorder info lists 'Create <id>: <blueprint> ...' followed by indented 'key = value' attribute lines."""
    cur = None
    for line in info.splitlines():
        m = re.match(r"\s*Create (\d+): (\S+)", line)
        if m:
            cur = int(m.group(1)) if m.group(2).startswith("vehicle.") else None
        elif cur is not None and re.match(r"\s*role_name = hero\s*$", line):
            return cur
    raise SystemExit("no actor with role_name = hero in the recorder log")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("route_id")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--seed", default="0")
    ap.add_argument("--port", type=int, default=2000)
    a = ap.parse_args()
    import carla

    zst = sorted(Path(a.run_dir, f"seed{a.seed}").glob(f"part*/recorder/RouteScenario_{a.route_id}_*.log.zst"))
    if not zst:
        sys.exit(f"no recorder log for route {a.route_id} in {a.run_dir}/seed{a.seed}")
    out = Path("results/scratch/replay")
    out.mkdir(parents=True, exist_ok=True)
    log = (out / f"{Path(a.run_dir).name}_seed{a.seed}_{zst[-1].name[:-4]}").resolve()
    subprocess.run(["zstd", "-q", "-d", "-f", str(zst[-1]), "-o", str(log)], check=True)

    client = carla.Client("localhost", a.port)
    client.set_timeout(120)
    info = client.show_recorder_file_info(str(log), False)
    hid = hero_id(info)
    m = re.search(r"(?:Duration|Total time recorded): ([\d.]+)", info)
    dur = float(m.group(1)) if m else 0.0
    print(f"route {a.route_id}: hero id {hid}, {dur:.0f} s recorded, speed x{a.speed}", flush=True)
    client.stop_replayer(False)  # drop actors left by an earlier replay (same map: no reload clears them)
    client.set_replayer_time_factor(a.speed)
    print(client.replay_file(str(log), 0.0, 0.0, hid).strip(), flush=True)  # start 0, duration 0 = whole log
    client.set_replayer_time_factor(a.speed)  # set before and after: replay_file can report/keep the old factor
    world = client.get_world()
    end = time.time() + dur / max(a.speed, 0.01) + 3.0
    while time.time() < end:  # proof that the spectator follows: its distance to the replayed hero
        time.sleep(min(5.0, max(end - time.time(), 0.0)))
        heroes = [v for v in world.get_actors().filter("vehicle.*") if v.attributes.get("role_name") == "hero"]
        if heroes:
            h = heroes[0].get_location()  # replayed actors report zero velocity, so print position instead
            d = world.get_spectator().get_location().distance(h)
            print(f"  spectator-hero distance {d:.1f} m, hero at ({h.x:.1f}, {h.y:.1f})", flush=True)
    client.stop_replayer(False)
    print("replay finished", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
