"""Chase-camera frames from a CARLA recorder log, offscreen (Phase 6 demo video).

Windowed CARLA crashed on some map loads on this laptop (SYSTEM_REPORT "Visible CARLA window"), so the demo renders
offscreen: replay the route's recorder log in synchronous mode, attach an RGB camera behind the replayed hero, and
save one JPEG per 0.05 s tick together with the hero's position. The positions let make_demo.py line the camera up
with the agent's BEV frames (which are indexed by agent tick, not replay time).

  python scripts/demo/render_camera.py <run_dir> <route_id> <out_dir> [--start 0] [--duration 40] [--port 2000]
"""

from __future__ import annotations

import argparse
import json
import queue
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from replay_follow import hero_id

DT = 0.05


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("route_id")
    ap.add_argument("out_dir")
    ap.add_argument("--seed", default="0")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=40.0)
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--res", default="960x540")
    a = ap.parse_args()
    import carla

    zst = sorted(Path(a.run_dir, f"seed{a.seed}").glob(f"part*/recorder/RouteScenario_{a.route_id}_*.log.zst"))
    if not zst:
        sys.exit(f"no recorder log for route {a.route_id}")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log = (out / zst[-1].name[:-4]).resolve()
    subprocess.run(["zstd", "-q", "-d", "-f", str(zst[-1]), "-o", str(log)], check=True)

    client = carla.Client("localhost", a.port)
    client.set_timeout(180)
    hid = hero_id(client.show_recorder_file_info(str(log), False))
    print(client.replay_file(str(log), a.start, a.duration, 0).strip(), flush=True)  # loads the log's map
    world = client.get_world()
    old = world.get_settings()
    cam, frames = None, []
    try:
        s = world.get_settings()
        s.synchronous_mode, s.fixed_delta_seconds = True, DT  # replay advances one recorded step per tick
        world.apply_settings(s)
        client.set_replayer_time_factor(1.0)
        hero = None
        for _ in range(100):
            world.tick()
            hero = next((v for v in world.get_actors().filter("vehicle.*")
                         if v.attributes.get("role_name") == "hero"), None)
            if hero is not None:
                break
        if hero is None:
            sys.exit(f"hero (recorded id {hid}) did not appear in the replay")
        w, h = a.res.split("x")
        bp = world.get_blueprint_library().find("sensor.camera.rgb")
        bp.set_attribute("image_size_x", w)
        bp.set_attribute("image_size_y", h)
        bp.set_attribute("fov", "90")
        q: queue.Queue = queue.Queue()
        cam = world.spawn_actor(bp, carla.Transform(carla.Location(x=-7.0, z=3.2), carla.Rotation(pitch=-14.0)),
                                attach_to=hero)
        cam.listen(q.put)
        n = int(a.duration / DT)
        for i in range(n):
            fid = world.tick()
            img = q.get(timeout=30)
            while img.frame < fid:
                img = q.get(timeout=30)
            loc = hero.get_location()
            img.save_to_disk(str(out / f"{i:05d}.jpg"))
            frames.append({"i": i, "t": a.start + i * DT, "x": loc.x, "y": loc.y})
            if i % 200 == 0:
                print(f"  frame {i}/{n} hero ({loc.x:.1f}, {loc.y:.1f})", flush=True)
    finally:
        if cam is not None:
            cam.stop()
            cam.destroy()
        world.apply_settings(old)
        client.stop_replayer(False)
        log.unlink(missing_ok=True)
    (out / "frames.json").write_text(json.dumps(frames))
    print(f"wrote {len(frames)} frames to {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
