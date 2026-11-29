"""Source B of the Phase 4 dataset (D-051): CARLA Traffic Manager autopilot drives the ego, for map and weather
variety and clean driving to dilute B0's crash-heavy frames.

Same sensors as sources A/C (the leaderboard's fixed LiDAR + the narrow front camera), the same labels (the oracle
BEV via CarlaDataProvider, exactly as inside the evaluator) and the same Collector, so frames are interchangeable.
The route is the Traffic Manager's own planned path for the ego (its next actions), extended along the lane; it
drives the route channel and the light association ("the light on our route").

Usage (CARLA already running on --port, see scripts/collect_autopilot.sh):
  python perception/collect_autopilot.py --town Town01 --kept 2100 --seed 0 --out data/collect/B
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import queue
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perception.collect_data import CollectConfig, Collector

# Bench2Drive's agent_wrapper.py fixes these for every agent; sources A/C got exactly them.
LIDAR_ATTRIBUTES = {"range": "85", "rotation_frequency": "10", "channels": "64", "upper_fov": "10",
                    "lower_fov": "-30", "points_per_second": "600000", "atmosphere_attenuation_rate": "0.004",
                    "dropoff_general_rate": "0.45", "dropoff_intensity_limit": "0.8", "dropoff_zero_intensity": "0.4"}
WEATHERS = ("ClearNoon", "CloudyNoon", "WetNoon", "WetCloudyNoon", "MidRainyNoon", "HardRainNoon", "SoftRainNoon",
            "ClearSunset", "CloudySunset", "WetSunset", "WetCloudySunset", "MidRainSunset", "HardRainSunset",
            "SoftRainSunset", "ClearNight", "CloudyNight", "WetNight", "WetCloudyNight", "SoftRainNight",
            "MidRainyNight", "HardRainNight")
EGO_BLUEPRINT = "vehicle.lincoln.mkz_2020"  # the leaderboard's ego model
DT = 0.05


# ---- pure helpers (tested) ------------------------------------------------------------------------------------------
def lidar_array(raw: bytes) -> np.ndarray:
    """(N, 4) float32 [x, y, z, intensity] in the sensor frame, as the leaderboard's sensor interface parses it."""
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 4).copy()


def bgra_array(raw: bytes, height: int, width: int) -> np.ndarray:
    return np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 4).copy()


def pseudo_route_xy(ego_xy, path_xy: np.ndarray, min_gap: float = 0.5) -> tuple[np.ndarray, float]:
    """The ego's position followed by its planned path, dropping points within min_gap of the previous kept one.
    Returns (xy, polyline length)."""
    out = [np.asarray(ego_xy, float)]
    for p in np.asarray(path_xy, float).reshape(-1, 2):
        if math.dist(p, out[-1]) >= min_gap:
            out.append(p)
    xy = np.array(out)
    return xy, float(np.sum(np.hypot(*np.diff(xy, axis=0).T))) if len(xy) > 1 else 0.0


def town_targets(total: int, towns: list[str], town12_share: float = 0.25) -> dict[str, int]:
    """Kept-frame target per town: Town12 (130 of the 220 evaluation routes) gets town12_share, the rest equally."""
    t12 = round(total * town12_share) if "Town12" in towns else 0
    others = [t for t in towns if t != "Town12"]
    base, extra = divmod(total - t12, len(others)) if others else (0, 0)
    out = {t: base + (1 if i < extra else 0) for i, t in enumerate(others)}
    if "Town12" in towns:
        out["Town12"] = t12 if others else total
    return out


def random_episode(rng: np.random.Generator) -> dict:
    return {"weather": str(rng.choice(WEATHERS)), "n_vehicles": int(rng.integers(20, 81)),
            "n_walkers": int(rng.integers(10, 61)), "walker_cross_share": float(rng.uniform(0.3, 0.6)),
            "speed_diff_pct": float(rng.uniform(-20.0, 10.0))}


def walker_heading(loc_xy, target_xy, arrive_m: float = 1.0) -> tuple[float, float, bool]:
    """Unit direction from a walker to its target, and whether it has arrived."""
    dx, dy = target_xy[0] - loc_xy[0], target_xy[1] - loc_xy[1]
    d = math.hypot(dx, dy)
    if d < 1e-6:
        return 0.0, 0.0, True
    return dx / d, dy / d, d < arrive_m


# ---- CARLA side (checked by the 1-town run, not unit tests) ---------------------------------------------------------
def _route_from_tm(tm, hero, cmap, min_len: float = 80.0):
    from planning.route import build_route

    tf = hero.get_transform()
    pts = []
    try:
        pts = [(w.transform.location.x, w.transform.location.y) for _, w in tm.get_all_actions(hero)]
    except RuntimeError:
        pass
    xy, length = pseudo_route_xy((tf.location.x, tf.location.y), np.array(pts) if pts else np.zeros((0, 2)))
    wp = cmap.get_waypoint(carla_location(xy[-1]))
    while length < min_len and wp is not None:  # extend along the lane (first branch) beyond the TM's buffer
        nxt = wp.next(2.0)
        if not nxt:
            break
        wp = nxt[0]
        p = np.array([wp.transform.location.x, wp.transform.location.y])
        length += math.dist(p, xy[-1])
        xy = np.vstack([xy, p])
    return build_route(xy, step=1.0) if len(xy) >= 2 else None


class SidewalkWalkers:
    """Walk along sidewalk lanes (waypoints 4 m apart, random branch at forks); at each waypoint, with probability
    cross_share, walk straight across the road to the opposite sidewalk instead."""

    def __init__(self, world, rng, cross_share: float):
        import carla

        self.carla, self.world, self.cmap, self.rng, self.cross = carla, world, world.get_map(), rng, cross_share
        self.walkers: list = []
        self._wp: dict = {}
        self._target: dict = {}
        self._speed: dict = {}

    def _sidewalk(self, loc):
        wp = self.cmap.get_waypoint(loc, project_to_road=True, lane_type=self.carla.LaneType.Sidewalk)
        return wp if wp is not None and wp.transform.location.distance(loc) < 3.0 else None

    def _opposite(self, wp):
        """The sidewalk on the other side of the road: step across lanes until a sidewalk other than ours."""
        for step in ("get_left_lane", "get_right_lane"):
            w = wp
            for _ in range(10):
                w = getattr(w, step)()
                if w is None:
                    break
                if w.lane_type == self.carla.LaneType.Sidewalk and w.road_id == wp.road_id and w.lane_id != wp.lane_id:
                    return w
        return None

    def spawn(self, n: int) -> None:
        bps = self.world.get_blueprint_library().filter("walker.pedestrian.*")
        for _ in range(4 * n):
            if len(self.walkers) >= n:
                break
            loc = self.world.get_random_location_from_navigation()
            wp = self._sidewalk(loc) if loc is not None else None
            if wp is None:
                continue
            bp = bps[int(self.rng.integers(len(bps)))]
            if bp.has_attribute("is_invincible"):
                bp.set_attribute("is_invincible", "false")
            t = wp.transform
            w = self.world.try_spawn_actor(bp, self.carla.Transform(t.location + self.carla.Location(z=1.0), t.rotation))
            if w is None:
                continue
            self.walkers.append(w)
            self._wp[w.id] = wp
            self._target[w.id] = wp.transform.location
            self._speed[w.id] = float(self.rng.uniform(1.0, 1.8))

    def _next(self, wid):
        wp = self._wp[wid]
        if self.rng.random() < self.cross:
            o = self._opposite(wp)
            if o is not None:
                return o
        nxt = [w for w in wp.next(4.0) if w.lane_type == self.carla.LaneType.Sidewalk] or \
              [w for w in wp.previous(4.0) if w.lane_type == self.carla.LaneType.Sidewalk]
        return nxt[int(self.rng.integers(len(nxt)))] if nxt else wp

    def step(self, client) -> None:
        """Called before every world.tick(): one batched WalkerControl per walker."""
        cmds = []
        for w in self.walkers:
            loc = w.get_location()
            tgt = self._target[w.id]
            dx, dy, arrived = walker_heading((loc.x, loc.y), (tgt.x, tgt.y))
            if arrived:
                self._wp[w.id] = self._next(w.id)
                tgt = self._target[w.id] = self._wp[w.id].transform.location
                dx, dy, _ = walker_heading((loc.x, loc.y), (tgt.x, tgt.y))
            ctl = self.carla.WalkerControl(self.carla.Vector3D(dx, dy, 0.0), self._speed[w.id])
            cmds.append(self.carla.command.ApplyWalkerControl(w.id, ctl))
        if cmds:
            client.apply_batch(cmds)


def carla_location(xy):
    import carla

    return carla.Location(x=float(xy[0]), y=float(xy[1]), z=0.0)


def _spawn_traffic(client, world, tm, rng, ep, tm_port, hero_spawn):
    import carla

    bps = [b for b in world.get_blueprint_library().filter("vehicle.*") if int(b.get_attribute("number_of_wheels"))
           == 4]
    spawns = [s for s in world.get_map().get_spawn_points() if s.location.distance(hero_spawn.location) > 8.0]
    rng.shuffle(spawns)
    batch = []
    for s in spawns[:ep["n_vehicles"]]:
        bp = bps[int(rng.integers(len(bps)))]
        if bp.has_attribute("color"):
            bp.set_attribute("color", str(rng.choice(bp.get_attribute("color").recommended_values)))
        batch.append(carla.command.SpawnActor(bp, s).then(carla.command.SetAutopilot(carla.command.FutureActor,
                                                                                         True, tm_port)))
    vehicles = [r.actor_id for r in client.apply_batch_sync(batch, True) if not r.error]
    # Walkers are steered by SidewalkWalkers, NOT controller.ai.walker: AI-navigated walkers are invisible to the
    # (semantic) LiDAR and report zero velocity in CARLA 0.9.15 (D-051). Scenario walkers in sources A/C are
    # moved the same way (WalkerControl), and those are visible.
    drv = SidewalkWalkers(world, rng, ep["walker_cross_share"])
    drv.spawn(ep["n_walkers"])
    world.tick()
    return vehicles, drv.walkers, [], drv


def run(args) -> int:
    import carla
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

    from bev.oracle import OracleBEV, OracleBEVConfig
    from core.types import EgoState, SensorFrame

    client = carla.Client("localhost", args.port)
    client.set_timeout(180.0)
    world = client.load_world(args.town)
    orig = world.get_settings()
    s = world.get_settings()
    s.synchronous_mode, s.fixed_delta_seconds = True, DT
    world.apply_settings(s)
    tm = client.get_trafficmanager(args.tm_port)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(args.seed)
    CarlaDataProvider.set_client(client)
    CarlaDataProvider.set_world(world)
    CarlaDataProvider.set_traffic_manager_port(args.tm_port)
    cmap = world.get_map()
    rng = np.random.default_rng(args.seed)
    ccfg = CollectConfig()
    oracle = OracleBEV(OracleBEVConfig())
    kept, ep_i, t_start = 0.0, 0, time.time()
    actors: list = []
    try:
        while kept < args.kept:
            ep = random_episode(rng)
            world.set_weather(getattr(carla.WeatherParameters, ep["weather"]))
            spawns = cmap.get_spawn_points()
            hero = None
            for k in rng.permutation(len(spawns)):
                bp = world.get_blueprint_library().find(EGO_BLUEPRINT)
                bp.set_attribute("role_name", "hero")
                hero = world.try_spawn_actor(bp, spawns[int(k)])
                if hero is not None:
                    break
            CarlaDataProvider._carla_actor_pool = {hero.id: hero}  # the oracle finds the ego by role_name 'hero'
            world.tick()
            vehicles, walkers, controllers, walk_drv = _spawn_traffic(client, world, tm, rng, ep, args.tm_port,
                                                            hero.get_transform())
            hero.set_autopilot(True, args.tm_port)
            tm.vehicle_percentage_speed_difference(hero, ep["speed_diff_pct"])
            q_l, q_c = queue.Queue(), queue.Queue()
            lb = world.get_blueprint_library().find("sensor.lidar.ray_cast")
            for k, v in LIDAR_ATTRIBUTES.items():
                lb.set_attribute(k, v)
            lx, ly, lz = ccfg.lidar_mount
            lidar = world.spawn_actor(lb, carla.Transform(carla.Location(x=lx, y=ly, z=lz)), attach_to=hero)
            cb = world.get_blueprint_library().find("sensor.camera.rgb")
            for k, v in {"image_size_x": ccfg.cam_width, "image_size_y": ccfg.cam_height, "fov": ccfg.cam_fov}.items():
                cb.set_attribute(k, str(v))
            cx, cy, cz = ccfg.cam_mount
            cam = world.spawn_actor(cb, carla.Transform(carla.Location(x=cx, y=cy, z=cz)), attach_to=hero)
            lidar.listen(q_l.put)
            cam.listen(q_c.put)
            actors = [lidar, cam, *controllers]
            name = f"{args.town}_s{args.seed}_ep{ep_i:03d}"
            col = Collector(ccfg, Path(args.out), name)
            # light cross-check (Nitin): CARLA's own "light affecting the hero" next to our route-based label, per
            # saved tick; frames where they disagree are dropped at dataset build (perception/collect_data.py is
            # imported by the running A/C collection, so this is a sidecar file instead of a frame field)
            tl_lines: list[str] = []
            mesh_ids = {a.id for a in world.get_actors().filter("static.prop.mesh")}
            for _ in range(40):  # 2 s warm-up: traffic starts moving, sensors fill
                walk_drv.step(client)
                world.tick()
            for q in (q_l, q_c):
                while not q.empty():
                    q.get()
            n_ticks = int(args.episode_s / DT)
            for tick in range(n_ticks):
                walk_drv.step(client)
                frame = world.tick()
                ld, cd = q_l.get(timeout=10.0), q_c.get(timeout=10.0)
                while ld.frame < frame:
                    ld = q_l.get(timeout=10.0)
                while cd.frame < frame:
                    cd = q_c.get(timeout=10.0)
                tf, v = hero.get_transform(), hero.get_velocity()
                fwd = tf.get_forward_vector()
                lim = hero.get_speed_limit()
                ego = EgoState(x=tf.location.x, y=tf.location.y, yaw=math.radians(tf.rotation.yaw),
                               speed=v.x * fwd.x + v.y * fwd.y, t=tick * DT, frame=frame,
                               speed_limit=(lim / 3.6) if lim and lim > 0 else None)
                if tick % ccfg.every_ticks == 0:
                    route = _route_from_tm(tm, hero, cmap)
                    if route is not None:
                        oracle.set_route(route)
                        bev = oracle.get(SensorFrame({}, frame, ego.t), ego)
                        # no leaderboard parked cars in source B, so every static.prop.mesh is map furniture (Town01
                        # cafe chairs, 1.04 x 0.11 m); the oracle files static.prop.mesh as vehicles (D-034) -> static
                        bev.objects = [dataclasses.replace(o, kind="static") if o.id in mesh_ids else o
                                       for o in bev.objects]
                        inp = {"LIDAR": (frame, lidar_array(ld.raw_data)),
                               "CAM_NARROW": (frame, bgra_array(cd.raw_data, ccfg.cam_height, ccfg.cam_width))}
                        n0 = col.n_saved
                        col.step(tick, inp, ego, bev, route)
                        if col.n_saved > n0:
                            kept += 1.0 if ego.speed >= 0.5 else 0.1  # the dataset keeps 10 % of standstill
                            tl = hero.get_traffic_light()
                            tl_lines.append(json.dumps({"tick": tick, "speed_limit": ego.speed_limit,  # for the plausibility filter
                                                     "hero_tl_id": tl.id if tl is not None else None,
                                                     "hero_tl_state": str(tl.get_state()).split(".")[-1].lower()
                                                     if tl is not None else "none"}) + "\n")
                    else:
                        col._prev = None
                else:
                    col._prev = (lidar_array(ld.raw_data), (ego.x, ego.y, ego.yaw))
                if kept >= args.kept:
                    break
            print(f"[collect_autopilot] {name}: {ep['weather']} veh {len(vehicles)} walk {len(walkers)} "
                  f"saved {col.n_saved} ({col.bytes_saved / 1e6:.0f} MB) kept-est {kept:.0f}/{args.kept} "
                  f"wall {time.time() - t_start:.0f} s", flush=True)
            (col.dir / "tl_check.jsonl").write_text("".join(tl_lines))
            lidar.stop()
            cam.stop()
            for c in controllers:
                c.stop()
            client.apply_batch_sync([carla.command.DestroyActor(a) for a in
                                     [lidar.id, cam.id, *[c.id for c in controllers], *[w.id for w in walkers],
                                      *vehicles, hero.id]], True)
            actors = []
            ep_i += 1
    finally:
        for a in actors:
            try:
                a.destroy()
            except RuntimeError:
                pass
        tm.set_synchronous_mode(False)
        world.apply_settings(orig)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--town", required=True)
    ap.add_argument("--kept", type=int, required=True, help="kept-frame target (moving + 10 % of standstill)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/collect/B")
    ap.add_argument("--episode-s", type=float, default=150.0)
    ap.add_argument("--port", type=int, default=30010)
    ap.add_argument("--tm-port", type=int, default=50010)
    return run(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
