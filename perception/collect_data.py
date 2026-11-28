"""Data collector for B4's learned perception (Phase 4 step 1, D-051).

Runs inside the ModularAgent when its config has a `collect:` block (opt-in; without it the agent's sensors and
behaviour are exactly B3's, tested). Every `every_ticks` ticks it saves one frame:
  - LiDAR: the last two half sweeps merged in the current ego frame. The leaderboard fixes the LiDAR at 10 Hz
    rotation (agent_wrapper.py), so a 20 Hz tick holds only half a sweep (~30 k points); the older half is moved
    with the known pose change (gt_ego_pose, privileged).
  - the front narrow camera as JPEG (traffic-light classifier input),
  - labels: the oracle BEV grid (all 8 channels), the oracle objects in the ego frame with their LiDAR point
    counts (the training visibility filter; recall is evaluated against all objects), and the state of the light
    affecting our lane (nearest stop line on our route ahead, from the HD map).

Frames: CARLA world (left-handed, +y right); ego = sensor axes (forward, right, up), rotation as bev/rasterize.py.
"""

from __future__ import annotations

import io
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

KINDS = {"vehicle": 0, "pedestrian": 1, "cyclist": 2, "static": 3}
OBJ_DTYPE = [("id", "i4"), ("kind", "i1"), ("f", "f4"), ("r", "f4"), ("yaw", "f4"), ("length", "f4"),
             ("width", "f4"), ("vf", "f4"), ("vr", "f4"), ("n_points", "i4")]
SPEEDOMETER = {"type": "sensor.speedometer", "reading_frequency": 20, "id": "SPEED"}


@dataclass
class CollectConfig:
    every_ticks: int = 10  # 2 Hz at 20 Hz ticks: fewer near-duplicate frames
    lidar_mount: tuple[float, float, float] = (0.0, 0.0, 2.5)  # roof centre [m] (x fwd, y right, z up)
    cam_mount: tuple[float, float, float] = (0.8, 0.0, 1.7)  # behind the windscreen
    cam_fov: int = 60  # narrow: traffic lights at 30-60 m need pixels
    cam_width: int = 960
    cam_height: int = 480
    jpeg_quality: int = 90
    light_range_m: float = 60.0  # light label: nearest stop line on our route within this distance
    out_subdir: str = "frames"


def sensor_specs(cfg: CollectConfig | None) -> list[dict]:
    """The agent's sensor list. None → B3's (speedometer only)."""
    if cfg is None:
        return [dict(SPEEDOMETER)]
    lx, ly, lz = cfg.lidar_mount
    cx, cy, cz = cfg.cam_mount
    return [dict(SPEEDOMETER),
            {"type": "sensor.lidar.ray_cast", "x": lx, "y": ly, "z": lz, "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
             "id": "LIDAR"},
            {"type": "sensor.camera.rgb", "x": cx, "y": cy, "z": cz, "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
             "width": cfg.cam_width, "height": cfg.cam_height, "fov": cfg.cam_fov, "id": "CAM_NARROW"}]


# ---- geometry (pure) ------------------------------------------------------------------------------------------------
def _ego_to_world(f, r, pose):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return x + c * f - s * r, y + s * f + c * r


def _world_to_ego(wx, wy, pose):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = wx - x, wy - y
    return c * dx + s * dy, -s * dx + c * dy


def merge_half_sweeps(prev_pts, prev_pose, cur_pts, cur_pose, mount) -> np.ndarray:
    """(N, 4) [f, r, z, intensity] in the CURRENT ego frame (z relative to the ego origin, ground ≈ 0): the current
    half sweep plus the previous one moved by the pose change (2-D; roll/pitch ignored). prev first, then cur."""
    mx, my, mz = mount

    def to_ego(p):
        out = p.astype(np.float64).copy()
        out[:, 0] += mx
        out[:, 1] += my
        out[:, 2] += mz
        return out

    cur = to_ego(np.asarray(cur_pts))
    if prev_pts is None or prev_pose is None or len(prev_pts) == 0:
        return cur.astype(np.float32)
    prev = to_ego(np.asarray(prev_pts))
    wx, wy = _ego_to_world(prev[:, 0], prev[:, 1], prev_pose)
    prev[:, 0], prev[:, 1] = _world_to_ego(wx, wy, cur_pose)
    return np.concatenate([prev, cur]).astype(np.float32)


def points_in_boxes(pts: np.ndarray, boxes: np.ndarray, min_z: float = 0.2) -> np.ndarray:
    """LiDAR points (ego frame, z above the ego's ground) inside each oriented footprint (f, r, yaw, hl, hw).
    Points below min_z are ground hits, not the object."""
    pts = np.asarray(pts)
    out = np.zeros(len(boxes), np.int64)
    if len(pts) == 0:
        return out
    p = pts[pts[:, 2] > min_z]
    for i, (f, r, yaw, hl, hw) in enumerate(boxes):
        df, dr = p[:, 0] - f, p[:, 1] - r
        c, s = math.cos(yaw), math.sin(yaw)
        lf, lr = c * df + s * dr, -s * df + c * dr
        out[i] = int(np.count_nonzero((np.abs(lf) <= hl) & (np.abs(lr) <= hw)))
    return out


def light_for_route(stops, route_xy: np.ndarray, route_s: np.ndarray, ego_s: float, max_ahead: float = 60.0,
                    lat_tol: float = 1.75, max_heading: float = math.radians(45.0)) -> tuple[int | None, float]:
    """The light affecting our lane: nearest stop line (light_id, x, y, yaw) that lies on our route (within lat_tol
    of it, facing along it) between the ego and max_ahead. Returns (light_id, distance along the route) or
    (None, inf)."""
    best: tuple[int | None, float] = (None, math.inf)
    if not len(stops):
        return best
    for lid, x, y, yaw in stops:
        d2 = (route_xy[:, 0] - x) ** 2 + (route_xy[:, 1] - y) ** 2
        i = int(np.argmin(d2))
        if d2[i] > lat_tol ** 2:
            continue
        j0, j1 = max(i - 1, 0), min(i + 1, len(route_xy) - 1)
        tx, ty = route_xy[j1] - route_xy[j0]
        dh = abs((math.atan2(ty, tx) - yaw + math.pi) % (2 * math.pi) - math.pi)
        if dh > max_heading:
            continue
        ahead = float(route_s[i] - ego_s)
        if 0.0 <= ahead <= max_ahead and ahead < best[1]:
            best = (int(lid), ahead)
    return best


# ---- frame encoding -------------------------------------------------------------------------------------------------
def encode_frame(grid, objects, lidar, jpeg, light: dict, meta: dict) -> bytes:
    grid = np.asarray(grid) > 0.5
    buf = io.BytesIO()
    np.savez_compressed(buf, grid=np.packbits(grid, axis=None), grid_shape=np.array(grid.shape),
                        objects=np.asarray(objects, dtype=OBJ_DTYPE), lidar=np.asarray(lidar, np.float16),
                        jpeg=np.asarray(jpeg, np.uint8), light=np.array(json.dumps(light)),
                        meta=np.array(json.dumps(meta)))
    return buf.getvalue()


def decode_frame(blob: bytes) -> dict:
    z = np.load(io.BytesIO(blob))
    shape = tuple(z["grid_shape"])
    grid = np.unpackbits(z["grid"], count=int(np.prod(shape))).reshape(shape).astype(np.float32)
    return {"grid": grid, "objects": z["objects"], "lidar": z["lidar"].astype(np.float32), "jpeg": z["jpeg"],
            "light": json.loads(str(z["light"])), "meta": json.loads(str(z["meta"]))}


# ---- the CARLA side (inside the agent) ------------------------------------------------------------------------------
class Collector:
    """Reads only: sensors, the oracle BEV the agent already computed, and the world's traffic lights."""

    def __init__(self, cfg: CollectConfig, out_dir: Path, save_name: str):
        self.cfg = cfg
        self.dir = Path(out_dir) / cfg.out_subdir / save_name
        self.dir.mkdir(parents=True, exist_ok=True)
        self._prev: tuple[np.ndarray, tuple] | None = None
        self._stops: list[tuple] | None = None
        self._lights: dict = {}
        self._meta: dict = {}
        self.n_saved, self.bytes_saved, self.save_ms = 0, 0, []

    def _lazy_init(self) -> None:
        if self._stops is not None:
            return
        from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

        world = CarlaDataProvider.get_world()
        self._stops = []
        for tl in world.get_actors().filter("traffic.traffic_light"):
            self._lights[tl.id] = tl
            for w in tl.get_stop_waypoints():
                t = w.transform
                self._stops.append((tl.id, t.location.x, t.location.y, math.radians(t.rotation.yaw)))
        w = world.get_weather()
        self._meta = {"town": CarlaDataProvider.get_map().name.split("/")[-1],
                      "weather": {k: float(getattr(w, k)) for k in ("cloudiness", "precipitation", "fog_density",
                                                                     "sun_altitude_angle", "wetness")}}

    def step(self, tick: int, input_data: dict, ego, bev, route) -> None:
        import cv2

        from planning.route import project

        if "LIDAR" not in input_data:
            return
        pose = (ego.x, ego.y, ego.yaw)
        cur = np.asarray(input_data["LIDAR"][1])
        if tick % self.cfg.every_ticks == 0 and bev is not None and "CAM_NARROW" in input_data:
            t0 = time.perf_counter()
            self._lazy_init()
            prev = self._prev
            pts = merge_half_sweeps(prev[0] if prev else None, prev[1] if prev else None, cur, pose,
                                    self.cfg.lidar_mount)
            objs = np.zeros(len(bev.objects), dtype=OBJ_DTYPE)
            boxes = []
            for k, o in enumerate(bev.objects):
                f, r = _world_to_ego(o.x, o.y, pose)
                yaw = (o.yaw - ego.yaw + math.pi) % (2 * math.pi) - math.pi
                c, s = math.cos(ego.yaw), math.sin(ego.yaw)
                objs[k] = (o.id, KINDS.get(o.kind, 3), f, r, yaw, o.length, o.width,
                           c * o.vx + s * o.vy, -s * o.vx + c * o.vy, 0)
                boxes.append((f, r, yaw, o.length / 2, o.width / 2))
            if boxes:
                objs["n_points"] = points_in_boxes(pts, np.array(boxes))
            ego_s = project(route.xy, route.s, (ego.x, ego.y)).s
            lid, dist = light_for_route(self._stops, route.xy, route.s, ego_s, self.cfg.light_range_m)
            state = str(self._lights[lid].get_state()).split(".")[-1].lower() if lid is not None else "none"
            bgr = np.asarray(input_data["CAM_NARROW"][1])[:, :, :3]
            ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, self.cfg.jpeg_quality])
            blob = encode_frame(grid=bev.grid, objects=objs, lidar=pts, jpeg=jpg.ravel() if ok else np.zeros(0),
                                light={"id": lid, "state": state, "dist": dist},
                                meta={**self._meta, "tick": tick, "t": ego.t, "speed": ego.speed,
                                      "pose": list(pose)})
            (self.dir / f"{tick:06d}.npz").write_bytes(blob)
            self.n_saved += 1
            self.bytes_saved += len(blob)
            self.save_ms.append((time.perf_counter() - t0) * 1e3)
        self._prev = (cur, pose)
