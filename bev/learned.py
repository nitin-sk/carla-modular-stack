"""Learned BEV provider for B4 (Phase 4 step 7; D-051 revision, D-052, D-053). Privileged: hd_map (not oracle_bev).

Same 8-channel grid and object list as bev/oracle.py, so the planner and safety layer are untouched (B3 -> B4 is a
perception-only change):
  learned:   vehicles, pedestrians   LiDAR (last two half sweeps merged) -> pillars -> U-Net (ped_b)
             objects                 grid -> detections -> B4 tracker (CA, zero init, 3 hits, no_reverse)
                                     -> lane-following paths through the oracle's own lane_paths (D-032)
             tl_stop                 the route light chosen from the HD map (nearest stop line on our route within
                                     60 m, as the collector labelled it); its state from the narrow camera
                                     (crop model beyond 20 m, whole frame otherwise; D-052), through the
                                     asymmetric LightSmoother; on "stop" that light's stop lines are drawn
  from map:  drivable, lane_lines, same_direction, stop_sign (static map content), route (navigation input)

What it does NOT see (by design, D-051 revision): static props (cones, barriers, warning signs) were never a
training target; they reach B4 only if the net calls them vehicles. A failure-analysis category, not a fix here.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

from bev.channels import CHANNELS
from bev.map_layer import MapLayer, build_segments
from bev.oracle import ROUTE_WIDTH_M, _near, _sign_waypoints, _stop_quad
from bev.prediction import PredictionConfig, lane_paths
from bev.rasterize import GridSpec, draw_polylines, fill_convex, world_to_grid
from core.types import BEV, EgoState, Route, SensorFrame
from perception.collect_data import CollectConfig, light_for_route, merge_half_sweeps, sensor_specs
from perception.detect import attach_paths, detections_from_grid
from perception.eval_light_logic import light_inputs
from perception.light_logic import LightSmoother
from perception.model import LightNet, PillarUNet
from perception.pillars import pillar_features
from planning.route import project
from planning.tracking import MultiObjectTracker, TrackerConfig

# D-053 step 7: CV with sigma_z 0.5 replaced the CA model after the 20 Hz replay of smoke-1 grids (dev routes):
# CA gave 28 % of stationary cars >= 0.5 m/s and 17 % phantom hard braking of the lead; CV 1.9 % and 0.5 %.
B4_TRACKER = {"motion": "cv", "sigma_z": 0.5, "init_velocity": "zero", "velocity_after_hits": 3, "no_reverse": True}


@dataclass
class LearnedBEVConfig:
    bev_checkpoint: str = "results/phase4/ped_b/best.pt"
    light_checkpoint: str = "results/phase4/light_v1/best.pt"
    light_crop_checkpoint: str = "results/phase4/light_crop_v1/best.pt"
    threshold: float = 0.5  # fixed, as in the offline evaluation (nothing tuned closed-loop)
    crop_beyond_m: float = 20.0  # D-052 distance switch
    light_range_m: float = 60.0  # the collector's label range
    light_release_s: float = 0.5  # N = 2 at 2 Hz, chosen on the selection split by the pre-fixed rule (D-053)
    jpeg_roundtrip: bool = True  # the training images went through the collector's q90 JPEG
    tracker: dict = field(default_factory=lambda: dict(B4_TRACKER))
    lane_prediction: bool = True
    prediction_horizon_s: float = 5.5  # as OracleBEVConfig
    video: bool = False
    log_oracle: bool = True  # logging only: oracle BEV every tick, after control (IoU, ghost checks; D-053)
    dump_dir: str = ""  # diagnostics only (scratch runs): learned + oracle grids and objects every dump_every ticks
    dump_every: int = 10


class LearnedBEV:
    def __init__(self, cfg: LearnedBEVConfig | None = None, spec: GridSpec | None = None):
        self.cfg = cfg or LearnedBEVConfig()
        self.spec = spec or GridSpec()
        self._collect = CollectConfig()  # sensor rig and mounts the models were trained with
        self._pred_cfg = PredictionConfig()
        self.route: Route | None = None
        self._map_layer: MapLayer | None = None
        self._prev: tuple[np.ndarray, tuple] | None = None
        self._route_i = 0
        self.tracker = MultiObjectTracker(TrackerConfig(**self.cfg.tracker))
        self.smoother = LightSmoother(self.cfg.light_release_s)
        self.dev = torch.device("cuda")
        repo = Path(__file__).resolve().parent.parent

        def load(m, p):
            p = Path(p) if Path(p).is_absolute() else repo / p
            m.load_state_dict(torch.load(p, map_location=self.dev))
            return m.to(self.dev).eval()

        self.unet = load(PillarUNet(), self.cfg.bev_checkpoint)
        self.light = [load(LightNet(pretrained=False), self.cfg.light_checkpoint),
                      load(LightNet(pretrained=False), self.cfg.light_crop_checkpoint)]
        self.debug: dict = {}

    def sensor_specs(self) -> list[dict]:
        return sensor_specs(self._collect)

    def set_route(self, route: Route) -> None:
        self.route = route

    def _lazy_init(self) -> None:
        if self._map_layer is not None:
            return
        world, cmap = CarlaDataProvider.get_world(), CarlaDataProvider.get_map()
        self._cmap = cmap
        self._map_layer = MapLayer(build_segments(cmap), self.spec)
        self._stops, self._light_quads = [], {}
        for tl in world.get_actors().filter("traffic.traffic_light"):
            ws = tl.get_stop_waypoints()
            self._light_quads[tl.id] = [_stop_quad(w) for w in ws]
            for w in ws:  # as Collector._lazy_init: the label's light association
                t = w.transform
                self._stops.append((tl.id, t.location.x, t.location.y, math.radians(t.rotation.yaw)))
        self._sign_quads = [_stop_quad(w) for s in world.get_actors().filter("traffic.stop")
                            for w in _sign_waypoints(s, cmap)]

    def _classify(self, bgr: np.ndarray, dist: float) -> str:
        whole, crop = light_inputs(bgr, jpeg_roundtrip=self.cfg.jpeg_roundtrip)
        far = dist > self.cfg.crop_beyond_m
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            k = int(self.light[1 if far else 0]((crop if far else whole)[None].to(self.dev)).argmax(1).item())
        return ("stop", "go", "none")[k]

    def get(self, sensors: SensorFrame, ego: EgoState) -> BEV:
        self._lazy_init()
        sp, d = self.spec, sensors.data
        t0 = time.perf_counter()
        grid = np.zeros((len(CHANNELS), sp.height, sp.width), np.float32)
        ex, ey, eyaw = ego.x, ego.y, ego.yaw
        pose = (ex, ey, eyaw)
        grid[0], grid[1], grid[7] = self._map_layer.render(ex, ey, eyaw)
        r2 = (sp.radius_m + 5.0) ** 2
        if self.route is not None:
            near = np.hypot(*(self.route.xy - (ex, ey)).T) < sp.radius_m + 2.0
            if near.any():
                i0, i1 = np.nonzero(near)[0][[0, -1]]
                draw_polylines(grid[2], [world_to_grid(self.route.xy[i0:i1 + 1], ex, ey, eyaw, sp)],
                               width_cells=ROUTE_WIDTH_M / sp.res)
        fill_convex(grid[6], [world_to_grid(q, ex, ey, eyaw, sp) for q in self._sign_quads if _near(q, ex, ey, r2)])
        t_map = time.perf_counter()

        # ---- objects: LiDAR -> pillars -> U-Net -> detections -> tracker ----
        objects, n_det = [], 0
        if "LIDAR" in d:
            cur = np.asarray(d["LIDAR"][1])
            pts = merge_half_sweeps(self._prev[0] if self._prev else None, self._prev[1] if self._prev else None,
                                    cur, pose, self._collect.lidar_mount)
            self._prev = (cur, pose)
            feats = torch.from_numpy(pillar_features(pts, sp))[None].to(self.dev)
            t_pil = time.perf_counter()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                prob = torch.sigmoid(self.unet(feats).float())[0].cpu().numpy()
            t_net = time.perf_counter()
            self.last_prob = prob
            grid[3] = (prob[0] > self.cfg.threshold).astype(np.float32)
            grid[4] = (prob[1] > self.cfg.threshold).astype(np.float32)
            dets = detections_from_grid(prob, pose, sp, self.cfg.threshold)
            n_det = len(dets)
            tracks = self.tracker.update(dets, ego.t)
            if self.cfg.lane_prediction:
                ez = CarlaDataProvider.get_hero_actor().get_location().z

                def fn(x, y, yaw, speed):
                    return lane_paths(self._cmap, x, y, ez, yaw, speed, self.cfg.prediction_horizon_s, self._pred_cfg)

                tracks = attach_paths(tracks, fn)
            objects = tracks
        else:
            t_pil = t_net = time.perf_counter()
        t_trk = time.perf_counter()

        # ---- traffic light: map picks the light, the camera reads it, the smoother decides ----
        lid, dist, pred = None, math.inf, "none"
        if self.route is not None:
            pr = project(self.route.xy, self.route.s, (ex, ey), start=max(self._route_i - 5, 0), window=400)
            self._route_i = pr.index
            lid, dist = light_for_route(self._stops, self.route.xy, self.route.s, pr.s, self.cfg.light_range_m)
        if lid is not None and "CAM_NARROW" in d:
            pred = self._classify(np.ascontiguousarray(np.asarray(d["CAM_NARROW"][1])[:, :, :3]), dist)
        state = self.smoother.step(lid, pred, ego.t)
        if state == "stop" and lid is not None:
            fill_convex(grid[5], [world_to_grid(q, ex, ey, eyaw, sp) for q in self._light_quads.get(lid, [])])
        t_end = time.perf_counter()
        self.debug = {"light_id": -1 if lid is None else lid, "light_dist": dist, "light_pred": pred,
                      "light_state": state, "n_det": n_det, "n_tracks": len(objects),
                      "lat_map_ms": (t_map - t0) * 1e3, "lat_pillars_ms": (t_pil - t_map) * 1e3,
                      "lat_unet_ms": (t_net - t_pil) * 1e3, "lat_track_ms": (t_trk - t_net) * 1e3,
                      "lat_light_ms": (t_end - t_trk) * 1e3}
        return BEV(grid=grid, resolution=sp.res, channels=CHANNELS, objects=objects)
