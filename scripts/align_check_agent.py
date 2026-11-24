"""Diagnostic leaderboard agent: do ego, actors, route and traffic signals share ONE world frame?

Why: the oracle BEV (Phase 2) rasterises the ego, other actors' bounding boxes, the route and
traffic-light/stop state into one grid. On CARLA large maps (Town12/13) we already found one API
(physics-control wheel positions) reporting in a frame shifted by (3000, 1000) m when the leaderboard
spawns the hero (D-011). This agent checks every API the BEV will use, inside the real evaluator
(a plain spawn without role_name="hero" did NOT reproduce the shift), while standing still.

Run:  eval/run_b2d.sh --routes leaderboard/data/bench2drive_0.0.4_val.xml --subset 16390 \
          --agent scripts/align_check_agent.py --config none --out results/scratch/align_town12
Output: <out>/align_check_<route>.json + a PASS/FAIL table in the evaluator log.

Thresholds are deliberately loose (metres, not centimetres): they target frame offsets of hundreds
to thousands of metres. Full distributions are saved so finer issues can be inspected by eye.
"""

from __future__ import annotations

import json
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import carla
import numpy as np
from leaderboard.autoagents.autonomous_agent import AutonomousAgent
from leaderboard.autoagents.autonomous_agent import Track as LBTrack
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

from core.config import parse_agent_config_arg

SAMPLE_TICKS = (1, 20, 100, 400, 1000)  # background traffic keeps spawning/moving, so look several times
TH = {  # [m]
    "ego_vs_route_start": 2.0,  # leaderboard spawns the ego at route[0]
    "ego_on_lane": 2.0,  # roughly half a lane width
    "bbox_centroid": 1.5,  # bbox centre vs actor origin (bbox.location is a small local offset)
    "route_on_map": 0.5,  # the route is built FROM map waypoints
    "route_vs_xml": 3.0,  # XML keypoints are snapped to lanes by the route planner
    "vehicles_on_lane_median": 1.5,  # parked cars sit on shoulders/parking lanes, so use the median
    "walkers_to_lane_median": 6.0,  # walkers are on sidewalks next to lanes
    "tl_trigger_vs_stop_wp": 10.0,  # stop waypoints are derived from the trigger volume
    "stop_trigger_vs_lane": 10.0,
}


def get_entry_point() -> str:
    return "AlignCheckAgent"


def _xy(loc: carla.Location) -> np.ndarray:
    return np.array([loc.x, loc.y])


def _stats(a: list[float]) -> dict:
    if not a:
        return {"n": 0}
    v = np.asarray(a)
    return {"n": len(v), "median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "max": float(v.max())}


def _bbox_centroid_dist(actor: carla.Actor) -> float:
    verts = actor.bounding_box.get_world_vertices(actor.get_transform())
    c = np.mean([[v.x, v.y] for v in verts], axis=0)
    return float(np.linalg.norm(c - _xy(actor.get_location())))


class AlignCheckAgent(AutonomousAgent):
    def set_global_plan(self, global_plan_gps, global_plan_world_coord):
        super().set_global_plan(global_plan_gps, global_plan_world_coord)
        # Keep z: Town12/13 are hilly (roads at z ≈ 340 m), and map.get_waypoint() with z = 0 can snap to a
        # different nearby waypoint. (A first version dropped z and "failed" route-on-map with 1.56 m.)
        self._dense3 = np.array([[tf.location.x, tf.location.y, tf.location.z] for tf, _ in global_plan_world_coord])
        self._dense = self._dense3[:, :2]

    def setup(self, path_to_conf_file):
        self.track = LBTrack.SENSORS
        _, self.save_name = parse_agent_config_arg(path_to_conf_file)  # suffixes pile up per route
        self.route_id = self.save_name.split("_")[1] if self.save_name else "unknown"
        self.out = Path(os.environ.get("B2D_RESULTS_DIR", "agent_logs"))
        self.samples: list[dict] = []
        self.static: dict = {}
        self._n = 0

    def sensors(self):
        return [{"type": "sensor.speedometer", "reading_frequency": 20, "id": "SPEED"}]

    def run_step(self, input_data, timestamp):
        self._n += 1
        if self._n == 1:
            self.static = self._static_checks()
        if self._n in SAMPLE_TICKS:
            self.samples.append(self._dynamic_checks())
        return carla.VehicleControl(throttle=0.0, brake=1.0)  # stand still: we only observe

    # ---- checks ----------------------------------------------------------------------------

    def _static_checks(self) -> dict:
        cmap = CarlaDataProvider.get_map()
        world = CarlaDataProvider.get_world()
        hero = self.hero_actor
        ego = _xy(hero.get_location())
        out: dict = {"map": cmap.name, "world_map": world.get_map().name}

        out["ego_vs_route_start_m"] = float(np.linalg.norm(ego - self._dense[0]))

        # Route vs map lanes (sample every 5th point to keep it quick on long routes).
        pts = self._dense3[::5]
        d_route = [_xy(cmap.get_waypoint(carla.Location(x=float(p[0]), y=float(p[1]), z=float(p[2]))).transform.location)
                   for p in pts]
        out["route_on_map_m"] = _stats(list(np.linalg.norm(np.array(d_route) - pts[:, :2], axis=1)))

        # Route vs the XML keypoints it was traced from.
        xml_pts = self._xml_keypoints()
        if xml_pts is not None:
            d = [float(np.min(np.linalg.norm(self._dense - p, axis=1))) for p in xml_pts]
            out["route_vs_xml_m"] = _stats(d)

        # Physics-control wheels (D-011): informational only.
        w = hero.get_physics_control().wheels
        wc = np.mean([[x.position.x, x.position.y] for x in w], axis=0) / 100.0
        out["INFO_physics_wheels_frame_shift_m"] = float(np.linalg.norm(wc - ego))
        out["INFO_physics_wheels_shift_xy"] = [float(v) for v in (wc - ego)]

        # Traffic lights: trigger volume (world) vs the stop-line waypoints the map derives for it.
        tl_d, tl_pole = [], []
        for tl in world.get_actors().filter("traffic.traffic_light"):
            stops = tl.get_stop_waypoints()
            if not stops:
                continue
            trig = tl.get_transform().transform(tl.trigger_volume.location)
            sw = np.array([_xy(s.transform.location) for s in stops])
            tl_d.append(float(np.min(np.linalg.norm(sw - _xy(trig), axis=1))))
            tl_pole.append(float(np.min(np.linalg.norm(sw - _xy(tl.get_location()), axis=1))))
        out["traffic_light_trigger_vs_stop_wp_m"] = _stats(tl_d)
        out["INFO_traffic_light_pole_vs_stop_wp_m"] = _stats(tl_pole)

        # Stop signs: trigger volume should sit on a driving lane.
        st_d = []
        for st in world.get_actors().filter("traffic.stop"):
            trig = st.get_transform().transform(st.trigger_volume.location)
            wp = cmap.get_waypoint(trig, project_to_road=True, lane_type=carla.LaneType.Driving)
            st_d.append(float(np.linalg.norm(_xy(wp.transform.location) - _xy(trig))))
        out["stop_sign_trigger_vs_lane_m"] = _stats(st_d)
        return out

    def _dynamic_checks(self) -> dict:
        cmap = CarlaDataProvider.get_map()
        world = CarlaDataProvider.get_world()
        hero = self.hero_actor
        ego_loc = hero.get_location()
        s: dict = {"tick": self._n}
        s["ego_on_lane_m"] = float(np.linalg.norm(
            _xy(cmap.get_waypoint(ego_loc).transform.location) - _xy(ego_loc)))
        s["ego_bbox_centroid_m"] = _bbox_centroid_dist(hero)
        s["ego_vs_nearest_route_pt_m"] = float(np.min(np.linalg.norm(self._dense - _xy(ego_loc), axis=1)))

        veh_lane, veh_bbox, veh_dist = [], [], []
        for v in world.get_actors().filter("vehicle.*"):
            if v.id == hero.id:
                continue
            loc = v.get_location()
            wp = cmap.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Any)
            veh_lane.append(float(np.linalg.norm(_xy(wp.transform.location) - _xy(loc))))
            veh_bbox.append(_bbox_centroid_dist(v))
            veh_dist.append(float(np.linalg.norm(_xy(loc) - _xy(ego_loc))))
        s["vehicles_to_lane_m"] = _stats(veh_lane)
        s["vehicles_bbox_centroid_m"] = _stats(veh_bbox)
        s["INFO_vehicles_dist_to_ego_m"] = _stats(veh_dist)

        wk = []
        for w in world.get_actors().filter("walker.pedestrian.*"):
            loc = w.get_location()
            wp = cmap.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Any)
            wk.append(float(np.linalg.norm(_xy(wp.transform.location) - _xy(loc))))
        s["walkers_to_lane_m"] = _stats(wk)
        # Scenario fingerprint (D-016 check): what was spawned where. Same scenario seed ⇒ same blueprints.
        s["INFO_fingerprint"] = sorted(
            f"{a.type_id}@{round(a.get_location().x)},{round(a.get_location().y)}"
            for a in list(world.get_actors().filter("vehicle.*")) + list(world.get_actors().filter("walker.pedestrian.*"))
            if a.id != hero.id)
        return s

    def _xml_keypoints(self) -> np.ndarray | None:
        path = os.environ.get("B2D_ROUTES_FILE")
        if not path:
            return None
        for r in ET.parse(path).getroot().findall("route"):
            if r.get("id") == self.route_id:
                return np.array([[float(p.get("x")), float(p.get("y"))] for p in r.find("waypoints").findall("position")])
        return None

    # ---- verdicts --------------------------------------------------------------------------

    def destroy(self):
        if not getattr(self, "static", None):
            return
        st, sm = self.static, self.samples
        checks = []

        def add(name, value, th):
            ok = value is not None and not math.isnan(value) and value < th
            checks.append({"check": name, "value_m": value, "threshold_m": th, "pass": bool(ok)})

        def worst(key, field="max"):
            vals = [x[key][field] if isinstance(x[key], dict) else x[key] for x in sm
                    if (not isinstance(x[key], dict)) or x[key].get("n", 0) > 0]
            return max(vals) if vals else None

        add("ego vs route start", st["ego_vs_route_start_m"], TH["ego_vs_route_start"])
        add("ego on a lane (worst sample)", worst("ego_on_lane_m"), TH["ego_on_lane"])
        add("ego bbox centroid (worst sample)", worst("ego_bbox_centroid_m"), TH["bbox_centroid"])
        add("route points on map lanes (max)", st["route_on_map_m"]["max"], TH["route_on_map"])
        if "route_vs_xml_m" in st:
            add("route vs XML keypoints (max)", st["route_vs_xml_m"]["max"], TH["route_vs_xml"])
        add("vehicles to lane centre (worst-sample median)", worst("vehicles_to_lane_m", "median"),
            TH["vehicles_on_lane_median"])
        add("vehicles bbox centroid (max)", worst("vehicles_bbox_centroid_m"), TH["bbox_centroid"])
        if worst("walkers_to_lane_m", "median") is not None:
            add("walkers to nearest lane (worst-sample median)", worst("walkers_to_lane_m", "median"),
                TH["walkers_to_lane_median"])
        if st["traffic_light_trigger_vs_stop_wp_m"].get("n", 0):
            add("traffic-light trigger vs stop waypoints (max)", st["traffic_light_trigger_vs_stop_wp_m"]["max"],
                TH["tl_trigger_vs_stop_wp"])
        if st["stop_sign_trigger_vs_lane_m"].get("n", 0):
            add("stop-sign trigger vs driving lane (max)", st["stop_sign_trigger_vs_lane_m"]["max"],
                TH["stop_trigger_vs_lane"])

        report = {"route_id": self.route_id, "save_name": self.save_name, "all_pass": all(c["pass"] for c in checks),
                  "checks": checks, "static": st, "samples": sm}
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / f"align_check_{self.route_id}.json").write_text(json.dumps(report, indent=2))
        print("\n[AlignCheck] ==== frame alignment report, route", self.route_id, "====", flush=True)
        for c in checks:
            v = "None" if c["value_m"] is None else f'{c["value_m"]:.3f}'
            print(f'[AlignCheck] {"PASS" if c["pass"] else "FAIL"}  {c["check"]:<48} {v:>10} m  (< {c["threshold_m"]})',
                  flush=True)
        print(f'[AlignCheck] INFO physics-wheel frame shift: {st["INFO_physics_wheels_frame_shift_m"]:.1f} m '
              f'{st["INFO_physics_wheels_shift_xy"]} (known, D-011; never use wheel positions)', flush=True)
        print(f'[AlignCheck] ALL PASS: {report["all_pass"]}', flush=True)
