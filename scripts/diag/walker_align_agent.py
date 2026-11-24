"""Diagnostic agent: closes D-014's pedestrian gap. Do WALKERS share the ego/map frame on Town12 while driving?

Drives exactly like B0 (subclass of agent.b2d_agent.ModularAgent, same config), and every 5 ticks measures, for
every visible walker (scenario + background):
  bbox_centroid_m   |world bbox centre - actor origin|                (D-014 did this for vehicles: max 0.033 m)
  map_xy_m          xy distance to the nearest map waypoint of ANY lane type (sidewalk, crosswalk, driving …),
                    queried with the walker's real z (D-014 rule)      → a frame offset of metres to km shows here
  map_dz_m          walker z - that waypoint's z                       → a vertical offset (Town12 roads at z≈340 m)
  ego_gap_m         gap between the ego's and the walker's oriented bounding boxes (0 = touching)
Walkers parked in the scenario's hidden spawn spot (~100 m below the map) are counted, not measured.

Run (scratch only):  eval/run_b2d.sh --routes leaderboard/data/bench2drive_0.0.4_val.xml --subset 10791 \
    --agent <this file> --config configs/b0.yaml --out results/scratch/walker_align_town12
Output: <out>/walker_align_<route>.json
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import carla
import numpy as np
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

from agent.b2d_agent import ModularAgent

EVERY = 5
HIDDEN_DZ = 20.0  # m below the map surface → the scenario's hidden spawn spot, not a real position


def get_entry_point() -> str:
    return "WalkerAlignAgent"


def _corners(actor: carla.Actor) -> np.ndarray:
    """Oriented bbox footprint in world xy (4×2)."""
    bb, tr = actor.bounding_box, actor.get_transform()
    pts = []
    for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
        p = tr.transform(carla.Location(bb.location.x + sx * bb.extent.x, bb.location.y + sy * bb.extent.y, 0))
        pts.append((p.x, p.y))
    return np.array(pts)


def _seg_dist(p, a, b) -> float:
    ab, ap = b - a, p - a
    t = float(np.clip(ap @ ab / max(ab @ ab, 1e-12), 0, 1))
    return float(np.linalg.norm(p - (a + t * ab)))


def _inside(p, poly) -> bool:
    s = [np.cross(poly[(i + 1) % 4] - poly[i], p - poly[i]) for i in range(4)]
    return all(x >= 0 for x in s) or all(x <= 0 for x in s)


def _poly_gap(P, Q) -> float:
    if any(_inside(p, Q) for p in P) or any(_inside(q, P) for q in Q):
        return 0.0
    return min(min(_seg_dist(p, Q[i], Q[(i + 1) % 4]) for p in P for i in range(4)),
               min(_seg_dist(q, P[i], P[(i + 1) % 4]) for q in Q for i in range(4)))


class WalkerAlignAgent(ModularAgent):
    def setup(self, path_to_conf_file: str):
        super().setup(path_to_conf_file)
        self._wa_tick = 0
        self._wa = {"samples": [], "hidden_samples": 0, "walker_ids": {}}

    def run_step(self, input_data, timestamp):
        ctrl = super().run_step(input_data, timestamp)
        self._wa_tick += 1
        if self._wa_tick % EVERY == 0:
            world, cmap = CarlaDataProvider.get_world(), CarlaDataProvider.get_map()
            self._wa["town"] = cmap.name  # the world is already released when destroy() runs
            hero = CarlaDataProvider.get_hero_actor()
            ego_poly = _corners(hero)
            for w in world.get_actors().filter("walker.*"):
                tr = w.get_transform()
                wp = cmap.get_waypoint(tr.location, project_to_road=True, lane_type=carla.LaneType.Any)
                dz = tr.location.z - wp.transform.location.z
                if dz < -HIDDEN_DZ:
                    self._wa["hidden_samples"] += 1
                    continue
                c = tr.transform(w.bounding_box.location)
                v = w.get_velocity()
                self._wa["walker_ids"][str(w.id)] = w.attributes.get("role_name", "")
                self._wa["samples"].append({
                    "tick": self._wa_tick, "t": round(timestamp, 2), "id": w.id,
                    "xy": [round(tr.location.x, 2), round(tr.location.y, 2)], "z": round(tr.location.z, 2),
                    "speed": round(math.hypot(v.x, v.y), 2),
                    "bbox_centroid_m": round(tr.location.distance(c), 3),
                    "map_xy_m": round(math.hypot(tr.location.x - wp.transform.location.x,
                                                 tr.location.y - wp.transform.location.y), 3),
                    "map_dz_m": round(dz, 3), "lane_type": str(wp.lane_type),
                    "ego_gap_m": round(_poly_gap(ego_poly, _corners(w)), 3)})
        return ctrl

    def destroy(self):
        out = Path(os.environ.get("B2D_RESULTS_DIR", "."))
        S = self._wa["samples"]

        def st(k):
            v = np.array([s[k] for s in S]) if S else np.array([])
            return {"n": int(v.size), **({"median": float(np.median(np.abs(v))), "p95": float(np.percentile(np.abs(v), 95)),
                                         "max": float(np.abs(v).max())} if v.size else {})}

        summ = {"town": self._wa.get("town"), "n_walkers": len(self._wa["walker_ids"]),
                "roles": self._wa["walker_ids"], "hidden_samples": self._wa["hidden_samples"],
                "bbox_centroid_m": st("bbox_centroid_m"), "map_xy_m": st("map_xy_m"), "map_dz_m": st("map_dz_m"),
                "lane_types": {lt: sum(s["lane_type"] == lt for s in S) for lt in {s["lane_type"] for s in S}},
                "min_ego_gap_m": min((s["ego_gap_m"] for s in S), default=None),
                "moving_samples": sum(s["speed"] > 0.3 for s in S)}
        (out / f"walker_align_{self._wa_tick}ticks.json").write_text(json.dumps({"summary": summ, "samples": S}, indent=1))
        super().destroy()
