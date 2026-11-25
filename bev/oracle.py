"""Oracle BEV provider: the BEV grid rasterised from CARLA ground truth (PRIVILEGED: `oracle_bev`, D-015).

Channels (docs/concepts/bev.md, D-024/D-026), ego-centred grid from bev.rasterize.GridSpec:
  0 drivable     driving lanes + junction interiors                    (map_layer, static, tiled)
  1 lane_lines   lane boundaries outside junctions                     (map_layer)
  2 route        the global route as a 1 m wide band                   (from the dense route the agent holds)
  3 vehicles     other vehicles (not bicycles), leaderboard parked cars (D-034), static props (oriented boxes; drive-over debris excluded, D-037)
  4 pedestrians  walkers + bicycles (min 1 m × 1 m footprint so they never fall between cell centres)
  5 tl_stop      stop lines of RED or YELLOW traffic lights affecting a lane
  6 stop_sign    stop lines of stop signs (the planner owns the stop-then-go memory)
  7 same_direction  lanes heading within ±90° of the ego + junction interiors (from the map; D-030)

Also returns BEV.objects: every drawn actor as a Track (world frame, with velocity and yaw), so the planner can
predict motion (Nitin's choice, D-024). For B4/B5, Phase 3's tracker fills `objects` from the learned grid instead.

Hidden actors: scenarios park actors far below the map (≈ −100 m / −500 m) before they appear; anything more
than HIDDEN_DZ below or above the ego is ignored.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import carla
import numpy as np
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

from bev.channels import CHANNELS
from bev.map_layer import MapLayer, build_segments
from bev.parked import is_drive_over, parked_half_dims
from bev.prediction import PredictionConfig, lane_paths
from bev.rasterize import GridSpec, box_corners, draw_polylines, fill_convex, world_to_grid
from core.types import BEV, EgoState, Route, SensorFrame, Track

HIDDEN_DZ = 30.0  # m
MIN_PED_HALF = 0.5  # m
ROUTE_WIDTH_M = 1.0
STOP_LINE_DEPTH_M = 1.0


@dataclass
class OracleBEVConfig:
    video: bool = False  # write <save_name>_bev.mp4 next to the tick log (bev/viz.py)
    lane_prediction: bool = True  # D-032: predict moving vehicles along their lanes (False → constant velocity)
    prediction_horizon_s: float = 5.5  # planner horizon (5 s) + vehicle time buffer (0.5 s)


class OracleBEV:
    def __init__(self, cfg: OracleBEVConfig | None = None, spec: GridSpec | None = None):
        self.cfg = cfg or OracleBEVConfig()
        self._pred_cfg = PredictionConfig()
        self.spec = spec or GridSpec()
        self.route: Route | None = None
        self._map_layer: MapLayer | None = None
        self._lights: list[tuple[carla.TrafficLight, list[np.ndarray]]] = []
        self._signs: list[tuple[int, list[np.ndarray]]] = []

    # ---- setup (first tick: the world exists) -----------------------------------------------------------------
    def set_route(self, route: Route) -> None:
        self.route = route

    def _lazy_init(self) -> None:
        if self._map_layer is not None:
            return
        world, cmap = CarlaDataProvider.get_world(), CarlaDataProvider.get_map()
        self._map_layer = MapLayer(build_segments(cmap), self.spec)
        for tl in world.get_actors().filter("traffic.traffic_light"):
            self._lights.append((tl, [_stop_quad(w) for w in tl.get_stop_waypoints()]))
        for sign in world.get_actors().filter("traffic.stop"):
            self._signs.append((sign.id, [_stop_quad(w) for w in _sign_waypoints(sign, cmap)]))

    # ---- per tick -----------------------------------------------------------------------------------------------
    def get(self, sensors: SensorFrame, ego: EgoState) -> BEV:
        self._lazy_init()
        sp = self.spec
        grid = np.zeros((len(CHANNELS), sp.height, sp.width), np.float32)
        ex, ey, eyaw = ego.x, ego.y, ego.yaw
        grid[0], grid[1], grid[7] = self._map_layer.render(ex, ey, eyaw)

        if self.route is not None:
            near = np.hypot(*(self.route.xy - (ex, ey)).T) < sp.radius_m + 2.0
            if near.any():
                i0, i1 = np.nonzero(near)[0][[0, -1]]
                draw_polylines(grid[2], [world_to_grid(self.route.xy[i0:i1 + 1], ex, ey, eyaw, sp)],
                               width_cells=ROUTE_WIDTH_M / sp.res)

        objects: list[Track] = []
        world = CarlaDataProvider.get_world()
        hero = CarlaDataProvider.get_hero_actor()
        ez = hero.get_location().z
        r2 = (sp.radius_m + 5.0) ** 2
        # filter by type in C++ first: on large maps get_actors() also returns thousands of signs/lights/sensors.
        # Suspected cause of Town12's 15.3 ms BEV p50 (vs 5.6 ms on Town07); re-measured in the next run.
        actors = world.get_actors()
        for a in [*actors.filter("vehicle.*"), *actors.filter("walker.*"), *actors.filter("static.prop.*")]:
            tid = a.type_id
            if a.id == hero.id or is_drive_over(tid):  # flat debris decals are driven over (D-037)
                continue
            tr = a.get_transform()
            loc = tr.location
            if abs(loc.z - ez) > HIDDEN_DZ or (loc.x - ex) ** 2 + (loc.y - ey) ** 2 > r2:
                continue
            bb = a.bounding_box
            yaw = math.radians(tr.rotation.yaw)
            c = tr.transform(bb.location)  # bbox centre in world (may be offset from the actor origin)
            hl, hw = bb.extent.x, bb.extent.y
            if tid.startswith("walker."):
                kind, ch = "pedestrian", 4
            elif tid.startswith("vehicle.") and a.attributes.get("base_type", "") == "bicycle":
                kind, ch = "cyclist", 4
            elif tid.startswith("vehicle."):
                kind, ch = "vehicle", 3
            elif tid == "static.prop.mesh":  # leaderboard parked car: a stationary VEHICLE (vehicle margin; D-034)
                kind, ch = "vehicle", 3
                hl, hw = parked_half_dims(a.attributes.get("mesh_path", ""), hl, hw)
            else:
                kind, ch = "static", 3
            if ch == 4:
                hl, hw = max(hl, MIN_PED_HALF), max(hw, MIN_PED_HALF)
            fill_convex(grid[ch], [world_to_grid(box_corners(c.x, c.y, yaw, hl, hw), ex, ey, eyaw, sp)])
            v = a.get_velocity() if kind != "static" else carla.Vector3D()
            speed = math.hypot(v.x, v.y)
            paths: tuple = ()
            if self.cfg.lane_prediction and kind == "vehicle" and speed >= 0.5:
                br = lane_paths(CarlaDataProvider.get_map(), c.x, c.y, loc.z, yaw, speed,
                                self.cfg.prediction_horizon_s, self._pred_cfg)
                paths = tuple(br) if br else ()
            objects.append(Track(id=a.id, x=c.x, y=c.y, vx=v.x, vy=v.y, length=2 * hl, width=2 * hw,
                                 kind=kind, yaw=yaw, paths=paths))

        red = (carla.TrafficLightState.Red, carla.TrafficLightState.Yellow)
        tl_quads = [q for tl, qs in self._lights if tl.get_state() in red for q in qs]
        fill_convex(grid[5], [world_to_grid(q, ex, ey, eyaw, sp) for q in tl_quads if _near(q, ex, ey, r2)])
        sign_quads = [q for _, qs in self._signs for q in qs]
        fill_convex(grid[6], [world_to_grid(q, ex, ey, eyaw, sp) for q in sign_quads if _near(q, ex, ey, r2)])
        return BEV(grid=grid, resolution=sp.res, channels=CHANNELS, objects=objects)


def _near(q: np.ndarray, ex: float, ey: float, r2: float) -> bool:
    m = q.mean(axis=0)
    return (m[0] - ex) ** 2 + (m[1] - ey) ** 2 <= r2


def _stop_quad(w: carla.Waypoint) -> np.ndarray:
    """A stop line across the lane at waypoint `w`: lane-width wide, STOP_LINE_DEPTH_M deep (world xy, 4×2)."""
    t = w.transform
    return box_corners(t.location.x, t.location.y, math.radians(t.rotation.yaw), STOP_LINE_DEPTH_M / 2, w.lane_width / 2)


def _sign_waypoints(sign: carla.Actor, cmap: carla.Map) -> list[carla.Waypoint]:
    """Driving-lane waypoints covered by a stop sign's trigger volume (sampled every 1 m across it), one per lane.
    The trigger volume is in the actor's local frame; transform it to world before querying the map (real z)."""
    tr, vol = sign.get_transform(), sign.trigger_volume
    out: dict[tuple[int, int, int], carla.Waypoint] = {}
    ext = vol.extent
    for dx in np.arange(-ext.x, ext.x + 1e-6, 1.0):
        for dy in np.arange(-ext.y, ext.y + 1e-6, 1.0):
            p = tr.transform(carla.Location(vol.location.x + dx, vol.location.y + dy, vol.location.z))
            w = cmap.get_waypoint(p, project_to_road=False, lane_type=carla.LaneType.Driving)
            if w is not None:
                out.setdefault((w.road_id, w.section_id, w.lane_id), w)
    return list(out.values())
