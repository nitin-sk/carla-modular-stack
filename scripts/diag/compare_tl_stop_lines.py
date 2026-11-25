"""Where is a traffic light's stop line? Ours (oracle BEV: tl.get_stop_waypoints()) vs the evaluator's
(RunningRedLightTest.get_traffic_light_waypoints: trigger volume → waypoints advanced to the junction edge).

Prints, for the light nearest --light, both lines' positions along the ego's heading relative to a pose (e.g. where
B1 held on route 11658), so the gap between the two definitions is measured in metres.

Usage (CARLA server running): python scripts/diag/compare_tl_stop_lines.py --town Town12 --light 1042.78 4413.19 \
        --pose 1033.31 4431.30 -1.37415
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import carla

B2D = Path.home() / "av/Bench2Drive"
sys.path.insert(0, str(B2D / "scenario_runner"))
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.scenarioatomics.atomic_criteria import RunningRedLightTest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--town", default="Town12")
    ap.add_argument("--light", type=float, nargs=2, required=True)
    ap.add_argument("--pose", type=float, nargs=3, required=True, help="x y yaw[rad] of the ego origin")
    ap.add_argument("--port", type=int, default=2000)
    a = ap.parse_args()
    client = carla.Client("localhost", a.port)
    client.set_timeout(600.0)
    world = client.get_world()
    if not world.get_map().name.endswith(a.town):
        world = client.load_world(a.town)
        time.sleep(5)
    cmap = world.get_map()
    CarlaDataProvider.set_world(world)
    tls = list(world.get_actors().filter("traffic.traffic_light"))
    tl = min(tls, key=lambda t: t.get_transform().location.distance(carla.Location(*a.light, 0)))
    print(f"light id {tl.id} at {tl.get_transform().location}")

    px, py, pyaw = a.pose
    fx, fy = math.cos(pyaw), math.sin(pyaw)

    def rel(loc):  # (ahead of the ego origin along its heading, sideways) [m]
        dx, dy = loc.x - px, loc.y - py
        return dx * fx + dy * fy, -dx * fy + dy * fx

    # evaluator: reuse its own method (needs only self._map and rotate_point)
    crit = RunningRedLightTest.__new__(RunningRedLightTest)
    crit._map = cmap
    center, ev_wps = crit.get_traffic_light_waypoints(tl)
    print(f"evaluator trigger centre {center}, ego-to-centre {center.distance(carla.Location(px, py, center.z)):.1f} m "
          f"(test active ≤ {RunningRedLightTest.DISTANCE_LIGHT} m)")
    for w in ev_wps:
        ahead, side = rel(w.transform.location)
        print(f"  EVALUATOR line: road {w.road_id} lane {w.lane_id}  ahead {ahead:+6.2f} m  side {side:+5.2f} m")
    for w in tl.get_stop_waypoints():
        ahead, side = rel(w.transform.location)
        print(f"  OURS (get_stop_waypoints): road {w.road_id} lane {w.lane_id}  ahead {ahead:+6.2f} m  side {side:+5.2f} m")
    ego_ext = 2.44  # lincoln mkz_2020 bbox extent.x; the evaluator's tail segment is [-0.8 ext, -ext - 1]
    print(f"evaluator flags (while Red) when its line is between {-0.8 * ego_ext:.2f} and {-ego_ext - 1:.2f} m 'ahead'")
    return 0


if __name__ == "__main__":
    sys.exit(main())
