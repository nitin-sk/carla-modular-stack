"""Box of a leaderboard parked car (D-034). No CARLA import, so it is unit-testable."""

from __future__ import annotations

# Leaderboard parked cars (D-034). Bench2Drive's route scenario spawns them as `static.prop.mesh` with a parked-car
# mesh at scale 0.9 (leaderboard/scenarios/route_scenario.py:229, slots in utils/parked_vehicles.py). CARLA reports a
# wrong box for these meshes: the long axis is on local y (extent.y 1.83–2.28) and extent.x (1.17–1.51) is 0.3–0.6 m
# wider than any car, so drawing (extent.x, extent.y) as (half-length, half-width) put every parked car SIDEWAYS
# across ~1 m of the driving lane (route 10791 stalled behind them in all 3 b1_dev seeds). True half-dims: the same
# models spawned as drivable vehicles (scripts/diag/parked_car_dims.py), × 0.9 spawn scale, (half-length, half-width) m.
PARKED_MESH_HALF_DIMS = {
    "TeslaM3": (2.16, 0.97), "Lincoln": (2.20, 0.83), "Mini2021": (2.05, 0.94), "NissanPatrol2021": (2.50, 0.97),
    "MercedesCCC": (2.10, 0.82), "FordCrown": (2.41, 0.81), "Charger": (2.25, 0.85), "VolkswagenT2": (2.00, 0.80),
}


def parked_half_dims(mesh_path: str, ext_x: float, ext_y: float) -> tuple[float, float]:
    """(half-length along the actor's yaw, half-width) of a leaderboard parked car. Known mesh → measured dims;
    unknown → the reported extents with the larger one as the length (conservative: x is over-wide)."""
    for key, dims in PARKED_MESH_HALF_DIMS.items():
        if f"/ParkedVehicles/{key}/" in mesh_path:
            return dims
    return max(ext_x, ext_y), min(ext_x, ext_y)


# Drive-over props (D-037): flat ground decals that scenarios place ON the lane for the ego to drive over, so they are
# neither obstacles nor vehicles-channel cells. Treating them as boxes stopped B1 in front of ControlLoss's debris
# (23469: B0 100 → B1 v2 13). Full scan of Bench2Drive's scenario_runner + leaderboard (`static.prop.*` literals):
#   static.prop.dirtdebris01: ControlLoss (control_loss.py, 3 pieces on the lane)
#   static.prop.dirtdebris02: ConstructionObstacle (construction_crash_vehicle.py, `debris`)
# Everything else spawned there is solid (cones, barriers, warning signs, containers, vending machine, bus stop,
# advertisement, food cart; `static.prop.mesh` = parked car, D-034). CARLA's catalogue also has DirtDebris03 (covered
# by the prefix) and BrokenTile01–04 (not spawned by any scenario, flatness unverified: NOT excluded).
DRIVE_OVER_PREFIXES = ("static.prop.dirtdebris",)


def is_drive_over(type_id: str) -> bool:
    return type_id.startswith(DRIVE_OVER_PREFIXES)
