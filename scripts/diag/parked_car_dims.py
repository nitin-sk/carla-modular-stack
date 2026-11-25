"""Measure the true size of the leaderboard parked-car models (D-034): spawn the same models as drivable vehicles
and print their bbox half-dims, plus x0.9 (the parked-mesh spawn scale). Needs a running CARLA server."""
import carla, time
c = carla.Client("localhost", 2000); c.set_timeout(60); w = c.get_world()
lib = w.get_blueprint_library()
sp = w.get_map().get_spawn_points()
models = ["vehicle.tesla.model3", "vehicle.lincoln.mkz_2020", "vehicle.mini.cooper_s_2021", "vehicle.nissan.patrol_2021",
          "vehicle.mercedes.coupe_2020", "vehicle.ford.crown", "vehicle.dodge.charger_2020", "vehicle.volkswagen.t2_2021"]
for i, m in enumerate(models):
    try:
        bp = lib.find(m)
    except Exception as e:
        print(m, "missing"); continue
    a = w.try_spawn_actor(bp, sp[i * 3])
    if a is None:
        print(m, "spawn failed"); continue
    w.wait_for_tick(); e = a.bounding_box.extent
    print(f"{m:30s} half-length {e.x:.2f} half-width {e.y:.2f}  x0.9 -> {0.9*e.x:.2f} / {0.9*e.y:.2f}")
    a.destroy()
