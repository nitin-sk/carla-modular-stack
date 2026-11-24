# CARLA basics

## Intuition

CARLA is a **video game with a remote control API**. The game (the *server*, an Unreal Engine 4
binary called `CarlaUE4`) simulates a city: roads, physics, weather, traffic lights and other
cars. Your Python program (the *client*) connects over a network socket (TCP port 2000) and
can spawn things, read sensors and drive.

Analogy: the server is a **theatre stage**, and your client is the **director**. The director
can put actors on stage (cars, pedestrians, cameras), tell them what to do, and decide when
the next moment of the play happens (`tick()`). The audience view (spectator camera) is
optional. We usually run with no audience at all (`-RenderOffScreen`).

## Core vocabulary

| Term | What it is | Our example |
|---|---|---|
| **Client** | Python connection to the server | `carla.Client("localhost", 2000)` |
| **World** | The running simulation: map + all actors + settings | `client.get_world()` |
| **Map** | Static road network (OpenDRIVE) + 3D buildings | `Town03`: junctions, roundabout |
| **Blueprint** | A *template* for an actor, with tunable attributes | `vehicle.lincoln.mkz_2020` |
| **Actor** | Anything spawned in the world: vehicle, walker, sensor, traffic light | our ego car |
| **Sensor** | An actor that produces data via a callback | `sensor.other.collision`, cameras, LiDAR |
| **Waypoint** | A point on the lane centre line with lane info (lane id, road id, next/prev) | used by the route planner |
| **Traffic Manager (TM)** | Built-in autopilot that drives NPC cars | 40 NPCs in hello_drive |
| **Tick** | Advance the simulation by one time step | `world.tick()` |

Blueprint vs actor is the class vs instance distinction: `blueprint_library.find(...)` gives you
the class, and `world.spawn_actor(bp, transform)` creates an instance at a pose.

## Synchronous vs asynchronous mode (the most important concept)

```
ASYNC (default)                         SYNC (what we use)
server: tick tick tick tick tick ...    server: [waits] tick [waits] tick
client:   ..thinking.......act          client:  think → tick() → think → tick()
→ sim advances while Python is busy     → sim advances only when the client says so
→ results depend on CPU speed           → same inputs ⇒ same outputs (reproducible)
```

In sync mode with `fixed_delta_seconds = 0.05`, every `world.tick()` advances **exactly 50 ms
of simulated time**, however long your Python took. So:

- **Simulated time** ≠ **wall-clock time**. In hello_drive, 337 s of driving took about 32 s of
  wall time, a realtime factor of about 10× (0 NPCs). With 40 NPCs it dropped to about 5×,
  because the Traffic Manager and physics have more to compute.
- Our planner gets a **50 ms budget per tick** only if we want to run in real time. For
  *evaluation* we could go slower, but Phase 2 targets real time anyway because a real car
  can't pause the world.

Pitfall: if a client sets sync mode and then crashes without restoring it, the server waits
forever for a tick that never comes and looks "frozen". That's why `hello_drive.py` restores
settings in `finally`.

## Coordinate frame (left-handed!)

CARLA uses Unreal's frame: **x forward, y RIGHT, z up**. That's left-handed. ROS and most
textbooks use x forward, y LEFT, z up (right-handed).

```
 Textbook / ROS (right-handed)      CARLA / Unreal (left-handed)
          y                                 
          ↑                                 
          |                                 
          +----→ x                    +----→ x
                                      |
                                      ↓
                                      y
 yaw +90° = turn LEFT               yaw +90° = turn RIGHT
 positive steer = left              positive steer = RIGHT (steer ∈ [-1, 1])
```

Worked example: ego at (0, 0) with yaw 0°, and a car at CARLA (10, 3). In CARLA the car is
10 m ahead, **3 m to the right**. In a ROS frame that same car is at (10, **−3**). Conversion:
`y_ros = −y_carla`, `yaw_ros = −yaw_carla`. Every frame transform we write gets a unit test.

## Traffic Manager

The TM is a C++ module inside the client library that runs NPC autopilots on its own port
(8000). In sync mode **the TM must also be told it's synchronous**
(`tm.set_synchronous_mode(True)`), or NPCs stutter or the sim deadlocks. `set_random_device_seed`
makes NPC behaviour reproducible. The TM deliberately avoids hitting the ego **when it can**,
which is why only the *ego's* blindness produced collisions in hello_drive.

## How it maps to our code

| Concept | Where |
|---|---|
| Connect, sync mode, restore in `finally` | `scripts/hello_drive.py::main` |
| Batch-spawn NPCs with TM autopilot | `scripts/hello_drive.py::spawn_npcs` |
| Collision sensor → distinct events | `scripts/hello_drive.py::collision_events` (+ `tests/test_hello_drive.py`) |
| Server launch flags + GPU check | `scripts/soak_test.sh`, DECISIONS D-002 |

## Common pitfalls (✱ = we actually hit it)

- ✱ **Wrong GPU on a hybrid laptop.** CARLA "worked" but rendered on a non-NVIDIA Vulkan
  device. Check `nvidia-smi` for the `CarlaUE4-Linux-Shipping` process (about 5.6 GB). Fix:
  `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json` (D-002).
- ✱ **Sensors fire per frame, not per event.** The collision sensor reported about 60 callbacks
  for one continuous push. Always de-duplicate (D-004).
- ✱ **Route timeouts.** The stock `BasicAgent` at 30 km/h needs about 337 s for a 1.6 km
  route with junctions. Size timeouts from route length ÷ realistic average speed.
- ✱ **`BasicAgent` isn't "route following only".** By default it brakes for lead vehicles
  and red lights. With those disabled (`--blind`) it hit 9 cars over 2.9 km.
- ✱ **Large maps (Town12/13) rebase the physics frame.** With a `hero` actor, `get_physics_control()` wheel
  positions came back shifted by a location-dependent round offset, e.g. (−3000, −1000) m and (−3000, −5000) m,
  from `get_transform()`. Use only differences between wheel positions (D-011). Every other API the BEV
  needs was verified aligned (D-014).
- ✱ **Keep z in map queries on Town12/13.** Roads sit at z ≈ 340 m; `map.get_waypoint(Location(x, y))` with
  z = 0 snapped 1.56 m off in our checker (D-014). Diagnostics must spawn with `role_name="hero"` to reproduce it.
- **Spawned actors appear only after a tick** in sync mode (`apply_batch_sync(..., True)`).
- **Server left in sync mode** → frozen server. Restore settings in `finally`.
- **Left-handed frame** → sign errors in steering and lateral offsets.
- **The CARLA tarball only ships py2.7/py3.7 wheels.** The cp310 wheel is on PyPI
  (`pip install carla==0.9.15`), see D-001.

## Explain it in 60 seconds

"CARLA is an open-source driving simulator built on Unreal Engine, with a client/server
design: the server simulates the world and renders sensors on the GPU, and a Python client
spawns actors and controls the ego car over TCP. Everything in the world is an *actor*
created from a *blueprint*. Sensors such as cameras, LiDAR and collision detectors deliver
data through callbacks. For research you run it in *synchronous mode* with a fixed time step,
50 ms in my case, so the simulation advances only when the client calls `tick()`. That makes
runs reproducible and decouples sim time from compute time. On my machine a 1.6 km drive is
about 10× faster than real time with no traffic and about 5× with 40 cars. NPC traffic comes
from the built-in Traffic Manager. Two gotchas I hit: on a hybrid-graphics laptop it silently
rendered on the wrong GPU, and its coordinate frame is left-handed, so positive y and positive
steer point right."
