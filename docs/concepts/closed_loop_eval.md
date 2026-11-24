# Closed-loop evaluation & the Bench2Drive leaderboard

## Intuition

**Open-loop** evaluation is a driving-theory exam: show the model a recorded scene, ask "what
would you do?", and compare with what the human did (e.g. L2 error of the predicted path).
**Closed-loop** evaluation is the road test: the model's actions *change what it sees next*.
A 20 cm error in open loop is just a 20 cm error. In closed loop it puts the car 20 cm off
centre, the next input looks different, and errors compound until you hit a kerb. Bench2Drive's
README (2025/02/05 note) explicitly calls open-loop L2 "not a meaningful indicator".

Analogy: open loop grades your **answers**, closed loop grades your **consequences**.

## The agent lifecycle (read from `leaderboard_evaluator.py`, Bench2Drive commit 55831bf)

```
evaluator start ──► launch CARLA itself (CarlaUE4.sh -RenderOffScreen -graphicsadapter=N)
                    sleep(30) ; sync mode, dt = 1/20 s ; Traffic Manager sync
for each route in routes.xml:
   load town ─► build RouteScenario (route + scenario triggers + background traffic)
   agent = YourAgent(host, port, debug)          # NEW instance every route: no state carries over
   agent.set_global_plan(gps_route, world_route) # ① BEFORE setup(): the config isn't loaded yet
   agent.setup(config_path + "+" + save_name)    # ② note the appended "+save_name"
   agent.sensors()   (first route ONLY)          # ③ sensor suite fixed for the whole run
   validate sensors against the track            #    SENSORS track forbids sensor.opendrive_map
   loop every tick (50 ms sim time):
        input_data = {sensor_id: (frame, data)}
        control = agent.run_step(input_data, timestamp)   # ④ return carla.VehicleControl
        criteria update (collisions, red lights, route %, blocked, …)
   stop: agent.destroy() ; write route record to results.json   # ⑤
```

**Gotchas we found by reading the code (not in the README):**
1. `set_global_plan` runs **before** `setup`, so don't depend on config there.
2. ✱ `setup()` receives `"<your config path>+<save_name>"`, and the suffix **piles up**: the evaluator does
   `args.agent_config += '+' + save_name` on every route and never resets it, so route k gets
   `"<config>+<save_1>+…+<save_k>"`. Config = first segment, current route = **last** segment
   (`core/config.py::parse_agent_config_arg`). We first took "everything after the first `+`", so every
   route after the first reused route 1's name (tick logs, alignment reports). Caught by the
   run_matrix plumbing test.
3. The base `set_global_plan` **downsamples** the route with `downsample_route(route, 50)`:
   it keeps a point roughly every **50 m**, plus every road-option change (junction entry/exit,
   lane change). A pure pursuit controller with ~5–10 m look-ahead needs a dense path, so we
   have to densify (e.g. interpolate or use the map's waypoints) or keep the dense plan. Decision
   pending (Phase 1, step 3).
4. `sensors()` is called once per evaluator process, not per route.
5. A new agent object is built per route, so warm-up costs (model loading!) are paid per route.
6. The evaluator doesn't kill CARLA on a clean exit; our `eval/run_b2d.sh` does.

## Scoring: the math

For route *i*:

$$ DS_i = RC_i \times P_i, \qquad P_i = \prod_{j \in \text{infractions}} p_j $$

- **RC** (route completion, 0–100 %): fraction of the route driven before the run ends.
- **P** (infraction penalty): starts at 1.0 and is multiplied by a factor for **every** infraction:

| Infraction | Factor *p* |
|---|---|
| Collision with pedestrian | 0.50 |
| Collision with vehicle | 0.60 |
| Collision with static object (layout) | 0.65 |
| Red light | 0.70 |
| Scenario timeout | 0.70 |
| Failure to yield to emergency vehicle | 0.70 |
| Stop sign | 0.80 |
| Driving outside route lanes | × (1 − % of route driven outside) |
| Min speed | **unused** in Bench2Drive (removed 2024/08) |

Events that **end** the route early (RC frozen): route deviation, agent blocked (no progress for
~60 s of sim time, as the DummyAgent showed), simulation timeout.

**Driving Score** = mean of DS_i over **all 220 routes** (missing routes count as 0).
**Success Rate** = fraction of routes with RC = 100 % *and* zero infractions.

**Worked example:** finish 100 % of a route but hit one car and run one red light:
DS = 100 × 0.60 × 0.70 = **42**. Stop safely at 50 % and get blocked: DS = 50 × 1.0 = **50**.
Being timid can beat being reckless, and that's the score trade-off the safety layer (B3) plays with.

## Route sets

| File | Routes | Use |
|---|---|---|
| `bench2drive_0.0.4_val.xml` | 220 | **current official eval set (v0.0.4)**: towns mostly Town12 (130) / Town13 (41), 44 scenario types |
| `bench2drive220.xml` | 220 | previous official set (v0.0.3 numbers) |
| `drivetransformer_bench2drive_dev10.xml` | 10 | quick dev set picked to be "difficult and representative with low variance" |

Published v0.0.4 baselines are in the Bench2Drive README (copied in Phase 3 with the link, as
D-019 requires; not quoted here so they don't go stale).

## How it maps to our code

| Concept | Where |
|---|---|
| Launch evaluator with our env (py3.10, NVIDIA ICD, provenance) | `eval/run_b2d.sh` |
| py3.10 compatibility patch | `eval/patch_b2d.sh` (D-006) |
| Our agent (lifecycle above) | `agent/b2d_agent.py` (next) |
| Official-parity metrics on all / held-out / dev (+ privileged label) | `eval/analyze.py` (D-012, D-015) |
| Seeds → per-seed analysis → mean ± std [min–max] | `eval/run_matrix.sh`, `eval/aggregate_seeds.py` (D-016) |
| Frozen dev subset | `eval/dev20.json`, `eval/make_dev_subset.py` (D-012) |

## Common pitfalls (✱ = we hit it)

- ✱ **Python 3.9+ breaks the evaluator** (`Element.getchildren()` removed), see D-006.
- ✱ **Bench2Drive's `run_evaluation.sh` hard-codes `CARLA_ROOT` and the py3.7 egg**, so we use our own launcher.
- ✱ **Sensors dominate simulation speed:** DummyAgent (3 × 800×600 cams + LiDAR + radar) ran at
  1.11× realtime, vs about 13× for hello_drive with no cameras.
- **Missing routes score 0** in `merge_route_json.py`: a crashed run silently tanks the mean.
- **`--resume=True`** continues from `results.json`. Delete the folder to rerun from scratch.
- ✱ **The evaluator's seed only seeds the Traffic Manager.** Scenario randomness uses `CarlaDataProvider._rng`,
  fixed at 2000 and reset before every route. Our seed k also sets it to 2000 + k (`eval/run_evaluator.py`);
  seed 0 = official protocol (D-016). Say exactly what your error bars vary.
- ✱ **Seeds can't be pooled in one analysis** (same route id repeats). Analyse per seed, then aggregate
  (`eval/aggregate_seeds.py`).
- **Route deviation and blocked end the route**: RC freezes at that point.

## Explain it in 60 seconds

"Closed-loop evaluation means the policy actually drives in simulation, so its mistakes change
its future inputs, unlike open-loop metrics such as L2 error, which Bench2Drive's authors
explicitly reject. Bench2Drive runs 220 short routes in CARLA, each built around one of 44
scenarios like cut-ins, pedestrians stepping out or construction zones. Each route's score is
route completion times a penalty that multiplies down per infraction: 0.6 for hitting a
vehicle, 0.5 for a pedestrian, 0.7 for a red light. The Driving Score is the mean over routes,
and Success Rate counts routes finished with zero infractions. The agent interface is small:
`setup`, `sensors`, `run_step` returning steer/throttle/brake each 50 ms tick, and `destroy`.
I had to patch three lines to run the evaluator on Python 3.10, and I log that diff with every
result."
