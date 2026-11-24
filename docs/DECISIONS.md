# Design Decisions

Each entry records a choice between real alternatives. Format: context, options considered, decision, why, trade-offs, how we'll know it was right, outcome.

## D-001: One conda env (`av`, Python 3.10) for CARLA client + PyTorch (Phase 0) — CONFIRMED in Phase 1 (with D-006 patch)
**Context:** Bench2Drive notes say the CARLA 0.9.15 client supports only py3.7/3.8, while PyTorch with Blackwell (sm_120) support needs CUDA 12.8 wheels and py ≥ 3.9.
**Options considered:** (a) one py3.10 env; (b) two envs (`carla` py3.8 + `ml` py3.10) with the learned BEV running as a separate inference server over ZeroMQ.
**Decision:** (a), provisionally.
**Why:** measured on 2026-11-23: `pip install carla==0.9.15` succeeds on Python 3.10.22 (PyPI has a cp310 wheel) and `import carla` works; `torch 2.11.0+cu128` lists `sm_120` and runs a GPU matmul. One env means in-process inference with no serialization or IPC latency, and simpler debugging.
**Trade-offs / risks:** (1) import ≠ working, so this must still pass a real client↔server test (hello_drive). (2) Bench2Drive's leaderboard/scenario_runner code may use py3.8-only dependencies; we'll find out in Phase 1. Fallback is option (b). numpy is pinned `<2` because the CARLA 0.9.15 / leaderboard code predates numpy 2.
**How we'll know it was right:** hello_drive runs in `av`; the Bench2Drive evaluator runs in `av` in Phase 1.
**Interview soundbite:** "The docs said the CARLA client was py3.8-only, which would have forced a two-process design for the neural net. I tested it instead of assuming, found a py3.10 wheel worked, and kept inference in-process. That removed a whole IPC layer."

## D-002: CARLA launch flags: `VK_ICD_FILENAMES=<nvidia_icd.json> CarlaUE4.sh -RenderOffScreen -nosound` (Phase 0)
**Context:** first launch with `-RenderOffScreen -nosound` worked (client connected, map loaded), but `nvidia-smi` showed 14 MiB used and 0 % utilisation: CARLA was **not rendering on the RTX GPU**. `/proc/<pid>/maps` showed the Vulkan loader had loaded every installed driver (Intel, lvp/llvmpipe, nouveau, NVIDIA), and UE4 picked a non-NVIDIA one.
**Options considered:** (a) `-prefernvidia` flag; (b) PRIME offload env vars (`__NV_PRIME_RENDER_OFFLOAD=1`, `__VK_LAYER_NV_optimus=NVIDIA_only`); (c) `VK_ICD_FILENAMES` pointing only at the NVIDIA ICD; (d) Docker image.
**Decision:** (c), plus `-RenderOffScreen` (headless, sidesteps Wayland) and `-nosound`.
**Why:** (c) is the most direct and verifiable: the Vulkan loader physically can't see any other device, so UE4 has nothing else to pick. Verified: 5,655 MiB on the RTX, 99 % utilisation. Process-local, so no sudo and no system change.
**Trade-offs / risks:** path is hard-coded to `/usr/share/vulkan/icd.d/nvidia_icd.json`; newer Vulkan loaders prefer `VK_DRIVER_FILES` (the old name still works with loader 1.3.275). Didn't test (a) or (b), so we can't say they'd fail. **Confirmed later with `vulkaninfo`:** the loader enumerates Intel as device 0, NVIDIA as 1, llvmpipe as 2, and UE4 took device 0.
**How we'll know it was right:** soak test (`scripts/soak_test.sh`) ≥ 10 min with no crash and GPU memory on the RTX.
**Interview soundbite:** "On a hybrid-graphics laptop CARLA silently rendered on the wrong GPU. It still 'worked', just slowly. I caught it because GPU memory didn't move, traced it to Vulkan device selection, and pinned the loader to the NVIDIA driver."

## D-003: Keep NVIDIA driver 595.99.02 (open kernel module) (Phase 0)
**Context:** Bench2Drive reports 470 as most stable for CARLA and some 550s as buggy, but Blackwell (sm_120) requires ≥ 570.
**Options considered:** (a) keep 595 (installed); (b) downgrade to a 570-series driver; (c) run CARLA in Docker.
**Decision:** (a).
**Why:** no driver older than 570 supports this GPU, so the Bench2Drive "use 470" advice can't apply. The 595 driver passed the client/server test and the soak test (see SYSTEM_REPORT). Changing drivers carries real risk (black screen) for no measured benefit.
**Trade-offs / risks:** if CARLA crashes appear during long Bench2Drive runs, suspect the driver first; fallback is (c) or (b).
**How we'll know it was right:** no driver-attributed crashes across the Phase 1 dev-subset runs.
**Interview soundbite:** "The benchmark's recommended driver doesn't support Blackwell, so I measured stability on the newest driver with a soak test instead of following outdated advice."

## D-004: hello_drive counts collisions per actor with a 1 s gap from LAST contact (Phase 0)
**Context:** the collision sensor fires every physics frame while touching something. The first counter merged events by actor *type* with a 1 s window from the *first* contact frame, so one 65 s shove counted as ~60 collisions (91 for one route).
**Options considered:** (a) count raw callbacks; (b) window from first contact; (c) per-actor events, new event only after a > 1 s break in contact.
**Decision:** (c), in `collision_events()` with unit tests.
**Why:** matches the intuitive (and leaderboard-like) meaning of "a collision". Contact duration is kept separately because a long shove is a different failure than a graze.
**Trade-offs / risks:** this is only for Phase 0 smoke testing; Bench2Drive's own infraction counting will replace it from Phase 1.
**How we'll know it was right:** tests in `tests/test_hello_drive.py`; counts look plausible against contact durations.
**Interview soundbite:** "My first metric was off by 20x because the sensor reports per frame, not per event. A unit test for 'one continuous push equals one collision' catches that class of bug."

## D-005: Use Bench2Drive unmodified, as an external tool; our agent lives in our repo (Phase 1)
**Context:** Bench2Drive's README says its assets and code are CC-BY-NC-ND "unless specified otherwise" (individual leaderboard files carry MIT headers from the original CARLA leaderboard). ND = no distributing modified versions. Their README suggests putting agents inside `leaderboard/team_code/`.
**Options considered:** (a) fork Bench2Drive and add our agent/fixes inside it; (b) vendor a copy into our repo; (c) clone it untouched at `~/av/Bench2Drive`, pin the commit, and point the evaluator at our agent file by absolute path.
**Decision:** (c). `eval/run_b2d.sh` sets `PYTHONPATH` and passes `--agent <our file>`; every result records the Bench2Drive commit.
**Why:** keeps our repo cleanly ours (publishable on GitHub) and avoids redistributing modified CC-BY-NC-ND code. It's also better science: the evaluator is provably the official one.
**Trade-offs / risks:** if we ever need an evaluator change (e.g. longer `sleep` on crash-prone runs, as their README suggests), it must stay a local, unpublished patch, documented here. Not legal advice; non-commercial portfolio use fits the NC term.
**How we'll know it was right:** no Bench2Drive files in our git history; results are reproducible from `provenance.txt`.
**Interview soundbite:** "I treated the benchmark as a read-only dependency pinned by commit, so nobody can ask whether I tweaked the scorer."

## D-006: 3-line local patch so the Bench2Drive evaluator runs on Python 3.10 (Phase 1) (amends D-001, D-005)
**Context:** first evaluator smoke test crashed in `route_parser.py:132` with `AttributeError: 'Element' object has no attribute 'getchildren'`. `Element.getchildren()` was removed in Python 3.9, which is the concrete reason behind Bench2Drive's "py3.7/3.8 only" advice. A scan for other 3.9+/numpy-1.24 breakages (`getiterator`, `collections.Mapping`, `time.clock`, `np.float`, `imp`, …) found only 3 `getchildren()` calls on the evaluation path (+1 `np.bool` in the unused `manual_control.py`).
**Options considered:** (a) idempotent local patch `x.getchildren()` → `list(x)`; (b) runtime shim forcing pure-Python ElementTree and re-adding the method; (c) two envs (py3.8 evaluator + py3.10 ML server over ZeroMQ).
**Decision:** (a), chosen by Nitin. `eval/patch_b2d.sh` applies it (only for the audited commit 55831bf); `eval/run_b2d.sh` refuses to run unpatched and logs the local diff in `provenance.txt`.
**Why:** `list(elem)` returns exactly the children `getchildren()` returned, so behaviour is identical and scoring code is untouched. Smallest, most transparent change; keeps one env and in-process inference (D-001).
**Trade-offs / risks:** other 3.10 incompatibilities may hide in code paths only specific scenarios hit (dynamic imports, rare branches). Mitigation: a full pass over the Dev10/dev-subset scenarios before trusting results; any new patch is added to the script and logged here.
**How we'll know it was right:** DummyAgent smoke route runs to a scored result; all dev-subset scenario types load without Python errors.
**Interview soundbite:** "The benchmark said Python 3.7 only. I found the actual cause, a removed XML API in three lines, patched it reproducibly, and logged the diff with every result so the scoring is provably unchanged."

## D-007: Follow the evaluator's dense 1 m route, resampled to uniform 1 m arc length (Phase 1)
**Context:** the leaderboard base class's `set_global_plan` downsamples the route to ~1 point per 50 m (+ junction/lane-change points). Pure pursuit with a 4–20 m look-ahead needs a dense path. The evaluator itself builds the route with `GlobalRoutePlanner(hop_resolution=1.0)` and passes that dense list to `set_global_plan` before downsampling.
**Options considered:** (a) linearly interpolate the sparse 50 m points; (b) keep the dense world-coordinate plan passed to `set_global_plan`; (c) re-trace between sparse points with our own `GlobalRoutePlanner`.
**Decision:** (b), then `planning/route.py::resample_polyline` to exactly 1 m arc-length spacing (dropping the duplicate points where consecutive traces join), plus smoothed signed curvature.
**Why:** (a) cuts corners: a chord between points 50 m apart runs straight across a junction's curve. (c) rebuilds the same thing (b) already gives us. Uniform spacing makes "the point L_d ahead" a lookup, and keeps finite-difference curvature well-conditioned.
**Trade-offs / risks:** uses route information that sparse-route agents (TCP, UniAD…) don't use. Fair across B0–B5 because every run uses the same route input, but noted for the baselines comparison (D-008). Progress tracking uses a windowed projection so overlapping route parts can't capture the ego (tested).
**How we'll know it was right:** low mean |cross-track error| in B0 tick logs; no "skip ahead" jumps in `route_s`.
**Interview soundbite:** "The benchmark hands agents a route thinned to one point every 50 m. Interpolating that cuts junction corners, so I kept the dense route the evaluator traced and resampled it by arc length."

## D-008: Privileged-information policy: ground-truth ego pose + route + speed limit in all runs (Phase 1)
**Context:** the leaderboard's SENSORS track gives agents GNSS/IMU/speedometer. Our research question is about *perceiving the environment* (oracle vs learned BEV), not localisation.
**Options considered:** (a) estimate pose from GNSS+IMU (EKF); (b) use the hero actor's ground-truth transform and posted speed limit in every run; (c) mix per run.
**Decision:** (b) for B0–B5: GT pose from `hero_actor.get_transform()`, speed from the speedometer sensor (legal), dense route (D-007), speed limit from `vehicle.get_speed_limit()`.
**Why:** keeps exactly one variable changing between B3 and B4 (perception). Localisation error would muddy the perception-gap attribution, which is the headline result.
**Trade-offs / risks:** our numbers are **not directly comparable** to sensor-only leaderboard entries. Every results table must say "privileged localisation + route; oracle or learned BEV" (enforced by the config declaration + table label, D-015). Optional extension: GNSS/IMU EKF run ("B4-loc", D-015).
**How we'll know it was right:** failure analysis (Phase 4) can attribute B4 infractions to perception without a localisation confound.
**Interview soundbite:** "I deliberately gave every configuration ground-truth localisation, so the oracle-versus-learned gap measures perception only, and I state that wherever I compare to published numbers."

## D-009: `Planner.plan` / `SafetyLayer.check` accept `bev: BEV | None` (Phase 1)
**Context:** the interface spec types the planner input as `BEV`. B0 has no BEV.
**Options considered:** (a) `BEV | None`; (b) pass an all-zeros BEV; (c) a separate B0 code path bypassing the interface.
**Decision:** (a).
**Why:** an all-zeros grid looks like *valid data* ("no obstacles anywhere") and would silently hide a misconfigured run that forgot its BEV provider. `None` fails loudly if a BEV-using planner gets none. (c) breaks "one interface, swappable implementations".
**Trade-offs / risks:** BEV-using implementations must check for `None`. Small cost.
**How we'll know it was right:** B1+ planners raise immediately if run without a BEV provider.
**Interview soundbite:** "An empty BEV and a missing BEV mean different things, so the type says so."

## D-010: B0 controller/planner starting parameters (Phase 1). To be tuned on the dev subset only
**Context:** B0 needs values before any measurement; every parameter choice is recorded.
**Decision (starting values, `configs/b0.yaml`):** look-ahead L_d = clip(0.8 s · v, 4 m, 20 m); speed cap = posted limit, hard max 20 m/s (72 km/h), 8.33 m/s if unknown; curve speed v ≤ √(a_lat/|κ|) with a_lat = 2.0 m/s²; backward-pass deceleration 2.5 m/s²; PID kp = 0.25, ki = 0.05, kd = 0.02 (derivative on measurement), integral cap 0.3, throttle ≤ 0.75, brake dead-band 0.05; curvature smoothing 5 m.
**Why:** standard textbook ranges: 0.8 s look-ahead ≈ typical pure pursuit time-headway; 2 m/s² ≈ comfortable lateral acceleration (~0.2 g); 2.5 m/s² ≈ comfortable braking. Hard cap 72 km/h because Bench2Drive's Town12/13 include highway-ish roads where an uncapped limit could exceed what a 20 Hz pure pursuit tracks well.
**Trade-offs / risks:** untested in closed loop. Every change after measurement gets a new entry with before/after numbers.
**How we'll know it was right:** B0 on the dev subset: mean |CTE| and lane-invasion counts reasonable; no oscillation in the steer trace.
**Interview soundbite:** "I started from physically motivated defaults (comfortable g-levels, a time-headway look-ahead) and only tuned them on a dev subset, never on the evaluation routes."

## D-011: Vehicle geometry from shift-invariant wheel differences (rear axle = −L/2) (Phase 1)
**Context:** the agent reads wheelbase, rear-axle offset and max steer from `get_physics_control().wheels`. On Dev10 route 2091 (Town12) the read failed the plausibility check every tick: the actor was at (2773.27, 1633.80) but the rear axle was reported at (−226.72, 635.19), i.e. the physics frame was shifted by **exactly (−3000, −1000) m**, i.e. wheel = world + (−3000, −1000) (diagnostic `frame_shift_m` = 3162.3 = √(3000² + 1000²); the shift varies with location, (−3000, −5000) m on route 16390, see D-014). A standalone spawn on Town12 did *not* reproduce it, because large-map streaming/rebasing follows the actor with `role_name="hero"` and the diagnostic car didn't have it. (Lesson: reproduce the exact conditions before rejecting a hypothesis.)
**Options considered:** (a) direct offset `dot(rear_axle − actor_location, forward)`, which breaks under rebasing; (b) estimate and subtract the shift; (c) use only wheel *differences*: wheelbase = |front − rear|, rear offset = −L/2 (actor origin assumed at the axle midpoint); (d) hard-code the MKZ's values.
**Decision:** (c), with config fallback after 20 ticks of implausible reads, and the raw first-tick values logged in each route summary.
**Why:** differences cancel any frame shift, and one formula on every map keeps geometry identical across experiments. Error of the midpoint assumption measured on Town03 (no rebasing): true −1.379 m vs −L/2 = −1.430 m, **5 cm**, negligible for pure pursuit with L_d ≥ 4 m.
**Trade-offs / risks:** assumes the actor origin is near the axle midpoint (true for the MKZ; re-check if the ego blueprint changes).
**How we'll know it was right:** both wiring routes (Town03, Town12) now read L = 2.86 m, rear −1.43 m, δ_max = 70° at tick 0; `source` in every summary JSON says `carla@tick0`.
**Interview soundbite:** "On CARLA's large maps the physics API reports wheel positions in a rebased frame, kilometres off. I caught it because a sanity check failed on one town only, proved it with a round-number offset, and switched to quantities that are invariant to the shift."

## D-012: Frozen 20-route dev subset of the v0.0.4 eval set; report on all 220 and on the 200 held out (Phase 1)
**Context:** tuning on the full 220 evaluation routes would overfit the very routes we report on. Nitin asked for scenario + town diversity, a list committed before any run and never changed, and results on both the full set and the routes outside the dev subset.
**Options considered:** (a) Bench2Drive's Dev10 (10 routes picked by the DriveTransformer authors); (b) random 20; (c) a deterministic greedy selection with ability targets, town caps and minimum quotas.
**Decision:** (c) → `eval/dev20.json` (ids sha256 `b1819d2a…136fc`), made by `eval/make_dev_subset.py` (seed 0). Constraints: 20 distinct scenario types; ability targets Overtaking/Merging/Emergency_Brake/Traffic_Signs ≥ 4, Give_Way ≥ 2 (only 2 types exist); Town12 = 6, Town13 = 3 (min quota = cap), other towns ≤ 2.
**Result:** 20/42 scenario types, 10/12 towns (missing Town01/02, 3 of 220 routes), abilities Merging 7, Traffic_Signs 8, Emergency_Brake 5, Overtaking 5, Give_Way 2. Ids: 334,6673,10791,11658,18868,22983,23469,24519,24906,25134,25538,25613,25727,26023,26370,26828,26872,34183,34436,36792.
**Why:** (a) is only 10 routes and covers 10 types; (b) would mostly draw Town12 and miss abilities. A first draft of (c) without minimum quotas gave only 2 + 2 large-map routes (20 % vs 78 % of the eval set), so quotas were added **before** anything was committed or run.
**Trade-offs / risks:** 20 routes × 1 run is noisy, so tuning decisions should use clear differences, not 1–2 DS points. Large maps are under-represented relative to the eval set (45 % vs 78 %) on purpose, for diversity.
**Rules:** never edited (guarded by `tests/test_dev_subset.py` hash check); all tuning only on these ids; `eval/analyze.py` reports all-220, held-out-200 and dev-20 side by side.
**How we'll know it was right:** dev-20 vs held-out-200 gap stays small after tuning (a large gap = overfitting).
**Interview soundbite:** "I froze a 20-route tuning subset before running anything, hash-checked in the tests, and always report the 200 held-out routes next to the full set, so you can see whether tuning overfitted."

## D-013: CARLA recorder always on, logs zstd-compressed in each results folder (Phase 1)
**Context:** Nitin asked for the CARLA recorder on every evaluation run, with logs saved in each results folder (for replaying failures, the demo video and failure analysis).
**Options considered:** (a) opt-in flag; (b) always on via `eval/run_b2d.sh --record=<out>/recorder`, raw logs; (c) always on + compression.
**Decision:** (c). The launcher passes `--record` unconditionally (the evaluator then calls `start_recorder` per route), and compresses each `.log` with `zstd -3` after the evaluator exits; `provenance.txt` records count and raw → compressed size.
**Measured (Town12 route 16390, 60.05 s sim, ~12 vehicles):** raw 16.1 MB; zstd -3 → 0.91 MB (17.6×) in 0.01 s; zstd -19 → 0.88 MB in 4.7 s (not worth it); decompression is byte-identical.
**Why:** always-on means no evaluation run can lack a replay. Uncompressed, a 220-route run is several GB (≈ 0.27 MB per sim-second with ~12 cars; exact per-run size TBD from B0); ~15+ full runs across B0–B5 × seeds would eat a large slice of the 250 GB project budget for no benefit.
**Trade-offs / risks:** replay needs one `zstd -d` first. A crashed route leaves a partial log (still compressed and kept).
**How we'll know it was right:** every results folder has one `.log.zst` per evaluated route; measured size per full run recorded after B0.
**Interview soundbite:** "Every evaluation run keeps a full CARLA replay of every route, compressed 18×, so any infraction in a results table can be replayed and inspected."

## D-014: Town12 frame-alignment check before the oracle BEV (Phase 1)
**Context:** D-011 showed one CARLA API (physics-control wheel positions) reports in a shifted frame on large maps. The oracle BEV (Phase 2) will rasterise ego, actors' bounding boxes, the route and traffic-light/stop state together, so any other shifted API would corrupt every channel. Nitin asked for the check before Phase 2.
**Method:** `scripts/align_check_agent.py`, a standing-still diagnostic agent run *inside the evaluator* (the shift only appears with the leaderboard-spawned `hero`), on Town12 route 16390 (signalised junction, not in dev20), sampling ticks 1/20/100/400/1000.
**Result (all PASS):** ego vs route start 0.000 m; ego on lane 0.000 m; ego bbox centroid 0.008 m; route on map lanes max 0.155 m (junctions only); route vs XML keypoints max 1.045 m; vehicles to lane centre median 0.097 m (up to 12 vehicles); vehicle bbox centroid max 0.033 m; traffic-light triggers vs stop waypoints max 1.75 m (1,101 lights); stop-sign triggers vs driving lane max 0.80 m (609 signs). Physics wheels shifted by (−3000, −5000) m on this route (vs (−3000, −1000) on route 2091): the shift varies with location, consistent with origin rebasing; D-011 is invariant to it.
**Bug found in the check itself:** a first version queried `map.get_waypoint` with z = 0 and "failed" route-on-map with 1.56 m. Town12 roads sit at z ≈ 340 m; with the real z it's 0.155 m, matching an offline reproduction. **Rule for Phase 2: always keep the real z in map queries on Town12/13.**
**Gap:** 0 pedestrians were present (no pedestrian scenario on this route, and the scenario never triggers while standing still). Walkers use the same actor-transform API verified for vehicles, but this is **not directly measured**. To do: repeat the check during a driving run on a Town12 pedestrian route before the BEV pedestrian channel is trusted.
**Interview soundbite:** "Before building the BEV I verified on the biggest map that every API I'd rasterise from shares one frame. 1,100 traffic lights, 600 stop signs, every vehicle within centimetres. I also found and fixed a z-coordinate bug in my own checker."

## D-015: Privileged-input labelling is mandatory; B4/B5 keep the exact ego pose (labelled) (Phase 1, review)
**Context:** review note: B0–B3 use simulator-truth inputs (exact ego pose, D-008; B1–B3 also the oracle BEV) and must never appear next to sensor-only baselines without saying so. B4 needs an explicit localisation decision.
**Labelling mechanism:** every config must declare `privileged:` from a fixed vocabulary {gt_ego_pose, dense_route, speed_limit, oracle_bev} (`core/config.py`; `load_config` rejects a config without it, and `bev.type: oracle` without `oracle_bev`). `run_b2d.sh` copies the config into each results folder; `analyze.py` and `aggregate_seeds.py` read it back and print the label under the title of every table ("**PRIVILEGED:** … Not comparable to sensor-only Bench2Drive baselines without this label."). Folders without a declaration are labelled "UNKNOWN, do not report". Rule for Phase 3+: any table containing published baselines gets a "privileged inputs" column.
**B4 options considered:** (a) keep exact ego pose (+ dense route, speed limit), learned BEV, labelled privileged-localisation; (b) estimate pose from GNSS + IMU (EKF) in B4.
**Decision:** (a) for B4 and B5. Optional extra run after the main matrix: B4 + GNSS/IMU EKF ("B4-loc"), to measure what realistic localisation costs on top.
**Why:** each matrix row changes one thing . B3 → B4 must change *only* perception, or the headline "perception gap" mixes in localisation error and the failure analysis can't attribute infractions to BEV errors. (b) would answer a different question in the same row.
**Trade-offs / risks:** B4 is still not a sensor-only result, so it's labelled as such; claims about "learned perception" must say "with privileged localisation". B4-loc, if run, tells us how much that label matters.
**How we'll know it was right:** B3 vs B4 differ only in `bev.type` and `privileged` (oracle_bev removed); the config diff is part of the results.
**Interview soundbite:** "Every results table is generated with a privileged-inputs label read from the run's own config, so I can't accidentally compare an oracle-localisation run to a sensor-only leaderboard entry."

## D-016: What a "seed" varies in Bench2Drive, and how multi-seed results are reported (Phase 1, review)
**Finding (read from the code, commit 55831bf):** the evaluator's `--traffic-manager-seed` only calls `traffic_manager.set_random_device_seed`. All scenario randomness (background traffic spawns and blueprints, scenario actors, flows, pedestrian crossings, obstacles) comes from `CarlaDataProvider._rng`, which is a class constant seeded with **2000** and re-created from 2000 in `cleanup()` before every route; nothing in the leaderboard or scenario_runner calls a setter. So "seed k" in an official-style run varies **only the Traffic Manager** (NPC driving randomness) + simulator non-determinism; scenarios are identical across seeds.
**Implemented now:** seed k → `--traffic-manager-seed k`; `provenance.txt` records `tm_seed` and `scenario_rng: 2000 (fixed)`; each seed is analysed separately (`analyze.py` rejects duplicate route ids) and `aggregate_seeds.py` reports mean ± sample std [min–max] per metric and subset, only for subsets every seed covered completely.
**Options considered:** (a) TM seed only (official knob), spread labelled "TM + simulator noise"; (b) vary TM **and** scenario RNG; (c) single official seed, no error bars.
**Decision (Nitin):** (b). Seed k → `--traffic-manager-seed k` and scenario RNG **2000 + k**, so seed 0 = exactly the official protocol (both are Bench2Drive's defaults). Implemented by `eval/run_evaluator.py`, a wrapper that sets `CarlaDataProvider._random_seed` (the class attribute `cleanup()` re-seeds from before every route) and then runs the **unmodified** official evaluator via `runpy`; it appends `scenario_rng_applied: N` to `provenance.txt` from inside the evaluator process. A wrapper instead of `sitecustomize` because Python imports only one `sitecustomize` and it would collide with debugging hooks.
**Reporting:** `aggregate_seeds.py` prints a seed-0 table ("official protocol") and a robustness table (mean ± sample std [min–max] over seeds), only for subsets every seed covered completely.
**Verified (Town03 route 24906, diagnostic agent, scenario fingerprint = blueprint@position of every vehicle/walker):** seed 0 vs a repeat of seed 0 → identical blueprints *and* positions for all 11 actors at ticks 20 and 100 (reproducible); seed 0 vs seed 1 → different blueprints, only 2 of 11 actors shared (likely the route file's fixed scenario actors). Applied seeds read back from each folder: 2000 / 2000 / 2001.
**Trade-offs / risks:** seeds ≠ 0 depart from the official protocol by design, so only seed 0 may be compared with published numbers (and then only with the privileged label, D-015).
**Is seed 0 really the official protocol? (checked in Bench2Drive's own scripts, commit 55831bf)**
- **TM seed:** none of `leaderboard/scripts/run_evaluation.sh`, `run_evaluation_debug.sh`, `run_evaluation_multi_{uniad,vad,tcp,admlp}.sh` passes `--traffic-manager-seed`, so the official runs use the argparse default **0**. They vary only the TM *port* per parallel process (50000 + 150·i), which doesn't affect randomness. ✓ matches our seed 0.
- **Re-seeded per route:** `set_random_device_seed(args.traffic_manager_seed)` is in `_load_and_wait_for_world` (line 286), called for every route (line 332); `CarlaDataProvider.cleanup()` (which re-creates `_rng` from `_random_seed`) is called from `_cleanup()` at the end of every route on all four exit paths (lines 343/389/400/442). So every route starts from the same TM and scenario RNG state, and **route order and the official multi-process split (`tools/split_xml.py`, 8–12 parallel processes) don't change the randomness**. Our sequential single-process run sees the same per-route seeds. ✓
- **Other flags match:** `--repetitions=1`, track SENSORS, `--resume=True`, `--debug=0`, default `--timeout` 600, 20 Hz. Differences that don't touch randomness: we record with the CARLA recorder (theirs passes an empty `--record`), run one process instead of 8–12, and use `-graphicsadapter=0` with the NVIDIA-only Vulkan ICD (D-002).
- **⚠ Route file discrepancy:** the official scripts still default to `leaderboard/data/bench2drive220.xml`, but `docs/v004_update.md` names **`bench2drive_0.0.4_val.xml`** as the v0.0.4 evaluation set behind the current results table. The two are different route sets: 220 routes each, only **2 shared ids**, and those 2 differ in content. We use `bench2drive_0.0.4_val.xml` (D-012), consistent with the v0.0.4 table. Anyone reproducing with Bench2Drive's scripts unchanged evaluates on the *old* set. (Dev10, used only for early wiring tests, is drawn from the old set.)
**Conclusion:** seed 0 = TM seed 0 + scenario RNG 2000 on `bench2drive_0.0.4_val.xml` reproduces the official v0.0.4 protocol's randomness; only seed 0 is compared with published v0.0.4 numbers.
**Interview soundbite:** "Before reporting error bars I checked what the benchmark's seed controls: only the traffic manager, never the scenarios. So my seed k also re-seeds the scenario generator. Seed 0 stays exactly the official protocol, and I verified with actor fingerprints that seed 0 reproduces exactly while seed 1 is a genuinely different scenario."

## D-017: Missing vs not-run routes, and per-route wall-clock timing (Phase 1, review)
**Context:** review notes: (1) `aggregate_seeds.py` blanked any subset with missing routes, so "attempted but N routes crashed after retries" looked like "not run"; (2) record wall-clock per route including map loading, to plan the full matrix.
**Decision 1 (missing vs not run):** `run_matrix.sh` writes `route_set.json` (the intended route ids) into each seed folder *before* running (`eval/write_route_set.py`, refuses to change on resume). `analyze.py` gives each subset a status: `complete`, `attempted, N missing` (intended, no record after retries), `not run` (not in this run's route set), or `partial route set`. Attempted subsets are reported under the **official rule** (missing = 0 in DS/SR, skipped for abilities) with a note listing the missing routes; routes that ended in a simulator/agent crash have records (scored as recorded) and are listed separately. `aggregate_seeds.py` aggregates a subset when every seed attempted all of it ("ok" or "ok, routes missing" + per-seed lists); "not run", "not run in full" (e.g. the all-220 column of a dev-only run) and "not comparable" show no numbers.
**Decision 2 (timing):** `eval/run_evaluator.py` now imports the official evaluator module (instead of `runpy`), wraps `LeaderboardEvaluator.__init__` (startup: CARLA launch + its fixed 30 s sleep) and `_load_and_run_scenario` (world load + scenario build + agent setup + drive + cleanup) with timers, then calls the module's own `main()`. The evaluator's only `__main__` dependency is that guard, so behaviour is unchanged. One JSON line per event in `route_timing.jsonl`. `eval/timing.py` extrapolates **per town** (dev is 45 % large-map routes vs 78 % in the full set) and multiplies by an explicit per-config slowdown factor (unknown factors are flagged, not guessed).
**Status:** B0 dev timing and the seed-allocation proposal are TBD until B0 runs (blocked on `pure_pursuit_steer`).
**Interview soundbite:** "A crashed route and a route you never ran look identical in a results file, so each run records what it intended to run. Missing routes then count as zero under the official rule and are listed, instead of silently disappearing."

