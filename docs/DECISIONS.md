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
**Outcome (Phase 6 review, 2026-12-01):** Right. Every phase ran in the single `av` env (CARLA client, evaluator, PyTorch training, TensorRT 11); no IPC server was ever needed, and the learned BEV ran in-process at U-Net p50 1.9 ms (B4).

## D-002: CARLA launch flags: `VK_ICD_FILENAMES=<nvidia_icd.json> CarlaUE4.sh -RenderOffScreen -nosound` (Phase 0)
**Context:** first launch with `-RenderOffScreen -nosound` worked (client connected, map loaded), but `nvidia-smi` showed 14 MiB used and 0 % utilisation: CARLA was **not rendering on the RTX GPU**. `/proc/<pid>/maps` showed the Vulkan loader had loaded every installed driver (Intel, lvp/llvmpipe, nouveau, NVIDIA), and UE4 picked a non-NVIDIA one.
**Options considered:** (a) `-prefernvidia` flag; (b) PRIME offload env vars (`__NV_PRIME_RENDER_OFFLOAD=1`, `__VK_LAYER_NV_optimus=NVIDIA_only`); (c) `VK_ICD_FILENAMES` pointing only at the NVIDIA ICD; (d) Docker image.
**Decision:** (c), plus `-RenderOffScreen` (headless, sidesteps Wayland) and `-nosound`.
**Why:** (c) is the most direct and verifiable: the Vulkan loader physically can't see any other device, so UE4 has nothing else to pick. Verified: 5,655 MiB on the RTX, 99 % utilisation. Process-local, so no sudo and no system change.
**Trade-offs / risks:** path is hard-coded to `/usr/share/vulkan/icd.d/nvidia_icd.json`; newer Vulkan loaders prefer `VK_DRIVER_FILES` (the old name still works with loader 1.3.275). Didn't test (a) or (b), so we can't say they'd fail. **Confirmed later with `vulkaninfo`:** the loader enumerates Intel as device 0, NVIDIA as 1, llvmpipe as 2, and UE4 took device 0.
**How we'll know it was right:** soak test (`scripts/soak_test.sh`) ≥ 10 min with no crash and GPU memory on the RTX.
**Interview soundbite:** "On a hybrid-graphics laptop CARLA silently rendered on the wrong GPU. It still 'worked', just slowly. I caught it because GPU memory didn't move, traced it to Vulkan device selection, and pinned the loader to the NVIDIA driver."
**Outcome (Phase 6 review, 2026-12-01):** Right. Every benchmark run used these flags: 1,560 reported route-runs (B0–B5, dev × 3 + held-out) with 0 recorded crashes. Limit found later: a *visible* window also needs PRIME offload variables and Low quality, and windowed map loads still crash on Town03 (SYSTEM_REPORT), so the demo renders offscreen.

## D-003: Keep NVIDIA driver 595.99.02 (open kernel module) (Phase 0)
**Context:** Bench2Drive reports 470 as most stable for CARLA and some 550s as buggy, but Blackwell (sm_120) requires ≥ 570.
**Options considered:** (a) keep 595 (installed); (b) downgrade to a 570-series driver; (c) run CARLA in Docker.
**Decision:** (a).
**Why:** no driver older than 570 supports this GPU, so the Bench2Drive "use 470" advice can't apply. The 595 driver passed the client/server test and the soak test (see SYSTEM_REPORT). Changing drivers carries real risk (black screen) for no measured benefit.
**Trade-offs / risks:** if CARLA crashes appear during long Bench2Drive runs, suspect the driver first; fallback is (c) or (b).
**How we'll know it was right:** no driver-attributed crashes across the Phase 1 dev-subset runs.
**Interview soundbite:** "The benchmark's recommended driver doesn't support Blackwell, so I measured stability on the newest driver with a soak test instead of following outdated advice."
**Outcome (Phase 6 review, 2026-12-01):** Right. No driver change was ever needed: 0 recorded crashes in 1,560 reported route-runs, one crash rerun in total (b2_heldout route 3475, D-021).

## D-004: hello_drive counts collisions per actor with a 1 s gap from LAST contact (Phase 0)
**Context:** the collision sensor fires every physics frame while touching something. The first counter merged events by actor *type* with a 1 s window from the *first* contact frame, so one 65 s shove counted as ~60 collisions (91 for one route).
**Options considered:** (a) count raw callbacks; (b) window from first contact; (c) per-actor events, new event only after a > 1 s break in contact.
**Decision:** (c), in `collision_events()` with unit tests.
**Why:** matches the intuitive (and leaderboard-like) meaning of "a collision". Contact duration is kept separately because a long shove is a different failure than a graze.
**Trade-offs / risks:** this is only for Phase 0 smoke testing; Bench2Drive's own infraction counting will replace it from Phase 1.
**How we'll know it was right:** tests in `tests/test_hello_drive.py`; counts look plausible against contact durations.
**Interview soundbite:** "My first metric was off by 20x because the sensor reports per frame, not per event. A unit test for 'one continuous push equals one collision' catches that class of bug."
**Outcome (Phase 6 review, 2026-12-01):** Right for its purpose; superseded as planned by Bench2Drive's infraction counting from Phase 1 on. The per-event idea carried over: we report collisions per km, never raw sensor callbacks.

## D-005: Use Bench2Drive unmodified, as an external tool; our agent lives in our repo (Phase 1)
**Context:** Bench2Drive's README says its assets and code are CC-BY-NC-ND "unless specified otherwise" (individual leaderboard files carry MIT headers from the original CARLA leaderboard). ND = no distributing modified versions. Their README suggests putting agents inside `leaderboard/team_code/`.
**Options considered:** (a) fork Bench2Drive and add our agent/fixes inside it; (b) vendor a copy into our repo; (c) clone it untouched at `~/av/Bench2Drive`, pin the commit, and point the evaluator at our agent file by absolute path.
**Decision:** (c). `eval/run_b2d.sh` sets `PYTHONPATH` and passes `--agent <our file>`; every result records the Bench2Drive commit.
**Why:** keeps our repo cleanly ours (publishable on GitHub) and avoids redistributing modified CC-BY-NC-ND code. It's also better science: the evaluator is provably the official one.
**Trade-offs / risks:** if we ever need an evaluator change (e.g. longer `sleep` on crash-prone runs, as their README suggests), it must stay a local, unpublished patch, documented here. Not legal advice; non-commercial portfolio use fits the NC term.
**How we'll know it was right:** no Bench2Drive files in our git history; results are reproducible from `provenance.txt`.
**Interview soundbite:** "I treated the benchmark as a read-only dependency pinned by commit, so nobody can ask whether I tweaked the scorer."
**Outcome (Phase 6 review, 2026-12-01):** Right. No Bench2Drive file is in our git history; every results folder's `provenance.txt` records the Bench2Drive commit (55831bf) and the local diff (the 3-line D-006 patch only).

## D-006: 3-line local patch so the Bench2Drive evaluator runs on Python 3.10 (Phase 1) (amends D-001, D-005)
**Context:** first evaluator smoke test crashed in `route_parser.py:132` with `AttributeError: 'Element' object has no attribute 'getchildren'`. `Element.getchildren()` was removed in Python 3.9, which is the concrete reason behind Bench2Drive's "py3.7/3.8 only" advice. A scan for other 3.9+/numpy-1.24 breakages (`getiterator`, `collections.Mapping`, `time.clock`, `np.float`, `imp`, …) found only 3 `getchildren()` calls on the evaluation path (+1 `np.bool` in the unused `manual_control.py`).
**Options considered:** (a) idempotent local patch `x.getchildren()` → `list(x)`; (b) runtime shim forcing pure-Python ElementTree and re-adding the method; (c) two envs (py3.8 evaluator + py3.10 ML server over ZeroMQ).
**Decision:** (a), chosen by Nitin. `eval/patch_b2d.sh` applies it (only for the audited commit 55831bf); `eval/run_b2d.sh` refuses to run unpatched and logs the local diff in `provenance.txt`.
**Why:** `list(elem)` returns exactly the children `getchildren()` returned, so behaviour is identical and scoring code is untouched. Smallest, most transparent change; keeps one env and in-process inference (D-001).
**Trade-offs / risks:** other 3.10 incompatibilities may hide in code paths only specific scenarios hit (dynamic imports, rare branches). Mitigation: a full pass over the Dev10/dev-subset scenarios before trusting results; any new patch is added to the script and logged here.
**How we'll know it was right:** DummyAgent smoke route runs to a scored result; all dev-subset scenario types load without Python errors.
**Interview soundbite:** "The benchmark said Python 3.7 only. I found the actual cause, a removed XML API in three lines, patched it reproducibly, and logged the diff with every result so the scoring is provably unchanged."
**Outcome (Phase 6 review, 2026-12-01):** Right. All 1,560 reported route-runs scored under the patched evaluator with no Python errors; `provenance.txt` shows the same 3-line diff every time.

## D-007: Follow the evaluator's dense 1 m route, resampled to uniform 1 m arc length (Phase 1)
**Context:** the leaderboard base class's `set_global_plan` downsamples the route to ~1 point per 50 m (+ junction/lane-change points). Pure pursuit with a 4–20 m look-ahead needs a dense path. The evaluator itself builds the route with `GlobalRoutePlanner(hop_resolution=1.0)` and passes that dense list to `set_global_plan` before downsampling.
**Options considered:** (a) linearly interpolate the sparse 50 m points; (b) keep the dense world-coordinate plan passed to `set_global_plan`; (c) re-trace between sparse points with our own `GlobalRoutePlanner`.
**Decision:** (b), then `planning/route.py::resample_polyline` to exactly 1 m arc-length spacing (dropping the duplicate points where consecutive traces join), plus smoothed signed curvature.
**Why:** (a) cuts corners: a chord between points 50 m apart runs straight across a junction's curve. (c) rebuilds the same thing (b) already gives us. Uniform spacing makes "the point L_d ahead" a lookup, and keeps finite-difference curvature well-conditioned.
**Trade-offs / risks:** uses route information that sparse-route agents (TCP, UniAD…) don't use. Fair across B0–B5 because every run uses the same route input, but noted for the baselines comparison (D-008). Progress tracking uses a windowed projection so overlapping route parts can't capture the ego (tested).
**How we'll know it was right:** low mean |cross-track error| in B0 tick logs; no "skip ahead" jumps in `route_s`.
**Interview soundbite:** "The benchmark hands agents a route thinned to one point every 50 m. Interpolating that cuts junction corners, so I kept the dense route the evaluator traced and resampled it by arc length."
**Outcome (Phase 6 review, 2026-12-01):** Right. Dense-route following worked from B0 on (B0 held-out RC 85.7 %); the windowed projection never captured the ego on overlapping routes. Remains a privileged input, labelled on every table (D-015).

## D-008: Privileged-information policy: ground-truth ego pose + route + speed limit in all runs (Phase 1)
**Context:** the leaderboard's SENSORS track gives agents GNSS/IMU/speedometer. Our research question is about *perceiving the environment* (oracle vs learned BEV), not localisation.
**Options considered:** (a) estimate pose from GNSS+IMU (EKF); (b) use the hero actor's ground-truth transform and posted speed limit in every run; (c) mix per run.
**Decision:** (b) for B0–B5: GT pose from `hero_actor.get_transform()`, speed from the speedometer sensor (legal), dense route (D-007), speed limit from `vehicle.get_speed_limit()`.
**Why:** keeps exactly one variable changing between B3 and B4 (perception). Localisation error would muddy the perception-gap attribution, which is the headline result.
**Trade-offs / risks:** our numbers are **not directly comparable** to sensor-only leaderboard entries. Every results table must say "privileged localisation + route; oracle or learned BEV" (enforced by the config declaration + table label, D-015). Optional extension: GNSS/IMU EKF run ("B4-loc", D-015).
**How we'll know it was right:** failure analysis (Phase 4) can attribute B4 infractions to perception without a localisation confound.
**Interview soundbite:** "I deliberately gave every configuration ground-truth localisation, so the oracle-versus-learned gap measures perception only, and I state that wherever I compare to published numbers."
**Outcome (Phase 6 review, 2026-12-01):** Right. It let the Phase 4 failure analysis attribute B4's infractions to perception and prediction without a localisation confound (D-055). Cost: no sensor-only claim; B4-loc (GNSS/IMU) was never run, so what realistic localisation would cost stays unmeasured.

## D-009: `Planner.plan` / `SafetyLayer.check` accept `bev: BEV | None` (Phase 1)
**Context:** the interface spec types the planner input as `BEV`. B0 has no BEV.
**Options considered:** (a) `BEV | None`; (b) pass an all-zeros BEV; (c) a separate B0 code path bypassing the interface.
**Decision:** (a).
**Why:** an all-zeros grid looks like *valid data* ("no obstacles anywhere") and would silently hide a misconfigured run that forgot its BEV provider. `None` fails loudly if a BEV-using planner gets none. (c) breaks "one interface, swappable implementations".
**Trade-offs / risks:** BEV-using implementations must check for `None`. Small cost.
**How we'll know it was right:** B1+ planners raise immediately if run without a BEV provider.
**Interview soundbite:** "An empty BEV and a missing BEV mean different things, so the type says so."
**Outcome (Phase 6 review, 2026-12-01):** Right. B0 ran with `None` throughout; no BEV-using run ever started without a provider.

## D-010: B0 controller/planner starting parameters (Phase 1). To be tuned on the dev subset only
**Context:** B0 needs values before any measurement; every parameter choice is recorded.
**Decision (starting values, `configs/b0.yaml`):** look-ahead L_d = clip(0.8 s · v, 4 m, 20 m); speed cap = posted limit, hard max 20 m/s (72 km/h), 8.33 m/s if unknown; curve speed v ≤ √(a_lat/|κ|) with a_lat = 2.0 m/s²; backward-pass deceleration 2.5 m/s²; PID kp = 0.25, ki = 0.05, kd = 0.02 (derivative on measurement), integral cap 0.3, throttle ≤ 0.75, brake dead-band 0.05; curvature smoothing 5 m.
**Why:** standard textbook ranges: 0.8 s look-ahead ≈ typical pure pursuit time-headway; 2 m/s² ≈ comfortable lateral acceleration (~0.2 g); 2.5 m/s² ≈ comfortable braking. Hard cap 72 km/h because Bench2Drive's Town12/13 include highway-ish roads where an uncapped limit could exceed what a 20 Hz pure pursuit tracks well.
**Trade-offs / risks:** untested in closed loop. Every change after measurement gets a new entry with before/after numbers.
**How we'll know it was right:** B0 on the dev subset: mean |CTE| and lane-invasion counts reasonable; no oscillation in the steer trace.
**Interview soundbite:** "I started from physically motivated defaults (comfortable g-levels, a time-headway look-ahead) and only tuned them on a dev subset, never on the evaluation routes."
**Outcome (Phase 6 review, 2026-12-01):** Reasonable start. B0 drove: dev DS 55.25 ± 2.19 (3 seeds), held-out 47.37 with RC 85.7 %; its failures were collisions (13.3/km), which is what B1's planner was for, not controller tuning.

## D-011: Vehicle geometry from shift-invariant wheel differences (rear axle = −L/2) (Phase 1)
**Context:** the agent reads wheelbase, rear-axle offset and max steer from `get_physics_control().wheels`. On Dev10 route 2091 (Town12) the read failed the plausibility check every tick: the actor was at (2773.27, 1633.80) but the rear axle was reported at (−226.72, 635.19), i.e. the physics frame was shifted by **exactly (−3000, −1000) m**, i.e. wheel = world + (−3000, −1000) (diagnostic `frame_shift_m` = 3162.3 = √(3000² + 1000²); the shift varies with location, (−3000, −5000) m on route 16390, see D-014). A standalone spawn on Town12 did *not* reproduce it, because large-map streaming/rebasing follows the actor with `role_name="hero"` and the diagnostic car didn't have it. (Lesson: reproduce the exact conditions before rejecting a hypothesis.)
**Options considered:** (a) direct offset `dot(rear_axle − actor_location, forward)`, which breaks under rebasing; (b) estimate and subtract the shift; (c) use only wheel *differences*: wheelbase = |front − rear|, rear offset = −L/2 (actor origin assumed at the axle midpoint); (d) hard-code the MKZ's values.
**Decision:** (c), with config fallback after 20 ticks of implausible reads, and the raw first-tick values logged in each route summary.
**Why:** differences cancel any frame shift, and one formula on every map keeps geometry identical across experiments. Error of the midpoint assumption measured on Town03 (no rebasing): true −1.379 m vs −L/2 = −1.430 m, **5 cm**, negligible for pure pursuit with L_d ≥ 4 m.
**Trade-offs / risks:** assumes the actor origin is near the axle midpoint (true for the MKZ; re-check if the ego blueprint changes).
**How we'll know it was right:** both wiring routes (Town03, Town12) now read L = 2.86 m, rear −1.43 m, δ_max = 70° at tick 0; `source` in every summary JSON says `carla@tick0`.
**Interview soundbite:** "On CARLA's large maps the physics API reports wheel positions in a rebased frame, kilometres off. I caught it because a sanity check failed on one town only, proved it with a round-number offset, and switched to quantities that are invariant to the shift."
**Outcome (Phase 6 review, 2026-12-01):** Right. Geometry read `carla@tick0` on every map in every run; the Town12/13 frame shift never reached the controller.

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
**Outcome (Phase 6 review, 2026-12-01):** Right, and it earned its keep: dev20 was consistently optimistic vs held-out for the tuned stacks (B1 64.6 vs 51.3; B3 63.9 vs 50.8) and pessimistic for B4 relative to B3 (dev ΔDS −7.5 vs held-out +1.0, D-055). Without the held-out 200, Phase 4 would have reported a perception gap that isn't there.

## D-013: CARLA recorder always on, logs zstd-compressed in each results folder (Phase 1)
**Context:** Nitin asked for the CARLA recorder on every evaluation run, with logs saved in each results folder (for replaying failures, the demo video and failure analysis).
**Options considered:** (a) opt-in flag; (b) always on via `eval/run_b2d.sh --record=<out>/recorder`, raw logs; (c) always on + compression.
**Decision:** (c). The launcher passes `--record` unconditionally (the evaluator then calls `start_recorder` per route), and compresses each `.log` with `zstd -3` after the evaluator exits; `provenance.txt` records count and raw → compressed size.
**Measured (Town12 route 16390, 60.05 s sim, ~12 vehicles):** raw 16.1 MB; zstd -3 → 0.91 MB (17.6×) in 0.01 s; zstd -19 → 0.88 MB in 4.7 s (not worth it); decompression is byte-identical.
**Why:** always-on means no evaluation run can lack a replay. Uncompressed, a 220-route run is several GB (≈ 0.27 MB per sim-second with ~12 cars; exact per-run size TBD from B0); ~15+ full runs across B0–B5 × seeds would eat a large slice of the 250 GB project budget for no benefit.
**Trade-offs / risks:** replay needs one `zstd -d` first. A crashed route leaves a partial log (still compressed and kept).
**How we'll know it was right:** every results folder has one `.log.zst` per evaluated route; measured size per full run recorded after B0.
**Interview soundbite:** "Every evaluation run keeps a full CARLA replay of every route, compressed 18×, so any infraction in a results table can be replayed and inspected."
**Outcome (Phase 6 review, 2026-12-01):** Right. Every reported route has a replay; they powered the failure analysis, `scripts/view_replay.sh`, and the Phase 6 demo video. A 200-route held-out run is ~1 GB including replays.

## D-014: Town12 frame-alignment check before the oracle BEV (Phase 1)
**Context:** D-011 showed one CARLA API (physics-control wheel positions) reports in a shifted frame on large maps. The oracle BEV (Phase 2) will rasterise ego, actors' bounding boxes, the route and traffic-light/stop state together, so any other shifted API would corrupt every channel. Nitin asked for the check before Phase 2.
**Method:** `scripts/align_check_agent.py`, a standing-still diagnostic agent run *inside the evaluator* (the shift only appears with the leaderboard-spawned `hero`), on Town12 route 16390 (signalised junction, not in dev20), sampling ticks 1/20/100/400/1000.
**Result (all PASS):** ego vs route start 0.000 m; ego on lane 0.000 m; ego bbox centroid 0.008 m; route on map lanes max 0.155 m (junctions only); route vs XML keypoints max 1.045 m; vehicles to lane centre median 0.097 m (up to 12 vehicles); vehicle bbox centroid max 0.033 m; traffic-light triggers vs stop waypoints max 1.75 m (1,101 lights); stop-sign triggers vs driving lane max 0.80 m (609 signs). Physics wheels shifted by (−3000, −5000) m on this route (vs (−3000, −1000) on route 2091): the shift varies with location, consistent with origin rebasing; D-011 is invariant to it.
**Bug found in the check itself:** a first version queried `map.get_waypoint` with z = 0 and "failed" route-on-map with 1.56 m. Town12 roads sit at z ≈ 340 m; with the real z it's 0.155 m, matching an offline reproduction. **Rule for Phase 2: always keep the real z in map queries on Town12/13.**
**Gap:** 0 pedestrians were present (no pedestrian scenario on this route, and the scenario never triggers while standing still). Walkers use the same actor-transform API verified for vehicles, but this is **not directly measured**. To do: repeat the check during a driving run on a Town12 pedestrian route before the BEV pedestrian channel is trusted.
**Gap closed (2026-11-24, before the BEV pedestrian channel was built):** `scripts/diag/walker_align_agent.py` (B0 driving + walker measurements every 5 ticks) on Town12 route 10791 (VehicleTurningRoutePedestrian, seed 0, the b0_dev_v2 dev route; drove identically: DS 36). One scenario walker, 149 visible samples (26 while walking; 9 hidden-spawn samples correctly skipped): bbox centre vs origin **0.000 m**; xy distance to the nearest map lane of any type median **0.00 m**, max **1.36 m** (Sidewalk 119, Parking 13, Driving 13, Shoulder 4 samples: it crosses the road); height above the lane surface constant **1.10 m** (origin at mid-body + kerb), so no vertical or horizontal frame offset; closest approach to the ego 0.48 m. **PASS: walkers share the ego/map frame on Town12.** Evidence: `docs/evidence/D-014_walkers_town12_route10791.json`.
**Interview soundbite:** "Before building the BEV I verified on the biggest map that every API I'd rasterise from shares one frame. 1,100 traffic lights, 600 stop signs, every vehicle within centimetres. I also found and fixed a z-coordinate bug in my own checker."
**Outcome (Phase 6 review, 2026-12-01):** Right. No frame-alignment bug was found in the oracle BEV in later phases (BEV videos and the Phase 4 oracle-vs-learned comparisons on Town12/13); the real-z rule was kept.

## D-015: Privileged-input labelling is mandatory; B4/B5 keep the exact ego pose (labelled) (Phase 1, review)
**Context:** review note: B0–B3 use simulator-truth inputs (exact ego pose, D-008; B1–B3 also the oracle BEV) and must never appear next to sensor-only baselines without saying so. B4 needs an explicit localisation decision.
**Labelling mechanism:** every config must declare `privileged:` from a fixed vocabulary {gt_ego_pose, dense_route, speed_limit, oracle_bev} (`core/config.py`; `load_config` rejects a config without it, and `bev.type: oracle` without `oracle_bev`). `run_b2d.sh` copies the config into each results folder; `analyze.py` and `aggregate_seeds.py` read it back and print the label under the title of every table ("**PRIVILEGED:** … Not comparable to sensor-only Bench2Drive baselines without this label."). Folders without a declaration are labelled "UNKNOWN, do not report". Rule for Phase 3+: any table containing published baselines gets a "privileged inputs" column.
**B4 options considered:** (a) keep exact ego pose (+ dense route, speed limit), learned BEV, labelled privileged-localisation; (b) estimate pose from GNSS + IMU (EKF) in B4.
**Decision:** (a) for B4 and B5. Optional extra run after the main matrix: B4 + GNSS/IMU EKF ("B4-loc"), to measure what realistic localisation costs on top.
**Why:** each matrix row changes one thing . B3 → B4 must change *only* perception, or the headline "perception gap" mixes in localisation error and the failure analysis can't attribute infractions to BEV errors. (b) would answer a different question in the same row.
**Trade-offs / risks:** B4 is still not a sensor-only result, so it's labelled as such; claims about "learned perception" must say "with privileged localisation". B4-loc, if run, tells us how much that label matters.
**How we'll know it was right:** B3 vs B4 differ only in `bev.type` and `privileged` (oracle_bev removed); the config diff is part of the results.
**Interview soundbite:** "Every results table is generated with a privileged-inputs label read from the run's own config, so I can't accidentally compare an oracle-localisation run to a sensor-only leaderboard entry."
**Outcome (Phase 6 review, 2026-12-01):** Right. Every table and figure in the README carries the PRIVILEGED label from the run's own config; B3 → B4 differs only in `bev.type` and `privileged` (oracle_bev → hd_map).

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
**Outcome (Phase 6 review, 2026-12-01):** Right. Seed 0 = official protocol for every held-out run; dev × 3 seeds gave the seed spread used to judge noise (e.g. B4 dev DS 54.3–58.5, the yardstick for D-056's rule).

## D-017: Missing vs not-run routes, and per-route wall-clock timing (Phase 1, review)
**Context:** review notes: (1) `aggregate_seeds.py` blanked any subset with missing routes, so "attempted but N routes crashed after retries" looked like "not run"; (2) record wall-clock per route including map loading, to plan the full matrix.
**Decision 1 (missing vs not run):** `run_matrix.sh` writes `route_set.json` (the intended route ids) into each seed folder *before* running (`eval/write_route_set.py`, refuses to change on resume). `analyze.py` gives each subset a status: `complete`, `attempted, N missing` (intended, no record after retries), `not run` (not in this run's route set), or `partial route set`. Attempted subsets are reported under the **official rule** (missing = 0 in DS/SR, skipped for abilities) with a note listing the missing routes; routes that ended in a simulator/agent crash have records (scored as recorded) and are listed separately. `aggregate_seeds.py` aggregates a subset when every seed attempted all of it ("ok" or "ok, routes missing" + per-seed lists); "not run", "not run in full" (e.g. the all-220 column of a dev-only run) and "not comparable" show no numbers.
**Decision 2 (timing):** `eval/run_evaluator.py` now imports the official evaluator module (instead of `runpy`), wraps `LeaderboardEvaluator.__init__` (startup: CARLA launch + its fixed 30 s sleep) and `_load_and_run_scenario` (world load + scenario build + agent setup + drive + cleanup) with timers, then calls the module's own `main()`. The evaluator's only `__main__` dependency is that guard, so behaviour is unchanged. One JSON line per event in `route_timing.jsonl`. `eval/timing.py` extrapolates **per town** (dev is 45 % large-map routes vs 78 % in the full set) and multiplies by an explicit per-config slowdown factor (unknown factors are flagged, not guessed).
**Status:** B0 dev timing and the seed-allocation proposal are TBD until B0 runs (blocked on `pure_pursuit_steer`).
**Interview soundbite:** "A crashed route and a route you never ran look identical in a results file, so each run records what it intended to run. Missing routes then count as zero under the official rule and are listed, instead of silently disappearing."
**Outcome (Phase 6 review, 2026-12-01):** Right. Every reported subset reached status `complete`; no route went missing silently.

## D-018: Results immutability and the scratch folder (Phase 1)
**Context:** new rule from Nitin: results of real runs (B0–B5, or any run cited in docs) are never deleted or overwritten without asking; diagnostic/plumbing runs live in `results/scratch/`, which may be cleared freely.
**Options considered:** (a) convention only (documented rule); (b) enforcement in the tools: naming/location policy + finalization (checksum manifest + read-only) + refusals in every writer.
**Decision:** (b).
- **Moved** to `results/scratch/`: align_town12, smoke_dummy (not on Nitin's list but a DummyAgent diagnostic), wiring_geom_2091, wiring_geom_25378, wiring_smoke, wiring_smoke_turn, wiring_smoke_turn2, plumbing_matrix, plumbing_timing, seedcheck, seedcheck_repeat. **Kept** in place: `results/phase0/` (cited Phase 0 measurements, SYSTEM_REPORT).
- **Evidence for decisions** whose run folders are now in scratch was **copied** into git: `docs/evidence/D-014_align_check_town12_route16390.json`, `docs/evidence/D-016_fingerprint_{seed0,seed0_repeat,seed1}.json` + `D-016_fingerprint_provenance.txt`.
- **Location policy** (`run_b2d.sh`): output only under `results/scratch/…` or `results/b0…b5…/`; real runs need a config and refuse `EXTRA_PYTHONPATH` injection; default `--out` is scratch. `run_matrix.sh`: `--name` must be `b<k>_<label>` (real) or `scratch/<label>`; `--config none` and `--set ids:` only in scratch.
- **Finalization:** when all seeds of a real run finish, `run_matrix.sh` calls `eval/finalize_run.sh`: `MANIFEST.sha256` of every file + `FINALIZED.txt` (date, commit) + `chmod -R a-w`. `eval/verify_run.sh` re-checks checksums and lists files added later. `run_b2d.sh`, `run_matrix.sh`, `analyze.py` and `aggregate_seeds.py` refuse to write into a finalized run (re-analysis goes to scratch via `--out`).
- **Fixed a latent violation:** `scripts/soak_test.sh` used to write its first runs into `results/phase0/hello_*.json`, so a rerun would have overwritten the cited Phase 0 results. It now writes only to `results/scratch/soak`.
**Verified:** 9 refusal paths (outside results/, real run without config, injection into a real run, writing into a finalized run via run_b2d/run_matrix/analyze, bad name, `--config none`/`ids:` with a real name) all exit non-zero with a clear message; finalize → verify OK → write and delete fail with "Permission denied" → tampered file detected (exit 1) → finalize refuses scratch.
**Trade-offs / risks:** retrying missing routes of a finalized run needs Nitin to unlock it (`chmod -R u+w`), which is intended. Read-only doesn't stop `rm -rf` by the owner after a chmod, so the manifest is the record of truth.
**Rerun rule (Nitin, 2026-11-24):** if a finalized run turns out to have a bug (in the agent, the launcher or the analysis that produced it), it is **never unlocked**. Instead it is rerun under a **new name** with a version suffix (`b0_dev` → `b0_dev_v2` → `b0_dev_v3` …), and the reason is recorded in two places: (1) a new DECISIONS entry naming the bug, the commit that fixed it, and which numbers changed; (2) a `SUPERSEDES.txt` in the new run folder pointing at the old run and that entry. The old run stays read-only as the record of what was reported before the fix; tables and the README cite only the latest version. (`run_matrix.sh`'s naming pattern `b<k>_<label>` already accepts `_v2`, `_v3`.)
**Interview soundbite:** "Every finished experiment folder is checksummed and made read-only by the pipeline itself, so a results table can't silently change after the fact."
**Outcome (Phase 6 review, 2026-12-01):** Right. All B0–B5 runs are finalized and checksummed (`MANIFEST.sha256`); none was edited, and reruns used new names (b0_dev_v2, b1_dev_v2–v4). Diagnostics stayed in `results/scratch/`.

## D-019: Which published baselines are comparable (route file + evidence), and what to do with old-file-only numbers (Phase 1)
**Context:** new rule: compare only like with like. Bench2Drive has two different 220-route files (D-016: `bench2drive220.xml`, the older set, and `bench2drive_0.0.4_val.xml`, ours; only 2 shared ids). Every baseline number must carry its route file (with a source link) and a privileged label; never mix files in one table.
**Findings (machine-readable in `eval/baselines.json`, guarded by `tests/test_baselines.py`):**
1. **Bench2DriveZoo UniAD/VAD (README: UniAD-Base 45.81/16.36, UniAD-Tiny 40.73/13.18, VAD 42.35/15.00) → `bench2drive220.xml`, verified.** The README's linked eval JSONs (`analysis/*.json`, identical on branches `uniad/vad` 498c1f7 and `uniad/vad-0.0.4` d9caa0a) contain only route ids from `bench2drive220.xml` (218/218, 215/215, 213/213; the 2 hits in the 0.0.4 file are the 2 shared ids), and recomputing DS/SR under the official rule (missing = 0) reproduces the README exactly. The `-0.0.4` branch was never re-evaluated.
2. **Bench2Drive v0.0.3 table** (`assets/benchmark_v3.jpg`) → `bench2drive220.xml` (same UniAD/VAD numbers as 1; predates the new file).
3. **Bench2Drive v0.0.4 table** (README + `docs/v004_update.md`, 10 rows: LEAD 95.59, SimLingo 86.55, Drive-π0 69.71, DriveTransformer 60.20, DriveAdapter 54.96, ThinkTwice 52.84, TCP 51.44, UniAD 38.69, VAD 38.65, AD-MLP 35.39) → `bench2drive_0.0.4_val.xml` **per the authors' statement**: since the 0.0.4 release commit (7ec25d1) the table sits directly under "new evaluation set … bench2drive_0.0.4_val.xml" as "2. Results". **No per-route evidence is published**, so this is weaker than (1). Supporting evidence: **every one of the 10 rows differs from both the v0.0.3 table and the method's own paper** (e.g. SimLingo paper 85.07 → 86.55; Drive-π0 55.85 → 69.71; DriveTransformer 63.46 → 60.20; LEAD paper's TFv6 95.2 → 95.59), so they were re-measured, not copied. The latest commit (55831bf) also corrected "220 routes (44 scenarios × 5)" to "220 routes". We had counted 42 distinct types in that file (D-012).
4. **Method papers** (LEAD arXiv 2512.20563v2, SimLingo 2503.09594v1, DriveMoE/Drive-π0 2505.16278v2, DriveTransformer 2503.07656v2) say "official 220 routes" without naming a file, and all were published before `bench2drive_0.0.4_val.xml` existed (released 2026-08-11) → `bench2drive220.xml`, **inferred from dates**.
5. Ambiguity: the v0.0.4 "LEAD" row (95.59) doesn't say whether it is the LEAD paper's student (TFv6) or its expert.
6. Relevant protocol caveats from "Comfortably Stuck" (arXiv 2610.21741, BMW/TUM/TU Wien, Oct 2026): Bench2Drive's default PID controller overrides the model's steering in many frames (UniAD's Dev10 DS 53.42 → 19.76 when removed); the official Comfort metric has implementation errors (10 Hz assumed vs 20 Hz logging; degrees vs radians). **We won't compare on Comfort**, and we'll note the controller caveat next to UniAD/VAD.
**Privileged labels:** all baselines are sensor-based end-to-end policies at test time ("per method paper"; AD-MLP uses ego state only). Ours is privileged (D-015). Every comparison table states both.
**Decision:** the Phase 3 baselines table uses **only the 10 v0.0.4 rows**, each tagged "route file: bench2drive_0.0.4_val.xml (authors' statement), privileged: sensor-based E2E", next to **our seed-0** result (official protocol, D-016) with our privileged label. Old-file numbers (1, 2, 4) never share a table with ours.
**Proposal for old-file-only baselines:** **leave them out** rather than also running our stack on `bench2drive220.xml`. Every method family with an old-file number also has a re-measured v0.0.4 number; the old-file-only entries are variants (UniAD-Tiny, TCP-ctrl, TCP-traj w/o distillation, SimLingo-BASE, DriveMoE, TFv5, HiP-AD…) that don't serve our research questions, and an extra 220-route run per configuration costs TBD hours (B0 timing pending). Revisit only if a baseline we need lacks a v0.0.4 number. **Confirmed by Nitin (2026-11-24): leave them out.**
**Our controls vs Bench2Drive's default PID controller (Nitin's check, 2026-11-24):**
- The steering override described in arXiv 2610.21741 lives in **Bench2DriveZoo's baseline agents**, not in the evaluator: `team_code/pid_controller.py::PIDController.control_pid` (branch `uniad/vad`, 498c1f7) replaces the model's aim angle with the route-target angle when `use_target_to_aim = |angle_target| < |angle|` (lines 77–80); `uniad_b2d_agent.py` imports it (line 16) and calls it every step (line 377).
- **Our agent never uses it.** Our repo imports from Bench2Drive only `AutonomousAgent`, `Track` (leaderboard) and `CarlaDataProvider` (scenario_runner); nothing from any `team_code`. `ModularAgent.run_step` returns `carla.VehicleControl(steer, throttle, brake)` built from our own `PurePursuitPID` (`agent/b2d_agent.py:145, 165`). In the evaluator, `AutonomousAgent.__call__` only sets `manual_gear_shift = False`, `AgentWrapper.__call__` returns it unchanged, and `ScenarioManager._tick_scenario` applies it with `ego.apply_control(ego_action)` (line 199). No PID, steering clamp or override exists anywhere in `leaderboard/` or `scenario_runner/srunner/scenariomanager/`.
- **One exception, by design, for every agent alike:** the **ControlLoss** scenario's `AddNoiseToRouteEgo` behaviour (`atomic_behaviors.py`, only used by `control_loss.py`) runs in `scenario_tree.tick_once()` (line 203) *after* our `apply_control`, reads the ego's control, adds Gaussian noise to steer and throttle, and re-applies it (the last `apply_control` before the world tick wins). Affects 9 of 220 routes, 1 dev route (23469). This is the scenario's intended challenge, not a controller override.
- **Runtime confirmation (b0_dev seed 1, all 20 dev routes; `scripts/check_applied_controls.py`):** the CARLA recorder's per-frame ego controls (what the car actually received) vs our tick logs (what `run_step` returned). The recorder starts 11 frames before the agent's first tick (12 on the three 4,000-tick routes), so sequences are aligned at lag 11. **19/20 routes match on every frame with max |difference| = 0.0** in steer, throttle and brake (26,447 frames). The exception is **ControlLoss route 23469**: 34 of 370 frames differ (steer ≤ 0.10, throttle ≤ 0.053, **brake never**), in **three contiguous bursts of 11–12 frames** (≈ 0.6 s each, at ≈ 5.0 s, 9.4 s and 12.8 s), which is exactly `AddNoiseToRouteEgo`'s behaviour. Evidence: `docs/evidence/D-019_control_check_b0_dev_seed1.json`.
**Not changed:** no route file, and not the dev subset (D-012).
**Interview soundbite:** "Bench2Drive quietly has two different 220-route sets. I traced every baseline number to its route file, down to matching route IDs in the published eval JSONs where they exist, and I only compare against numbers measured on the same file as mine."
**Outcome (Phase 6 review, 2026-12-01):** Right, and Phase 6 tightened it: the README splits published numbers by route file. TCP 51.44 is plain TCP on bench2drive_0.0.4_val.xml (Bench2Drive v0.0.4 doc); the 40.70 often quoted is TCP* (expert feature distillation) from the Bench2Drive paper on the original 220 routes, and so can't share a table with ours. TF++ 84.21 / PDM-Lite 97.02 (arXiv 2412.09602, Dec 2024) are also old-file numbers.

## D-020: Our own comfort metrics from the tick logs, instead of Bench2Drive's Comfort (Phase 1)
**Context:** Bench2Drive's Comfort metric has implementation errors (arXiv 2610.21741: assumes 10 Hz vs CARLA's 20 Hz, yaw degrees treated as radians, time segments that reward standing still), so we don't compare on it (D-019). Nitin asked for our own longitudinal/lateral jerk and peak lateral acceleration with correct units, unit-tested on synthetic trajectories with known jerk.
**Options considered:** (a) finite differences on 20 Hz signals; (b) moving-average smoothing + finite differences; (c) Savitzky–Golay derivative filter (local cubic least squares).
**Decision:** (c), `eval/comfort.py`: window 0.55 s (11 samples at 20 Hz), cubic fit, `mode="interp"`. dt is read from the logged `t` (non-uniform or duplicate timestamps are rejected); yaw is logged in **radians** and unwrapped. a_lon = dv/dt, j_lon = d²v/dt², a_lat = v·ψ̇ (planar kinematics), j_lat = d(a_lat)/dt. Per route: p95 and max of |a_lat|, |j_lon|, |j_lat| (+ max |a_lon|). **p95 is the headline**; max is dominated by one-frame collision impulses.
**Why:** a jerk is a 2nd derivative of speed, and finite differences at 20 Hz amplify sensor noise twice. SG returns the exact derivatives of any polynomial up to cubic (so tests with known jerk are exact) while damping noise.
**Verified (`tests/test_comfort.py`, 8 tests):** constant jerk 0.8 m/s³ recovered to 1e-9 including edges; circle v = 10 m/s, R = 50 m → a_lat = 2.0 m/s², j_lat = 0; clothoid κ = c·s → j_lat = c·v³ = 1.0 m/s³; right turn → a_lat > 0 (CARLA sign); same trajectory at 20 Hz and 10 Hz → same jerk (the official metric's bug); yaw crossing ±π → no spike; 1 cm/s noise → ≥ 10× lower p95 jerk than finite differences; bad sampling rejected.
**First values (b0_dev, PRELIMINARY: written to `results/scratch/comfort_b0_dev/` until the re-analysis location is decided):** median over routes, mean ± std over 3 seeds: p95 |a_lat| 1.46 ± 0.04 m/s² (max 2.16, consistent with B0's a_lat cap of 2.0 m/s², D-010); p95 |j_lat| 1.08 ± 0.22 m/s³; **p95 |j_lon| 11.2 ± 1.0 m/s³** (max 53), driven by the PID's throttle/brake switching and collision impacts. That's a target for MPC with jerk limits (Phase 2).
**Interview soundbite:** "The benchmark's comfort score had unit bugs, so I computed jerk myself with a Savitzky–Golay derivative filter, unit-tested on clothoids and constant-jerk profiles, and checked the lateral numbers against the planner's own acceleration cap."


**Update (Phase 2, B2; Nitin's call): moving-only p95 is the headline for comparing configs.** The whole-route p95 counts standstill samples (≈ 0 jerk), so a config that stalls more looks more comfortable: b1_dev_v4 moves 31 % of the time (median over route-runs) vs b0_dev_v2 94 %. New headline: p95 over samples with speed > 1 m/s (`eval/comfort.py` `p95_moving_abs_*`; derivatives still on the full gap-free signal, only the percentile is restricted; test: the moving p95 is unchanged when a standstill is lengthened). The whole-route p95 stays alongside for continuity. Comparison tool: `eval/compare_control.py` (paired route-runs, median over route-runs of per-route p95s). Baseline, dev20 × 3 seeds (`results/analysis/b1_dev_v4/a1_compare_control_vs_b0_dev_v2/`):
| median over 60 route-runs | B0 `b0_dev_v2` | B1 `b1_dev_v4` |
|---|---|---|
| p95 \|a_lat\| moving (whole) m/s² | 1.73 (1.45) | 0.12 (0.04) |
| p95 \|j_lon\| moving (whole) m/s³ | 14.2 (10.7) | 3.6 (2.2) |
| p95 \|j_lat\| moving (whole) m/s³ | 1.67 (1.00) | 0.31 (0.11) |
| moving fraction | 0.94 | 0.31 |
**Limits:** moving-only removes the standstill dilution but not route coverage: B1 never drives the parts of routes beyond where it stalls (often junction turns), so B0 vs B1 still compares different road. B1 vs B2 has similar coverage (same planner), which is where these metrics are meant to be used. The 1 m/s cut also drops the last metre or so of each stop, where the end-of-braking jerk sits; stop behaviour is measured separately (stop overshoot, `eval/compare_control.py`).
**Outcome (Phase 6 review, 2026-12-01):** Right. The moving-only p95 jerk separated controllers where Bench2Drive's Comfort wouldn't: it showed B2's MPC is smoother while scoring lower (D-046).

## D-021: Simulator crashes: one retry on a fresh CARLA, and at most 10 routes per CARLA process (Phase 1)
**Status:** approved by Nitin 2026-11-24 (retry rule); chunking added at his request, with N set from the data below. Applies from b0_dev_v2 onward; b0_dev stays finalized as is (seed-0 DS 56.22 with the crash counted as 0).
**Context:** in b0_dev, route 24906 (Town03) segfaulted CARLA (signal 11) inside `load_world` in **2 of 3 seeds**, both times as the **20th route in one CARLA process**, right after 25727 (Town04). The two crashes were scored differently: in seed 0 the evaluator **recorded** `Failed - Simulation crashed` (route = 0, ≈ 1.05 DS lost); in seed 2 the evaluator process aborted (`carla::client::TimeoutException`) before recording, so the old resume re-ran it on a fresh CARLA, where it ran normally (DS 20.91, as in seed 1). Same fault, different score, depending only on where the client noticed it.
**Crash diagnosis (evidence: `docs/evidence/D-021_crash_24906.json`; tools: `scripts/diag/`):**
- No kernel OOM-killer or NVIDIA Xid messages in the journal around either crash (dmesg itself is restricted for our user; no core dump, since apport drops unpackaged binaries).
- **Not GPU memory:** VRAM was logged at 1 Hz during a rerun that crashed again: **6.4 GB at the moment of the crash**, 8.2 GB peak during that run, out of 12 GB.
- **Not the town transition itself:** a fresh CARLA loading Town04 → Town03 crashed **0 of 8** times.
- **Bare map loads did not reproduce it:** the exact 20-town dev sequence of `load_world` calls (no traffic, agent or recorder) on one CARLA process ran **3 × 20 loads with 0 crashes** (76 bare loads in total). They did show memory building up within one process: VRAM 8.3 → 10.3–10.5 GB and RSS ≈ 10 → 12–14.7 GB after 20 loads. The slowest load was 41.8 s (Town13).
- **The real evaluator sequence does reproduce it:** rerunning B0 dev seed 0 unchunked crashed on 24906 again (3 crashes in 4 unchunked runs of this sequence). Every run of 24906 on a fresher process (resume, retry, or a 10-route chunk) succeeded: 0 crashes in 4.
- **Conclusion:** a CARLA-internal fault that depends on state built up from *running routes* (actors, sensors, recorder) in one long-lived server, triggered when loading Town03 after ~19 routes. Not reproducible on a fresh server. Per Nitin, the investigation stops here.
**What the official tooling does:** Bench2Drive's resume (`leaderboard/utils/route_indexer.py::validate_and_resume`, lines 72–95) rewinds to the **first** record with status `Failed`, `Failed - Simulation crashed` or `Failed - Agent crashed`, and re-runs and **overwrites** everything from there. So the evaluator intends crashed routes to be re-run, but its mechanism would also re-run agent crashes and drop first attempts.
**Decision:**
1. **Parts, not resume.** `run_matrix.sh` runs each seed as a sequence of evaluator invocations, `seed<k>/part<NN>/`, each a **fresh CARLA** with an explicit list of routes that have no record yet (`eval/seed_progress.py`). Bench2Drive's `--resume` is never relied on.
2. **Chunking: at most `--chunk 10` routes per CARLA process (default).** Chosen from the data: crashes happened only at the 20th route of one process, and never on fresh processes. 10 halves the longest process lifetime while costing one extra restart per 10 routes. **Measured restart cost: 33.7 s** per extra part (3.6 s teardown/launch gap + the evaluator's fixed 30.1 s startup), measured on `scratch/chunk10` (B0 dev seed 0 in 2 parts: 11.8 min vs 11.1 min unchunked, no crash, DS 57.27). Cost on the plan: ≈ 12 min per full 220-route seed, ≈ 0.6 min per dev seed; **+1.5 h** on the revised seed plan.
3. **One retry of simulator crashes (backup).** After a seed's parts finish, routes whose first attempt is exactly `Failed - Simulation crashed` are re-run **once** into `seed<k>/retry1/` on a fresh CARLA, with the same seed (the scenario RNG is reset per route). `analyze.py` uses the retry's record in place of the crashed one, and only for that status. Both attempts stay on disk unmodified. A route that crashes again scores 0.
4. **Unrecorded crashes** (the evaluator dies before writing a record) get the same treatment: the next part offers the route once more; a route started twice without a record is not offered again and counts as missing (0). They are detected from repeated `Preparing RouteScenario_<id>` lines across the seed's first-attempt logs.
5. **Never retried:** `Failed - Agent crashed` (our code raised) and every driving outcome (TickRuntime, timeouts, blocked).
6. **Always reported:** every analysis table lists retried routes, routes still crashed after retry, and unrecorded crash reruns. A retried route is flagged in the seed-0 "official protocol" table, since a retry is not the official single pass.
**Why:** a crash inside `load_world` happens before the agent drives a metre, so it carries no information about the stack. Scoring it 0 adds noise that depends on how long CARLA has been running, not on our agent. Chunking prevents most such crashes; the retry absorbs the rest, and both remain visible.
**Trade-offs / risks:** a crash *during* driving could correlate with what the agent does (e.g. a physics blow-up after a collision); a retry then gives the agent a second chance. Mitigation: retries are always listed, and if a retry ever changes a headline comparison, both numbers are reported. Chunk boundaries add ~34 s each.
**Verified:** `tests/test_analyze.py` (retry replaces only `Simulation crashed`; a crash after the retry stays 0; the first attempt's file is untouched; unrecorded reruns detected) and `tests/test_seed_progress.py` (route-file order, chunking, one more attempt for unrecorded crashes, retry folders excluded). End to end: `scratch/crashcheck_nochunk` seed 0 crashed on 24906 (now with the 180 s timeout), was retried automatically in `retry1/` (DS 20.91) and reported as "Retries (D-021): 1 route(s) … 24906"; `scratch/chunk10` ran in 2 parts with no crash. That check also caught a launcher bug: `run_matrix.sh` relied on the caller's shell for CARLA's PythonAPI path, so analysis failed and stopped the run after seed 0; the script now sets `CARLA_ROOT`/`PYTHONPATH` itself.
**How we'll know it was right:** in b0_dev_v2 and later runs, crashes are rare (target ≤ 1 per 100 route-runs), and a retried route's result matches the same route in other seeds.
**Interview soundbite:** "CARLA segfaulted loading a map after about 20 routes in one process. I showed it wasn't GPU memory and wasn't the map, and that bare loads couldn't reproduce it, so I restart the simulator every 10 routes for about 34 seconds each, and retry the rare remaining load crashes once with both attempts kept and counted."
**Outcome (Phase 6 review, 2026-12-01):** Right. 0 recorded crashes in 1,560 reported route-runs (target ≤ 1 per 100); one crash rerun in total (b2_heldout, route 3475).

## D-022: Evaluator `--timeout` 600 s → 180 s (Phase 1)
**Status:** approved by Nitin 2026-11-24. Default in `eval/run_b2d.sh` and `eval/run_matrix.sh` (`--timeout`), recorded in each part's provenance as `client_timeout_s`.
**Context:** a CARLA crash is only noticed when an RPC call times out. At the default 600 s each crash idled for 10 minutes (seed 0: 600.07 s; seed 2: a 636 s gap).
**What `--timeout` controls (read in the evaluator):** the client RPC timeout (`load_world` etc., `leaderboard_evaluator.py:214–216`), `world.tick()` (`scenario_manager.py:168`), the per-tick simulation and agent watchdogs (lines 87–89, 147–151) and the agent-setup watchdog (`leaderboard_evaluator.py:350`). It does **not** touch scoring: the route's own time limit is `RouteTimeoutBehavior(ego, route)` (`route_scenario.py`) plus Bench2Drive's 4,000-tick limit. So a score can only change if a *legitimate* operation takes longer than the timeout.
**Measured:** the slowest whole route in b0_dev (load + setup + drive) took **95.1 s** (18868, Town12); the slowest single `load_world` was **41.8 s** (Town13, crash-repro harness). Startup is a fixed 30.1 s sleep.
**Decision:** `--timeout 180` (≥ 1.9× the slowest whole route; 4.3× the slowest load).
**Verified:** the `scratch/crashcheck_nochunk` crash was detected after **180.04 s** instead of 600 s.
**Why:** cuts each crash from ≈ 665 s to ≈ 245 s; crash allowance on the revised seed plan ≈ 11.7 h → 4.3 h at B0's crash rate (and lower with chunking, D-021).
**Risks:** B4/B5 agent setup (loading a model, building a TensorRT engine) could exceed 180 s. Mitigation: TensorRT engines are built offline (Phase 5 `export_trt.py`), and the first B4/B5 dev run measures setup time; raise the timeout for that config if setup exceeds 90 s.
**How we'll know it was right:** no "Agent took longer than" or "simulation took longer than" errors in any run.
**Interview soundbite:** "The timeout is only a hang detector, so I set it from measured load times (slowest route 95 s) instead of the 10-minute default. That cut the cost of each simulator crash by almost two thirds."
**Outcome (Phase 6 review, 2026-12-01):** Right. No 'took longer than' errors in any reported run's evaluator log.

## D-023: Where re-analysis of a finalized run is written (Phase 1)
**Context:** `results/b0_dev` is finalized and read-only (D-018). New analyses of it (first: the comfort metrics, D-020) need a home that doesn't touch the run folder, and that can itself be cited.
**Options considered:** (a) unlock the run and add files: breaks D-018's guarantee that a finalized folder never changes; (b) `results/scratch/`: fine for exploration, but may be cleared at any time, so nothing there can be cited; (c) a separate, versioned analysis tree bound to the run's checksums.
**Decision (approved by Nitin, 2026-11-24):** (c). `results/analysis/<run>/a<k>_<label>/`, e.g. `results/analysis/b0_dev/a1_comfort/`. Each folder holds the outputs plus `SOURCE.json`: run path, the sha256 of the run's `MANIFEST.sha256`, the analysis git commit (and dirty flag), and the exact command. The analysis script refuses to write if the run's manifest doesn't verify. Once a number from it is cited, the folder is finalized like a run (`MANIFEST.sha256` + read-only). A buggy analysis is redone as `a<k+1>_<label>` with the reason recorded (the same rule as D-018 for runs). Exploration stays in `results/scratch/`.
**Why:** the run stays byte-identical, while every derived number still traces back to an exact run state and code version.
**How we'll know it was right:** any number in the README traces to either a run folder or an analysis folder whose SOURCE.json manifest hash matches the run.
**Interview soundbite:** "Raw runs are write-once; analyses live next to them, pinned to the run's checksum and the analysis commit, so I can add metrics later without ever touching the data."
**Outcome (Phase 6 review, 2026-12-01):** Mostly followed: analyses live under `results/analysis/<run>/`. Not every later script writes `SOURCE.json` (the Phase 4–6 reports record their input run paths instead); the README traces each number to a run folder and the script that computed it.

## D-024: BEV grid geometry, and object velocities on the BEV (Phase 2)
**Context:** the oracle BEV (Phase 2) and learned BEV (Phase 4) must produce the same grid; the lattice planner needs other actors' velocities for constant-velocity prediction, but a grid has none, and the fixed `Planner.plan(bev, ego, route)` signature has no tracks argument.
**Options considered (velocities, asked Nitin):** (a) an optional `objects: list[Track]` on `BEV`; (b) vx/vy channels in the grid; (c) no prediction until Phase 3.
**Decision:** (a), Nitin's choice. B1–B3: filled from simulator truth (privileged `oracle_bev`). B4/B5: Phase 3's tracker fills it from the learned grid, so planner code never changes. `Track` gains `yaw`. Grid: **0.5 m/cell, 160 × 96 cells, ego bbox centre at row 128 / col 48 facing up → 64 m ahead, 16 m behind, ±24 m.**
**Why:** 0.5 m keeps pedestrians at 1–2 cells and lanes at 5–7 cells while staying small for the learned model; 64 m covers braking from 20 m/s at 4 m/s² (50 m) and the lattice horizon; 16 m behind shows a car in the next lane before a lane change.
**Trade-offs / risks:** objects from simulator truth are cleaner than anything a tracker will give: part of the oracle→learned gap will be tracking, which failure analysis (Phase 4) must separate.
**How we'll know it was right:** B1 avoids moving traffic it would hit under a static snapshot; BEV video shows predictions matching motion.
**Interview soundbite:** "The grid tells the planner where things are; a separate object list tells it how they move. Oracle fills both from the simulator now, a tracker fills the list later, and the planner never notices."
**Outcome (Phase 6 review, 2026-12-01):** Right. The 0.5 m grid + object list with velocities served B1–B5 unchanged; B4's tracker filled the same fields, so the planner never changed. Weak point found later: velocity from a learned grid is where B4 lost (side cars seen but not predicted to merge, D-055).

## D-025: Static map layers are pre-rendered into world tiles and warped per tick (Phase 2)
**Context:** drawing the drivable area and lane lines (hundreds of lane quads around the ego) every tick took **12–26 ms** (measured, Town12/Town05), a big share of the 50 ms tick.
**Options considered:** (a) draw per tick; (b) one huge world raster per town (Town12 at 0.125 m ≈ 1.6 GB); (c) lazily rendered 64 m world tiles at 0.125 m/px, cached, warped into the ego grid with one `cv2.warpAffine` per layer.
**Decision:** (c). Measured offline on 12 random poses per town: **2.8–3.2 ms/tick** (first visit to a tile ≈ 20 ms once); drivable cells differ from direct drawing by ≤ 1.2 % (edges), and every lane-line cell is within one cell of the direct render.
**Also decided (pitfalls found while testing, `docs/concepts/bev.md`):** actor boxes use an exact cell-centre rule (`cv2.fillPoly` made a 4 × 2 m box 4.5 × 2.5 m); each convex polygon is filled separately (one call over overlapping polygons leaves holes); lane lines use "any coverage", drivable "≥ 50 %"; junction interiors are filled with the convex hull of their lanes.
**Interview soundbite:** "The map never changes, so I render it once into tiles and just rotate the right patch under the car each tick: 3 ms instead of 20."
**Outcome (Phase 6 review, 2026-12-01):** Right for the oracle (BEV p50 13.8 ms in B3 held-out including objects). In the learned provider the map step (rasterised map + route + stop signs) measured 8–9 ms p50 next to CARLA, the single largest BEV component (D-057): the next latency target.

## D-026: Seven BEV channels: red-light stop lines and stop-sign lines are separate (Phase 2)
**Context:** the original plan had 6 channels with one `stop` channel. A red light means "stay stopped until green"; a stop sign means "stop, then go". In one channel neither the planner nor a learned model can tell them apart: the car would either run stop signs or wait at them forever.
**Options considered:** (a) one channel + type from simulator metadata (unavailable to the learned BEV); (b) value-coded channel (1.0 light, 0.5 sign), awkward for per-channel sigmoid outputs; (c) two channels.
**Decision:** (c): `[drivable, lane_lines, route, vehicles, pedestrians, tl_stop, stop_sign]`. Bicycles go in `pedestrians` (vulnerable road users); spawned static props in `vehicles` (obstacles). Pedestrian boxes have a 1 × 1 m minimum footprint so they never fall between cell centres. The stop-then-go memory lives in the planner.
**Trade-offs:** one more channel for the learned model; easy to merge back if Nitin prefers the default.
**Update (D-030):** an eighth channel, `same_direction`, was added at Nitin's request (lane direction for the planner).
**Interview soundbite:** "A stop line from a red light and from a stop sign look identical but demand different behaviour, so they're different channels."
**Outcome (Phase 6 review, 2026-12-01):** Right. Separate stop channels let the light logic and the stop-sign logic be debugged independently; red lights fell from 38 (B0) to 11 (B1) on held-out.

## D-027: b0_dev_v2 supersedes b0_dev as the B0 dev reference (Phase 1 → 2, D-018 rerun rule)
**Reason:** crash-retry/chunking policy D-021 and timeout D-022 (commit 3164810). In b0_dev, route 24906 crashed CARLA in seeds 0 and 2 and was scored inconsistently. b0_dev stays finalized and read-only; `results/b0_dev_v2/SUPERSEDES.txt` points back to it.
**Result (PRIVILEGED; dev only; not comparable to published baselines):** no crashes or retries in any seed (each seed ran as 2 parts of 10 routes). Seed 0: **DS 57.27** (b0_dev: 56.22 with the crash scored 0), SR 25.0, RC 91.0. Three seeds: **DS 55.25 ± 2.19** [52.91–57.27], SR 23.33 ± 2.89, RC 91.00 ± 0.00, 11.82 ± 1.00 infractions/km, ability mean 34.67 ± 2.31. Seed 0 reproduced the scratch `chunk10` run exactly (57.27).
**What changed vs b0_dev:** only 24906 in seed 0 (0 → 20.91, +1.05 DS); everything else is identical. Mean |CTE| is now 0.218 ± 0.030 m because 24906 (stuck behind an obstacle, CTE 1.47 m) is included in all seeds.
**Known benchmark issues** affecting these numbers (6673, 24519, VehicleTurningRoutePedestrian double-counting) are in `docs/BENCHMARK_ISSUES.md`; official scoring unchanged.
**Outcome (Phase 6 review, 2026-12-01):** Right. b0_dev_v2 has been the only B0 dev reference since; b0_dev remains as the record.

## D-028: Lattice planner design v0 (Phase 2, B1)
**Context:** B1 needs a planner that avoids static and moving obstacles, stops for red lights and stop signs, and changes lanes around blockers, within the 50 ms tick together with the BEV.
**Options considered:** (a) Frenet lattice (sampled quintic/quartic candidates, hard checks, weighted cost); (b) graph search (hybrid A*) on the BEV; (c) optimisation-based (e.g. QP/iLQR) trajectory generation.
**Decision:** (a), `planning/lattice.py`. Lateral quintics to d ∈ {0, ±0.5, ±1, ±3.5 m} in {2, 3.5 s}; longitudinal quartics to {100, 70, 40 %} of B0's reference speed in {2, 4 s}, follow-the-lead, quintic stops in {2–5 s} per stop target (red light, unserved stop sign, route end, blocking obstacle), emergency brake: ≈ 105–195 candidates over a 5 s horizon at 0.1 s. Hard checks: accel ∈ [−6, 3] m/s², κ ≤ 0.25 /m, lateral accel ≤ 4 m/s², footprint on drivable cells, no crossing a red/stop-sign line we can stop for (≤ 6 m/s²), no collision with constant-velocity predictions. Cost weights v0 in `planning/costs.py` (lat jerk 0.05, lon jerk 0.02, offset 2, speed 1, proximity 5, consistency 0.5, lane change 5).
**Also decided (found by tests, docs/concepts/frenet_lattice.md):**
- a **temporal collision buffer** (±1.5 s pedestrians, ±0.5 s vehicles): without it the planner accelerated to 12 m/s to pass in front of a crossing pedestrian;
- stop lines found by sampling the route through the grid are moved back one cell (the car otherwise stopped 0.5 m late);
- the trajectory handed to the controller carries speeds **0.5 s ahead in time** (our pure pursuit + PID reads the speed at the rear-axle projection; an unshifted plan only ever asks for the current speed);
- B0's speed profile is the lattice's speed reference (shared function), so B0 → B1 changes the planner, not the speed policy;
- stop-then-go memory for stop signs lives in the planner (served once ≤ 0.3 m/s within 4 m of the line).
**Measured (synthetic, `tests/test_lattice.py`):** 8/8 behaviour tests pass. Plan time p50 11.0 ms (105 candidates, empty road), 20.4 ms (195 candidates, 8 vehicles + 1 pedestrian) after caching shared profiles (from 13.4 / 25.4 ms).
**Trade-offs / risks:** constant-velocity prediction is wrong for turning vehicles at junctions; the left lane may be oncoming traffic (the BEV doesn't encode lane direction), so overtaking relies on collision checks against oncoming objects; pedestrians standing near the kerb may cause over-cautious stops. All to be judged on dev.
**How we'll know it was right:** B1 vs B0 on dev: fewer vehicle collisions and red-light infractions per km, Overtaking/Emergency_Brake ability up, latency p95 within budget.
**Update after the B1 smoke test (6 dev routes, seed 2, `results/scratch/b1smoke`):** 0 collisions, but the car froze: 5/6 routes ended blocked or out of time (e.g. 22983 RC 0 vs B0 100). The tick and candidate logs showed three planner bugs, all from standstill:
1. *No acceleration build-up:* every tick replanned from a0 = 0, so the speed handed to the PID 0.5 s ahead was ≈ 0.3 m/s and the car crept. Now the plan starts from the previous plan's acceleration (speed stays measured).
2. *Fixed durations violated the limits:* a stop 24.6 m away from rest needs a 5.77·D/T² peak, i.e. 5.7 m/s² at T = 5 s (> 3 m/s²), and reaching the reference speed needs a 1.5·Δv/T peak. So every forward candidate was rejected and only "stand still" remained. Durations are now derived from the limits (shortest feasible T × {1.0, 1.5}; up to 20 s).
3. *Time-based lateral moves at walking pace:* d(t) while barely moving gives huge curvature, so all lateral candidates were rejected (including tiny centring corrections). Below 3 m/s, lateral profiles are d(s) over {6, 12, 20} m.
Also: stopping gap behind a stationary obstacle 4 → **7 m** (from standstill the car needs ≥ 6 m bumper gap to pull out within κ ≤ 0.25, measured), and lateral offsets trimmed to {0, ±0.5, ±3.5}. Plan time 8.9–24.6 ms p50 (77–176 candidates) after rejecting on acceleration before the Cartesian conversion. New closed-loop tests: pulls away from standstill (> 4 m/s after 3 s); approaches a stopped car 25 m ahead and stops 1–10 m behind it; pulls out around a blocker from the 7 m gap.
**Interview soundbite:** "About 150 polynomial candidates every 50 ms, hard safety checks with a time buffer so it can't squeeze past a pedestrian, and a cost that reuses the baseline's speed policy, so the comparison isolates planning. The first closed-loop run was collision-free only because it never moved; three standstill bugs, all visible in the candidate logs."
**Update after B1 smoke 4–5 and b1_dev (B1 v0), before b1_dev_v2:**
- *Committed after smoke 4 (dc80701, 87eb6f8):* curvature measured over ≥ 1 m chords (per-sample curvature exploded at crawl speed); constant-velocity predictions held where they leave the drivable area; no reverse start after stopping (a0 clamped); bodies as **4 circles** instead of 3 (3 over-stated each car's half-width by ≈ 0.27 m, so with the 0.4 m margin two cars in opposite lanes needed ≈ 3.0 m between centrelines and every oncoming car on Town07's narrow lanes "collided"), collision checks every 0.2 s.
- *Route 10791 regression after the 4-circle change (88.2 → 31.7 between smoke 4 and smoke 5): not caused by the circles.* Reruns of 10791 seed 2 alone, each commit in its own git worktree, two repeats each: dc80701 (3 circles) 53.9, 53.9; 87eb6f8 (4 circles) 53.9, 53.9: same stop point (route s ≈ 39.6 m, inside the junction exit), same blockers. B1 v0 (`results/b1_dev`) stalls there in all 3 seeds (RC 51.8 / 52.9 / 53.9). So 53.9 is the normal outcome at both commits; 88.2 and 31.7 were traffic-dependent outliers. The smoke-5 video at the collision: the exit road was lined with parked cars drawn SIDEWAYS ~1 m into our lane (oracle bug, D-034); the ego offset left (d = −1.3 m) to get round them, into the oncoming lane of a narrow two-lane road, the emergency fallback stopped it there, and an oncoming car (vehicle.nissan.patrol_2021) drove into it (recorded twice: the known duplicate-collision record, docs/BENCHMARK_ISSUES.md). The circles are kept. The width diagnosis for 334 stands only for oncoming traffic on narrow lanes (`test_passing_an_oncoming_car_on_narrow_3_m_lanes_is_not_a_collision`); 334's stall was crossing cars 47–68 m away, a prediction problem (D-032), not width. **Risk kept open:** a stop chosen while straddling the oncoming lane (the fallback holds the current offset); the safety layer (B3) is the place to handle it.
- *18868 (ConstructionObstacle):* not traffic: the cones form a line ON the boundary between our lane and the left lane. Passing in the left lane's centre (1.75 m from the line) needed ego circle 1.22 + cone radius 0.31 + vehicle margin 0.4 ≈ 1.93 m of clearance, so every left-lane candidate "collided" with the cones (smoke 5: left-lane candidates rejected for collision 720 / curvature 432 / lateral accel).
- *New `margin_static` = 0.2 m for `static` objects.* `static` = `static.prop.*` props except `static.prop.mesh`: Bench2Drive spawns constructioncone, trafficwarning, warningconstruction, warningaccident, streetbarrier, container, vendingmachine, dirtdebris02. Vehicles keep 0.4 m: crashed/parked scenario cars (Accident, ParkedObstacle, BlockedIntersection: `vehicle.*`) and the leaderboard's parked cars (`static.prop.mesh`, mapped to `vehicle` by D-034); bicycles are cyclists (1.0 m).
- *Sizing `margin_static` to tracking error:* B0's controller |CTE| over all moving ticks of b0_dev_v2 (n = 18,946): p50 0.014, **p95 0.36**, p99 0.83 m. Effective lateral buffer to a prop = margin + circle inflation (ego 0.17 m, cone 0.01 m): 0.15 m → 0.33 m (< p95: would risk swapping stalls for layout collisions), so **0.2 m → 0.38 m ≥ p95**. p99 is not covered (risk: occasional cone contact → layout collision ×0.65). A B1 proxy from existing logs (|d − chosen lateral target|) was unusable (it mixed manoeuvres with tracking), so the controller's cross-track error to the planned path is now logged (`track_err`, plus `near_static_m` / `near_actor_m`) and `eval/smoke_report.py` reports it near props.
- *Smoke 6 (18868, seed 2): still blocked* (29.1, unchanged). The ego reached the free lane and stopped 10 m short of the cones: in the video the cone line is ≈ 1.6 m from that lane's centre (slightly inside the boundary, not on it), below the ≈ 1.73 m the circle model needs at 0.2 m (ego circle ≈ 1.22 + cone 0.31 + 0.2). The remaining cost is the circle over-approximation of the ego's width, a structural change (box-vs-box checks), not a margin to tune. `track_err` near props: n = 109 moving ticks (18868, 25727), p95 0.05 m: small sample, and the car never drove past the cones, so margin coverage where it matters is still untested. All moving ticks: p95 0.08 m (tracking error to the *planned* path; B0's 0.36 m is to the route centre).
- *25727 (AccidentTwoWays), not addressed this round:* smoke 6 43.1 (smoke 5 41.4). The ego waits behind the accident; its d = −3.5 m (oncoming-lane) candidates still collide with a stationary accident car (id 11918, 25 m ahead, conflict ≈ 4.4 s), i.e. it seems to protrude into the oncoming lane, and the lattice has no offset between 0.5 and 3.5 m. Not verified further (time box).
- *Test:* cone line on the boundary → a left-lane candidate drives past the closure alongside the cones with 0.2 m, none with 0.4 m (`tests/test_lattice_maps.py`). The slack is thin (model clearance 0.225 m vs margin 0.2 m); whether 18868 passes is for the smoke test.
**Outcome (Phase 6 review, 2026-12-01):** Right on its main goal: collisions per km 13.3 → 0.90 on held-out (B0 → B1), red lights 38 → 11, DS +3.95 [−0.57, +8.57]. Cost: RC 85.7 → 54.7 %, mostly blocking (no oncoming-lane passing, close-quarters deadlock; D-050). Planner p50/p95 17.6/45.4 ms next to CARLA: inside the 50 ms tick but the largest module.

## D-029: MPC design v0 (Phase 2, B2)
**Context:** B2 swaps pure pursuit for an MPC with steering-angle, steering-rate and acceleration constraints at 20 Hz.
**Options considered:** (a) CasADi + IPOPT nonlinear MPC; (b) linearised kinematic-bicycle MPC as a QP with OSQP; (c) LQR.
**Decision:** (b), `control/mpc.py`: path-error coordinates, linearised around the path curvature with feedforward δ_ff = atan(Lκ), N = 20, dt = 0.1 s (2 s), weights q_y 1, q_ψ 2, q_v 0.5, r_δ 0.1, r_a 0.05, r_Δδ 20, r_Δa 2; |δ| ≤ max steer, |δ̇| ≤ 0.6 rad/s, a ∈ [−6, 3] m/s². Throttle/brake via the unchanged B0/B1 speed PID tracking the MPC's speed 0.3 s ahead (cascade; avoids calibrating CARLA's throttle map).
**Why:** solves in ≈ 1 ms (p95 1.5 ms, `tests/test_mpc.py`); constraints are first-class; nonlinearity is mild at urban speeds; the cascade keeps B1 → B2 a single change.
**Bug found:** the first-step rate bound used the model step (0.1 s) although it's applied every 0.05 s tick, allowing 1.2 rad/s (2× the limit); fixed to use the tick period.
**Trade-offs / risks:** the speed PID still produces throttle/brake switching; if B2's longitudinal jerk barely improves, calibrate an acceleration→throttle map and drop the cascade (new decision).
**How we'll know it was right:** B1 vs B2: cross-track error, p95 lateral/longitudinal jerk (D-020 metrics), lane invasions, solve time p50/p95.
**Interview soundbite:** "A 103-variable QP solved in a millisecond, linearised around the path's own curvature so the feedforward steering is exact; the tests caught that my rate limit was twice too loose because the model step and the control period differ."
**Outcome (Phase 6 review, 2026-12-01):** Mixed. Solve time fine (controller p50/p95 2.5/3.4 ms) and tracking error halved, but B2 lost DS out of sample (held-out ΔDS −4.54 [−6.79, −2.50] vs B1; D-046/D-050), so B2 became a side branch (D-047).

## D-030: Lane direction for the planner: oracle `same_direction` channel + `oncoming` cost (Phase 2, Nitin's request)
**Context:** the lattice's lane changes and nudges could move into an oncoming lane, because the BEV said "drivable" but not which way the lane runs. Nitin asked for lane-direction information before B1 runs.
**Options considered:** (a) an oracle channel marking same-direction lanes, used as a cost; (b) the same channel used as a hard constraint; (c) a cost from map lookups inside the planner (not via the BEV, so no learned counterpart).
**Decision:** (a). New channel 7 `same_direction`: lanes whose travel direction is within ±90° of the ego's heading, plus junction interiors (no "oncoming" side there). Computed from the map: each world tile stores a per-pixel lane-heading code (uint8: 0 none, 1–254 direction, 255 junction), compared with the ego's yaw every tick through a lookup table, so it costs no extra drawing. New cost term `oncoming` = share of the candidate's path on drivable cells that are not same-direction, weight 20.
**Why not a hard ban:** Bench2Drive's TwoWays scenarios (AccidentTwoWays, ConstructionObstacleTwoWays, ParkedObstacleTwoWays, HazardAtSideLaneTwoWays: 34 of 220 routes) can only be passed by briefly using the oncoming lane. With weight 20, going around a stopped blocker through it costs ≈ 32 vs ≈ 64 for waiting; collisions with oncoming objects stay hard-rejected.
**Found while adding it (fixed):** the speed term compared every candidate with the speed-limit reference, so following a 4 m/s lead (13.9 m/s limit) cost 83 while pulling into the oncoming lane to overtake cost 59. The speed term now uses a **traffic-limited reference**, min(v_ref, v_lead) for a moving lead in our lane; stopped blockers (< 1 m/s) are obstacles, not leads, and are still overtaken.
**Verified:** `tests/test_map_layer.py` (Town05 two-way road: own lane same-direction, left neighbour not; junction interior allowed); `tests/test_lattice.py` (two-way road: goes around a stopped car through the oncoming lane; follows a 4 m/s car instead of pulling out).
**Privileged:** yes, the channel comes from the map, so it's part of `oracle_bev`. Whether B4 may use map-derived channels (drivable, lane lines, same_direction) from the HD map is a Phase 4 decision.
**Update (Nitin's review, same day):**
1. *Heading codes are never interpolated.* Confirmed all mosaics were already warped with `INTER_NEAREST` and the code→same-direction lookup is applied per sub-pixel before averaging; the heading warp now has its own explicit constant (`HEADING_WARP_FLAGS`) so a change to the other layers can't leak into it. New tests: codes near 0°/360° decode within one step (≈1.4°) of the true heading; on a Town05 lane heading within 2° of 0°, the ego lane stays `same_direction` at −25°…+25° ego rotations.
2. *Speed cap per target lane.* The cap now applies only to candidates whose target lane contains the moving lead (|d_lead − d_target| < half a lane). On its own that made following almost free (cost 0.6) so the car **never** changed lanes, so two more pieces were needed:
   - a `progress` term = mean (v_des − lane cap)₊², i.e. how slow the target lane is (0 for a free lane; (13.9 − 4)² ≈ 98 behind a 4 m/s lead under a 13.9 m/s limit), weight 1.0. A first version charged it against the candidate's own speed, which double-counted the acceleration of free-lane candidates (lane change 55.5 vs staying 36.3), hence the lane-property form;
   - oncoming lanes are **only allowed to get around a stopped obstacle** in our lane (> 5 % of the path in oncoming lanes is rejected otherwise), so `progress` can't pull the car into oncoming traffic to pass moving vehicles. The `oncoming` cost (20) still makes it use as little of the oncoming lane as possible.
   Tests: 2 same-direction lanes + 4 m/s lead in ours + free left lane → changes lanes; oncoming left lane → follows; stopped car + oncoming left lane → goes around; 6 m/s lead under a 30 km/h limit + free lane → stays (no weaving). Plan time unchanged (10.6 / 21.3 ms).
**Interview soundbite:** "The planner keeps two numbers apart: how well a candidate tracks its lane's speed, and how slow that lane is. That lets it pass slow traffic in a free lane without ever pulling into oncoming traffic, except to get round a stopped obstacle, which 34 Bench2Drive routes require."
**Outcome (Phase 6 review, 2026-12-01):** Right for its purpose (keep the lattice in same-direction lanes). It also means the lattice never passes through the oncoming lane, the top cause of lost RC on *TwoWays routes (D-050 future work).

## D-031: Agent wall time per tick can change outcomes, but within seed noise: documented, no budget (Phase 2)
**Context:** while checking the oracle BEV, route 10791 (Town12, seed 0) scored **36.0** without BEV computation (b0_dev_v2, chunked scratch run, walker check) and **12.96** with it, alone or after another route. A plain **15 ms `time.sleep` per tick** with no BEV reproduced 12.96 exactly; 0 ms gave 36.0. Small-map routes (334 Town07, 25134 Town10HD) were unchanged. So in synchronous mode something still depends on real time. The likely cause is CARLA's asynchronous large-map handling under the evaluator's official settings (`tile_stream_distance = actor_active_distance = 650`, Traffic Manager hybrid physics). If systematic, every B0 → B1 → … comparison would hide a second change (compute time).
**Test (Nitin's criterion: compare with b0_dev_v2 per route, large vs small maps; budget only if the effect exceeds seed noise):** `scratch/b0_sleep40` = B0 + 40 ms per tick (≈ B1–B4 compute), dev, 3 seeds, vs b0_dev_v2 (`eval/compare_timing.py`; same-seed runs are deterministic: b0_dev vs b0_dev_v2 differ on 0 of 59 comparable route-runs).
| | Large maps | Small maps |
|---|---|---|
| route outcomes changed by the delay (same seed) | **0 / 39** | **1 / 20** (seed 2, 25727 Town04: 29.99 → 19.24) |
| mean \|ΔDS\| per route, delay | 0.0 | 0.5 |
| mean \|ΔDS\| per route, seed-to-seed (b0_dev_v2) | 9.0 (12 / 39 change) | 4.8 (2 / 21 change) |
Dev DS per seed: 57.27 / 52.91 / 55.03 vs 57.27 / 52.91 / 55.57 (mean −0.18 DS; seed std 2.19).
**Decision:** the effect is **within seed noise**: documented, no fixed real-time budget, no b0_dev_v3. The budget is implemented and stays available (`tick_budget_ms`, default 0, per-tick `compute_ms` / `tick_wall_ms` / overrun logging) if a later comparison needs it.
**Character of the effect (why it behaves like noise):** it's discrete and non-monotonic. 10791 changed at 15 ms but not at 40 ms; its "changed" value 12.96 is exactly seed 1's normal outcome for that route. Timing occasionally selects a different outcome from the same small set the seeds already produce, rather than biasing in one direction.
**Risks / when to revisit:** B4/B5 run a neural network next to CARLA (more compute and GPU contention). If a headline comparison (e.g. B3 vs B4) differs by less than about one seed std, re-run the faster configuration with a matched `tick_budget_ms` as a control before concluding.
**Also observed:** this run had one new simulator crash (36792, Town13, 7th route of a fresh process); D-021's retry reproduced b0_dev_v2's result exactly (60.0). Later parts of this scratch run imported agent code edited mid-run (D-030, budget option); B0's driving path was identical (no BEV, budget 0).
**Evidence:** `docs/evidence/D-031_timing_b0_sleep40_vs_b0_dev_v2.json`; `scripts/diag/sleep_agent.py`.
**Rerun at 65 ms (Nitin's rule: B1's in-sim p95 stayed > 40 ms; smoke 6 stack p95 64.4 ms, compute p95 66.4 ms, D-033):** `scratch/b0_sleep65` = B0 + 65 ms per tick, dev, 3 seeds. The delay was applied (route wall time median 3.16× b0_dev_v2, min 1.34×). **0 of 60 route-runs changed** (large maps 0/39, small 0/21; per-seed DS identical: 57.27 / 52.91 / 55.57) vs seed noise 8.98 (large) / 4.76 (small) mean |ΔDS|. Decision unchanged: no tick budget; b1_dev_v2 runs without one. Evidence: `docs/evidence/D-031_timing_b0_sleep65_vs_b0_dev_v2.json`.
**Interview soundbite:** "I found that agent compute time leaks into outcomes on CARLA's large maps even in synchronous mode. I measured it against seed noise before redesigning anything: zero of 39 large-map routes changed at 40 ms, so I documented it, kept a fixed-budget option ready, and wrote down when to use it."
**Outcome (Phase 6 review, 2026-12-01):** Right. Wall-time effects never exceeded seed noise; the D-056/D-057 latency changes (B5 ~1 ms faster per tick) left DS equivalent (+0.11 [−1.63, +1.84]).

## D-032: Lane-following prediction of other vehicles (Phase 2; a deliberate departure from the spec, approved by Nitin)
**Context:** the original plan specified constant-velocity (CV) prediction for the lattice's collision checks. In the B1 smoke tests, route 334 (Town07, unprotected left turn) never moved: every candidate, even waiting, "collided" with straight-line extrapolations of cars turning inside the junction (mid-turn a car's heading is diagonal, so its straight line cuts across the spot where the ego waits, although it will finish the turn and pass beside us). The cars blocking were 47–68 m away, at ≈10.4 m/s.
**Options considered:** (a) keep CV (spec), accept stalls at junctions; (b) CV truncated where it leaves the road (done before; doesn't help inside junctions, where everything is drivable); (c) lane-following prediction from the map; (d) a learned predictor (out of scope).
**Decision:** (c), `bev/prediction.py`. Per moving vehicle (≥ 0.5 m/s) every tick: snap to the nearest driving lane whose direction matches its heading within 45° (own lane or a neighbour; centre within 2.5 m); walk the lane centre with `waypoint.next(2 m)` for v · 5.5 s (horizon + vehicle time buffer), at least 10 m; branch at junctions (one branch per successor, at most 4); place the vehicle v · t metres along each branch. No lane match → CV (still truncated at the road edge). The planner checks every branch (a collision on any branch rejects the candidate: conservative where the car's choice is unknown). Pedestrians and cyclists stay CV.
**Privileged:** uses the map + the object's pose and speed; part of `oracle_bev` for B1–B3. For B4/B5 the same function can run on tracker output with the HD map (decision then).
**Pitfall found while testing:** CARLA's `waypoint.next(d)` advances d along the ROAD's reference line, not the lane's own arc length (inner lanes on a curve are shorter): a test using `next(30)` as ground truth was off by 3.2 m. Positions are placed by real arc length.
**Verified (offline, real OpenDRIVE maps):** Town05 curved lane (35°): predicted position after 3 s at 10 m/s within 1 m of the true one, CV ≈ 6.5 m off; branching at a junction (2–4 branches, each ≥ 50 m); perpendicular heading → no lane → CV. Route 334's real junction (Town07, `tests/test_lattice_maps.py`): a car 70 % through the junction lane into our road's opposite lane → **CV: 0 feasible candidates, fallback (the smoke-test failure mode); lane-following: waiting is feasible**; clear road → the car enters the junction. Cost ≈ 2 ms per tick for 20 vehicles.
**Smoke 6 (334, seed 2): not fixed, the failure moved.** RC 13.9 → 43.1: the car now reaches the junction entry and waits for the unprotected left turn, then never goes: for 166 s every tick (3,316/3,316) has at least one moving blocker, 84 distinct cars at 10–12 m/s (one every ≈ 2 s), predicted conflicts ≈ 2 s out. That is **gap acceptance in continuous traffic**, reported as such; not tuned this round (Nitin). Earlier text: The offline sweep was mixed: with an oncoming car 40 m out, lane-following prediction chose to wait (`emergency`) where CV chose to go (`keep`); branching makes it more cautious in some placements. If 334 still stalls in the smoke test, the remaining problem is gap acceptance in continuous oncoming traffic, reported as such; no further tuning this round (Nitin).
**Risks:** a car that changes lanes or ignores its lane (scenario actors, cut-ins) is predicted along its old lane; branching at every junction is conservative and may still block some turns. Revisit with the failure analysis on b1_dev_v2.
**Interview soundbite:** "Straight-line prediction made my car treat every turning car as if it would drive through my stop line. Predicting along the map's lanes, with a branch per possible exit, removes that failure on the real junction in a unit test; whether it's enough to get through continuous oncoming traffic is a separate gap-acceptance question I measured, not assumed."
**Outcome (Phase 6 review, 2026-12-01):** Right for B1–B3 (merge_side holds worked with oracle velocities). In B4 the same prediction fed by tracker velocities fired far less (merge_side active ticks 8,063 → 1,060), the inferred cause of B4's side collisions (D-055).

## D-033: Planner latency: batched candidate evaluation + lazy collision checks with an exact bound (Phase 2)
**Context:** in the simulator the lattice took 28–49 ms p50 and total tick time reached p95 48–72 ms (B1 smoke 4–5), over the 50 ms budget (Phase 2 acceptance) and above D-031's tested 40 ms.
**Decision:** (1) pass 1 for all candidates as (K, T) arrays: one Cartesian conversion, longitudinal limits as reductions, curvature over 1 m chords (light per-row loop), drivable footprint + oncoming share from one grid gather, stop lines, every cost term except proximity; (2) pass 2: collision + proximity in cost order, stopping as soon as the next candidate's cost-without-proximity ≥ the best checked total. Proximity only adds cost, so the result equals checking everything (`lazy_collision=False` keeps that mode; a test compares both on 8 scenes). Unchecked candidates are logged with their cost terms and `feasible = 2` (`eval/tick_logs.load_candidates` maps codes to explicit states and refuses unknown ones). Consequence for analysis: the tick CSV's `n_feasible` counts verified candidates only, so from D-033 on it is a **lower bound** and is not comparable with B1 v0's counts; v0 vs v2 comparisons use outcomes (chosen kind, fallback, speed, progress) and the new `n_unchecked` column.
**Measured (synthetic scenes, same machine, both under the same CPU load from the concurrent b1_dev run):** HEAD → draft p50: empty road 16.5 → 4.5 ms; standstill 25.6 → 7.0; blocker 23.2 → 8.1; 8 vehicles + pedestrian 28.5 → 11.6; worst case (20 vehicles, standstill, everything collides) 50.3 → 22.9 ms. **In simulator (smoke 6 vs smoke 5, same 6 routes, seed 2; `eval/smoke_report.py`):** planner p50 per route 13.5–44.5 ms (was 27.6–49.4); stack p95 (BEV + planner + controller) on routes that drive: 22983 62.9 → 33.3, 24519 71.6 → 33.7, 10791 57.4 → 50.2 ms; on stalled routes it stays high (18868 71.1 → 68.4, 25727 63.8 → 49.2): when every candidate collides, the lazy bound prunes nothing and all ~150 are collision-checked. All routes: stack p95 **64.4 ms** (was 68.2), compute p95 66.4 ms; BEV ≈ 7–15 ms of that. Over 40 ms → D-031's timing comparison rerun at 65 ms (`results/scratch/b0_sleep65`, B0 + 65 ms per tick, dev, 3 seeds) before b1_dev_v2.
**Interview soundbite:** "I made the planner 2–4× faster without changing a single decision: batch the cheap checks, then collision-check candidates in cost order and stop as soon as no remaining one can win, and a test proves the choice is identical to checking everything."
**Outcome (Phase 6 review, 2026-12-01):** Right. Planner p95 45 ms on held-out (B1/B3), within the 50 ms tick; a C++ port is listed as an optional extension, not needed for correctness.

## D-034: Leaderboard parked cars are stationary vehicles with measured boxes (Phase 2, oracle BEV bug)
**Context:** route 10791 stalled at the same point in all 3 b1_dev seeds and in 4/4 reruns (D-028 update). The blockers were `static` objects 19–25 m ahead. Bench2Drive's route scenario spawns parked cars near the ego as `static.prop.mesh` with a parked-car mesh at scale 0.9 (`leaderboard/scenarios/route_scenario.py:205–238`, slots in `utils/parked_vehicles.py`; it is the only use of `static.prop.mesh`). So our oracle labelled them `static` (props), and with D-028's `margin_static` they would have got 0.2 m instead of the vehicle margin. Worse, CARLA reports a wrong box for these meshes: extent.x 1.17–1.51, extent.y 1.83–2.28, while each slot's yaw is aligned with its lane (56/56 sampled slots within ±10°). Drawn as (half-length, half-width) = (x, y), every parked car stood sideways, ≈ 4–4.6 m across and poking ≈ 1 m into the driving lane.
**Ground truth:** (1) B0 drives along the lane centre and completed 10791 in all 3 seeds with **0 collisions with `static.prop.mesh` in 60 B0 dev route-runs**; its closest passes were 2.48–2.65 m centre-to-centre (impossible with a 2.28 m half-width plus the ego's 0.92). (2) The same 8 car models spawned as drivable vehicles (`scripts/diag/parked_car_dims.py`) × 0.9: half-lengths 2.00–2.50, half-widths 0.80–0.97 m. The mesh's extent.y is ≈ 0.9 × that half-length (long axis on local y); extent.x is 0.3–0.6 m wider than any car. (A ray-cast footprint check found no hits on these meshes, and a top-down camera crashed the server on Town12, so the drivable-model dims are the measurement.)
**Options considered:** (a) keep `static` with the 0.2 m prop margin (Nitin: parked cars must keep the vehicle margin); (b) `vehicle` with the reported extents swapped (by clearance arithmetic, not a run: Patrol half-width 1.51 + ego 1.09 effective + 0.4 margin ≈ 3.0 m needed vs 2.53 m available at B0's line, so the lane centre would still be blocked on 10791); (c) `vehicle` with the measured model dims, swapped extents only for unknown meshes.
**Decision:** (c), `bev/parked.py` (`PARKED_MESH_HALF_DIMS`, `parked_half_dims`), used by `bev/oracle.py`: `static.prop.mesh` → kind `vehicle`, speed 0, vehicle margin 0.4 m, box from the measured dims along the actor's yaw.
**Test:** `tests/test_lattice.py::test_drives_past_a_parked_car_in_the_parking_lane_with_the_vehicle_margin`: a parked Patrol in a 2.5 m parking lane next to a 3.5 m lane: keeping the lane past it is feasible at 0.4 m with the true box, blocked with the old sideways box; `tests/test_oracle_parked.py` (3 tests).
**Privileged:** part of `oracle_bev` (simulator truth corrected by a measured lookup). For B4/B5, the learned BEV is trained on this corrected oracle; the labels would otherwise teach it sideways cars.
**Risks:** the box centre is CARLA's reported centre (≤ 0.19 m from the slot origin, along the mesh's x); not checked whether towns also contain parked cars baked into the map as scenery (not actors), which would be invisible to the oracle (the empty Town12 world has no `static.prop` actors and no vehicles).
**How we'll know it was right:** 10791 drives past the parked cars in the smoke test without a collision; no `static.prop.mesh` collisions in b1_dev_v2.
**Smoke 6 (seed 2):** 10791 **100.0** (RC 100, 0 collisions; was 31.7 in smoke 5 and 53.9 in all 4 reruns).
**Interview soundbite:** "My planner refused to drive down a street that the baseline drove down every time. The oracle was wrong, not the planner: CARLA reports parked-car meshes with their axes swapped, so my ground truth had every parked car standing sideways in the lane. I measured the real sizes by spawning the same models as vehicles and used the baseline's no-contact passes as a sanity bound."
**Outcome (Phase 6 review, 2026-12-01):** Right. 0 collisions with `static.prop.mesh` parked cars in b1_dev_v4, b3_dev, and the B1–B3 held-out runs.

## D-035: B1 frozen as `b1_dev_v2` (Phase 2)
**Context:** the time-boxed B1 round (10791 regression, lane prediction, 18868 diagnosis, latency, min-speed accounting) is over; Nitin set B1 to be frozen after the `b1_dev_v2` run and the per-route comparison.
**Decision:** B1 = `results/b1_dev_v2` (code 3651973; driving code as of c9eadf3; configs/b1.yaml; dev20, seeds 0–2). No further B1 tuning. Comparison: `docs/evidence/B1_freeze_compare_b0v2_b1v0_b1v2.md` (`eval/compare_runs.py`, min-speed events included).
**Measured (dev20, 3 seeds, PRIVILEGED, route file `bench2drive_0.0.4_val.xml`):**
| Run | DS (official) | DS_lb2 (non-official) | SR % | RC % |
|---|---|---|---|---|
| B0 `b0_dev_v2` | 55.25 ± 2.19 | 42.49 ± 1.53 | 23.3 ± 2.9 | 91.0 |
| B1 v0 `b1_dev` | 40.82 ± 1.29 | 10.40 ± 0.34 | 20.0 ± 0.0 | 43.5 |
| B1 v2 `b1_dev_v2` | 54.79 ± 2.09 | 14.39 ± 1.07 | 30.0 ± 5.0 | 59.2 |
- v0 → v2 big gains: 26370 6.6 → 86.7, 26828 17.5 → 100, 25134 54.8 → 88.1, 34436 0 → 29.6, 11658 2.8 → 32.5, 334 13.5 → 39.1. Drops: 10791 52.9 → 47.2 (seed 2 blocked: 36), 26872 39.3 → 33.2.
- Statuses v2: 23 completed, 32 TickRuntime (stalled until the route timeout), 5 Agent-got-blocked. Infractions over 60 route-runs: 3 vehicle collisions (v0: 3), 0 with a `static.prop.mesh` parked car (D-034 check; collision records do name the actor type), 3 red lights (v0: 0), 2 outside-route-lanes, 3 yield-to-emergency.
- In-sim latency (video off): stack p95 62.7 ms over all ticks, so the < 50 ms target was **not** met; covered by D-031's 65 ms rerun (0/60 route-runs changed). Planner track error (moving) p95 0.12 m; near static props (< 6 m, n = 1353) p95 0.07 m, inside margin_static 0.2 m.
**Why B1 still loses to B0 on completion:** B1 mostly stalls rather than crashes (RC 59 vs 91 %), and official DS doesn't charge for that (the min-speed penalty is unused); DS_lb2 does. Stall causes, from tick + candidate logs (seed 0):
1. **Reference-line curvature artefact (planner bug, 26023, 36792; B0 60 / 44 → B1 14 / 7):** from route_s ≈ 15 m every driving candidate (incl. d = 0) is rejected for `curvature` (> κ_max 0.25 1/m); only emergency stops survive, so the car parks for 3 900 ticks. Same stall position in v0 (pre-existing). **Correction (B1.1):** this entry first said "B0 drives the same stretch with |κ| ≤ 0.005 1/m, so the road is straight"; that number was wrong (the logged yaw is already in radians and I converted it again, 57× too small). Recomputed from B0's positions: |κ| p95 0.12 / 0.18, max 0.21 / 0.35 1/m on 1 m chords, i.e. B0's pure pursuit swerves through a lane change. The kink diagnosis itself is confirmed by the offline rebuild in D-036 (a one-step lane change in the dense route), not by B0's path.
2. **Flat debris treated as an obstacle (oracle bug, 23469 ControlLoss; B0 100 → B1 13):** the blocker is `static.prop.dirtdebris01` (scenario_runner control_loss.py), a drive-over decal; the oracle puts it in the obstacle set.
3. **Gap acceptance in continuous traffic (334, 26872, 34183, 34436, 11658):** blockers are crossing/flow vehicles 30–65 m away (D-032 wording: reported, not tuned).
4. **Static/accident blockage (18868, 24906, 25727):** 18868 circle clearance (D-028 update); 24906/25727 accident cars with no lateral offset between 0.5 and 3.5 m.
**Trade-offs / risks:** B2 (MPC) changes only the controller, so B1 vs B2 stays a fair comparison with these defects in place; but 1 and 2 are bugs, not design limits, and they depress the B3 "upper bound".
**Recommendation (Nitin's call):** fix 1 and 2 as a small, separately recorded bug-fix (B1.1, with its own run) before B2, or carry them into B2/B3 as-is.
**Interview soundbite:** "Swapping route following for a lattice planner kept the official score flat but cut route completion from 91 to 59 %: the planner fails safe by stopping. Reading the candidate logs showed most of the stalls weren't traffic but two bugs: a kink in the reference line and flat road debris treated as a wall."
**Outcome (Phase 6 review, 2026-12-01):** Superseded by D-039 and D-040 (b1_dev_v3, then b1_dev_v4 after the B1.1/B1.2 fixes). Freezing still did its job: each later change got its own entry and a new run name.

## D-036: Smooth GlobalRoutePlanner's one-step lane changes in the planner's reference line (Phase 2, B1.1)
**Context:** D-035 stall cause 1 (26023, 36792). Both routes rebuilt offline (`scripts/diag/rebuild_route.py`: route XML from `bench2drive_0.0.4_val.xml` → `carla.Map` from the town's .xodr → `GlobalRoutePlanner(map, 1.0).trace_route` between XML waypoints, as `leaderboard/utils/route_manipulation.interpolate_trajectory` does; no server). Nitin's guess confirmed: the dense plan encodes CHANGELANELEFT as **one hop** to the next lane: 26023 at s ≈ 24 m, 5.3 m at −41° (3.5 m sideways); 36792 two hops at s ≈ 21.6 and 26.5 m (−46°, −51°: 7 m sideways within ~8 m). Resampled 1 m reference: max chord curvature 0.71 and 1.37 1/m vs κ_max 0.25, so every candidate (d = 0 included) is rejected for `curvature` as soon as the kink enters the horizon; at the logged stall pose only emergency stops remain (reproduced offline in the test).
**Options considered:** (a) raise κ_max / skip the check near lane changes (hides real infeasibility), (b) let lattice offsets do the change (needs the reference to stay in the old lane, i.e. a different route model), (c) smooth the jump in the reference.
**Decision:** (c), planner-side only (`LatticeConfig.smooth_lane_changes`, default on; `planning/route.smooth_lane_changes`). A step whose component normal to the previous heading exceeds 1.5 m is a lane change (1 m hops can't do that on a real road). Each is replaced by a quintic smoothstep in lateral offset over L = v √(5.77 |w| / a_lat), centred on the hop (clipped to start at s = 0): v = the planner's speed reference at its first tick (posted limit, ≤ v_hard_max), a_lat = 1.0 m/s², L ≥ 10 m. Changes closer than half a manoeuvre share one window sized for their total shift (36792: 7 m over 53 m) so a_lat isn't doubled. The route itself (B0's pure pursuit, logging, BEV route channel) is unchanged, so B0 is unaffected; `Route.raw_xy` keeps the dense plan because resampling smears the hop into a diagonal.
**Measured (offline):** 26023: one change, w = −3.5 m, L = 37.4 m, max chord κ 0.71 → 0.016 1/m; 36792: two changes grouped, L = 53.0 m, 1.37 → 0.028 1/m. Tests (`tests/test_lane_change_smoothing.py`): L bounds lateral acceleration; synthetic hop smooth and untouched outside the window; no-op on a 90° curve; back-to-back changes keep a_lat; **both real stalls reproduced without smoothing at the logged pose and fixed with it**.
**Trade-offs / risks:** L uses the first tick's speed reference for every change on the route (a later change in a faster zone gets a shorter, sharper manoeuvre); lanes assumed locally parallel inside the window; a 37–53 m manoeuvre spends longer straddling two lanes (watch `outside_route_lanes`).
**How we'll know it was right:** 26023 / 36792 progress past s ≈ 30 m in the smoke test and b1_dev_v3; no new lane infractions there.
**Interview soundbite:** "The route planner hands you lane changes as a 3.5-metre teleport between two points. As a Frenet reference that's a 40-degree kink, and my curvature check correctly rejected every trajectory, so the car parked. Replacing the jump with a quintic lateral shift whose length scales with speed fixed it without loosening any limit."

**Update (B1.1, rear-object filter; Nitin's hypothesis, confirmed):** smoke 7 (`results/scratch/b1smoke7`) completed 26023 and 36792 but each had one vehicle collision: a ~10 m/s car closing from behind during or just after the merge, first logged as a blocker at ~3 m. Cause: `_collision` skips objects behind the ego for candidates that "keep their lane", judged as |d_target − d| < 1. With the lane change inside the smoothed reference, d = 0 candidates physically change lanes but counted as lane-keeping, so the faster car in the target lane was never checked. Reproduced offline (`tests/test_rear_filter_lane_change.py`): on the smoothed route the old rule chose `keep`, d = 0, overlapping the car's constant-velocity prediction (centre distance 0.84 m); on the equivalent unsmoothed lattice lane change (d_target = −3.5 on a straight reference) the car blocks the move. b1_dev_v3 (first attempt, 3d41c36) was stopped by PID ~38 min in and moved to `results/scratch/b1_dev_v3_aborted/` (ABORTED.txt).
**Fix:** "keeps its lane" is judged physically, from the original route lanes: P(t) = Q(s(t)) + d(t), where Q(s) = `planning/route.lane_change_shift` is the lateral shift the smoothing added to the reference (0 before a change, Σw after it). Rear objects are skipped only if max_t |P(t) − P0| < 1 m (P0 = the ego's current Q + d). Without lane changes this is |d(t) − d0| < 1, identical to the old rule for monotone quintic profiles. Tests: car behind in the target lane → the chosen plan no longer overlaps it, and with all candidates checked it blocks some (both fail with the old rule, checked); after the change, a faster follower in our own lane is still ignored.
**Smoke 8 after the fix (`results/scratch/b1smoke8`, 26023 + 36792, seed 0):** 26023: no collision; the car now waits in the old lane (d = +3.16 m from the smoothed reference) for a gap in the ~10 m/s target-lane flow that never comes, and stalls at s ≈ 72 / 115 m (DS 57.9, RC 62.9, 1 `outside_route_lanes` 5.8 m for staying in the old lane past the route's change point): gap acceptance in continuous traffic, the known open limit. 36792: completes (RC 100) but still 1 vehicle collision (DS 60), a **different mechanism**, at route s ≈ 105 m, ~55 m after its smoothing window ends: from the CARLA recorder (show_all, actor 4747 vs hero), the other car starts 10 m behind and 4.6 m to the LEFT, angled +5° towards our lane, and closes laterally to 1.9 m while overtaking (our cross-track error stays 0.3–0.4 m), i.e. a car from the adjacent lane merging into ours from behind. The rear filter skips it because our path keeps its lane, under the assumption "objects behind avoid us", which fails when their lane merges into ours. B0 also collides on 36792 in all 3 seeds. **Recorded as a known limit (not fixed; outside the approved B1.1 scope):** possible fix = skip rear objects only if they are in our lane or their predicted path never enters our corridor.
**Known simplification (Nitin's note):** L for every lane change on a route uses the speed reference at the planner's FIRST tick (posted limit at the start). A later change in a faster zone gets a shorter, sharper manoeuvre than its own speed would give (a_lat above 1 m/s² by (v_later / v_first)²). Not fixed in B1; revisit if a dev route shows it.
**Outcome (Phase 6 review, 2026-12-01):** Right. 36792 RC 7 % → 100 % and 26023 14 % → 63–100 % (b1_dev_v2 → v3, 3 seeds each), with no new lane infractions there.

## D-037: Drive-over debris is not an obstacle (Phase 2, B1.1, oracle BEV bug)
**Context:** D-035 stall cause 2 (23469 ControlLoss: B0 100 → B1 v2 13): the blocker was `static.prop.dirtdebris01`, which the scenario lays on the lane for the ego to drive over.
**Full list** (every `static.prop.*` literal in Bench2Drive's scenario_runner + leaderboard, plus the route XML): drive-over = `static.prop.dirtdebris01` (ControlLoss, 3 pieces) and `static.prop.dirtdebris02` (ConstructionObstacle `debris`, i.e. also in 18868's scenario family). Solid (unchanged): constructioncone, streetbarrier, chainbarrier, trafficwarning, warningconstruction, warningaccident, container, vendingmachine, busstoplb, advertisement, foodcart; `static.prop.mesh` = parked car (D-034). CARLA's catalogue also has DirtDebris03 (covered by the prefix) and BrokenTile01–04 (spawned by no scenario, flatness unverified: not excluded).
**Decision:** `bev/parked.is_drive_over` (prefix `static.prop.dirtdebris`); the oracle skips these actors entirely (no object, no vehicles-channel cell).
**Test:** `tests/test_oracle_props.py` runs the real `OracleBEV.get()` with fake actors and a patched CarlaDataProvider: debris → no object and an empty vehicles channel; a cone at the same spot → one `static` object and filled cells. Fails with the exclusion disabled (checked).
**Interview soundbite:** "Ground truth isn't automatically the right input: the simulator reports flat road debris as an actor with a box, and a perfect-perception planner stopped in front of it."
**Outcome (Phase 6 review, 2026-12-01):** Right as far as measured: the only debris contact in any reported run is in B0 (no BEV; b0_heldout part05); B1–B5 record none. Whether debris ever caused an unnecessary stop was not separately measured.

## D-038: Red-light "can I still stop?" is measured to the line, not to the stop point (Phase 2, B1.1, planner bug)
**Context:** b1_dev_v2 had 3 red-light infractions (v0: 0): all on route 11658 (EnterActorFlow), one per seed, same light (id varies per run; light at (1042.8, 4413.2)). v0 never reached that light (11658 RC 3 % in v0; the stop line is at route s ≈ 20 m). So not the batched stop-line check (D-033): the rule is identical in v0's per-candidate code (commit 87eb6f8, `can_stop = s_stop - fs.s >= v0²/(2 a_decel_max) − 0.5`).
**What happened (tick logs, all 3 seeds identical):** the car approached at ~1 m/s, the planner chose an emergency stop with v_target = 0, but the shared longitudinal PID kept **throttle 0.04 → 0.13 with brake 0** while the speed fell from 0.96 to 0.37 m/s (the integral built up during the slow approach outweighs the P term; the hold-brake only engages below 0.3 m/s). The car rolled ~0.9 m past the stop point, i.e. the bumper was still ~0.1 m BEFORE the line. Stop distance −0.9 m < −0.5 m tolerance → "can't stop" → the red light was dropped → `keep` → through on red (stop distance −3.9 m when the light left the BEV).
**Decision:** fix the planner rule only: enforce while s_stop + stop_gap − s ≥ v²/(2 a_decel_max) − 0.5 (stoppable before the LINE), and then allow no motion beyond max(stop point + 0.5, current s + 0.25). The 14 m/s dilemma-zone behaviour (line 3 m ahead → proceed) is unchanged (existing test). Test: `test_does_not_go_through_a_red_light_after_creeping_past_the_stop_point` (3 cases; all failed before the fix).
**Not changed (recorded for B2):** the PID behaviour (throttle at v_target = 0 while still rolling) is in the controller B0 shares; changing it would change B0. B2's MPC feeds the same `LongitudinalPID`, so it carries over; revisit when B2's longitudinal control is designed.
**Interview soundbite:** "A 0.9-metre creep from integral windup turned into a red-light violation because my 'can I still stop?' test was measured to the wrong point. Two small bugs in two modules, and only their combination caused the infraction."

**Update (b1_dev_v3):** the fix works as intended: in all 3 seeds the car holds for the red on 11658 (route s ≈ 20.4, until the light turns green at tick 588; in v2, seeds 0 and 2 drove on to s ≈ 24.3 on red). But 2 red-light infractions remain (seeds 0, 1; same light) from a **different mechanism**: after the green the car creeps into the junction mouth to join the actor flow (EnterActorFlow) and stops there waiting for a gap, with its tail across the **evaluator's** stop line, for 1 364 / 1 219 ticks; the light cycles back to red and `RunningRedLightTest` fires (it flags when the segment from 0.8·extent to extent + 1 m behind the ego origin intersects the stop line while the light is Red). Seed 2 cleared the line in 61 ticks: no infraction. Measured with `scripts/diag/compare_tl_stop_lines.py` (diagnostic CARLA, Town12): at the hold pose, the evaluator's line (trigger volume → waypoints advanced to the junction edge) is 6.21 m ahead of the ego origin; ours (`tl.get_stop_waypoints()`) is 3.21 m ahead. So our line is 3 m earlier than the evaluator's (conservative for stopping), and once past it the planner (correctly) no longer stops for that light. **Not a bug in D-038; recorded as a known limit** together with gap acceptance / box checks: "don't stop straddling a stop line or in a junction mouth while waiting for a gap". B0 runs this light in all 3 seeds.
**Outcome (Phase 6 review, 2026-12-01):** Right as far as measured: red-light infractions on held-out B0 38 → B1 11 → B3 10. Stops past the line were not counted separately after B1.1.

## D-039: B1 frozen as `b1_dev_v3` after B1.1 (Phase 2)
**Context:** B1.1 (D-036 + rear-filter update, D-037, D-038), time-boxed by Nitin, ends with one dev run and a freeze. Run: `results/b1_dev_v3` (code f644924; driving code as of 6c63ed0; configs/b1.yaml; dev20, seeds 0–2; supersedes b1_dev_v2, SUPERSEDES.txt; first attempt aborted → `results/scratch/b1_dev_v3_aborted`). Evidence: `docs/evidence/B1_1_freeze_compare_b0v2_b1v2_b1v3.md`.
**Decision:** B1 = `results/b1_dev_v3`. No further B1 changes.
**Measured: TUNING-SET numbers (dev20, 3 seeds, PRIVILEGED, route file `bench2drive_0.0.4_val.xml`). The B1.1 fixes were found by reading dev20 logs, so these scores are optimistic for B1 and are not a generalisation result:**
| Run | DS (official) | DS_lb2 (non-official) | SR % | RC % |
|---|---|---|---|---|
| B0 `b0_dev_v2` | 55.25 ± 2.19 | 42.49 ± 1.53 | 23.3 ± 2.9 | 91.0 |
| B1 v2 `b1_dev_v2` | 54.79 ± 2.09 | 14.39 ± 1.07 | 30.0 ± 5.0 | 59.2 |
| B1 v3 `b1_dev_v3` | 65.19 ± 0.60 | 18.34 ± 1.16 | 36.7 ± 2.9 | 71.5 |
- Only the targeted routes moved (mean DS v2 → v3): 23469 13.4 → 100 (D-037), 26023 14.2 → 58.6, 36792 6.6 → 73.3 (D-036), 11658 32.5 → 38.1 and 334 39.1 → 43.9 (D-038). The other 15 routes are identical per seed.
- Statuses: 30 Completed / 28 TickRuntime / 2 Blocked (v2: 23 / 32 / 5). Infractions over 60 route-runs: 6 vehicle collisions (v2: 3), 2 red lights (v2: 3), 4 outside-route-lanes (v2: 2), 3 yield-to-emergency.
- Latency (video off, 154 500 ticks): BEV p95 17.4 ms, planner p50/p95 20.6/47.4 ms, controller 0.1 ms, **stack p50/p95/p99 31.0/62.8/70.4 ms; 18 % of ticks > 50 ms**.
**Held-out evaluation (when):** B1 has not been run on the 200 held-out routes. Plan: once B3 is frozen (Phase 3), run B0, B1, B2 and B3 on the held-out 200 with configs frozen (no changes after seeing them; seed 0 first, more seeds if time allows), and report those as the matrix results; dev20 numbers stay labelled as tuning-set.
**New collisions, diagnosed:** 36792 seeds 0 and 2: adjacent-lane car merging from behind (smoke-8 mechanism, D-036 update; known limit). 26023 seed 2: merge conflict with a 10 m/s target-lane car while straddling the lanes (the planner bug below was found here, but did not cause it: D-040).
**Bug found, not fixed (outside B1.1 scope): "emergency latch".** The planner starts each plan from the previous plan's acceleration (lattice.py, change C). After an emergency plan (−8 m/s²) every normal candidate starts below −a_decel_max (−6) and is rejected for `accel`, so emergency is re-chosen until the speed drops below ~4 m/s (where the existing clamp −v/0.5 takes over) or the speed deviates by 1.5 m/s. b1_dev_v3: 20 episodes, 83 ticks over 60 route-runs; in 26023 seed 2 it braked from 7.2 to ~0 m/s in front of the target-lane car (ticks 194–202) before it hit us. **[Corrected in D-040: in b1_dev_v4 the same ticks evaluate normal candidates and all of them collide with that car, so the emergency stop was genuine; the lock-in did not cause it.]** Fix candidate: clamp a0 to [−a_decel_max, a_accel_max]. Nitin's call: fix before B2 (needs a B1 rerun) or carry into B2/B3 unchanged.
**Known limits carried into B2 (not tuned):** gap acceptance in continuous traffic (26023 stall, 334, 26872, 34183, 34436, 11658); stopping position while waiting (tail across the evaluator's stop line, 11658; 18868 box checks); 24906/25727 accident cars; adjacent-lane merge from behind (36792); the emergency latch; the shared LongitudinalPID's creep at v_target = 0 (D-038, B2 designs longitudinal control).
**Phase 2 gate items (recorded now, per Nitin):**
1. **Accepted deviation, 50 ms tick budget:** the plan asks for planner + controller to fit 50 ms. Measured: stack p95 62.8 ms (b1_dev_v3), 62.7 ms (b1_dev_v2). Accepted because in synchronous mode compute time does not drop ticks, and D-031 measured its effect on outcomes: 0/60 route-runs changed at 65 ms per tick vs b0_dev_v2 (`docs/evidence/D-031_timing_b0_sleep65_vs_b0_dev_v2.json`). Not acceptable for a real-time car; revisit with C++/pybind11 (optional extension) or for B5's latency study.
2. **D-036 simplification:** the lane-change length uses the speed reference at the planner's first tick for every change on the route.
**Interview soundbite:** "Fixing three bugs (a reference-line kink, debris treated as a wall, a red-light rule measured to the wrong point) raised the dev score from 55 to 65 with less seed spread. The new collisions all trace to things perfect perception can't fix: merging behaviour and when to accept a gap."
**Outcome (Phase 6 review, 2026-12-01):** Superseded by D-040 (b1_dev_v4, emergency lock-in fix); b1_dev_v4 is the B1 used everywhere since.

## D-040: Emergency lock-in fix (B1.2) and B1 frozen as `b1_dev_v4` (Phase 2)
**Context:** D-039 found that each lattice plan starts from the previous plan's acceleration; after an emergency plan (−8 m/s²) every normal candidate was rejected for `accel`, so emergency was re-chosen until ~4 m/s (b1_dev_v3: 83 ticks, 20 episodes). Nitin approved a fix strictly limited to this (B1.2).
**Options considered:** (a) clamp the carried-over a0 to the normal candidates' limits; (b) reset a0 to 0 after an emergency plan (reintroduces the flat-start creep that change C fixed); (c) let normal candidates start at any a0 and only check the limit after t > 0 (hides a real jump in commanded deceleration).
**Decision:** (a): `a0 = clip(a0, −a_decel_max, a_accel_max)` in `LatticePlanner.plan`. Test first: `tests/test_emergency_latch.py` (emergency plan, hazard gone on the next tick → must not re-choose emergency); failed before the fix (66 of 70 candidates rejected for `accel`), passes after; 177 tests.
**Smoke:** `results/scratch/b1smoke9` (26023, 25134, 26828; seed 0): 0 lock-in ticks; DS 57.9 / 100 / 100 (= v3 seed 0).
**Measured, b1_dev_v4 (code 1c5f419; dev20 = TUNING SET, 3 seeds, PRIVILEGED, route file `bench2drive_0.0.4_val.xml`):** DS **64.64 ± 1.56** (v3 65.19 ± 0.60), DS_lb2 18.58 ± 1.38 (18.34), SR 36.7 ± 2.9 % (same), RC 70.9 % (71.5). Lock-in ticks **0** (83). Statuses, collisions, red lights and lane infractions identical in count and route/seed (6 / 2 / 4). Stack latency p95 63.5 ms. 18 of 20 routes identical per seed; changes: 25134 seed 1 83.6 → 49.7 (same until tick 774, a red-light stop during a lane change; the clamped start brakes slightly differently, the car stops ~1 m further on, and the traffic then diverges; v4 stalls behind a stationary vehicle at s = 93 vs v3 at s = 143; within the route's v3 seed spread 100 / 84 / 81); 26872 −0.8 mean. Evidence: `docs/evidence/B1_2_freeze_compare_b1v3_b1v4.md`.
**Correction to D-039:** the 26023 seed-2 collision is unchanged in v4 (identical trajectory to the cm until tick 576). At ticks 194–202 the planner now evaluates normal candidates, and all of them collide with car 144, so that emergency braking was genuine. The lock-in was a real bug, but it did not cause any collision in v3.
**Was it right?** Yes as a bug fix (lock-in gone, nothing else moved beyond seed-level divergence); the score change (−0.55 DS) is within seed noise and one route-run. B1 is frozen as `b1_dev_v4`; v3 stays read-only as superseded.
**Interview soundbite:** "I fixed a real bug, the score went down by half a point, and that was the honest result: the one collision I'd blamed on it turned out to be a genuine emergency stop when I re-ran with the fix and read the candidate logs."
## D-041: B2 longitudinal control: the stop fix belongs to B2, measured with an ablation (Phase 2, B2 design)
**Context:** D-038 found that the shared `LongitudinalPID` throttles while the planner commands a stop: the integral winds up during a slow approach and outweighs the small negative P term of the new error, and the hold brake only engages below 0.3 m/s. Size (b1_dev_v3 tick logs, read-only): of 2 324 ticks with v_target < 0.05 while rolling at ≥ 0.3 m/s, **1 767 (76 %) had throttle > 0**, in 380 episodes (most: 23469, 24906, 10791, 11658, 34436). Reproduce the tick count: `python eval/compare_control.py results/b1_dev_v3 --seeds 0,1,2` (creep_ticks 1767; b1_dev_v4: 1632). B0 never commands a stop while rolling (0 such ticks), so it never showed. Throttle while faster than target by > 0.5 m/s, a general overshoot, is small in both (B0 2.4 %, B1 1.1 % of ticks; excess p50 ≈ 0.7 m/s): not targeted.
**Does the fix belong to B2?** Yes. It changes the Controller (throttle/brake from a speed target), which is exactly B2's row; B0 and B1 are frozen with the old PID. Implemented as an opt-in flag (`no_throttle_when_stopping`, default false), so B0/B1 code paths are byte-identical (test).
**Options considered:** (a) leave the PID unchanged, B2 = MPC only; (b) a stop rule in the PID: when v_target < 0.05 and still rolling, throttle 0, drop any positive integral, brake ≥ `stop_brake_min` (0.2); (c) replace the cascade with the MPC's planned acceleration through a calibrated acceleration → throttle/brake map (D-029's fallback; needs CARLA calibration data, a bigger change); (d) fix it in the planner (no: the planner already says "stop").
**Decision:** (b) for B2 (`configs/b2.yaml`); (c) stays deferred per D-029. The MPC already passes a commanded stop through (`v_target = 0` when the planner's speed at the car is ≤ 0.05), so the fix fires in B2 (test through `MPCController`).
**Ablation (so B1 → B2 splits into "MPC" and "stop fix"):** run `b2_dev_mpc_only` (`configs/b2_mpc_only.yaml`: MPC with B1's PID exactly) next to `b2_dev`, both dev20 × 3 seeds (≈ 7 h each). B1 → B2_mpc_only = value of MPC (lateral control plus the MPC's speed shaping); B2_mpc_only → B2 = value of the stop fix under MPC. Each step changes one thing. The other order (B1 → B1 + fix → B2) is not run, so an MPC × fix interaction is not measured; say so when reporting.
**Parameters:** stop_brake_min 0.2 is a starting value, not measured (the P term alone gives brake 0.09 at 0.35 m/s, too weak to stop within the ~0.9 m D-038 overshoot); CARLA's brake → deceleration map is not calibrated. Check stop overshoot in the B2 smoke test; any change goes here.
**Tests:** `tests/test_longitudinal_stop.py` (5): the default reproduces the D-038 creep (integral at its 0.3 cap: throttle > 0, brake 0); with the fix no throttle at 0.9…0.35 m/s and brake ≥ 0.2; standstill hold unchanged; normal tracking identical; pull-away after the stop is P-dominated (no lurch); MPC path with the fix off creeps and on doesn't.
**How we'll know it was right:** in B2, ticks with v_target < 0.05, speed ≥ 0.3 m/s and throttle > 0 → 0 (b1_dev_v3: 1 767); smaller overshoot past red-light / stop-sign stop points than b2_dev_mpc_only; no new rear-end collisions from the firmer stop.
**Interview soundbite:** "The planner said stop, and the speed PID kept a little throttle on, because its integral remembered the slow approach. That's a controller bug, so I fixed it in the controller row (B2) and ran B2 with and without the fix, so the score change splits cleanly into MPC and stop logic."
**Outcome (Phase 6 review, 2026-12-01):** Measured and not adopted for the matrix: the variant with the stop fix (`b2_dev`) scored DS 52.90 vs 57.10 for MPC steering alone (`b2_dev_mpc_only`); the reported B2 is the one-change variant (D-044).

## D-042: B2 keeps the lattice's 0.5 s speed preview: the MPC's effective preview is ~0.4 s, not 0.8 s (Phase 2, B2)
**Context (Nitin's check):** the lattice samples each output point's speed `preview_s` = 0.5 s ahead for pure pursuit (D-028), and the MPC passes its PID its own planned speed `speed_preview` = 3 × 0.1 s ahead. Does B2 track speeds 0.8 s ahead (a double preview), which would confound B1 → B2?
**Measured (offline, real lattice plans fed to both controllers; τ = plan time at which the planned speed equals the controller's PID target; accelerating from 2 and 5 m/s, braking for a stopped car from 2, 6 and 8 m/s):**
| | preview_s 0.5 (B1 setting) | preview_s 0 |
|---|---|---|
| pure pursuit + PID | τ = 0.50 s (all cases) | 0.00 s |
| MPC (PID target = its v[3]) | **τ = 0.32–0.43 s** | 0.14–0.28 s |
| MPC reference v_ref[3] | 0.50–0.61 s | 0.00–0.13 s |
Reproduce: `python scripts/diag/speed_preview.py`.
**Why not 0.8 s:** (1) the MPC's reference starts at the rear-axle projection, 1.38 m behind the centre, where the trajectory holds the plan's speed at t = 0 + 0.5 s, so for the first 1.38 / v seconds the reference doesn't advance in plan time; (2) the acceleration-rate cost (r_da 2) makes the MPC's planned speed lag its reference by ~0.15 s.
**Options considered:** (a) keep the shifted speeds; (b) give the MPC unshifted speeds (preview_s 0 for B2); (c) also remove the MPC's own speed_preview.
**Decision:** (a). The double preview doesn't happen: with the shift, B2's effective preview (0.32–0.43 s) is close to B1's (0.50 s); without it, B2 would track 0.14–0.28 s, i.e. lag the plan more than B1 does, which would be a confound in the other direction. No code or config change.
**Test:** `tests/test_speed_preview.py` (5 cases): pure pursuit τ = 0.50 ± 0.02 s; MPC τ in [0.25, 0.6] s (a double preview would fail at ≈ 0.8).
**Trade-offs / risks:** the residual difference (~0.1–0.2 s less preview in B2) is part of "the controller swap"; if B2 shows later braking at stops than B1, this is a candidate explanation (check stop overshoot).
**Update (D-043):** the MPC's speed reference is now time-indexed from the plan, so it no longer reads `traj.v` (preview_s no longer matters to the MPC); re-measured τ: reference v_ref[3] = 0.50 s exactly, MPC PID target 0.38–0.46 s (`scripts/diag/speed_preview.py`). The conclusion (no double preview; B2 ≈ B1's 0.5 s) holds.
**Interview soundbite:** "Two components each added a speed look-ahead, which looked like a 0.8-second double count. Measuring it on real plans showed 0.4 s, because the MPC reads the path from the rear axle and smooths acceleration, so I kept it and wrote a test so it stays that way."
**Outcome (Phase 6 review, 2026-12-01):** Right. With matched preview the B1 vs B2 comparison isolates steering; B2's loss is from close-quarters deadlocks (D-046), not preview lag.

## D-043: MPC speed reference indexed by time from the plan, not marched along the path (Phase 2, B2 bug)
**Context:** smoke test `results/scratch/b2smoke1` (configs/b2.yaml, 8 dev routes, seed 0, commit 078d1bb) was not clean: median moving fraction 0.06 vs 0.64 for b1_dev_v4 seed 0; RC fell on 6 of 8 routes (22983 100 → 38, 26828 100 → 32, 26023 63 → 29, 334 44 → 28); 11658 stopped 3.9 m past a stop point. Tick logs: no blocker; the car crawled (22983: 50 m in 4 000 ticks at 0.89 m/s, PID target 1.08, throttle 0.27) while the planner chose `keep` / `follow` plans accelerating to ~8 m/s.
**Cause (reproduced offline):** `MPCController._reference` built the speed reference by marching along the trajectory at the reference's own speed, starting at the rear axle (1.38 m behind the centre, where points carry the plan's t = 0 + 0.5 s speed). At 0.3 m/s the 2 s horizon covered 1.29 m and ended behind the centre, so v_ref was flat at 0.64 m/s while the plan reached 4.3 m/s at 2 s; the MPC asked for +0.07 m/s over the current speed (pure pursuit +0.34). With CARLA's weak low-throttle response the loop settled into a crawl. D-042's lower-than-B1 effective preview was the high-speed face of the same effect.
**Options considered:** (a) tune q_v / r_da (treats the symptom; the reference itself is wrong); (b) start the march at the centre (still slow-marching at low speed); (c) index the reference by time from the plan the lattice already attaches (`traj.info` t_plan, v_plan).
**Decision:** (c), `MPCConfig.plan_time_reference` (default true; both B2 configs): position at step k = where the plan's own speed takes the car by t = k·dt (from the rear-axle projection); speed v_ref[k] = plan speed at k·dt + `plan_time_offset_s` 0.2 s, so the PID target (MPC speed 0.3 s ahead) lands near the plan at 0.5 s, like B1's pure pursuit. Trajectories without a plan (route_follow) keep the old march. B0/B1 unaffected (no MPC).
**Tests:** `tests/test_speed_preview.py::test_mpc_asks_for_the_plans_acceleration_at_low_speed` (0.3, 0.9, 2.0 m/s): v_ref[3] = plan(0.5 s) exactly, the reference is not flat, and the MPC's target gain ≥ 0.6 × pure pursuit's (measured 0.62–0.77; the rest is the acceleration-rate cost smoothing from a_prev = 0 on the first tick). Failed before the fix (gain 0.07 vs 0.34 at 0.3 m/s). Effective τ now 0.38–0.46 s (D-042 update).
**How we'll know it was right:** the B2 smoke rerun moves like B1 (moving fraction, RC) on the same routes; stop overshoot no worse than B1.
**Interview soundbite:** "My MPC walked along the path at the reference speed to find what speed to aim for. At walking pace it never walked past its own bonnet, so it saw a flat profile and the car crawled for whole routes. Indexing the reference by time from the planner's plan fixed it, and a unit test at 0.3 m/s now catches it."
**Outcome (Phase 6 review, 2026-12-01):** Right. The smoke rerun moved like B1; B2's later DS loss was traced to deadlocks, not speed tracking.

## D-044: In B2 the MPC steers; the speed PID tracks the plan's reference speed, as in B1 (Phase 2, B2 bug / design)
**Context:** smoke 2 (`results/scratch/b2smoke2`, after D-043, commit 6e94539) fixed the crawl on 22983 / 24519 (both 100 again; mean DS over the 8 smoke routes 48.7 → 63.0, B1 v4 seed 0: 78.9), but B2 still needed **about twice the ticks per route** (22983 2 978 vs 1 404; 24519 3 417 vs 1 510) and sat near standstill: on 22983 ~1 000 ticks at 0.1 m/s with PID target ~0.8 m/s and throttle ~0.19 (B1 at the same place: target 1.6, throttle 0.33, moving). Cause: D-029's cascade risk. The PID tracked the MPC's own planned speed 0.3 s ahead; the MPC replans from the measured speed every tick and its acceleration-rate cost ramps acceleration up slowly, so that target sits only a little above the current speed (0.62–0.77 of pure pursuit's gain, D-043). From standstill the resulting throttle stays below CARLA's breakaway, and every emergency tick resets the integral. Also suspected (not separately verified) in smoke 2's 26828 stall (RC 63) and 6673's two collisions (slower junction entry).
**Options considered:** (a) tune r_da / q_v (keeps the lagging target; still below breakaway somewhere); (b) PID tracks the reference speed at the same preview point, i.e. with D-043 exactly the plan's speed 0.5 s ahead, the target B1's pure pursuit gives its PID; the MPC handles steering (its speed states stay in the QP for the linearisation); (c) acceleration feedforward through a calibrated throttle/brake map (D-029's fallback; needs calibration data).
**Decision:** (b), `MPCConfig.pid_target = "reference"` (default; both B2 configs). `"mpc"` keeps D-029's behaviour for reference. This also makes Nitin's split exact: B1 → `b2_dev_mpc_only` changes only the **lateral** controller (pure pursuit → MPC; same PID target, same PID), and `b2_dev_mpc_only` → `b2_dev` changes only the longitudinal stop fix (D-041).
**Scope (Nitin, recorded):** B2 now tests **MPC lateral control only**. The speed loop is B1's (same target, same PID), plus the D-041 stop fix in `b2_dev` only. Any B1 → B2 result is about steering (and, for `b2_dev_mpc_only` → `b2_dev`, the stop fix), not about MPC speed control.
**Trade-offs / risks:** B2 no longer uses the MPC's acceleration / jerk shaping for speed, which D-029 listed as a benefit; longitudinal comfort in B2 comes from the planner's quartic/quintic profiles, as in B1. Revisit with (c) if longitudinal comfort is the question.
**Tests:** `tests/test_speed_preview.py::test_mpc_pid_target_is_the_plan_half_a_second_ahead_like_pure_pursuit` (7 cases incl. 0.1 and 0.9 m/s): MPC PID target = plan(0.5 s) exactly and = pure pursuit's within 0.05 m/s. D-042/D-043 measurements pinned to `pid_target="mpc"`; `scripts/diag/speed_preview.py` prints both.
**Interview soundbite:** "My MPC both steered and set the speed target, and its smoothing made it ask for so little speed from a standstill that CARLA's car didn't move. Since the question for B2 is lateral control, I let the MPC steer and gave the speed loop exactly the same target as the baseline, which also made the ablation clean."
**Outcome (Phase 6 review, 2026-12-01):** Right. It made B1 → B2 a single change (lateral only), which is why B2's held-out loss (−4.54 DS) can be pinned on MPC steering.

## D-045: No first-sample gate on the MPC's speed target; smoke 4 shows the slowdown is not MPC steering (Phase 2, B2; last fix round)
**Context:** smoke 3 (`results/scratch/b2smoke3`, b2, commit a33e113) still took 1.3–2× B1's ticks on completed routes. Nitin's test: smoke `b2_dev_mpc_only` (`results/scratch/b2smoke4_mpc_only`, same commit, same 8 routes, seed 0) and compare ticks, moving fraction and p95 j_lon:
| | B1 `b1_dev_v4` s0 | `b2_mpc_only` (smoke 4) | `b2` (smoke 3) |
|---|---|---|---|
| ticks 6673 / 22983 / 24519 / 25134 / 26828 | 907 / 1404 / 1510 / 1824 / 1047 | 1536 / 1499 / 2703 / 4000 / 1156 | 1771 / 1895 / 2965 / 3056 / 4000 |
| sum of ticks, 8 routes | 18 692 | 22 894 | 25 687 |
| median moving fraction | 0.64 | 0.33 | 0.22 |
| median p95 \\|j_lon\\| moving (m/s³) | 2.70 | 4.51 | 4.92 |
| mean DS, 8 routes | 78.9 | 66.5 | 69.8 |
So mpc_only is also slow: the stop fix is not the main cause (it adds some: 26828 stalls only with it).
**What the logs show (not steering):** mpc_only keeps B1's pace for most of each route (24519 identical to within ~30 ticks through s = 90; 6673 reaches s = 70 27 ticks *earlier* than B1) and tracks its own trajectory better (track_err p95 0.05–0.06 m). The time is lost in one or two traffic episodes per route near standstill: on 6673 it arrives at the end zone into a stream of crossing cars (10–14 m/s) that B1 missed, then creeps to the route end on small targets (~0.3 m/s, throttle ~0.08, below CARLA's breakaway); on 24519 the planner holds a different lateral position (1.15 m from the route vs 0.31) while a car closes. These are trajectory-timing divergences (cf. 25134 in D-040), amplified by low-speed pull-away.
**The one longitudinal difference left vs B1 (found here):** `MPCController.step` set v_target = 0 whenever v_ref[0] (the plan at 0.2 s) ≤ 0.05, even when the plan's speed at 0.5 s was not 0. Pure pursuit has no such gate. At standstill this triggers the hold brake and the integral reset in BOTH B2 configs (and with the stop fix, braking ≥ 0.2 while rolling) on a single low first sample. Smoke 3: 155 ticks with v_target < 0.05 under a keep/follow plan, all at standstill (B1: 0). This is Nitin's suspect, generalised: it was not specific to the stop fix.
**Decision:** with `pid_target = "reference"` the PID target is exactly B1's (plan speed 0.5 s ahead), no gate. A plan that really stops is ≈ 0 at 0.5 s, so the hold brake and the D-041 stop fix still engage (they now trigger only when the plan stops within 0.5 s, not on one low first sample). `"mpc"` keeps the old gate. Tests: `test_a_slow_first_sample_does_not_zero_the_speed_target` (both configs; failed before: target 0 vs 0.38), `test_a_plan_that_really_stops_still_holds_the_brake`; 205 tests.
**Time box (Nitin):** this is the last fix round. After it, `b2_dev_mpc_only` and `b2_dev` run on dev20 × 3 seeds whatever the outcome; no weight tuning; B2 doesn't have to beat B1.
**Interview soundbite:** "The ablation ruled out my first suspect, the stop fix. Reading the logs ruled out the second, the MPC's steering. What was left was one line in my own glue code that zeroed the speed target on a single low sample."
**Outcome (Phase 6 review, 2026-12-01):** Right. The slowdown was not MPC steering; no gate was needed, and B2's final numbers use this setting.

## D-046: B2 result: MPC lateral control is smoother but loses DS on dev20; reported as measured (Phase 2, B2)
**Context:** per the D-045 time box, `b2_dev_mpc_only` (`configs/b2_mpc_only.yaml`) and `b2_dev` (`configs/b2.yaml`) ran on dev20 × 3 seeds at commit ab7ecf4 with no further fixes or tuning. Route file `bench2drive_0.0.4_val.xml`, PRIVILEGED (oracle BEV, exact pose). These are tuning-set numbers (D-039). Smoke 5 (`results/scratch/b2smoke5`, b2, 8 routes, s0) checked D-045 first: the gate is gone (0 creep, track_err p95 0.047 m), but the mean DS over the 8 routes is 62.9 (smoke 3: 69.8, B1 v4 s0: 78.9) and the median moving fraction is 0.16. D-045 fixed a real bug, but not the main cause.
**Result (3 seeds, mean ± std):**
| | B1 `b1_dev_v4` | `b2_dev_mpc_only` (MPC lateral) | `b2_dev` (+ stop fix) |
|---|---|---|---|
| Driving Score | 64.64 ± 1.56 | 57.10 ± 1.95 | 52.90 ± 2.90 |
| Route completion % | 70.9 | 64.0 | 61.2 |
| Success rate % | 36.7 | 25.0 | 20.0 |
| Infraction penalty | 0.929 | 0.914 | 0.901 |
| Infractions over 60 route-runs (red light / veh. collision / outside lanes / blocked) | 2 / 6 / 4 / 2 | 6 / 6 / 1 / 3 | 4 / 10 / 0 / 3 |
| track_err p95, median over route-runs (m) | 0.061 | 0.032 | 0.030 |
| p95 \|a_lat\| moving (whole route), m/s² | 0.124 (0.044) | 0.090 (0.015) | 0.090 (0.010) |
| p95 \|j_lat\| moving (whole), m/s³ | 0.307 (0.105) | 0.153 (0.025) | 0.163 (0.023) |
| p95 \|j_lon\| moving (whole), m/s³ | 3.61 (2.22) | 3.81 (1.96) | 4.54 (1.92) |
| median moving fraction | 0.31 | 0.11 | 0.10 |
| creep ticks (D-038) | 1 632 | 1 813 | 0 |
| red-light/stop-sign stops: n, overshoot mean / max (m) | 4, +0.80 / +0.90 | 3, +0.90 / +0.90 | 9, −0.08 / 0.00 |
| controller ms p50 / p95 | 0.06 / 0.07 | 2.57 / 3.41 | 2.46 / 3.41 |
| stack ms p50 / p95 | 31.0 / 63.5 | 35.0 / 64.8 | 32.2 / 60.2 |
Sources: `results/analysis/b2_dev/a3_compare_control_vs_b1_dev_v4/` (a1 is superseded: its overshoot episodes counted a light already behind the car, giving a false "+3.9 m" on 34183 with no red-light infraction; the definition is fixed in `eval/compare_control.py` with a test) and `results/analysis/b2_dev/a2_compare_runs/report.md`.
**Split, judged on aggregates:**
- **B1 → `mpc_only` (MPC lateral): −7.5 DS.** Tracking and lateral comfort clearly improve (track_err p95 halves, moving j_lat p95 halves), but DS and RC drop. About 73 % of the drop (−110 of −151 route-points) is two routes that time out (TickRuntime = 4 000-tick limit) on **all 3 seeds**: 23469 (100 → 41) and 26370 (87 → 35). Both are planner deadlocks: the car stops close behind a stopped or slow vehicle, every lattice candidate fails the collision check, and the emergency fallback holds until timeout (26370: 4.9 m behind parked actor, 144 collision rejects per tick, 3 500 ticks). On 26370 the MPC car drifts from 0 to +0.36 m off the route centre while tracking its own trajectory to ~0.01 m; B1 returns to +0.07 m and finds a 3.5 m overtake at s ≈ 53. **Hypothesis, not tested:** each tick the lattice replans from the measured lateral offset, and the MPC tracks the start of that plan closely, so nothing pulls the car back to the centre at low speed. Pure pursuit's lookahead aims further along the plan, where d is closer to its target. The offset then changes which overtake candidates are collision-free. Across all ticks the median |CTE| is not worse with MPC (v 1–3 m/s: 0.138 vs 0.168 m), so this is a local effect, not a global bias.
- **`mpc_only` → `b2_dev` (stop fix): −4.2 DS.** It does its job: creep 1 813 → 0, and stops end at or before the line (9 stops, max 0.00 m, vs B1's +0.9 m on 11658). The loss comes from 26828 (2 of 3 seeds: the same close-quarters deadlock, 2.5 m behind a stopped car) and 6673 (collisions in 2 seeds), which are trajectory-timing divergences of the D-040 / 25134 kind. Longitudinal jerk rises (moving p95 3.81 → 4.54 m/s³) from the harder stop braking (`stop_brake_min` 0.2).
**Decision:** report B2 as measured: on dev20, lateral MPC (B2) scores **lower** than pure pursuit (B1), with better tracking and lateral comfort. No further fixes in B2 (time box). For B3, the configuration to carry forward is Nitin's call (options at the Phase 2 gate): (a) B1's controller (best DS) or (b) `b2_dev` (smoothest, no creep, no overshoot) plus a test of the drift hypothesis.
**Known limit surfaced (planner, not controller):** close-quarters deadlock. If the car is stopped within ~5 m of a stationary vehicle, no lattice candidate passes the collision check and the emergency stop holds forever. It also appears in B1 (10791 "Agent got blocked"), and both B2 configs hit it more often. Natural home: Phase 3 (a creep / nudge-around candidate, or a recovery state).
**Trade-offs / risks:** dev20 has 20 routes and three of them carry most of the difference, so B1 vs B2 is a statement about failure modes, not a precise effect size. The moving-only comfort p95s are computed over fewer moving ticks for B2 (moving fraction 0.11 vs 0.31).
**How we'll know it was right:** if B3 keeps the MPC, the drift hypothesis must be tested (CTE vs speed on 26370 with a lookahead point in the MPC reference) before the full-route run, and the deadlock must be addressed. Otherwise B3 uses B1's controller.
**Interview soundbite:** "Swapping pure pursuit for an MPC halved my tracking error and lateral jerk but cost 7.5 Driving Score points. Almost all of that came from two routes where a 35 cm offset left the planner with no collision-free way past a parked car. A better controller doesn't help if the planner can't get out of a tight spot."
**Evidence (in repo):** `docs/evidence/B2_dev_compare_b1v4_b2mpconly_b2.md` (aggregate scores, per-route table, controller metrics, smoke 5).
**Outcome (Nitin, Phase 2 gate):** gate approved; option (a) chosen, see D-047. The drift hypothesis goes to future work, untested.
**Which run is "B2" (Nitin, held-out review):** the reported B2 is **`b2_dev_mpc_only`** (`configs/b2_mpc_only.yaml`, commit ab7ecf4), and the held-out B2 (`b2_heldout`) uses the same config and commit. Why: the experiment matrix requires each row to change exactly one thing, and `mpc_only` changes only the lateral controller vs B1 (MPC steering, speed PID unchanged, D-044). `b2_dev` adds a second change (the stop fix in the speed controller), so it is a variant, not the matrix row. The choice follows the one-change rule, not the score (`mpc_only` also scored higher, 57.10 vs 52.90).

## D-047: B3 = B1 v4 + safety layer; B2 is a side branch (Phase 3)
**Context:** D-046. On dev20 × 3 seeds, B2 (MPC steering) scored lower than B1 (DS 57.1 vs 64.6) despite better tracking. B2's stop fix removed creep and overshoot but lost a further 4.2 DS.
**Options considered:** (a) B3 builds on B1 v4 (pure pursuit + PID, no stop fix); (b) B3 builds on `b2_dev` after testing the drift hypothesis and fixing the deadlock.
**Decision (Nitin):** (a). B3 = B1 v4 config + `safety: ttc` (D-048). That is the only change: same planner, controller, BEV and commit-frozen B1 code paths. B4/B5 inherit B3's controller. The matrix in experiment matrix is updated: B2 is reported as a side result ("value of MPC" was measured, and was negative on dev20), and B3 → B5 use pure pursuit + PID.
**Explicitly not in B3:** the close-quarters deadlock fix (D-046 known limit: stays, so B1 → B3 isolates the safety layer); the B2 stop fix (no-throttle-when-stopping); the MPC drift hypothesis (future work, untested).
**Trade-offs / risks:** B3 keeps B1's PID creep (1 632 ticks on dev20) and its +0.9 m stop overshoot on 11658 (one red-light infraction in seeds 0–1). Those are known and attributable to B1, so they don't confound B1 → B3.
**Interview soundbite:** "My MPC tracked better but drove worse in closed loop, so I froze it as a negative result and built the safety layer on the simpler controller. That way each row of the experiment matrix still changes exactly one thing."
**Outcome (Phase 6 review, 2026-12-01):** Right. B3 → B4 → B5 each changed one thing, so the perception gap (+1.03 [−1.74, +3.92] held-out) and the engine swap (+0.11 [−1.63, +1.84]) are clean attributions. B2 stays a reported side result.

## D-048: Safety layer design: space-time conflict check of the planned path over a few speed profiles (Phase 3) **[APPROVED with two changes, see update]**
**Context:** the lattice already checks every candidate against predicted objects (time-indexed circles, lane-following or road-truncated constant-velocity prediction, D-024/D-032), and falls back to a −8 m/s² emergency stop when every candidate collides. With oracle input, a forward-only safety layer that repeats that check would mostly be silent, so B3 would measure nothing. The measured gaps are elsewhere. B1 v4's 5 distinct vehicle collisions over 60 dev route-runs (from the tick logs' `blockers` column, matched by actor id; the evaluator's "collision location" is the ego's own position):
| Route-run | Other actor | Geometry | Why the planner missed it |
|---|---|---|---|
| 36792 s0 | 19807, 10 m/s | from behind-left, merging into our lane (ego 6.9 m/s) | rear filter: lane-keeping candidates ignore objects behind; first logged as a blocker at 3.3 m |
| 36792 s2 | 19728, 10 m/s | from behind, closing at ~1.6 m/s while ego drove 8.4 m/s | seen as a blocker of 5 candidates from 9.8 m (conflict t = 0), but the chosen `follow` candidate was a lane-keeper, so the rear filter skipped it |
| 26023 s2 | 144, 10 m/s | from behind in the target lane during our lane change (ego 5.7–7.3 m/s) | the planner saw it, found no candidate free, and emergency-braked mid-lane-change (cte 1.0 m) in front of a car closing at ~3 m/s |
| 26370 s1 | 17071, 0 m/s | parked car (VehicleOpensDoor), ego at 1 m/s | the opening door is not part of the bounding box |
| 10791 s2 | 12891, 0.6 → 8 m/s | approaching while the ego was already stopped (v 0.3) | no speed action helps a stopped car; also the known duplicate-record route |
So 3 of 5 involve a car **from behind / the side**, and in one (26023) the planner's hard braking made it worse. Other B1 v4 infractions: 3 yield-to-emergency-vehicle (25538, all seeds), 2 red lights (11658), not safety-layer problems.
**Options considered:**
- (a) **Classic forward TTC**: TTC = gap / closing speed to the lead in our lane, brake below a threshold. Simple, but by construction blind to crossing, merging and rear threats, and redundant with the planner on oracle input.
- (b) **RSS-style safe distances** (longitudinal + lateral safe distance with response times). Principled and explainable, but needs lane-aligned geometry for every pair, and its lateral rules assume both cars respond. Heavier, with more parameters to justify.
- (c) **Space-time conflict check over speed profiles** (recommended): keep the planner's **path**, evaluate a few **speed profiles** along it against predicted objects in all directions (no rear filter), and pick the gentlest conflict-free one; if none is conflict-free, pick the one whose first conflict is latest.
**Decision (proposed):** (c), `planning/safety.py: TTCSafetyLayer`.
1. **Profiles along the planner's path** (path never changed: a speed-only override cannot steer into a static obstacle, and lateral choices stay the planner's): P0 = planned; P1 = hold current speed (no acceleration); P2 = yield −2 m/s²; P3 = comfort stop −4 m/s²; P4 = emergency −8 m/s² (= the lattice's `a_emergency`). Each starts from the measured speed.
2. **Conflict test per profile:** the ego's oriented box (same circles as the lattice) moved along the path with that profile, against every object's predicted poses (the **same predictor as the planner**: lane-following branches, else CV truncated off-road), sampled at 0.1 s over **H = 4 s** (stopping from 13.9 m/s at 4 m/s² takes 3.5 s). Margins: vehicles 0.3 m, static 0.2 m, pedestrians/cyclists 0.8 m; no time buffer (the planner's 0.5/1.5 s buffers are comfort, and the last line should only act on actual predicted overlap). **TTC(profile) = time of first overlap** (∞ if none): a generalised TTC that also covers crossing, merging and rear threats.
3. **Choice:** if P0 is conflict-free → pass through unchanged (the expected case). Else the first conflict-free profile in order P1 → P4 (gentlest first). If none, the profile with the **largest TTC**: braking when the threat is ahead, not braking when it is behind (26023 s2). Ties go to the gentler profile.
4. **Pedestrian-in-path rule:** a pedestrian/cyclist currently inside the path corridor (half-width + 0.8 m) ahead within the planned stopping distance forces at least P3, whatever its predicted motion (CV says "walks out of the way"; we don't bet on that).
5. **Hysteresis:** an override is held until P0 has been conflict-free for 0.5 s (10 ticks), to avoid brake/release chatter.
6. **Output:** the same path with `traj.v` rewritten to the chosen profile, sampled with the lattice's 0.5 s preview convention (D-042) so pure pursuit + PID tracks it exactly like a planner profile; `info.t_plan/v_plan` updated.
7. **Logging (per tick):** `safety_active`, `safety_profile`, `safety_reason` ∈ {front, crossing, merge/side, rear, pedestrian_in_path}, from the threat's bearing and relative heading at detection; `safety_obj`, `ttc_planned`, `ttc_chosen`, `safety_ms`. Every override is logged with its reason (Phase 3 task 2).
**Threat coverage (explicit):**
| Threat | Example | Covered? | Response |
|---|---|---|---|
| Lead in our lane braking / stopped | 22983 HardBreakRoute | yes (mostly redundant with the planner on oracle input) | P2–P4 |
| Cut-in ahead from an adjacent lane | | yes | P1–P3 |
| Crossing vehicle at a junction (incl. red-light runner) | 6673, 26872 | yes, if its predicted path crosses ours within 4 s | P2–P4 |
| Pedestrian/cyclist crossing or standing in path | 24519, 10791 | yes (+ in-path rule) | P3/P4 |
| **Car merging into our lane from behind / beside** | **36792 (2/3 seeds)** | **yes: the main gap closed vs the planner** (no rear filter; lane-following prediction follows the merging lane) | P1/P2, i.e. yield so it merges ahead, unless braking makes the first conflict earlier |
| Faster car behind in our lane | 26023 s2 | **partly**: the layer never picks a harder brake than needed when it makes a rear conflict earlier, and may soften the planner's emergency stop. It cannot accelerate away or move sideways | largest-TTC profile |
| Our own lane change into a car from behind | 26023 s2 | **no** lateral abort (path is the planner's); speed only | |
| Car merging from behind that ends up behind us in our lane (added after smoke 1) | 36792 smoke 1 | **no**: within 1.75 m laterally it counts as a follower (change 1), and slowing cannot prevent a rear-end | |
| Door opening from a parked car | 26370 s1 | **no** (door not in the box) | |
| Being hit while stationary | 10791 s2 | **no** (no speed action helps) | logged only |
| Emergency vehicle from behind | 25538 | **no** (needs pulling over) | |
| Red lights / stop signs | 11658 | **no** (planner rules, D-038) | |
| Occluded/unseen actors | | **n/a in B3** (oracle sees everything); relevant in B4 | |
**Tracker (Phase 3 task 1):** `planning/tracking.py` (nearest-neighbour association with gating + constant-velocity Kalman filter) is built and unit-tested in Phase 3, then validated offline by feeding it oracle positions **without** velocities and comparing its velocity estimates to the truth. In B3's loop the safety layer and planner use the oracle's objects (`bev.objects`, true velocities), so B1 → B3 changes only the safety layer. The tracker enters the loop in B4, where the learned BEV has no velocities (types.py, D-024).
**Trade-offs / risks:** (1) **False alarms → stalls.** Every override slows the car, and DS punishes stalls through route completion. Using the planner's predictor (not a more conservative one) and no time buffer keeps the layer from fighting the planner; measured by overrides/km and RC vs B1. (2) The planner carries its own previous plan's acceleration (D-040), not the executed one; after an override the next plan starts from the measured speed with a mismatched a0 (clamped). Watch longitudinal jerk. (3) On oracle input many front threats are already handled by the planner, so B3 − B1 may be small; that is a valid result, and the layer's real test is B4 (noisy perception). (4) "Largest TTC" is a crude harm proxy: it ignores impact speed.
**Cost:** per tick ≤ 5 profiles × objects within 60 m, vectorised like the lattice's batch check; target ≤ 5 ms p95 (`safety_ms`). The planner p95 is already 43–49 ms (D-046), so the 50 ms gap (D-031) stays.
**Tests (written first):** a stopped lead ahead → P3/P4 and stops short; a merge from behind-left (36792 s0 geometry: 10 m/s, 4.6 m left, +5° toward our lane, ego 6.9 m/s) → P1/P2 and no overlap; a faster car directly behind plus a free road ahead → no braking override (P0); a fast rear car plus a stopped car ahead → braking chosen only as hard as needed; a crossing pedestrian → stop; a pedestrian in the corridor with zero velocity → ≥ P3; an oncoming car in its own lane on a curve → no override (lane-following prediction); hysteresis holds for 10 ticks; output speeds follow the 0.5 s preview convention.
**How we'll know it was right:** on dev20 × 3 seeds vs `b1_dev_v4`: 36792's collisions (2/3 seeds) gone; vehicle collisions per km down; RC and min-speed not worse beyond seed noise; every override's reason logged and the override rate per km reported; safety_ms p95 ≤ 5 ms. Then freeze B3 and run the held-out plan (D-039): B0–B3, seed 0, on the 200 held-out routes, about 10 h per config at the measured ~62 min per 20 routes, so ~42 h total.
**Interview soundbite:** "Textbook TTC only looks forward, but in my logs three of five collisions came from behind or the side. So my safety layer keeps the planner's path and checks a handful of braking profiles against everyone's predicted motion. It picks the gentlest one that's conflict-free, and if a crash can't be avoided it picks the one that delays it most, so it doesn't brake-check the car behind."

**Update (Nitin's approval, 2026-11-26): approved with two changes, both implemented test-first:**
1. **Rear objects:** followers in **our own lane are ignored** (judged physically with the lattice's lane reference, D-036: |offset_obj − offset_ego| < 1.75 m; ego-frame lateral as fallback). Rear objects in **another** lane are checked: they matter only if their predicted path enters our swept corridor. Why: CV extrapolation puts every faster follower into our bumper under every profile, so every profile would "conflict". Tests: `test_faster_follower_in_our_lane_on_a_free_road_is_ignored`, and the same through the real lattice over 5 ticks (nothing logged as an override); `test_rear_car_in_another_lane_that_stays_in_its_lane_is_not_a_threat`.
2. **Pedestrian-in-path rule** only for pedestrians on **drivable cells** or inside the car's own footprint + 0.3 m (|lateral| < 1.35 m), within the 1.85 m rule corridor, ahead within v²/(2·4) + 2.45 + 3 m. Tests: `test_stationary_pedestrian_on_the_sidewalk_is_not_an_override` (interpreted as 1.5 m between the car's side and the pedestrian's centre, i.e. 2.55 m from the path centreline, on a sidewalk cell); `test_in_path_rule_counts_drivable_cells_not_the_kerb` (1.6 m from the centreline: sidewalk → no, road → yes).
**Implementation details that differ from the proposal (recorded, not silent):**
- **Margins** vehicle 0.2 / static 0.1 / pedestrian 0.5 m (proposal: 0.3 / 0.2 / 0.8). They must be strictly inside the planner's 0.4 / 0.2 / 1.0, or the layer fires on paths the planner already judged clear by a hair. With the circle model (ego radius 1.22 m vs half-width 1.05) a 0.8 m pedestrian margin flagged a stationary pedestrian 1.5 m from the car's side.
- **The layer can only slow down:** every profile is min(plan, profile). So it **cannot soften the planner's own emergency stop**, and the coverage table's "partly" for 26023 seed 2 becomes **not covered**.
- **Hysteresis** releases after 10 consecutive conflict-free ticks; while held, the log says `safety_reason = hold`.
- If the plan itself has the latest contact (every profile conflicts and braking makes it earlier), nothing is changed and **no override is logged** (`ttc_planned` is still recorded).
**Measured (offline):** 36792-seed-0 merge geometry: TTC plan / hold / yield / comfort / emergency = 2.1 / 2.1 / 2.5 / ∞ / ∞ s → **comfort** (−4 m/s²), not yield. Stopped lead 15 m ahead at 8 m/s: 1.1 / 1.1 / 1.3 / ∞ / ∞ → comfort. Crossing pedestrian: yield is already conflict-free (stops in 9 m). Latency (one core, synthetic scenes, every profile evaluated): 0.6 ms (5 pedestrians), 1.9 ms p95 (20 vehicles + 5 pedestrians), 2.9 ms p95 (40 + 5); target ≤ 5 ms met offline. Tests: 17 in `tests/test_safety.py`; full suite 223 passed, ruff clean.
**Lattice change (info only):** `traj.info["lane_ref"]` = the ego's and each object's physical offset (D-036). No planning logic changed; lattice tests unchanged and passing. B3 still differs from B1 v4 only by `safety: ttc` (`configs/b3.yaml`, diff = name, comment, safety block).
**Finding, open (needs Nitin's decision before the dev runs):** constant-velocity prediction underestimates a **braking lead**. 1-D simulation with the real layer (ego plan keeps 13.9 m/s, lead brakes at −8 m/s², ego applies the chosen profile instantly, no planner): bumper gap 30 / 22.9 / 15 m → min gap 1.6 / 1.5 / 1.5 m; **10 m and 6 m → collision**. Each tick the lead "looks" like it keeps its current, already lower, speed, so the gentlest-conflict-free rule picks `yield` and escalates too late. RSS's d_min for this case is 22.9 m (`docs/concepts/ttc_safety.md`). Options: (a) **constant-acceleration prediction for objects decelerating** (the layer keeps each id's previous velocity, a = Δv/Δt, smoothed, clamped at stop; no interface change); (b) an **RSS-style floor for the in-lane lead**: if the gap < d_min(v_ego, v_lead), at least `yield`/`comfort`; (c) accept and rely on the planner's following distance (the 1-D test ignores the planner; HardBreakRoute 22983 is 100 in all B1 seeds). Recommendation: (a). It fixes the cause (prediction), stays in the "most-likely" family, and the tracker (Phase 3 task 1) estimates acceleration for B4 anyway.
**Update (smoke 1, `results/scratch/b3smoke1`, configs/b3.yaml at e0bd9b7, seed 0; 36792, 26023, 22983, 24519, 26370, 6673, 10791, 11658):**
| route | B1 v4 s0 DS (RC) | B3 smoke 1 DS (RC) | override events | moving time under override | reasons |
|---|---|---|---|---|---|
| 6673 | 100 (100) | 100 (100) | 0 | 0 % | |
| 10791 | 53 (53) | 56 (56) | 1 | 0 % | pedestrian_in_path (2.7 s at standstill, while the planner was already stopped) |
| 11658 | 29 (41) | 29 (41) | 0 | 0 % | |
| 22983 | 100 (100) | 100 (100) | 0 | 0 % | |
| 24519 | 100 (100) | 100 (100) | 0 | 0 % | |
| 26023 | 58 (63) | 58 (64) | 1 | 15.9 % | merge_side |
| 26370 | 100 (100) | 100 (100) | 0 | 0 % | |
| 36792 | 60 (100) | 60 (100) | 4 | 15.9 % | merge_side ×4 |
Aggregate (`eval/compare_control.py`, km = route_length × RC/100): km 0.830 / 0.834; collisions/km 1.20 / 1.20; override events 6 = **7.2 / km**; moving time under override 4.0 % (mean over route-runs); lat_safety p50 0.29, **p95 0.87 ms**, max 3.8 ms. Mean DS over the 8 routes: 74.9 → 75.3. Stalls caused by `pedestrian_in_path` or `hold` (≥ 5 s standstill under override): **none**.
**36792 finding (not fixed; question for Nitin):** the layer yielded to four merging cars in a row (12476, 12478, 12480, 12482: yield/hold, each passed, no contact), then a fifth (12484, 10 m/s vs ego 8.4) hit us from behind. From the CARLA recorder: 3 s before contact it was 9.8 m behind and 2.0 m to the left, angled 5° towards our lane. It converged to 0.2 m lateral and closed at ~1.6 m/s. Within the last ~2 s its lateral offset was < 1.75 m, so under change 1 it was a follower in our lane and was ignored. At its one earlier detection (tick 586, ~4.9 s before contact) every profile conflicted and braking only brought contact earlier, so the plan was kept. Slowing down cannot prevent a rear-end; only accelerating could (the planner was already accelerating, target 9 m/s). This is a limit of a slow-down-only layer by design, not a bug: the merging car does not yield. Recorded in the coverage table as: car merging from behind **that ends up behind us in our lane: not covered**.
**Update (a), braking leads (Nitin's decision, with his conditions):** `SafetyConfig.lead_accel_prediction` (default on). Vehicles only. Acceleration = least-squares slope of each id's speed over the last **0.25 s** (≥ 3 samples spanning ≥ 0.15 s). Constant-acceleration prediction is used only when **a < −1 m/s²**, and is held at zero speed (no reversing). Everyone else keeps the planner's predictor. Along lane-following branches when the object has them, else along its velocity direction with the road cut-off.
**1-D table, before → after** (`python scripts/diag/braking_lead_1d.py [--no-ca]`; lead brakes at −8 m/s² from t = 0; crash onset = largest start bumper gap, 0.5 m scan, that ends in contact):
| speed | before (a): crash onset | after (a): crash onset | after: first override |
|---|---|---|---|
| 13.9 m/s (50 km/h) | 14.5 m | 3.0 m | 0.15 s (comfort at ≥ 22.9 m, emergency at ≤ 15 m) |
| 8.3 m/s (30 km/h) | 6.0 m | 2.0 m | 0.15 s (yield at ≥ 22.9 m, comfort at 10–15 m, emergency at 6 m) |
**Caveat (Nitin):** the 1-D test applies braking **instantly** (no PID lag) and has **no planner**, so the real thresholds will differ. The B3 tick logs' `lead_gap_m` / `lead_speed` columns are the real measurement. How much it matters on dev20 (B1 v4 tick logs, proxy = follow mode and nearest actor centre < 14.9 m, i.e. ~10 m bumper gap): v > 8 m/s on 113 of 154 347 ticks (0.07 %, all on 36792); v > 7 m/s 145 (0.09 %, 36792); v > 5 m/s 410 (0.27 %: 36792, 25538, 26828, 26370, 24519). The car exceeds 8 m/s on only 0.2 % of ticks. Expect little effect on dev20 DS. Option (b) (RSS floor) not taken: it would fire whenever we follow closer than 22.9 m at 50 km/h.
**Tests (a):** braking lead survived at (13.9 m/s, 10 m), (13.9, 6), (8.3, 3), each of which crashed before; steady lead 10 m ahead at 10 m/s → no override over 60 ticks; accelerating lead → identical result with and without the feature; acceleration estimated for vehicles only (pedestrians never), −0.5 m/s² estimated but not used; prediction stops at zero speed.
**Logging only:** tick columns `lead_gap_m`, `lead_speed` (nearest vehicle ahead in our lane by the lattice's physical lane reference; NaN if none; `planning/safety.in_lane_lead`), computed after the control is decided. Tests: correct gap/speed and NaN cases; planner → safety → controller over 30 closed-loop ticks gives identical controls and trajectories with and without the call. `eval/compare_control.py` now reports km driven, collisions/km, **override events/km** (each new override once), moving share under override, events by reason, safety p95, per route and aggregate.
**Open items for B4 (tracker, no work now; Nitin):** (1) velocity from the second hit is a one-step finite difference: with 0.15 m position noise over 0.05 s that is roughly ±4 m/s. Add a test with noisy positions, and consider holding velocity back (not output or flagged as uncertain) until a few updates. (2) Tracker output has `paths=()`: B4 must run `lane_paths` on tracked vehicles, or B3 → B4 also changes the prediction method (D-032). (3) With (a) adopted, the tracker needs an acceleration estimate (constant-acceleration state) for B4. Measured offline on the current CV tracker: steady 13.9 m/s velocity error mean +0.11, sd 0.55 m/s; braking at −8 m/s², the estimate lags truth by 1.4 / 2.1 / 2.0 m/s after 0.25 / 0.5 / 1.0 s.
**Update (smoke 2, `results/scratch/b3smoke2`, f617e2e = smoke 1 + (a) + lead columns; same 8 routes, seed 0):** DS per route identical to smoke 1 (mean 75.3; B1 v4 s0 74.9); collisions/km 1.20 (same 36792 rear-end); statuses identical. **Override events 6 → 35 (7.2 → 42.0 / km)**; moving time under override 4.0 → 5.2 %; reasons merge_side 23, crossing 9, front 2, pedestrian_in_path 1; lat_safety p95 0.87 → 1.29 ms. No stall from `pedestrian_in_path` or `hold` (the pedestrian event is the same 2.7 s at standstill on 10791 as in smoke 1).
**Most new events are false alarms caused by (a)** (11658: 9 × `crossing`; 26023: 10 × `merge_side`; nearly all 0.5 s `hold` while already stopped, ttc_planned 3.1–4.0 s at the horizon edge). From the smoke-2 CARLA recorder (actor positions → speed, then the layer's 0.25 s least-squares slope): 11658 crossing-flow cars 7628 / 7634 / 7695 at 18.2 m/s show **−3.4 m/s²** at the event and are at **18.8 m/s one second later**. 26023 adjacent-lane cars 12663 / 12703 show −2.3 m/s² and are at 9.9 m/s 1 s later. So short speed dips (simulator / scenario-controller jitter), not braking, cross the −1 m/s² threshold. The CA prediction then delays their arrival at the conflict zone into our plan's path near the 4 s horizon. Cost on these 8 routes: none measurable (DS identical, holds at standstill), but it is a false-alarm mechanism that adds 0.5 s holds at junction pull-outs. (Recorder estimates are from positions; the layer's own estimate uses the oracle's get_velocity, which should be similar but is not logged.)
**`lead_gap_m` note:** small negative values occur (6673: −1.26 m) when a vehicle's centre is ahead and within 1.75 m laterally but bumpers overlap (a car alongside or turning across). Analyses of "gap below the crash threshold" should count gap ≥ 0 only, or report negatives separately.
**Question for Nitin (design change beyond the agreed conditions, not made):** to cut (a)'s false alarms, options: (i) require the deceleration to **persist** (e.g. a < −1 m/s² in ≥ 3 consecutive estimates, ~0.15 s more delay; the 1-D crash onset would move up slightly, to be re-measured); (ii) apply CA only to the **in-lane lead** (`in_lane_lead`), which is the case the 1-D test is about, with crossing/adjacent cars back on the planner's predictor; (iii) a **longer window** (0.5 s) or a stricter threshold (−2 m/s²); (iv) keep as is (cost so far: short holds while stopped). My recommendation: (ii), possibly with (i). It targets exactly the failure we measured, removes all 19 crossing/adjacent false alarms seen here by construction, and keeps the 1-D result unchanged (that test has only an in-lane lead).
**Update (a, ii), Nitin's decision on the question above:** constant-acceleration prediction for the **in-lane lead only**, chosen by the same function as the `lead_gap_m` column (`planning/safety._lead_track`, used by `in_lane_lead`: nearest vehicle ahead whose physical lateral offset is within 1.75 m of ours, D-036). Crossing and adjacent cars go back on the planner's predictor. Without a lane reference (synthetic tests, 1-D script) the lead is picked in the ego frame, as `_relevant` already does; every lattice output carries `lane_ref`, so in the stack the selection is exactly `in_lane_lead`'s.
**Why the dips are not braking (Nitin):** the same dip, −3.4 m/s² over 0.25 s and then back above the earlier speed within 1 s, appears on three different cars (7628 / 7634 / 7695) in the 11658 flow. Identical values across different cars suggest a scenario-controller pattern (the flow's speed controller), not drivers braking.
**Dip-replay test (Nitin):** a lead 10 m ahead at steady speed (8.3, 10 and 13.9 m/s) whose speed falls at −3.4 m/s² for 0.25 s and then recovers at +3.4 m/s² must give no override. **(ii) alone fails it** at all three speeds: the lead's own dip is below −1 m/s², so the layer brakes (comfort) behind a car that is not braking. The smallest extra condition that passes, scanned in the 1-D loop (`tests/test_safety._closed_loop`):
| extra condition on top of (ii) | dip test | crash onset 13.9 / 8.3 m/s (lead −8 m/s²) |
|---|---|---|
| none (threshold −1) | fails | 3.0 / 2.0 m |
| persistence (i): 2 / 3 / 4 / 5 consecutive ticks | fails | 3.5 / 2.5, 4.0 / 3.0, 5.0 / 3.0, 5.5 / 3.5 m |
| persistence (i): **6** ticks (0.3 s) | passes | **6.0 / 4.0 m** (3.0 / 2.0 m worse: over Nitin's 1 m limit) |
| threshold (iii) −2.0 / −3.0 | fails | 3.0 / 2.0 m |
| **threshold (iii) −3.5** | **passes** | **3.0 / 2.0 m (unchanged)** |
| threshold −4.0 | passes | 3.0 / 2.0 m |
**Decision: threshold −3.5 m/s²** (smallest passing; persistence fails the 1 m rule). `SafetyConfig.accel_threshold = -3.5`, `accel_lead_only = True`; `accel_persist_ticks` exists with default 1 (off). All written out in `configs/b3.yaml`.
**Costs, measured (flagged to Nitin before the B3 freeze):** (1) **zero margin**: with −3.5, a −3.45 m/s² dip passes and a −3.5 dip fails. The threshold sits 0.1 below the one dip we replayed. (2) **gentle braking is CV again**: crash onset by lead deceleration (`python scripts/diag/braking_lead_1d.py`, same instant-braking caveat):
| lead decel | CV only | threshold −1 (a) | threshold −3.5 (a, ii) |
|---|---|---|---|
| −3 m/s², 13.9 / 8.3 m/s | 15.0 / 5.5 m | 1.0 / 1.0 m | **15.0 / 5.5 m** |
| −4 m/s² | 13.0 / 5.5 m | 1.0 / 1.0 m | 1.0 / 1.0 m |
| −6 m/s² | 14.5 / 5.5 m | 1.5 / 1.5 m | 1.5 / 1.5 m |
| −8 m/s² | 14.5 / 6.0 m | 3.0 / 2.0 m | 3.0 / 2.0 m |
In its first 0.25 s a real −3.4 m/s² brake is indistinguishable from the dip; only waiting (persistence) separates them, and that costs onset at −8. So the dip test and gentle-braking coverage pull against each other with these inputs. The B3 dev run's `lead_accel` column will show how deep real in-lane-lead jitter goes.
**Logging only:** tick column `lead_accel` = the layer's own speed-slope estimate for the in-lane lead [m/s²] (from the oracle's get_velocity, not recorder positions; NaN if no lead or < 3 samples), recorded after the decision.
**Tests (a, ii):** dip replay at 8.3 / 10 / 13.9 m/s → no override; a braking car in the next lane and one crossing ahead are estimated as braking but keep the planner's predictor, while the in-lane lead gets CA; `lead_accel` NaN without a lead and equal to the layer's estimate with one; the −3 m/s² trade-off as a test (crashes at 10 m / 13.9 m/s with −3.5, survives with −1). 247 tests pass. Commit fda0e1f.
**Update (smoke 3, `results/scratch/b3smoke3`, fda0e1f = (a, ii) with threshold −3.5; same 8 routes, seed 0; `eval/compare_control.py` → `results/scratch/analysis_b3smoke3`):** DS and RC per route **identical to smoke 1** (max |ΔDS| 0.0; mean 75.3; statuses identical); collisions/km 1.20 (the same 36792 rear-end). Override events **35 → 8 (9.6 / km; smoke 1: 6, 7.2 / km)**: merge_side 5, front 2, pedestrian_in_path 1. All 9 crossing and 10 of 11 extra 26023 events of smoke 2 are gone. Moving time under override 4.1 % (smoke 1: 4.0 %). lat_safety p95 1.31 ms. Longest standstill under override: 2.7 s, the same 10791 pedestrian as in smokes 1–2 (no new stalls).
The two events not in smoke 1, both `front` → `hold`, both CA on an in-lane lead that was really slowing: 6673 t = 3.2 s, 0.5 s, ego 0.9 m/s, lead 18 m ahead at 0.9 m/s estimated −9.3 m/s² (stopping); 22983 (HardBreakRoute) t = 26.9 s, 0.8 s, ego 2.7 m/s, lead 15.9 m ahead at 7.0 m/s estimated −3.9 m/s².
**First real `lead_accel` data (per route, ticks with a lead):** 22983: 367 ticks below −1, 188 below −3.5, minimum −25.6 m/s²; 24519: 398 / 279, minimum −18.9; 26370: 150 / 77; 6673: 130 / 82; 10791: 22 / 12; 11658: 20 / 14; 36792: 21 / 3; 26023: 4 / 0. So in-lane leads spend about as many ticks between −1 and −3.5 m/s² as below −3.5, and estimates far beyond physical braking (−15 to −25 m/s²) occur. Not yet separated into real braking, near-standstill stops and jitter (open; the B3 dev run will have this column on all 20 routes).
**Smoke 3 criteria (Nitin):** DS within ±2 of smoke 1 on every route ✓; no new stalls ✓; override events/km close to 7.2 ✓ (9.6: +2 events, both genuine lead slowdowns). **B3 not frozen yet, by my choice:** the −3 m/s² trade-off above (crash onset back to 15.0 m at 13.9 m/s) and the zero-margin threshold are design consequences Nitin hasn't seen. The lead_accel data shows the −1 to −3.5 band is common for real leads. Question for Nitin before the freeze: accept −3.5 as B3, or another variant.
**Nitin's decision on the question above: accept −3.5 m/s² as B3.** Trade-off, as accepted: **gentle braking (around −3 m/s²) is left to the planner's following behaviour; the safety layer covers hard braking.** No further tuning of the threshold on dev20. Any change waits for the B3 dev run's `lead_accel` distribution and gets its own D-entry.
**Check before the freeze, the −15 to −25 m/s² estimates (read-only, smoke 3 tick logs):** 134 episodes with `lead_accel` < −10 m/s², none with an override. The most extreme: 22983 t = 28.45 s, −25.6 m/s²; the lead's own speed over the 0.25 s window (6 samples, full window) was 6.42 → 5.89 → 4.99 → 3.62 → 2.24 → 0.86 m/s with the gap continuous at 21.1–21.5 m, and it pulled away again (2.9 m/s 1 s later). The same pattern holds on 22983 (−21.6, −20.9, −20.4, −19.9), 26370 (−20.4, −19.4) and 24519 (−18.9): about 6 → < 1 m/s in about 0.3 s. The −14 m/s² group (24519, 6673) is 2–3 m/s → 0 in 0.1–0.15 s, repeated every ~1.5 s in queues. The lead id never changes inside these windows (the gap is continuous), the track isn't new, and the ego was at 0.5–4.5 m/s, 6–27 m behind. **Reading:** real. Traffic cars (and HardBreakRoute's lead) stop almost instantly at low speed in stop-and-go queues; the oracle reports it faithfully. **Harmless:** the CA prediction stops at zero speed, which is where the lead actually stops, and no episode produced an override. Not a bug; no code change.
**Outcome (Phase 6 review, 2026-12-01):** Partly met. Met: collisions/km down (dev 1.15 → 0.97, held-out 0.90 → 0.75), DS unchanged within noise (held-out ΔDS −0.56 [−1.70, +0.34]), every override logged, safety p95 1.09 ms (target ≤ 5). Not met: 36792's rear-end after the merge remains in all 3 B3 seeds; a slow-down-only layer can't prevent being hit from behind (D-050). Known issue: standstill flicker (D-049).

## D-049: B3 frozen at fda0e1f; B3 dev run (Phase 3)
**Context:** smoke 3 met Nitin's criteria (DS within ±2 of smoke 1 on every route, no new stalls, override events 9.6 / km vs 7.2), and he accepted the −3.5 m/s² threshold (D-048 update (a, ii)).
**Decision:** B3 = configs/b3.yaml at driving code **fda0e1f** (later commits are docs only) = B1 v4 + the TTC safety layer (D-047/D-048). Dev run `results/b3_dev`: dev20 × seeds 0–2, same settings as `b1_dev_v4` (`eval/run_matrix.sh` defaults: chunk 10, timeout 180 s).
**How we'll know it was right:** B3 vs b1_dev_v4 on DS ± std, collisions/km, override events/km; no stalls caused by the layer.
**Result (B3 dev run, `docs/evidence/B3_dev_compare_b1v4_b3.md`):** DS **63.88 ± 4.00** vs B1 v4 64.64 ± 1.56 (seeds 65.26 / 59.38 / 67.02 vs 65.74 / 62.85 / 65.32): within noise on the mean, wider spread. Collisions/km 1.152 → **0.968** (6 → 5). Override events 53.7 / km, of which 247 are a one-tick flicker at standstill on 26023 s1 (TTC at the 4 s horizon edge alternating 4.0 / ∞); 5.8 / km without it. Moving time under override 1.3 %; safety p95 1.45 ms; no stalls under override. Main DS changes: 36792 s1 rear-end (−40), 10791 red-light infractions on s1/s2 (s2 also loses its 2 collisions, net +34), 25134 lower RC on s0/s1. Open (not fixed; frozen): the horizon-edge flicker (counting and possibly behaviour), and whether the layer's slow-downs cause the 10791 red lights.
**Known issue (B3 frozen as is, no code change): override flicker at standstill (26023 s1).** Read-only check of the tick log, confirming Nitin's guess and correcting my first reading (horizon edge). The car stands still beside car 152, and every profile conflicts with it at 1.1–1.8 s (ttc_chosen finite even on active ticks). At ~0 m/s the profiles are nearly identical, so `choose_profile` often returns 0 (the plan has the latest conflict). The `k == 0` branch then resets the hold (`self._held = 0`), which defeats the 10-tick hysteresis: active (hold/yield) and inactive ticks alternate, and `v_target` toggles 0.6 ↔ 0. Effect: 247 raw override events on that route-run (47 merged); DS 57.9 → 56.25. Fix candidate for a later version: don't reset the hold in the k == 0 branch, or treat "all profiles conflict" as hold. Needs its own D-entry.
**Merged override count (`eval/compare_control.py`):** events that start < 0.5 s after the previous override ended count as one. B3 dev: **277 raw (53.7 / km) → 74 merged (14.3 / km)**; 26023 s1 247 → 47. The evidence table is regenerated with it.
**Outcome (Phase 6 review, 2026-12-01):** Right. B3 is the reference for B4; standstill flicker stayed a documented known issue and wasn't tuned away, so B1 → B3 isolates the layer.

## D-050: Held-out results, B0–B3 seed 0 (Phase 3)
**Context:** D-039's held-out plan: frozen B0, B1 v4, B2 (b2_mpc_only), B3 on the 200 held-out routes, seed 0, no changes after seeing them.
**Result** (`docs/evidence/heldout_B0_B3_seed0.md`): DS B0 47.37, **B1 51.32**, B2 46.78, B3 50.76; collisions/km 13.31 / 0.90 / 1.82 / **0.75**. Paired ΔDS [bootstrap 95 % CI over routes]: B1 − B0 +3.95 [−0.57, +8.57]; B2 − B1 **−4.54 [−6.79, −2.50]**; B3 − B1 −0.56 [−1.70, +0.34] (180 of 200 routes identical). Ranking B1 > B3 > B0 > B2, the same as dev20 seed 0. All configs score 9–15 DS lower than on dev20.
**Reading:** the safety layer doesn't change DS measurably (it lowers collisions/km 0.90 → 0.75, 11 → 9); MPC steering's loss replicates out of sample; the planner's gain over B0 is mostly fewer collisions (13.3 → 0.9 / km) offset by lower route completion (85.7 → 54.7 %: blocking, incl. the D-046 deadlock). B3 overrides: 25.9 / km merged, 518 of 734 raw on four routes (the D-049 standstill flicker).
**Trade-offs / risks:** a single seed; the CI covers route variation, not seed noise.
**Future work (ranked; top item first):**
1. **Planner limits (the main source of lost DS).** 95 % of B1's held-out DS loss is not finishing (TickRuntime 65 %, blocked 30 %; `docs/evidence/phase3_gate.md`). 19 routes never leave the start (RC < 1 %, the same in B3; B0 reaches 71 % RC on them). (a) **ParkingExit / close-quarters deadlock** (6 routes; D-046): stopped within ~5 m of a stationary vehicle, no lattice candidate passes the collision check and the emergency stop holds forever. (b) **No oncoming-lane passing** (11 *TwoWays routes: construction, door opening, accident, parked obstacle): the lattice won't borrow the oncoming lane to pass a blocking obstacle, so it waits until the timeout. Any fix is a new planner version with its own D-entry, kept out of B3/B4 so B3 → B4 still changes only perception.
2. Safety layer: the standstill flicker (D-049 known issue), and rear-ends after merges (36792), which a slow-down-only layer can't prevent.
3. MPC drift hypothesis (D-046/D-047), untested.
**Outcome (Phase 6 review, 2026-12-01):** Right. The ranking held and the held-out numbers are the README's B0–B3 rows; the ranked future work (oncoming-lane passing, deadlock escape) is still the top 'what's next'.

## D-051: B4 learned BEV, design (Phase 4) **[APPROVED with Nitin's simplification, see the revision at the end; it supersedes sections 1–3, 4's size, 6's detections and 10]**
**Context:** B4 = B3 with ground-truth perception replaced by a model trained on (sensor frame, oracle BEV) pairs. Headline question: how much DS is lost, and which channel errors cause which failures (RQ2), and whether offline IoU predicts it (RQ3). Constraints: 12 GB VRAM with CARLA at ~9 GB, so collect first and train with CARLA stopped. Project data under 250 GB (427 GB free now; results 6.5 GB). PyTorch 2.11 cu128 works in `av` (sm_120), so in-process inference is possible (D-001; no server needed).

### 1. What the model predicts
The oracle grid is 8 channels on 160 × 96 cells at 0.5 m (64 m ahead, 16 m behind, ±24 m). Seven come from the world, one from navigation:
| channel | source in the oracle | B4 proposal |
|---|---|---|
| drivable, lane_lines, same_direction | HD map (static) | **learned** (RQ2 asks about noisy lanes) |
| vehicles, pedestrians | actors | **learned** |
| tl_stop (red/yellow light stop lines), stop_sign | lights, signs | **learned** |
| route | the dense route the agent holds | **not learned**: rasterised exactly as now. It is a navigation input, not perception, and `dense_route` stays privileged in B4 too |
So the model outputs 7 channels and B4's grid still has all 8, which keeps the planner unchanged. **Question 1 for Nitin:** you asked for "the same 8 channels"; I propose 7 learned + route rasterised. Learning the route from sensors would be predicting an input.

### 2. Sensors (deviation from the original "LiDAR-first" plan)
LiDAR alone can't produce three of the channels. CARLA's ray-cast LiDAR has no colour, and its intensity depends only on distance, so it can't see light colour (tl_stop), paint (lane_lines) or sign faces (stop_sign). Proposed rig (Bench2Drive SENSORS track allows it):
- **1 LiDAR** on the roof (64 channels, 85 m, 20 Hz): vehicles, pedestrians, drivable (ground vs kerb height).
- **4 wide cameras** (front / left / right / rear, 110° FOV, 640 × 360): ground-plane texture via inverse perspective mapping (IPM, a fixed homography per camera; no learned depth), for lane lines, drivable area and stop lines.
- **1 front narrow camera** (60° FOV, 960 × 480): traffic-light colour and stop signs, which stand above the ground and IPM distorts.
**Question 2 for Nitin:** OK to use cameras from the start? LiDAR still carries the objects.

### 3. Model (kept simple): early-fusion BEV U-Net
- **Inputs on the 160 × 96 grid (about 9 channels):** LiDAR rasterised into pillars (max height, min height, log density, occupancy in 3 height bands), plus the four cameras' IPM RGB fused into one ground image and its valid mask.
- **Network:** a standard 4-level U-Net, base width 32 (~8 M parameters). A small CNN (ResNet-18, ImageNet-pretrained, a ~45 MB download) reads the narrow front image and conditions the bottleneck (FiLM). That's how "the light is red" reaches the stop-line cells.
- **Output:** 7 sigmoid channels. Loss: BCE + Dice per channel, weighted for small classes (pedestrians).
- **Why not Lift-Splat or BEVFormer:** learned depth / attention is much harder to train and debug on a laptop, and IPM + LiDAR covers our channels. Lift-Splat stays the stretch goal.
- **Labels:** full ground truth, including occluded actors. Occlusion then shows up as a failure cause instead of being hidden by a visibility mask.

### 4. Dataset
- **Collector** (`perception/collect_data.py`): saves sensors + the oracle BEV + the oracle object list every 10 ticks (2 Hz, which reduces correlation between frames).
  - (A) Bench2Drive's `routes_training.xml` (90 routes, Town12) driven by **B3** inside the evaluator, so the scenarios (cones, accidents, crossing pedestrians, parked obstacles) appear and the driving matches B4's.
  - (B) Traffic Manager autopilot with random spawns, traffic density and weather in Town01–07, 10HD, 11 and 15, for map and weather variety.
- **Validation (held-out town):** `routes_validation.xml` (20 routes, Town13) driven by B3. No Town13 frames in training, so the 41 Town13 evaluation routes are an unseen-town slice.
- **Never in training:** any of the 220 evaluation routes.
- **Caveat:** Town12 is both a training town and 130 of the 220 evaluation routes (same roads, different routes). That's the normal Bench2Drive protocol, but Town12 IoU will look better than Town13's, so they're reported separately.
- **Size:** about 0.6 MB per frame (4 × 55 KB JPEG + 90 KB narrow JPEG + ~240 KB LiDAR float16 + ~20 KB labels).

| frames | split | raw | training cache (model inputs, float16) | total |
|---|---|---|---|---|
| **100 k (proposed)** | ~60 k (A) + ~30 k (B) + ~10 k validation | ~60 GB | ~45 GB | **~105 GB** |
| 60 k (fallback) | | ~36 GB | ~27 GB | ~63 GB |
100 k frames at 2 Hz = ~14 h of simulated driving. Wall time depends on how fast CARLA runs with 6 sensors: TBD, measured in a 1-route pilot. At 0.5× real time it's ~28 h; if it's below ~0.3×, drop to 60 k. **Question 3 for Nitin:** the 100 k frame budget (~105 GB, project total ~150 GB).

### 5. Training (CARLA stopped)
AMP FP16, batch 32, AdamW, cosine LR, ~30 epochs, augmentation (brightness, small yaw jitter of the whole sample), and the best checkpoint chosen by mean IoU on Town13. Throughput is TBD, measured in the first epoch; rough estimate 2–5 h for the full run. Thresholds are set per channel on Town13 validation only, never from closed-loop results.

### 6. From grid to objects, and the tracker's three open items (D-048)
- **Detections:** vehicle blobs (connected components of the thresholded channel) → oriented boxes by PCA, sizes clamped to measured car dimensions. Pedestrian blobs → 1 m footprints. If blobs merge in queues (measured offline as merge rate), add one vehicle-centre heatmap head to split them.
- **(1) Noisy second-hit velocity:** start velocity at 0 with a large covariance instead of a two-point finite difference, and output velocity only after 3 updates; until then the track is predicted as static. Test first: noisy positions (σ 0.15 m) and a velocity-error bound after N hits.
- **(2) `paths=()`:** run `lane_paths` on every tracked vehicle, the same function and map as B3's oracle, so B3 → B4 doesn't change the prediction method (D-032). This uses the HD map. **Question 4 for Nitin:** add `hd_map` to the privileged vocabulary (D-015) and label B4 with it.
- **(3) Acceleration:** a constant-acceleration Kalman filter, state [x, y, vx, vy, ax, ay], with process noise high enough to follow the measured −15 to −25 m/s² stops (KI-5). The safety layer is unchanged: it still estimates acceleration from the speed history it receives. Offline check before B4: replay the Town13 validation set through detection + tracker and compare the in-lane-lead `lead_accel` distribution with B3's (2.83 / 4.90 / 2.22 % in the −1 to −3.5 / below −3.5 / below −10 bands). Much more jitter means more false alarms.

### 7. How B4 differs from B3
`configs/b4.yaml` = `b3.yaml` with two changes only:
- `bev.type: learned` (checkpoint path and thresholds as params; the provider declares its sensors);
- `privileged: [gt_ego_pose, dense_route, speed_limit, hd_map]` (oracle_bev removed).
Planner, safety layer and controller code paths are identical to fda0e1f; the config diff is stored with the results. Logging-only addition: the oracle BEV is also computed every tick, for per-tick IoU, object recall and the failure analysis. A test checks that it doesn't change behaviour (same pattern as the lead columns).

### 8. Evaluation plan
1. **Offline (Town13 validation; Town12 and others reported separately):** per-channel IoU; vehicle / pedestrian recall and precision by distance band (0–10, 10–20, 20–40, > 40 m); object-level matches (centre within 1.5 m); tracker velocity error; the `lead_accel` jitter comparison.
2. **Next to CARLA:** model latency p50 / p95 (warm) and peak VRAM; stack p95 vs B3's 63.3 ms.
3. **Closed loop:** smoke (the same 8 routes), then dev20 × 3 seeds, then held-out 200 at seed 0. Reported as DS ± std, paired per-route ΔDS **B4 − B3** with a bootstrap CI, collisions/km, raw and merged override events/km, infractions by type, and the Town13 (unseen) vs Town12 slices.
4. **Failure analysis (RQ2, `eval/failure_analysis.py`):** for each infraction, compare learned and oracle BEV in the preceding 3 s and label the cause (missed object, false positive, object misplaced, occlusion, wrong light state, lane error). Produce a cause × infraction table.
5. **RQ3:** per-route online IoU vs per-route ΔDS (scatter + Spearman), per channel.
6. **Optional (if time allows):** channel-swap ablations on dev20 seed 0 (learned everything except one channel taken from the oracle), which attribute DS loss to channels causally.

### 9. Risks
| risk | effect | mitigation |
|---|---|---|
| traffic lights are small at 30–50 m | red-light infractions dominate B4 | narrow camera; recall by distance; fallback: a dedicated light-state classifier (own D-entry) |
| IPM assumes a flat road | lane / stop-line errors on slopes | LiDAR ground height in the inputs; report IoU by slope if needed |
| sensors slow CARLA or exceed VRAM | collection too slow, or OOM next to CARLA | 1-route pilot measures FPS and VRAM first; lower resolution or fewer frames |
| blobs merge in queues | wrong object count and sizes | measure offline; vehicle-centre heatmap head |
| tracker jitter → safety-layer false alarms | override flicker, stalls | offline `lead_accel` replay check before closed loop |
| data comes from B3's driving | B4 drives into states the data never showed | accepted and noted (a DAgger-style issue); failure analysis will show it |
| Town12 overlap | optimistic Town12 IoU | Town13 unseen slice reported separately |
| the stack is already over 50 ms at p95 | the budget claim weakens | synchronous mode has no hard deadline; report per-module latency honestly |

### 10. Steps and rough time
| step | work (sessions) | unattended compute |
|---|---|---|
| 1. sensor rig + collector, test-first; 1-route pilot (FPS, VRAM, MB/frame) | 1 | ~1 h |
| 2. full collection (A + B + validation) | – | ~20–35 h (TBD after pilot) |
| 3. dataset, LiDAR pillars, IPM, cache (unit tests for the projections) | 1 | ~2 h cache build |
| 4. model + training loop; first training run | 1 | 2–5 h |
| 5. offline evaluation (IoU, recall by distance, blob merge rate) | 0.5 | <1 h |
| 6. detections + tracker fixes (1)–(3), test-first; `lead_accel` replay check | 1 | <1 h |
| 7. `bev/learned.py`, b4.yaml, latency / VRAM next to CARLA, oracle-logging test | 0.5–1 | <1 h |
| 8. smoke, then B4 dev20 × 3 seeds | 0.5 | ~3–6 h |
| 9. held-out 200, seed 0 | – | ~10–20 h |
| 10. failure analysis, RQ3, concept note `learned_bev.md`, Phase 4 gate | 1–1.5 | – |
| **total** | **~7–8 sessions** | **~40–70 h** |

**Decisions needed before building:** questions 1–4 above, plus the ResNet-18 download (~45 MB) and the camera deviation from the original Phase 4 plan.
**Revision (Nitin's approval with a simplification; supersedes the parts above where they differ):**
- **Learned:** only the dynamic channels, `vehicles` and `pedestrians`, with a **LiDAR pillar U-Net**; plus **traffic-light state** from a small classifier.
- **From the HD map** (`hd_map`, the same map access `lane_paths` uses): drivable, lane_lines, same_direction, stop-sign stop lines, and the stop lines of the light affecting us. Route: drawn from the route as now.
- **Learned map channels** become an optional extra row ("B4-map") only if time allows.
- **Traffic lights:** a small classifier (ResNet-18, ImageNet-pretrained) on the **front narrow camera** predicts red / yellow / green / none for the light affecting our lane, which is chosen via the HD map: the nearest light whose stop line lies on our route ahead. When it predicts red or yellow, that light's stop line is drawn from the map into `tl_stop`. Other lights' stop lines are not drawn (the oracle draws every red stop line in view; the planner only reacts to stop lines on its route, so this should not change behaviour, to be checked in the offline comparison).
- **The 4-camera IPM is dropped.** Sensors: 1 LiDAR + 1 front narrow camera.
- **LiDAR as the leaderboard fixes it:** 64 channels, 85 m, **10 Hz rotation**, 600 k points/s (`agent_wrapper.py`; attributes can't be chosen). At our 20 Hz tick each frame holds half a sweep, about 30 k points, so model inputs **merge the last two half-sweeps**, moving the older one into the current ego frame with the known pose change (gt_ego_pose, already privileged).
- **Labels:** train on objects with at least a few LiDAR points (a visibility filter, threshold set from the pilot data), but **evaluate recall against all objects**, so occlusion still appears as a failure cause.
- **Dataset size:** decided by the pilot, starting from **60 k frames**. Per frame: LiDAR (2 half-sweeps, float16) + 1 JPEG + labels.
- **Privileged vocabulary:** `hd_map` added (approved). B4 = `[gt_ego_pose, dense_route, speed_limit, hd_map]`.
- **ResNet-18 download approved** (torchvision into the `av` env).
- **B4 vs B3:** unchanged rule, only `bev.type` and the privileged label differ.
- **Eval plan:** unchanged, minus map-channel IoU. Adds traffic-light classification accuracy per class and by distance, and red-light infractions as a failure cause.

**Revised steps and rough time:**
| step | work (sessions) | unattended compute |
|---|---|---|
| 1. sensor rig (LiDAR + narrow camera) + collector, test-first; 1-route pilot (FPS, VRAM, MB/frame, visible-object point counts) | 1 | ~1 h |
| 2. collection, 60 k frames to start (A: Town12 training routes with B3; B: autopilot in other towns; validation: Town13) | – | TBD from the pilot (~10–20 h if the rig runs near 0.5× real time) |
| 3. dataset + pillar rasteriser + sweep merge + cache (tests for the transforms) | 0.5–1 | ~1 h |
| 4. LiDAR U-Net (vehicles, pedestrians) + light classifier; training | 1 | 2–4 h |
| 5. offline evaluation (IoU, recall by distance vs all objects, light accuracy, blob merges) | 0.5 | <1 h |
| 6. detections + tracker fixes (1)–(3), test-first; `lead_accel` replay check | 1 | <1 h |
| 7. `bev/learned.py` (learned objects + light, map channels from the HD map), b4.yaml, latency / VRAM, oracle-logging test | 0.5–1 | <1 h |
| 8. smoke, then B4 dev20 × 3 seeds | 0.5 | ~3–5 h |
| 9. held-out 200, seed 0 | – | ~10–15 h |
| 10. failure analysis, RQ3, `learned_bev.md`, Phase 4 gate | 1 | – |
| **total** | **~6–7 sessions** | **~20–40 h** |
**Pilot (step 1, training route 2, Town12, seed 0; `results/scratch/collect_pilot`, `collect_pilot_b0`; code 3f7efce):**
- 0.76× real time (200 s simulated in 263 s wall), so ~1.5 saved frames per wall second at 2 Hz. Peak VRAM 7,988 MiB (CARLA + LiDAR + narrow camera). **0.25–0.26 MB per frame.** Saving takes 40 / 45 ms (p50 / p95) once every 10 ticks.
- LiDAR: ~32 k points per merged frame (16 k per half sweep; the leaderboard's dropoff removes ~45 %).
- Points on vehicles (p10 / p50 / p90, share with 0 points): 0–10 m 275 / 346 / 1,373 (0 %); 10–20 m 45 / 75 / 169 (1 %); 20–40 m 3 / 14 / 37 (2 %); 40–80 m 0 / 3 / 10 (25 %). Pedestrians (B0 pilot): 0–10 m p50 90 (10 % zero), 10–20 m p50 30 (11 %), 20–40 m p50 4 (19 %). So a "few points" visibility threshold mainly removes far vehicles and occluded pedestrians.
- **Finding: B3 can't be the collection driver.** On route 2 it never moved (all 400 frames at 0 m/s: emergency fallback, no blocker). 42 of the 90 training routes start with ParkingExit (the D-046 / D-050 close-quarters deadlock), and most others with a TwoWays obstacle it can't pass.
- **B0 as driver** (`configs/collect_b0.yaml`: B0 route following, which never reads the BEV, plus the oracle BEV for labels only): RC 13 % in 200 s (~650 m), 68 % of frames moving (speed p50 5.2 m/s). Light labels red 162 / green 60 / yellow 14 / none 164. But 15 vehicle and 3 pedestrian collisions: frames during and after contact show pushed actors and the ego overlapping boxes.
**Half-sweep merge smear (Nitin):** the merge corrects only the ego's motion. The older half sweep is 0.05 s old, so an object moving at 10 m/s is smeared by ~0.5 m (one 0.5 m cell) along its motion; 0.25 m at 5 m/s. Accepted: it's below the planner's vehicle margin (0.4 m), and the labels are at the current tick, so the model learns the current position.
**Proposed collection plan (waiting for Nitin's OK):**
| source | driver | where | raw frames | kept after filters | wall time |
|---|---|---|---|---|---|
| A. training routes, seeds 0 and 1 | B0 (`collect_b0.yaml`) | `routes_training.xml`, Town12, 90 routes × 2 seeds, ≤ 200 s each | ~72 k | ~44 k | ~16.5 h |
| B. autopilot, map and weather variety | CARLA Traffic Manager ego (new script) | Town01–07, 10HD, 11, 15; ~1.5 k kept per town; random weather, traffic and walker density | ~17 k | ~15 k | ~4 h |
| C. validation (held-out town) | B0 | `routes_validation.xml`, Town13, 20 routes, seed 0 | ~8 k | ~5.5 k | ~2 h |
| **total** | | | **~97 k** | **~65 k** | **~22 h** |
- **Filters, applied when the dataset is built (raw frames are kept):** keep 10 % of standstill frames (speed < 0.5 m/s; 32 % of B0's frames); drop frames where any object box overlaps the ego footprint (contact, from B0's collisions). Expected effect of the contact filter: TBD, measured on A's first routes.
- **Disk:** raw ~97 k × 0.26 MB ≈ **25 GB**, training cache ≈ 18 GB, so **~45 GB** (project total ~52 GB of the 250 GB budget).
- **Source B needs a new script** (`perception/collect_autopilot.py`, test-first): a standalone synchronous 20 Hz world with the same sensors and Collector, the oracle labels via `CarlaDataProvider.set_world`, and the ego lane's next waypoints as the pseudo-route (route channel and light association).
- **Distribution caveats:** B0 drives differently from B4 (it collides, ignores lights). The labels stay correct, since they come from the oracle at the same tick. Town13 stays unseen in training.
**Nitin's OK on the collection plan, with adjustments:**
- B0 as driver approved, **with the contact filter** (drop frames where any object box overlaps the ego footprint).
- **Source B bigger: ~25–30 k kept frames**, and **Town12 included** with the other towns, so B0's crash-heavy frames are diluted by clean driving.
- **Light classifier: 3 classes**, stop (red or yellow) / go (green) / none. The collector stores the raw state; the mapping happens at dataset build.
- **Visibility threshold: ≥ 5 LiDAR points** (above the merged-sweep ground filter) for an object to count as a training target, from the pilot. It keeps nearly all vehicles within 20 m (p10 45 at 10–20 m) and removes most beyond 40 m (p50 3). Pedestrians: p50 30 points at 10–20 m but 4 at 20–40 m, with 19 % at 0 points, so **expect weak pedestrian recall beyond ~20 m** (evaluated against all objects).
- **Optional:** keep a thinned set of the B3 pilot frames (400 frames parked in a ParkingExit: close-range parked cars), e.g. every 5th frame.
- Updated totals: A ~44 k + B ~25–30 k + C ~5.5 k ≈ **75–80 k kept frames**, ~110 k raw, ~30 GB raw + ~22 GB cache ≈ **~52 GB**. Wall time ≈ 16.5 + ~7 + 2 ≈ **~26 h**.

**Collection findings and fixes (2026-11-29, commit 38b881d):**
- **A/C yield:** B0 drives into cars and keeps pushing them (Bench2Drive doesn't end a route on a collision), so the exact box-overlap contact filter drops ~60 % of A frames (45 % of C). Kept after filters: A s0 ~11.6 k, A s1 ~11.8 k, C ~3.8 k (vs the planned ~44 k + 5.5 k). Source B (clean autopilot driving) carries more weight as a result.
- **CARLA 0.9.15: AI-controlled walkers are invisible to the LiDAR.** Diagnosed with a semantic LiDAR: walkers driven by `controller.ai.walker` get 0 hits (12/12), and rays at their position hit the sidewalk; walkers without a controller get 49–62 points. They also report velocity 0 while walking. Re-enabling physics doesn't help. **Fix:** source B steers walkers itself (`SidewalkWalkers`: `carla.WalkerControl` along sidewalk waypoints, crossing to the opposite sidewalk with probability `walker_cross_share`, now 0.3–0.6), like the scenario walkers of A/C, which are visible. After the fix: pedestrians at 0–10 m p50 81–172 points (A: 90). **Interview point:** the simulator's pedestrian AI silently produced unlearnable labels; a semantic LiDAR found it in minutes.
- **Map furniture labelled as vehicles:** the oracle files every `static.prop.mesh` as a vehicle (D-034, leaderboard parked cars). Town01's café chairs and tables are `static.prop.mesh` too (1.04 × 0.11 m "vehicles" with 0 points). Source B has no leaderboard parked cars, so it relabels all `static.prop.mesh` as static. None found in A/C (0 of ~12.7 k sampled vehicle objects narrower than 0.6 m). The oracle itself is unchanged (frozen B3).
- **Dataset filters** (`perception/dataset_filters.py`, tested), applied in this order:
  - ego contact (exact rotated-box overlap);
  - implausible ego speed (> 1.5 × the speed limit, or a jump > 5 m/s between saved frames): A s0 75, A s1 104, C 25 frames;
  - light labels (B only): drop direct disagreements with `hero.get_traffic_light()`, and propagate that light backwards over the approach (stopping at a frame with no route light or another confirmed light);
  - 10 % of standstill frames kept.
- **Visibility filter = loss mask:** objects with < 5 points are ignored in the loss (`ignore` mask, `masked_bce_with_logits`), never labelled background; visible labels win where boxes overlap.
- **Light cross-check on Town01:** 95.7–98.7 % agreement where CARLA reports a light.
- **Collection done (2026-11-29).** Kept after all filters:
  - A s0 ~11.6 k, A s1 ~11.8 k, C (val) ~3.8 k;
  - B ~27.5 k: raw 42.4 k; dropped 9 for contact, 224 for implausible speed, 1,182 for light labels; standstill thinned to 10 %;
  - **total training ≈ 51 k frames** (vs 60 k planned), plus 3.8 k validation; 29 GB raw.
  - Source B: the Town15 collector timed out in its final actor cleanup after reaching its target (data complete).
  - **Gap:** `SidewalkWalkers` needs Sidewalk lanes in the OpenDRIVE map. Town04/06/11/12/15 have none there, so source B has **no walkers in those towns** (incl. Town12). Visible pedestrians (≥ 5 points, raw frames): B ~16.5 k, A ~2.1 k, C ~0.5 k.
- **No Town12 walker top-up (Nitin, 2026-11-29):** pedestrian appearance in LiDAR doesn't depend on the town, and B gives ~16.5 k visible pedestrians. Revisit only if pedestrian recall on C (Town13) is weak.
**Outcome (Phase 6 review, 2026-12-01):** Right on the main question: with LiDAR → BEV + camera lights, B4 matched B3 on held-out DS (+1.03 [−1.74, +3.92]). Two costs the design accepted showed up: static props were not a target (15 of 29 held-out collisions), and velocities from the learned grid were too late for merge prediction (D-055).

## D-052: Learned-BEV dataset, models and offline evaluation (Phase 4 steps 3–5)
**Context:** D-051 (revised) fixed the scope: a LiDAR pillar U-Net for vehicles and pedestrians, and a 3-class light classifier (stop / go / none) on the front narrow camera. This entry records the concrete choices.
**Options considered:**
- Inputs: (a) raw points with a PointPillars-style learned encoder, (b) hand-made pillar statistics on the oracle's grid.
- Light input: (c) the whole frame resized, (d) a crop of the upper centre at full resolution.
**Decision:** (b) and (c), with (d) tried once as a variant only if far-range stop accuracy is clearly worse.
- **Inputs:** 7 channels on the 160 × 96 grid at 0.5 m: log point count, log counts as ground (< 0.2 m) and in 3 height bands (0.2–1, 1–2, 2–4 m), max height, mean intensity (`perception/pillars.py`, tested).
- **Targets:** visible vehicles and pedestrians (≥ 5 points). Objects under the threshold go to an ignore mask, are excluded from the loss and are never background (`object_targets`). Pedestrians get the oracle's 1 m × 1 m minimum footprint.
- **Cache** (`perception/dataset.py`, 16 GB, built in ~1 min with 16 workers):
  - train 50,877 frames (A s0 11,560 + A s1 11,854 + B 27,463);
  - val 3,781 (C, Town13).
- **U-Net:** 4 levels, base 32, ~7.8 M parameters.
  - Loss: masked BCE + masked soft Dice (pedestrians are 0.004 % of cells, so BCE alone would ignore them).
  - Training: AdamW, one-cycle LR 2e-3, batch 32, 25 epochs, bf16 autocast, random left/right mirror.
  - Best epoch by mean validation IoU.
- **LightNet:** ResNet-18 (ImageNet-pretrained) on the whole frame resized to 448 × 224.
  - Loss: cross-entropy with sqrt inverse-frequency class weights (train: 7,550 stop / 4,045 go / 39,282 none).
  - Training: 8 epochs, brightness/contrast augmentation.
  - Best epoch by balanced validation accuracy.
- **Evaluation** (`perception/eval_iou.py`, `eval_learned.py`): fixed threshold 0.5, nothing tuned on validation.
  - IoU against the visible targets (ignored cells excluded) and against all objects.
  - Object recall (an object is detected when ≥ 25 % of its footprint is predicted) against all objects and against visible ones, by distance band.
  - Blob precision: a predicted blob counts as true if it touches any real object of that class, dilated by 1 cell.
  - Lights on the frames that have a route light within 60 m (the case B4 uses), by distance band. The dangerous error (true stop → go or none) is reported apart from the costly one (true go → stop).
**Trade-offs / risks:**
- **The checkpoint is selected on C (Town13), which is also where it is evaluated**, so the offline numbers are slightly optimistic: one choice among ~25 (BEV) or 8 (light) epochs, but no tuning.
- Hand-made pillar features cap what the net can learn from the raw points.
- Validation has only 92 "go" frames, so per-band "go" numbers are coarse.
**How we'll know it was right:** offline IoU and recall in step 5; then B4's closed-loop drop and its failure causes (step 10).
**Interview soundbite:** "Occluded objects were masked out of the loss rather than called background, so the network was never punished for not seeing through a truck; but we still measured recall against every object, so occlusion shows up in the failure analysis instead of disappearing from it."
**Step 5 results (C = Town13, 3,781 frames; `results/phase4/eval_v1`):**
- **Training:** U-Net 20.7 min, 7.76 M parameters, 29.7 MB checkpoint; best epoch 24 of 25. Pedestrian IoU stayed at 0 until about epoch 13. LightNet: 8.7 min, 11.2 M parameters, 42.7 MB.
- **IoU:** vehicles 0.819 against visible objects (0.758 against all); pedestrians 0.309 (0.184).
- **Vehicle recall against all objects** by band (0–10 / 10–20 / 20–40 / 40–64 m): 99.6 / 97.9 / 93.3 / 73.7 %.
- **Pedestrian recall against all objects:** 71.0 / 42.5 / 11.9 / 0.9 %; against visible ones 72.3 / 44.7 / 20.9 / 0 %.
- **Latency:** U-Net 0.99 ms and LightNet 0.96 ms on the GPU (p50, batch 1); pillars 0.57 ms on the CPU; 126 MiB VRAM.
- **Light variant (the crop triggered):** stop at 40–60 m was 79.6 % against 88.6 % at 0–20 m.
  - The crop helps far away (stop at 40–60 m: 87.6 %) but loses near the stop line (stop at 0–20 m: 77.2 %).
  - **Decision: the distance switch** (crop when the map's light distance is > 20 m, whole frame otherwise; both models, no retraining). Dangerous stop → go/none errors: 7.5 % (28/373), against 10.5 % for the whole frame and 11.3 % for the crop.
  - The switch threshold (20 m) came from Nitin's rule, not from a search. But choosing the switch over the other two was done on C, which adds to the optimism noted above.
**Pedestrian round (Nitin, 2026-11-29): one time-boxed round, at most 3 training runs.**
- **Selection split:** about 10 % of training groups held out per (source, town) stratum (`selection_split`, seed 0): 24 of 237 groups, 5,604 of 50,877 rows. A group is one B episode, or one A route with both its seeds (the same route with another seed would leak). Checkpoints and this round's choices are made on it. **C (Town13) becomes the test set, used once at the end** of the round; v1's C numbers above stay as they were, already optimistic.
- **Runs, all with `--select`:**
  - `ped_v1r`: the v1 recipe (25 epochs) without the held-out groups, so the comparison is fair;
  - `ped_a`: 50 epochs;
  - `ped_b`: 50 epochs with pedestrian BCE `pos_weight` 5 (picked once, not tuned).
- **Choice rule (fixed before the runs):** the highest pedestrian IoU against visible objects on the selection split, provided vehicle IoU is at most 0.01 below `ped_v1r`.
- **New metric:** pedestrian recall in either channel (a pedestrian predicted as a vehicle is still an obstacle).
**Light logic for step 7 (plan only; to be evaluated offline on C's frame sequences in step 7):**
- Asymmetric temporal smoothing: a stop is entered at once, and released only after N consecutive "go" frames.
- "none" while the map shows a route light means unknown: hold the last state.
**Pedestrian round outcome (selection split, best epoch by mean IoU):**
| run | best epoch | veh IoU | ped IoU | train min |
|---|---|---|---|---|
| ped_v1r (25 ep) | 24 | 0.812 | 0.432 | 18.6 |
| ped_a (50 ep) | 49 | 0.816 | 0.504 | 37.0 |
| **ped_b (50 ep, pos_weight 5)** | 39 | 0.810 | **0.517** | 37.1 |
- **Chosen: `ped_b`** by the fixed rule: its vehicle IoU (0.810) is within 0.01 of ped_v1r's (0.812).
- **Test on C, used once** (`results/phase4/eval_test_ped_b`; v1 re-run with the new metric in `eval_test_bev_v1`):
  - Pedestrian IoU vs visible 0.339 (v1 0.309). Recall vs visible by band: 72.3 / 57.2 / 27.9 / 20.0 % (v1 72.3 / 44.7 / 20.9 / 0 %). Either-channel recall vs all: 72.2 / 62.6 / 27.0 / 8.9 % (v1 74.1 / 51.1 / 25.8 / 5.4 %).
  - Pedestrian blob precision at 20–40 m fell from 45.5 % to 36.6 % (n = 71).
  - Vehicles are slightly worse: IoU 0.808 (v1 0.819); recall vs visible at 40–64 m 93.5 % (v1 95.6 %). ped_b also trained on about 11 % less data (the held-out groups).
- **B4 uses `ped_b`** with the switched light models.
**Outcome (Phase 6 review, 2026-12-01):** Offline metrics were sound (vehicle IoU 0.81, pedestrian 0.34 on held-out town; lights ~96–97 %), but per-route online IoU did not predict closed-loop ΔDS (ρ 0.11, no detectable relationship with one seed; D-055). The closed loop was necessary.

## D-053: Detections from the learned grid and the B4 tracker (Phase 4 step 6)
**Context:** B4 must turn the learned grid into tracks with velocities and lane-following predictions, like B3's oracle tracks. B3's tracker fed the safety layer phantom decelerations (two-point velocity init; CV lag after CARLA's near-instant stops, KI-5).
**Options considered:** (a) the B3 tracker unchanged; (b) the three fixes from D-051 §6 behind config flags; (c) a learned detection head.
**Decision:** (b), test-first (`tests/test_tracking_b4.py`, 8 tests):
- **Detections** (`perception/detect.py`): connected components at p > 0.5. Vehicles become PCA boxes (the major axis gives the heading, ambiguous by 180°), with length clamped to 3.6–12 m and width to 1.7–3 m; blobs under 3 cells are dropped. Pedestrians become 1 m footprints.
- **Fix 1:** velocity starts at 0 with a large covariance and is output only after 3 hits (`init_velocity="zero"`, `velocity_after_hits=3`).
- **Fix 2:** `attach_paths` uses the oracle's `lane_paths` and its speed rule (≥ 0.5 m/s). The yaw comes from the velocity, which resolves the 180° ambiguity.
- **Fix 3:** a constant-acceleration Kalman filter (`motion="ca"`) with white-jerk noise and a Singer acceleration decay (tau_a = 1 s). sigma_j was swept over 10–60 on synthetic stops; 10 gave a stop lag p50 of 0.05 s and jitter of 0.59 m/s, while 60 failed the jitter test (1.47 m/s).
- **`no_reverse`:** the CA filter overshoots a hard stop to −2 to −3 m/s, which looks like a phantom closing speed. So velocity against the established heading is set to 0. **Known limit: a vehicle that genuinely reverses appears stopped.**
- Defaults keep B3's behaviour; only B4's config turns the fixes on.

**Offline replay on C** (`perception/replay_tracker.py`, `results/phase4/eval_test_ped_b/replay.json`; caveat: 2 Hz, dt 0.5 s, gate 6 m):
- **Matched-vehicle velocity error, p50 / p90:** 0.70 / 3.59 m/s at 0–20 m; 0.88 / 3.81 m/s at 20–40 m; 1.21 / 7.97 m/s at 40 m+.
- **Heading error (mod 180°), p50 / p90 / share over 45°:** moving vehicles (box) 1.2° / 6.1° / 0.9 %; moving vehicles (velocity heading) 1.4° / 9.4° / 1.2 %; stationary vehicles 1.7° / 7.8° / 1.7 % (n = 5,184).
  - Stationary vehicles are not "many > 45°", so the HD-map lane snap (`--snap-town`) stays an unused option, off for B4. It was never run.
- **Lead vehicle:**
  - matched in 2,110 of 2,542 frames that have a true lead (83 %);
  - lead speed error |p50| 0.69 m/s, |p90| 4.03 m/s, mean −0.75 m/s (tracked slower than true).
- **Lead deceleration share (2 Hz differences), truth vs tracked:** −1 to −3.5 m/s²: 7.2 % vs 11.9 %; below −3.5: 6.5 % vs 13.5 %; below −10: 1.6 % vs 2.3 %. **The tracked lead brakes hard about twice as often as the truth.** It could cause needless TTC brakes. The 20 Hz comparison with B3 follows in step 7's smoke run.
**Trade-offs / risks:** `no_reverse` hides real reversing; a 3-hit delay means a car that appears suddenly is treated as static for 0.1 s at 20 Hz; merged blobs of queued cars become one long box.
**How we'll know it was right:** the step 7 smoke run's lead_accel distribution vs B3; B4's failure analysis (tracker-caused vs perception-caused).
**Interview soundbite:** "A constant-acceleration filter followed CARLA's instant stops, but it overshot into reversing, which a TTC check reads as a car coming at you. So I constrained velocity to the direction of travel, accepting that a truly reversing car looks parked."
**Replay caveat (Nitin):** the 2 Hz replay overstates lead slowness. The 3-hit velocity gate is 0.15 s at 20 Hz but 1.5 s at 2 Hz, so a newly confirmed lead reads 0 m/s for 1.5 s offline. That accounts for part of the mean lead speed bias (−0.75 m/s) and of the excess hard decelerations; the smoke run's 20 Hz logs are the real check.

### Step 7: learned provider, light logic, smoke (2026-11-29)
**Provider** (`bev/learned.py`, `configs/b4.yaml`):
- Two merged LiDAR half-sweeps → pillars → U-Net `ped_b` → detections → B4 tracker → `attach_paths` with the oracle's `lane_paths`.
- Map channels, stop-sign lines and the route are drawn from the HD map, exactly as the oracle does.
- tl_stop: the route light is picked from the map (the collector's `light_for_route`, 60 m). Its state comes from the switched classifier (`light_v1` / `light_crop_v1`) passed through the `LightSmoother`; on "stop", that light's stop lines are drawn.
- Camera frames go through the collector's JPEG q90 round trip. The preprocessing matches the caches exactly (max |Δ| = 0 on 3 frames).
- `b4.yaml` differs from `b3.yaml` only in `name`, the header comment, `bev.type` and `privileged` (oracle_bev → hd_map).
- Planner, safety and controller code are unchanged since fda0e1f (`git diff --stat`: only the `hd_map` label in `core/config.py` and B4-only tracker options).
- **Not seen by B4, by design:** static props (cones, barriers) were never a training target; they reach B4 only if the net calls them vehicles.

**Oracle logging, logging only** (`bev/compare.py`, tested: `tests/test_oracle_logging.py`):
- The oracle BEV is computed after the control is decided, with no lane prediction.
- Per-tick IoU cells for vehicles and pedestrians.
- The overriding object's distance to the nearest oracle object; a **ghost** is > 2 m.
- The oracle's in-lane lead and the true light state.

**Light logic** (`perception/light_logic.py`, tested):
- A stop is entered at once and released after `release_s` of uninterrupted "go".
- "none" with a map light holds the last state; at a new light, unknown counts as go.
- Defined in seconds: N go frames at 2 Hz = (N − 1) × 0.5 s.
- **Choice set-up:** sequences are scored on the RAW 2 Hz frames, because the cache drops 90 % of standstill frames, i.e. most of the waiting at red lights. The light models used for the choice were **retrained without the selection groups** (`light_v1r`, `light_crop_v1r`; same recipe). `light_v1` had seen those frames in training, which would have made the errors look rarer. B4 keeps the accepted `light_v1` / `light_crop_v1`.
- **Pre-fixed rule** (committed in e86f5cf before the sweep): the smallest N whose dangerous rate is within 0.5 points of the sweep's minimum over N = 1–8.

**Selection split** (33 episodes, 11,457 frames; 2,135 stop and 622 go frames scored):

| | dangerous stop → go | of which < 20 m | costly go → stop |
|---|---|---|---|
| raw switched classifier | 8.15 % (174) | 26 | 2.41 % (15) |
| N = 1 (hold on none only) | 7.40 % (158) | 21 | 3.22 % (20) |
| **N = 2 (release 0.5 s), chosen** | 7.07 % (151) | 17 | 11.74 % (73) |
| N = 4 | 6.79 % (145) | 11 | 28.14 % (175) |
| N = 8 | 6.65 % (142) | 8 | 47.11 % (293) |

**Test on C (Town13), used once with N = 2** (B4's models; 632 stop and 143 go frames):

| | dangerous stop → go | of which < 20 m | costly go → stop |
|---|---|---|---|
| raw switched | 7.91 % (50) | 28 | 11.19 % (16) |
| N = 2 | **4.27 % (27)** | 10 | 19.58 % (28) |

**Reading:** most of the remaining dangerous frames are long runs of misread lights that no release delay fixes. Every 0.5 s of delay costs about 0.5 s at each red → green change.

**Plumbing (6673, `results/scratch/b4plumb`):** DS 100. Peak VRAM 7,441 MiB total next to CARLA; torch allocates 156 MiB. Stack latency p50 28 / p95 40 ms.

**Smoke 1** (`results/scratch/b4smoke1`, e86f5cf, the 8 routes, seed 0):
- Mean DS **49.6** vs B3 smoke 3 75.3. Overrides 8 → 248 raw (140 merged). Three routes hit Bench2Drive's 4,000-tick cap that B3 finished (22983, 26370, 36792).
- **Cause** (20 Hz grid dumps on 26370 and 36792, `results/scratch/b4diag20`, `perception/replay20.py`):
  - **The CA tracker turned jitter in the blob centres into motion.** 28 % of stationary cars were reported at ≥ 0.5 m/s, which switches on lane-following prediction. The resulting phantom merges and "collisions" caused emergency fallbacks and merge_side floods.
  - The same jitter showed up as phantom hard braking of the lead: 17 % of lead ticks below −3.5 m/s² against 1.0 % in the truth.
  - Box centres wander only ~0.1 m per car, but the error is correlated over time, so it isn't white noise.
  - The synthetic sweep that chose CA (white noise) missed this. **The 2 Hz replay hid it too.**
- **Fix (perception only), chosen by a rule fixed before the last three variants:** the lowest share of stationary cars at ≥ 0.5 m/s, among variants whose tracked below −3.5 share is at most 2× the truth.

| tracker (20 Hz replay, 2 dev routes) | stationary ≥ 0.5 m/s | moving speed error p50 / p90 | lead below −3.5 / below −10 (truth 0.97 / 0.27 %) |
|---|---|---|---|
| CA, σ_z 0.15 (smoke 1) | 28.1 % | 0.70 / 2.79 | 17.0 / 2.0 % |
| CA, σ_z 0.5 | 13.8 % | 0.46 / 2.63 | 4.9 / 0.26 % |
| CV, σ_z 0.3 | 2.3 % | 0.20 / 2.03 | 0.44 / 0.03 % |
| **CV, σ_z 0.5 (chosen)** | **1.9 %** | 0.17 / 2.12 | 0.49 / 0.0 % |
| CV σ_a 2, σ_z 0.3 | 1.9 % | 0.18 / 2.10 | 0.50 / 0.0 % |

  - The tie at 1.9 % went to the lower moving-speed error.
  - **Trade-off:** CV lags CARLA's near-instant stops (KI-5). B4's tracked lead never shows below −10 m/s², so the safety layer's constant-acceleration lead prediction rarely triggers in B4.
  - Fix (3) of D-051 (the CA model) is thus **reversed** for B4. The CA option stays in the code, tested.
- **Box size:** learned boxes were too big. Selection split (10,355 matched vehicles): median +0.15 m wide, +0.17 m long, p90 +0.5 m wide. That bias is now removed before clamping (`SIZE_BIAS_M`). It was measured on the selection split, not on the smoke routes. On the dev dumps, the median width error goes from +0.29 to +0.14 m.
- The tuning used 2 dev routes (26370, 36792) that are also smoke routes, so smoke 2 is optimistic on those two. dev20 and the held-out 200 are the real tests.

**Smoke 2** (`results/scratch/b4smoke2`, 261801e; `results/scratch/b4smoke2/report.md`):

| route | B3 smoke 3 DS (RC) | B4 DS (RC) | B4 notes |
|---|---|---|---|
| 10791 | 56.0 (56) | 36.3 (52) | blocked (as B3), plus 1 red light: the light was green and correctly read when we crossed the line at 1.9 m/s; it turned red inside the junction (timing, not a misread) |
| 11658 | 28.8 (41) | 28.8 (41) | tick cap, as B3 |
| 22983 | 100 | 100 | |
| 24519 | 100 | 100 | |
| 26023 | 57.9 (64) | 60.0 (100) | completes; 1 vehicle collision (B3 got stuck instead) |
| 26370 | 100 | **36.1 (36)** | VehicleOpensDoorTwoWays: wider learned boxes beside parked cars (open door + size-bias tail), ego crept close, then every candidate collides at t = 0 → permanent emergency fallback (D-046's close-quarters deadlock, set off by perception). **Open, not tuned.** |
| 36792 | 60.0 (100) | 60.0 (100) | same rear-end as B3 |
| 6673 | 100 | 100 | |

- **Mean DS** 75.3 → **65.1**.
- **Collisions** 1 → 2 (1.20 → 2.54 /km).
- **Red lights** 1 → 2.
- **Overrides** raw 8 → 9 (9.6 → 11.4 /km), merged 7 → 8. No ghost-object overrides (every override's object had an oracle object within 2 m).
- **Light ticks** (true → used): red → stop 1,296, green → go 579, green → stop 30, **red → go 0**.
- **In-lane lead_accel at 20 Hz** (B3 vs B4; the safety layer's own estimate): −1 to −3.5: 3.86 vs 9.26 %; below −3.5: 5.54 vs 1.81 %; below −10: 2.46 vs 0.26 %. B4 sees hard braking later and gentler, the CV lag above.
- **Online IoU vs the oracle:** vehicles 0.723, pedestrians 0.174 (oracle vehicles include static props, which B4 doesn't predict).
- **Latency:** stack p50 / p95 B3 24.6 / 52.6 ms, B4 32.2 / 66.4 ms.
  - BEV 16.7 / 25.9 ms: map 8.1, pillars 1.6, U-Net 1.9, tracker 1.4, light 3.1 / 12.1 ms.
  - Oracle logging, 12 ms, is outside the stack time.
- **Peak VRAM:** 7,852 MiB total next to CARLA.
**Outcome (Phase 6 review, 2026-12-01):** Mixed. The CV tracker fixed smoke 1's fake motion (28 % → 1.9 % of parked cars 'moving'), but its slow velocity build-up cost braking-lead coverage and side-car merge prediction (D-054/D-055): the main non-prop failure source in B4.

## D-054: B4 frozen at 44631da (Phase 4)
**Context:** smoke 2 (D-053) after the perception-only fixes; Nitin, 2026-11-29: freeze, no more tuning.
**Decision:** B4 = `configs/b4.yaml` at driving code **44631da** (later commits are docs/analysis only):
- the learned BEV `ped_b`;
- the switched light models with smoothing N = 2 (release after 0.5 s of go);
- the CV tracker (σ_z 0.5, zero init, velocity after 3 hits, no_reverse);
- box size-bias correction;
- the planner, safety layer and controller of B3 (fda0e1f).
Runs: `results/b4_dev` (dev20 × seeds 0–2, `eval/run_matrix.sh` defaults as b3_dev: chunk 10, timeout 180 s), then `results/b4_heldout` (200 held-out routes, seed 0).
**Known costs, accepted as they are:**
- **Braking-lead coverage largely lost.** The CV tracker lags CARLA's near-instant stops: on smoke 2, tracked lead_accel below −10 m/s² was 0.26 % of ticks vs B3's 2.46 %. The safety layer's constant-acceleration lead prediction (D-048 (a, ii)) therefore rarely triggers in B4. It is a perception limit, labelled "braking lead not seen" in the failure analysis.
- **26370 deadlock:** wider learned boxes beside parked cars (open door, size-bias tail) lead into D-046's close-quarters deadlock. Not fixed.
- **Smoke 2 is slightly optimistic:** the tracker was chosen on 20 Hz dumps of two smoke routes (26370, 36792), which are also dev20 routes. The held-out 200 is the clean test.
- Static props (cones, barriers) are never predicted (D-051 revision).
**How we'll know it was right:** paired ΔDS B4 − B3 on dev20 and held-out with bootstrap CIs; failure causes (step 10).
**Interview soundbite:** "I froze the learned stack with its known gaps written down first: the tracker I could tune well against real jitter can't see CARLA's instant stops, so the hard-braking safety rule mostly goes quiet. That's part of the perception gap, and it's measured as such."
**Outcome (Phase 6 review, 2026-12-01):** Right. Freezing before seeing held-out kept B4 honest; the listed costs (lead coverage, 26370 deadlock in 2/3 dev seeds) all showed up as predicted, and the smoke-2 optimism was confirmed by dev20 × 3 (56.4 vs smoke 65.1).

## D-055: B4 results and failure analysis (Phase 4 steps 8–10)
**Context:** B4 frozen at 44631da (D-054); runs at f96ecf0 (adds only the analysis script). dev20 × 3 seeds (b3_dev settings) and held-out 200 at seed 0; `bench2drive_0.0.4_val.xml`, PRIVILEGED (pose, dense route, speed limit, HD map). Reports: `results/analysis/b4_dev/`, `results/analysis/b4_heldout/`.
**Results (paired ΔDS B4 − B3, bootstrap 95 % CI over routes):**

| slice | dev20 × 3 | held-out 200, seed 0 |
|---|---|---|
| all | 63.88 → 56.36, **−7.52 [−12.81, −2.61]** | 50.76 → 51.78, **+1.03 [−1.74, +3.92]** |
| Town12 | −6.15 [−10.71, −2.10] (6 routes) | +2.05 [−1.97, +6.18] (124) |
| Town13 (unseen) | −6.35 [−29.59, +13.33] (3) | −2.73 [−6.36, +0.52] (38) |
| collisions / km | 0.97 → 2.46 | 0.75 → 2.31 |
| red lights (per km) | 4 → 7 (0.78 → 1.44) | 10 → 8 (0.83 → 0.64) |
| overrides raw / merged per km | 53.7 / 14.3 → 21.5 / 13.5 | 61.0 / 25.9 → 31.1 / 20.8 |

**Failure causes (held-out, 170 B4 events):** 130 same as B3 (mostly stalls: 119 of 133). Of the 29 collisions, 15 were static traffic-warning props in ConstructionObstacle routes. Those props were never a training target (D-051), so they're a known gap by design, not a model failure. The other collisions: 4 same as B3; 4 SequentialLaneChange, 2 MergerIntoSlowTrafficV2, 2 VehicleTurningRoute (vehicles beside or merging, not in lane, inferred missed or late); 2 VehicleTurningRoutePedestrian (pedestrians). Stalls new to B4: 7 false/oversized object, 4 planner limit/deadlock, 3 other. Red lights: 7 same as B3, 1 light timing.
Dev hand labels for the 9 off-lane events: 18868 × 3 = static prop; 24519 = late pedestrian (pedestrian IoU 0 until 0.5 s before impact); 26023 × 3 = merging car (vehicle IoU 0.6 → 0.3, no merge_side override; inferred); 25134 × 3 = T-junction crossing traffic at ≤ 3.4 m/s (no crossing override in B4 dev; inferred velocity/crossing miss).
**Gate checks (2026-12-01, `results/scratch/b4_gate_checks/`):** these replace the first reading.
- Construction routes (22): B3 stalls in front of the props and hits the tick cap with no collision. In 15 of them B4 gets 5–9 RC points further (2614: blocked at 0 in B3, 48.6 in B4), hits one prop, and takes the 0.65 penalty, so it loses DS there: ΔDS −6.25 [−10.57, −1.41], 1 better / 18 worse. Hitting the props doesn't buy B4 any DS.
- Excluding those routes (178): ΔDS +1.92 [−1.12, +5.16]. Status mix B3 → B4: Completed 65 → 68, tick cap 94 → 93, blocked 41 → 39; mean RC 53.9 → 56.0.
- Collisions per km excluding props: B3 0.75 → B4 1.11 (B4 with props: 2.31).
- Merge-side drop: it isn't less flicker. Merged merge_side episodes fell 351 → 191 and active ticks 8,063 → 1,060 (−87 %); 10 routes lost merge_side entirely. Near the 11 side-collision points, B3 often held for a long time (merge_side active 1,148–2,883 ticks on 4 routes) where B4 barely fired. Whole-grid vehicle IoU stays at 0.61–0.87 in the 2 s before each impact (only 37223 drops, 0.81 → 0.61), so the side cars were mostly in B4's BEV. Inferred cause: they weren't predicted to merge (CV tracker with a 3-hit velocity gate gives slow or late velocities), not missed. In 7 of the 11 the ego was at ≤ 0.5 m/s, so the side car moved into a near-stationary ego. Likely mechanism (inferred): B4 crept forward into the merge zone where B3 had held earlier, so the side car moved into a slow or stopped ego. Caveat: whole-grid IoU can't prove one particular car was present.
- Without construction and the 4 routes where merge_side holds shrank by ≥ 10 s, B4 equals B3 on collisions (9 vs 9), ΔDS +1.89 [−1.22, +5.14].
**Reading (revised):** B4 roughly matches B3 everywhere except two concentrated losses. First, construction props it was never trained on: it drives into them instead of stalling, which costs DS. Second, side and merging cars that it sees but doesn't predict, which removed most of B3's merge_side holds; B4 crept into the merge zone where B3 held earlier (inferred). The near-equal overall DS is these losses offset by small gains elsewhere (CI includes 0), not B4 trading collisions for progress across the board. The dev subset (also used for tuning) overstated the gap.
**Research question 3 (`eval/iou_vs_score.py`, `results/analysis/b4_heldout/iou_vs_ds.png`):** only one model ran closed-loop, so the testable version is per route: B4's online IoU vs that route's ΔDS. Vehicles: Spearman ρ 0.11 (p 0.12, n 200); excluding construction −0.07 (p 0.37). Pedestrians: 0.14 (p 0.09, n 157); excluding construction 0.09. **Answer: no detectable per-route relationship (one seed, noisy ΔDS).** The losses come from specific classes and behaviours (props never trained on; side cars seen but not predicted to merge) that hardly move a cell-level IoU.
**Interview soundbite:** "Swapping oracle perception for a LiDAR U-Net cost no driving score on 200 held-out routes outside two failure pockets: construction props the model never learned, and side cars it saw but didn't predict would merge. Those two pockets account for all the extra collisions."
**Outcome (Phase 6 review, 2026-12-01):** Right; this entry is itself the outcome of D-051–D-054. Phase 5 confirmed the B4 numbers are reproducible with a different inference engine (B5 ≈ B4, D-057).

## D-056: TensorRT FP16 engines for B5; Conv+BN folded in fp32; the "B5 ≈ B4" rule fixed before running (Phase 5)
**Context:** B5 = B4 with only the inference engine changed. The networks: PillarUNet `ped_b`, LightNet `light_v1` (whole frame), `light_crop_v1` (crop). B4 runs them in PyTorch under bf16 autocast.
**Options considered:** (a) `torch.compile` / Torch-TensorRT; (b) ONNX → TensorRT engines run from Python with torch-owned buffers; (c) `trtexec` + a C++ runtime.
**Decision:** (b). TensorRT 11.5.0.63 (pip `tensorrt-cu12` in the `av` env; pure additions: tensorrt, onnx 1.23.2, onnxscript, onnx-ir, protobuf, ml_dtypes; numpy unchanged; 6.3 GB on disk). ONNX opset 18, dynamic batch 1–64 with a profile optimised for batch 1. `perception/export_trt.py` builds; `perception/trt_runtime.py` (`TRTModule`) runs on its own CUDA stream, ordered with torch's both ways. `bev/learned_trt.py` subclasses the frozen `LearnedBEV` and swaps only `self.unet` and `self.light`. `configs/b5.yaml` differs from b4.yaml only in `bev.type: learned_trt`. The pip wheel has no `trtexec`, so engines are built with the Python builder API.
**FP16 in TensorRT 11:** there's no FP16 builder flag any more; networks are strongly typed, so the precision is the ONNX graph's own. Each model is exported as fp32 in → fp16 inside → fp32 out.
**Bug found and fixed (BatchNorm overflow):** the first engines lost IoU on split C: vehicles 0.808 → 0.730, pedestrians 0.339 → 0.146 (vs visible). Pure PyTorch fp16 gave the same drop, so TensorRT was faithful and fp16 was the problem. Activations peak at about 4,400, far below the fp16 max of 65,504. The cause is the stored statistics: the bottleneck decoder BN (`dec.0.1`) has running variances up to 1.93e5. A `.half()` cast turns 235 of them into inf, so scale = w/√(var+ε) = 0 and those channels die. TensorRT folds BN into the conv, but from the already-overflowed fp16 values. **Fix:** fold Conv+BN in fp32 (`fuse_conv_bn_eval`), then cast. Max fp32 logit difference after folding is 0.014; folded scales are ≤ 1.6. Regression test: `tests/test_trt.py`.
**Parity on split C (rules fixed before the first run; `results/phase5/parity.json`):**

| check | rule | PyTorch bf16 (B4) | TensorRT fp16 | pass |
|---|---|---|---|---|
| vehicle IoU vs visible / all | Δ ≤ 0.005 | 0.8082 / 0.7448 | 0.8083 / 0.7448 | ✓ |
| pedestrian IoU vs visible / all | Δ ≤ 0.005 | 0.3395 / 0.2020 | 0.3395 / 0.2022 | ✓ |
| thresholded cells that differ | report | | 0.0008 % | |
| light (whole frame), 3,781 frames | agreement ≥ 99.5 % | acc 96.38 % | acc 96.32 %, agreement 99.95 % | ✓ |
| light (crop) | agreement ≥ 99.5 % | acc 97.01 % | acc 96.99 %, agreement 99.89 % | ✓ |
| switched lights + smoother N = 2, dangerous stop → go | Δ ≤ 0.5 pt | 27/632 = 4.27 % | 27/632 = 4.27 % | ✓ |
| costly go → stop | report | 28/143 = 19.58 % | 27/143 = 18.88 % | |

**Latency, warm, batch 1, as the provider uses each model (`perception/bench_trt.py`, no CARLA, p50/p95 ms):** U-Net (incl. sigmoid + copy to CPU) 1.10/1.13 → 0.25/0.26; light 1.04/1.19 → 0.27/0.28; light crop 1.06/1.20 → 0.30/0.31. About 4× faster, but that saves only about 1.7 ms per tick against a B4 BEV p50 of about 17 ms (smoke 2), so model inference isn't the bottleneck. The standalone "next to CARLA" micro-benchmark crashed CARLA (async Town12 load with sensors), so latency next to CARLA comes from the closed-loop tick logs (`lat_unet_ms`, `lat_light_ms`, `lat_bev_ms`, `lat_total_ms`) of the B4 and B5 runs themselves, on the same routes.
**"B5 ≈ B4" rule (fixed before any B5 run):**
- Primary: held-out 200, seed 0. Paired ΔDS = DS(B5) − DS(B4) per route, bootstrap 95 % CI over routes (10,000 resamples, `eval/paired_bootstrap.py`).
  - **CI entirely inside [−3, +3]: B5 ≈ B4.**
  - CI excludes 0: B5 differs from B4 (investigate before claiming anything).
  - Otherwise: inconclusive.
- Secondary: dev20 × 3 (per-route mean over seeds), same rule, reported alongside.
- Reported but not part of the rule: collisions per km, red lights, overrides, status mix.
- Why ΔDS won't be exactly 0 even with near-identical models: closed loop is chaotic. One flipped cell (0.0008 % of cells) can change one tick's plan, and from there the whole route. B4's own seed-to-seed spread on dev was 54.3–58.5 DS.
**Interview soundbite:** "TensorRT made the networks 4× faster, but only after I found that FP16 silently killed 235 channels: a BatchNorm variance above FP16's maximum. Folding BatchNorm into the convs in FP32 before the cast fixed it, and parity came back to within 0.0002 IoU. Then the closed loop told me inference was never the bottleneck."
**Outcome:** see D-057.

## D-057: B5 results — TensorRT is equivalent to B4 in closed loop; light latency is preprocessing, not the network (Phase 5)
**Context:** B5 = B4 with only the inference engine changed (D-056), run at c9d8ccc: dev20 × 3 and held-out 200 at seed 0, rc 0, no crashes, retries or tracebacks. Reports: `results/analysis/b5_heldout/`, `results/analysis/b5_dev/` (`eval/b5_report.py`). Verdict by the rule fixed in D-056 before running.
**Options considered:** (a) accept the pre-registered held-out verdict; (b) treat the dev +2.97 as a gain. **Decision:** (a); dev is secondary and its CI includes 0.

| | held-out 200, seed 0 (primary) | dev20 × 3 (secondary) |
|---|---|---|
| DS B4 → B5 | 51.78 → 51.90 | 56.36 → 59.34 |
| paired ΔDS [95 % CI] | **+0.11 [−1.63, +1.84]** | +2.97 [−0.24, +7.12] |
| better / worse / equal routes | 40 / 37 / 123 | 10 / 3 / 7 |
| verdict | **B5 ≈ B4** | inconclusive (CI too wide for ±3 with n = 20) |
| collisions/km (excluding props) | 2.31 (1.11) → 2.13 (1.11) | 2.46 (1.85) → 1.83 (1.22) |
| red lights | 8 → 10 | 7 → 5 |
| Completed / tick cap / blocked | 68/93/39 → 71/86/43 | 26/28/6 → 25/29/6 |
| mean RC | 56.0 → 56.5 | 65.9 → 66.5 |

Latency next to CARLA, held-out, all ticks after the first (p50 / p95 ms, B4 → B5): U-Net 1.92/3.66 → 0.73/3.23; lights 3.35/12.17 → 3.34/11.35; BEV 18.07/27.00 → 16.90/25.09; whole tick 31.93/53.25 → 30.90/52.17. Map layer 8.88/10.88 (unchanged) is the largest BEV component. VRAM: TensorRT engines 781 MiB device memory; torch peak 157 → 2 MiB.
**Was D-056 right?** Yes for the question asked: the engine swap is equivalent on the pre-registered primary test, and the dev "gain" (+2.97, CI includes 0) is the closed-loop noise the rule anticipated (B4's own per-seed dev DS spans 54.3–58.5). Inference speed-up is real (U-Net p50 −62 %) but buys ≈ 1 ms of a ≈ 31 ms tick. The p95 barely moves because the tail is CPU-side (light JPEG/preprocessing, map). Next speed-up target, if any: the map rasteriser, not the networks.
Latency next to CARLA, dev (p50 / p95 ms, B4 → B5): U-Net 1.93/3.59 → 0.72/3.18; lights 2.92/11.93 → 2.86/11.07; BEV 16.69/26.03 → 15.37/24.00; whole tick 30.92/56.31 → 29.64/55.52; pillars, tracker, map unchanged.
**Why light latency barely moved (2.92 → 2.86 ms dev p50)** (`results/scratch/b5_light_profile/`):
- `lat_light_ms` isn't the network. It times the whole light step: route projection + map light lookup on *every* tick, and only when a light is within range (14–16 % of ticks) camera preprocessing + network + smoother.
- So the p50 falls on no-light ticks (dev 1.25–1.27 ms, held-out 3.26–3.29 ms, B4 and B5 alike), where no network runs. TensorRT can't move it.
- On light ticks: B4 10.77/12.88 → B5 10.52/12.68 ms (dev), 11.98 → 11.10 (held-out p50). Offline profile of the frozen `_classify` path on 20 real split-C frames (no CARLA): `light_inputs` 5.29 ms = q90 JPEG round trip of the 960×480 frame 1.67 + resize 0.49 + q92 round trip whole 1.13 + q92 round trip crop 0.45 + two `image_tensor` conversions 2.10; network 1.07 (PyTorch) vs 0.27 (TensorRT). The network is ~10 % of a light tick; the rest is ~5 ms of preprocessing, the 1–3 ms projection, and (inferred) CPU contention with CARLA (~11 ms closed loop vs ~6 ms offline).
- The "0.21 ms" in the plumbing smoke was route 26370, which has no light in range: projection only (p50 0.17 ms). Route 10791 in the same smoke: 11.1 ms on light ticks.
- Expected saving from TensorRT: 0.8 ms × ~15 % of ticks ≈ 0.12 ms on the mean, matching the measured 0.06 ms p50 change.
- Cheap wins (not done; frozen code): build only the input that's used (whole *or* crop), and skip the training-matching JPEG round trips only after re-checking accuracy without them — about 2–3 ms per light tick.
**How we know it was right:** the pre-registered held-out CI sits inside ±3 with margin; collision rate without props is identical (1.11/km); results scatter both ways (40/37).
**Interview soundbite:** "Swapping PyTorch for TensorRT didn't change driving: +0.1 Driving Score, CI ±1.7 on 200 held-out routes, inside the ±3 equivalence band I'd fixed in advance. It made the network 4× faster, but the tick only 1 ms faster, because the time was in JPEG preprocessing and map rasterisation. Profile the whole loop before optimising the model."

## D-058: Write-up choices: baselines split by route file; demo from scratch reruns (Phase 6)
**Context:** the README needs published baselines and a 60 s demo. Two problems:
- **Baselines.** Bench2Drive's two 220-route files give different numbers for the same method. TCP is 51.44 on
  v0.0.4, but the 40.70 often quoted is TCP* on the original file. SimLingo is 86.55 vs 85.07. TF++ 84.21 and PDM-Lite
  97.02 (arXiv 2412.09602) exist only for the original file.
- **Demo.** The reported runs logged no BEV grids or camera frames, and windowed CARLA crashes on some map loads.

**Options considered (baselines):** (a) one table with route-file tags; (b) two tables, only the same-file table next to
our rows.
**Decision (baselines):** (b).
- Our rows in that table are all 220 routes at seed 0 (held-out + dev seed 0), matching the published protocol, and
  are labelled PRIVILEGED.
- Each number was re-verified against its source on 2026-12-01.

**Options considered (demo):** (a) replay the reported runs' recorder logs and recompute both BEVs during the replay;
(b) rerun the routes with logging switched on (config only: `video`, `dump_dir`) and render the camera from the rerun's
own recorder log; (c) camera only.
**Decision (demo):** (b).
- How it works: the BEV video and the oracle/learned grids come from the agent's existing logging, so no frozen code
  changed. Camera and BEV are aligned by the hero's position: offset +0.80 s, mean mismatch ≤ 0.05 m.
- Why not (a): it would recompute perception outside the agent, with new code.
- Check: all three reruns reproduced the reported outcomes (17749 Completed DS 100; 18490 prop collision DS 21.5;
  26370 deadlock DS 40.6), and the captions quote the reported runs.

**Trade-offs / risks:** a rerun is a new episode, so the video is illustrative, not evidence. The README says so.
Replaying two logs on one CARLA server segfaulted, so it's one route per server.
**Outcome:** done; README and video as described.
**Interview soundbite:** "The same method has two different published scores depending on which 220-route file was used.
So I split the comparison table by route file and only put numbers measured on our file next to ours."

