# Learning Log

## 2026-11-23: Phase 0 (system audit + environment)
- **Built:** SYSTEM_REPORT, conda env `av` (py3.10, carla 0.9.15 + torch 2.11 cu128), CARLA 0.9.15 + AdditionalMaps, `hello_drive.py`, `check_setup.sh`, `soak_test.sh`, collision de-dup tests (5 pass), concept note `carla_basics.md`, decisions D-001…D-004.
- **Learned:** the CARLA tarball only ships py3.7 wheels, but PyPI has cp310, so one env works. On a hybrid laptop CARLA silently rendered on the wrong GPU (caught via `nvidia-smi`, fixed with `VK_ICD_FILENAMES`). Collision sensors fire per frame (first counter was ~20× too high). BasicAgent isn't "route following only".
- **Numbers:** CARLA stable 13.6 min; peak VRAM 9.0 GB of 12 GB. Blind route following with 40 NPCs: 9 vehicle collisions / 2.86 km (≈3.1/km); with BasicAgent's braking: 0.
- **Open questions:** run-to-run jitter (±0.1 s) means runs aren't bit-exact; does Bench2Drive's leaderboard code run on py3.10? `glxinfo`/`vulkaninfo` still to install (sudo).
- **Next:** Phase 1: clone Bench2Drive, read the leaderboard agent API, summarise the lifecycle.

## 2026-11-24: Phase 1 (evaluation tooling, B0 on dev)
- **Built:** frozen dev20 subset; official-parity analyze.py (all/held-out/dev, privileged labels, missing vs not-run); seeds = TM + scenario RNG (seed 0 = official); run_matrix with crash-resume, finalization (manifest + read-only), scratch policy; baselines.json tagged by route file; comfort metrics; recorder-based control check; pure_pursuit_steer (exercise skipped).
- **Ran:** B0 on dev, 3 seeds (64 min): DS 54.90 ± 1.75, SR 23.3 %, RC 90.4 % (privileged; dev only).
- **Learned:** Bench2Drive has two different 220-route files; its seed only controls the Traffic Manager; the leaderboard piles '+save_name' suffixes per route; large maps rebase physics frames; a blind route follower still scores ~55 DS on dev because DS rewards completion; Bench2DriveZoo's PID controller (not the evaluator) overrides baselines' steering.
- **Open:** re-analysis location for finalized runs; crash policy (route 24906 crashed CARLA 2/3 seeds while loading after Town04); evaluator --timeout 600 → 120 s?; seed allocation for the full matrix.
- **Next:** Nitin's decisions above → Phase 1 gate (B0 on dev is the acceptance run) → Phase 2.


## 2026-11-24 (2): Phase 1 follow-ups after B0 → Phase 1 gate
- **Built:** D-021 crash policy (parts of ≤ 10 routes per CARLA, one retry of simulator crashes into `retry1/`, both attempts kept; `eval/seed_progress.py`), D-022 `--timeout 180`, D-023 re-analysis location (all approved); Emergency_Brake replay analysis; crash-repro harness; `scripts/diag/`; 81 tests pass.
- **Learned:** 0 of 8 Emergency_Brake passes involved braking (6673's hazard can't trigger on a right turn; 24519's walker is commanded but doesn't move in seeds 0–1). Route 24906's segfault is state built up over ~20 routes in one CARLA (3/4 unchunked runs; 0 on fresh servers; 0/76 bare loads; 6.4 GB VRAM at crash, so not OOM). Bench2Drive's resume rewinds and overwrites. rpclib clients created before the server is up never connect. `pkill -f` can match your own shell: stop processes by PID.
- **Numbers:** clean dev seed 11.1 min; CARLA restart 33.7 s; slowest load 41.8 s; revised seed plan ≈ 32.4 h nominal (26.9–40.1 h) incl. restarts, + ≤ 4.3 h crash allowance.
- **Open:** b0_dev_v2 (B0 dev, 3 seeds under D-021/D-022) is to run as the reference before B1; the 10791 duplicate-collision record is to be investigated.
- **Next:** Nitin's go-ahead → Phase 2 (oracle BEV, Frenet lattice, MPC).

## 2026-11-25: Phase 2, B1 round 2 and freeze (D-028 update, D-031 rerun, D-032…D-035)
- **Built:** lane-following prediction, batched + lazy lattice, static-prop margin, parked-car boxes (D-034), smoke_report, tick_logs (feasible = 2 handled).
- **Ran:** b1_dev_v2 (3 seeds): DS 54.79 ± 2.09 (B0 55.25, B1 v0 40.82), RC 59.2 %; D-031 rerun at 65 ms: 0/60 changed.
- **Learned:** 10791's regression was a parked-car bbox bug, not the circles; official DS hides stalls (min-speed penalty unused), DS_lb2 shows them; stack p95 62.7 ms in sim (target 50 not met).
- **Open:** reference-line curvature artefact (26023/36792), dirtdebris as obstacle (23469), gap acceptance, 18868 box checks; fix as B1.1 or carry into B2/B3?
- **Next:** Nitin's decision on B1.1, then B2 (MPC).

## 2026-11-25 (2): Phase 2, B1.1 round and freeze (D-036 update, D-037, D-038 update, D-039)
- **Built:** lane-change smoothing in the reference (D-036) with a physical rear-object filter; drive-over debris exclusion (D-037); red-light rule to the line (D-038); `compare_tl_stop_lines.py`; route-file tagging in aggregates/comparisons; 176 tests.
- **Ran:** smoke 7/8; b1_dev_v3 (3 seeds): DS 65.19 ± 0.60 (B0 55.25, B1 v2 54.79), RC 71.5 %, SR 36.7 %; only the 5 targeted routes changed.
- **Learned:** GlobalRoutePlanner encodes lane changes as one 3.5 m hop; moving a manoeuvre into the reference breaks any rule that judges "lane keeping" from d; the evaluator's red-light line can be 3 m past `get_stop_waypoints()`, and it fires on the tail while red, so where you wait matters; carrying acceleration across replans can latch emergency braking.
- **Open:** emergency latch (fix before B2 or carry?), gap acceptance, waiting position at junction mouths, adjacent-lane merges, PID creep; 50 ms target missed (p95 62.8 ms, accepted per D-031).
- **Next:** Nitin's go-ahead for B2 (MPC).

## 2026-11-25 (3): B1.2 (D-040) and B2 design (D-041, worktree)
- **Built:** emergency lock-in fix (a0 clamp, test first); B2 longitudinal stop fix as an opt-in PID flag + MPC-only ablation config (branch `phase-2-b2`, offline).
- **Ran:** smoke 9; b1_dev_v4 (3 seeds): DS 64.64 ± 1.56 (v3 65.19), lock-in ticks 83 → 0, infraction counts identical; B1 frozen.
- **Learned:** a fix can be correct and still lower the score by changing where the car stops (25134 seed 1); re-running with the fix showed that the collision blamed on the bug was a genuine emergency stop. PID creep in B1: 76 % of "stop while rolling" ticks had throttle.
- **Open:** gap acceptance, waiting position, adjacent-lane merge (known limits); held-out evaluation of B0–B3 after Phase 3.
- **Next:** Nitin's go-ahead on B2 runs (b2_dev + b2_dev_mpc_only).

## 2026-11-26: Phase 2, B2 dev runs (D-045 smoke 5, D-046)
- **Built:** stop-overshoot episodes now start only while the line is still ahead (`eval/compare_control.py`, test; 206 tests).
- **Ran:** smoke 5 (mean DS over the 8 routes 62.9, B1: 78.9); b2_dev_mpc_only DS 57.10 ± 1.95, b2_dev 52.90 ± 2.90 (B1 v4: 64.64 ± 1.56); controller 2.5 ms p50 / 3.4 ms p95.
- **Learned:** the MPC halves track_err and lateral jerk but loses DS. 73 % of the loss is two routes that deadlock behind a stopped car on every seed. "TickRuntime" is the 4 000-tick timeout, not a crash. My own metric reported a 3.9 m overshoot that was a passed light.
- **Open:** MPC low-speed offset drift (hypothesis: replan-from-state + tight tracking), close-quarters deadlock (planner), which controller B3 uses.
- **Next:** Phase 2 gate (checklist, REVIEW_QUESTIONS), then Nitin's go-ahead and choice for B3.

## 2026-11-26 (2): Phase 3 start: B3 safety layer, smoke 1, braking-lead fix (D-047, D-048)
- **Built:** TTC safety layer (5 speed profiles, generalised TTC, gentlest-conflict-free / latest-conflict); Nitin's rear-follower and kerb rules; constant-acceleration prediction for braking vehicles; CV Kalman tracker (B4); lead-gap log columns; override events/km in compare_control; 241 tests.
- **Ran:** smoke 1 (8 routes): DS equal to B1 s0 on 7 routes, +3 on 10791; 7.2 override events/km; safety p95 0.87 ms; no override-caused stalls.
- **Learned:** 3 of 5 B1 collisions came from behind/side; a slow-down-only layer can't stop a rear-end (36792 again, a different car); constant velocity makes "gentlest safe profile" too gentle for a braking lead (1-D crash onset 14.5 → 3.0 m at 50 km/h with constant acceleration).
- **Open:** 36792 rear-end after a merge (design limit); tracker items for B4 (noisy 2nd-hit velocity, lane paths, acceleration state).
- **Next:** smoke 2 for Nitin's review; then the B3 dev run on his go-ahead.
- **Smoke 2 (same session):** DS identical to smoke 1; override events 6 → 35, mostly 0.5 s holds at standstill: crossing/adjacent cars whose speed dips for 0.25 s (−2 to −3.4 m/s²) without braking trip the constant-acceleration prediction. Open question for Nitin: restrict (a) to the in-lane lead and/or require persistence.

## 2026-11-26 (3): D-048 update (a, ii) and smoke 3
- **Built:** constant-acceleration prediction for the in-lane lead only (same selection as the lead-gap column); dip-replay false-alarm test; threshold −3.5 m/s² (smallest passing condition); `lead_accel` log column; 247 tests.
- **Ran:** option scan in the 1-D loop (persistence needs 6 ticks and costs 3.0 / 2.0 m of crash onset; threshold −3.5 keeps 3.0 / 2.0 m); smoke 3: DS identical to smoke 1, 8 override events (9.6 / km), no new stalls.
- **Learned:** in its first 0.25 s a real gentle brake looks exactly like the scenario-controller dip; any filter that rejects the dip either waits (costs onset) or ignores gentle braking (−3 m/s² onset back to 15.0 m). Real lead_accel estimates span −1 to −25 m/s².
- **Open:** accept −3.5 for the B3 freeze? (question for Nitin in D-048.)
- **Next:** on Nitin's answer, freeze B3 and run the B3 dev run (dev20 × 3 seeds, b1_dev_v4 settings).

## 2026-11-26 (4): B3 frozen (D-049) and B3 dev run
- **Ran:** extreme lead_accel check (real near-instant stops in queues, harmless); b3_dev dev20 × 3: DS 63.88 ± 4.00 (B1 v4 64.64 ± 1.56); collisions/km 1.15 → 0.97; no stalls under override.
- **Learned:** an override counter needs hysteresis at the horizon edge too (26023 s1: 247 one-tick events); the lead gap almost never goes below the 1-D crash onset above 5 m/s.
- **Open:** horizon-edge flicker; 10791 red lights under B3; first seed-argument mistake (run_matrix wants "0 1 2").
- **Next:** Nitin's review of B3; then the held-out plan and the Phase 3 gate.

## 2026-11-28: Held-out runs B0–B3 (D-050)
- **Ran:** 4 × 200 held-out routes, seed 0, frozen commits, 0 crashes. DS 47.4 / 51.3 / 46.8 / 50.8.
- **Learned:** rankings replicate out of sample; MPC loss is real (CI excludes 0); the safety layer is DS-neutral with fewer collisions; dev20 overstates DS by 9–15.
- **Next:** Phase 3 gate (checklist, REVIEW_QUESTIONS, published baselines table on the same route file).

## 2026-11-28 (2): Phase 3 gate
- **Built:** gate document (`docs/evidence/phase3_gate.md`: checklist, B1 held-out failure breakdown, baselines table on all 220), REVIEW_QUESTIONS Q3.1–Q3.5.
- **Learned:** 95 % of B1's held-out DS loss is not finishing (TickRuntime 65 %, blocked 30 %); 19 routes never leave the start (ParkingExit, *TwoWays obstacles).
- **Next:** Nitin's gate review; B4 design proposal when he asks.

## 2026-11-29: Phase 4 data collection
- Built: sources A (training routes × 2 seeds) and C (Town13 val) with the B0 driver; source B (TM autopilot, 11 towns); dataset filters (contact, visibility loss mask, implausible speed, light-label propagation), tested.
- Learned: CARLA's AI walker controller makes pedestrians invisible to the LiDAR and zero-velocity (KI-6); a semantic LiDAR found it. The oracle's `static.prop.mesh` = vehicle rule also catches café furniture outside the leaderboard. B0 pushes cars for ~60 % of its frames.
- Result: ~51 k training + 3.8 k validation frames after filters, 29 GB.
- Open: no walkers in source B for Town04/06/11/12/15 (no sidewalk lanes in the map).
- Next: dataset build and cache, then the pillar U-Net (Phase 4 steps 3+), after Nitin's go-ahead.

## 2026-11-29 (cont.): Phase 4 steps 3–5
- Built: dataset cache with all filters (50,877 train / 3,781 val), PillarUNet + LightNet, offline evaluation; crop light variant + distance switch.
- Learned: vehicles are easy for LiDAR (IoU 0.82; recall ≥ 93 % to 40 m); pedestrians are hard beyond 10 m (recall vs visible 45 % at 10–20 m), and crossing groups fragment into single cells. The light crop trades near-range for far-range accuracy, so switching by map distance takes the best of each.
- Open: pedestrian recall; the late start of the pedestrian channel in training (IoU 0 until epoch ~13).
- Next: Nitin's review of the step 5 report before detections/tracker (step 6).

## 2026-11-29 (cont.): Phase 4 pedestrian round + step 6
- Built: a grouped selection split; 3 pedestrian runs; detections from the grid; tracker fixes (zero init, lane paths, CA + no_reverse); a 2 Hz replay on C with heading error.
- Learned: 50 epochs + pos_weight 5 lifted pedestrian recall at 10–20 m from 45 % to 57 % (visible), for −0.01 vehicle IoU. Box headings are fine (> 45° errors < 2 %), so the lane snap isn't needed. The tracked lead still shows about twice the hard braking of the truth at 2 Hz.
- Open: the lead_accel excess at 20 Hz; pedestrian precision at 20–40 m.
- Next: Nitin's review, then step 7 (agent wiring + smoke run + light smoothing offline).

## 2026-11-29 (cont.): Phase 4 step 7
- Built: bev/learned.py, b4.yaml (only bev.type + privileged differ), light smoother (N = 2 chosen on the selection split with light models retrained without it; C once), oracle logging (tested), smoke report, 20 Hz grid dumps + replay.
- Learned: the CA tracker chosen on synthetic white noise turned correlated blob jitter into motion (28 % of parked cars "moving"), and smoke 1 fell to DS 49.6. A 20 Hz replay of real grids picked CV σ_z 0.5 (1.9 %); smoke 2 DS 65.1 vs B3 75.3. The 2 Hz replay couldn't show this.
- Open: 26370 close-quarters deadlock with the wider learned boxes; CV lag on near-instant stops.
- Next: Nitin's review of the smoke report, then dev20 × 3 seeds.

## 2026-11-30: B4 runs and failure analysis (Phase 4 steps 8–10)
- Ran B4 (frozen 44631da) dev20 × 3 and held-out 200 at seed 0; no crashes.
- ΔDS B4 − B3: dev −7.5 [−12.8, −2.6]; held-out +1.0 [−1.7, +3.9]; Town13 (unseen) −2.7 [−6.4, +0.5].
- Collisions per km about 3× B3 on both; 15/29 held-out collisions are static traffic-warning props (not a training target, D-051).
- Learned: DS can hide a safety regression; the dev subset (also used for tuning) was a pessimistic estimate here.
- Next: Phase 4 gate (IoU vs closed-loop plot, review questions), then wait for go-ahead.
- 2026-12-01 gate checks: the construction pocket costs B4 DS (−6.3); outside it ΔDS +1.9. Collisions/km without props 1.11 (B3 0.75). The merge_side drop is a prediction miss, not flicker. RQ3: no detectable per-route relationship (one seed, noisy ΔDS), ρ 0.11. Concept note learned_bev.md and Phase 4 review questions added.

## 2026-12-01: Phase 5, TensorRT → B5
- Built: ONNX → TensorRT 11 FP16 engines (U-Net + 2 light nets), TRTModule runtime, parity + latency scripts, B5 config (only bev.type differs), view_replay.sh.
- Learned: FP16 overflow can hide in stored BN statistics (var 1.9e5 > 65,504 → 235 dead channels); fold BN in FP32, then cast. Parity then ≤ 0.0002 IoU.
- Results: held-out ΔDS B5 − B4 +0.11 [−1.63, +1.84] → B5 ≈ B4 (rule fixed in advance); dev +2.97 [−0.24, +7.12] inconclusive. U-Net p50 1.92 → 0.73 ms next to CARLA, whole tick only 31.9 → 30.9 ms.
- Open: map rasteriser (≈ 9 ms) is the real latency target; windowed CARLA crashes on Town03 load.
- Next: Nitin's go-ahead for Phase 6 (write-up and demo).
- Light latency: p50 lands on no-light ticks (no network); light ticks ≈ 11 ms, of which ~5 ms preprocessing (JPEG round trips, tensor conversion) and 0.27 ms TensorRT network (D-057).

## 2026-12-01: Phase 6, write-up and demo
- Built: README (architecture, B0–B5 table from `eval/final_table.py`, plots, failure analysis, baselines split by route file, limitations, setup), demo video (`scripts/demo/`), resume bullets + 2-min walkthrough (`docs/RESUME.md`), an outcome line on every decision (D-001–D-055), D-058.
- Learned: published numbers need their variant and route file. TCP 51.44 (v0.0.4) and TCP* 40.70 (original file) are different things; TF++ 84.21 / PDM-Lite 97.02 are original-file numbers.
- Found: one D-048 criterion was not met (36792's rear-end remains); recorded as such. Two CARLA replays on one server segfault.
- Open: review session (Nitin, separately).

