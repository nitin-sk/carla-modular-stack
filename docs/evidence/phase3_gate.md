# Phase 3 gate: tracking + TTC safety layer → B3
All our numbers: route file `bench2drive_0.0.4_val.xml`, seed 0 = official protocol (D-016) unless stated, **PRIVILEGED** (exact ego pose, dense route, speed limit, and for B1–B3 the oracle BEV from simulator truth; D-015).

## 1. Acceptance checklist (Phase 3)
| Promised | Status | Evidence |
|---|---|---|
| `planning/tracking.py`: association + CV Kalman filter, velocities | ✓ built, test-first (7 tests); not in the B3 loop by design (B3 uses oracle tracks; it enters in B4). Open items for B4 logged (noisy 2nd-hit velocity, `paths=()`, acceleration state) | D-048 open items |
| `planning/safety.py`: TTC + pedestrian-in-path checks along the chosen trajectory | ✓ generalised TTC over 5 speed profiles; vehicles, crossing, merging, oncoming, pedestrians; kerb rule; follower rule | D-048, `tests/test_safety.py` (32 tests) |
| Override with comfortable or emergency stop; log every override with reason | ✓ yield / comfort / emergency / hold; per-tick `safety_*` columns; events/km raw and merged in `eval/compare_control.py` | D-048, D-049 |
| Run B3 on the full route set, 3 seeds where applicable | ✓ with a planned deviation: dev20 × 3 seeds + all 220 seed 0 (dev20 + held-out 200); held-out × 3 seeds not run (D-039 plan: seed 0 first) | D-049, D-050 |
| B3 results with mean ± spread | ✓ dev20: 63.88 ± 4.00 (3 seeds); held-out: 50.76, per-route sd 33.1, paired ΔDS vs B1 with bootstrap CI | `B3_dev_compare_b1v4_b3.md`, `heldout_B0_B3_seed0.md` |
| Table vs published baselines, copied with links, each tagged with its route file | ✓ section 3 (v0.0.4 rows only, D-019) | `eval/baselines.json` |
| Concept note `ttc_safety.md` | ✓ incl. RSS worked example, 1-D tables, pitfalls | `docs/concepts/ttc_safety.md` |
| D-048 success criteria: 36792 collisions gone | ✗ still 3 of 3 dev seeds (merge from behind ends as a rear-end; a slow-down-only layer can't prevent it) | D-048 smoke 1 finding |
| D-048: collisions/km down | ✓ dev 1.15 → 0.97; held-out 0.90 → 0.75 (11 → 9) | D-049, D-050 |
| D-048: safety p95 ≤ 5 ms | ✓ 1.45 ms (dev), stack p95 unchanged (63.3 vs 63.5 ms) | D-049 |
| D-048: no override-caused stalls | ✓ none ≥ 5 s on dev; known issue: standstill flicker (26023 s1 and 4 held-out routes) | D-049 known issue |

## 2. B1 held-out failure breakdown (200 routes, seed 0; DS lost = 100 − DS)
| status | route-runs | DS lost | share of loss |
|---|---|---|---|
| Failed - TickRuntime (4 000-tick timeout) | 93 | 6 332 | 65 % |
| Failed - Agent got blocked | 40 | 2 920 | 30 % |
| Completed, with a collision | 8 | 320 | 3 % |
| Completed, other infractions (red light, lanes, …) | 6 | 163 | 2 % |
| Perfect (DS 100) | 53 | 0 | 0 % |
Top 5 by DS lost: 35330, 3475, 34391, 31736, 31654, each DS 0 / RC 0, "Agent got blocked" (tied with 14 more). **19 routes end at RC < 1 %** (blocked after ~60 s without leaving the start; also in B3, 19 of 19). B0 reaches RC 71 % on them (DS 35). Scenario types: ParkingExit 6 (starts boxed in between parked cars: the D-046 close-quarters deadlock), *TwoWays obstacles 11 (ConstructionObstacle 4, VehicleOpensDoor 3, Accident 3, ParkedObstacle 1: passing needs the oncoming lane), SignalizedJunctionLeftTurnEnterFlow 2. So 95 % of B1's held-out loss is not finishing (timeout or blocked), not infractions: a planner limit, not a perception or safety one.

## 3. Published baselines vs ours (all 220 routes)
Published rows: copied from Bench2Drive's [v0.0.4 update](https://github.com/Thinklab-SJTU/Bench2Drive/blob/55831bf43c8097404157753afb21990a192c7a6d/docs/v004_update.md) (`eval/baselines.json`, D-019); route file per the authors' statement, no per-route evidence published.
| Method | Driving Score | Success Rate (%) | Route file | Inputs at test time |
|---|---|---|---|---|
| LEAD | 95.59 | 87.28 | bench2drive_0.0.4_val.xml | sensor-based E2E policy (per method paper) |
| SimLingo | 86.55 | 70.45 | bench2drive_0.0.4_val.xml | sensor-based E2E policy |
| Drive-π0 | 69.71 | 45.91 | bench2drive_0.0.4_val.xml | sensor-based E2E policy |
| DriveTransformer | 60.20 | 35.91 | bench2drive_0.0.4_val.xml | sensor-based E2E policy |
| DriveAdapter | 54.96 | 30.45 | bench2drive_0.0.4_val.xml | sensor-based E2E policy |
| ThinkTwice | 52.84 | 27.73 | bench2drive_0.0.4_val.xml | sensor-based E2E policy |
| TCP | 51.44 | 26.36 | bench2drive_0.0.4_val.xml | sensor-based E2E policy |
| UniAD | 38.69 | 19.09 | bench2drive_0.0.4_val.xml | sensor-based E2E policy |
| VAD | 38.65 | 17.27 | bench2drive_0.0.4_val.xml | sensor-based E2E policy |
| AD-MLP | 35.39 | 0.00 | bench2drive_0.0.4_val.xml | ego state only |
| **Ours B0** (route following, PP + PID) | 48.27 | 15.00 | bench2drive_0.0.4_val.xml, seed 0 | **PRIVILEGED**: exact ego pose, dense route, speed limit |
| **Ours B1** (oracle BEV + lattice) | 52.63 | 27.73 | bench2drive_0.0.4_val.xml, seed 0 | **PRIVILEGED**: + ground-truth perception (oracle BEV) |
| **Ours B2** (B1 + MPC steering) | 47.59 | 20.45 | bench2drive_0.0.4_val.xml, seed 0 | **PRIVILEGED**: + ground-truth perception |
| **Ours B3** (B1 + TTC safety layer) | 52.08 | 25.91 | bench2drive_0.0.4_val.xml, seed 0 | **PRIVILEGED**: + ground-truth perception |
**Not directly comparable.** The published methods drive from their own sensors (cameras, some also LiDAR). Ours read ground truth from the simulator (perception, ego pose) and a dense route, so our rows are an upper bound for this stack's planning and control, not a perception result. B4 (learned BEV) is the first row that replaces ground-truth perception, and even it keeps privileged localisation (D-015). Our all-220 numbers mix dev20 (the tuning set) and the held-out 200; held-out alone: B0 47.37, B1 51.32, B2 46.78, B3 50.76 (D-050).
