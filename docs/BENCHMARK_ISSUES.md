# Known Bench2Drive issues (found while evaluating our stack)

**Policy:** official scoring is **unchanged** in every headline number. These issues apply to every agent
evaluated on Bench2Drive v0.0.4 (`bench2drive_0.0.4_val.xml`), ours and the published baselines alike. They are
listed so that results can be read correctly and failure analysis (Phase 4) doesn't blame the stack for them.
Bench2Drive is used unmodified apart from the py3.10 patch (D-006). Evidence files are in `docs/evidence/`.

| ID | Route(s) | Scenario | Effect on scoring | Found |
|---|---|---|---|---|
| KI-1 | 6673 (1 of 220) | OppositeVehicleRunningRedLight | hazard never triggers when the route turns right → free Emergency_Brake pass | Phase 1 |
| KI-2 | 24519 (1 of 2 routes of this type) | ParkingCrossingPedestrian | in some seeds the commanded pedestrian never moves → free pass | Phase 1 |
| KI-3 | 9 of 220 (dev: 10791) | VehicleTurningRoutePedestrian | collisions during the scenario are recorded **twice** → penalty 0.6² = 0.36 | Phase 1 |

Related, documented elsewhere: Bench2Drive's Comfort metric has unit errors, so we use our own (D-020);
Bench2DriveZoo's PID controller overrides baseline agents' steering, which our agent doesn't use (D-019).

---

## KI-1: OppositeVehicleRunningRedLight can't trigger on a right-turning route (6673)
**What happens:** the adversary (an emergency vehicle) waits in the **oncoming** entry lane, heading exactly opposite
to the ego's entry heading (179.9°). It starts only when the ego is within 12 m of the scenario's
`_collision_location`, or reaches it in < 2.2 s (`InTriggerDistanceToLocation` / `InTimeToArrivalToLocation`).
That location is the straight-line intersection of the ego's and the adversary's entry lanes
(`get_geometric_linear_intersection`). For near-antiparallel lanes that intersection lands **40 m past the junction
entry, in the adversary's own lane**: (3056.8, 5714.0), from an exact offline replica of the scenario code on
the Town12 map.
**Measured (b0_dev, all 3 seeds, CARLA recorder):** our ego turned right (yaw 99° → 9°), came no closer than
**27.2 m** to that point (trigger needs < 12 m), with minimum time to arrival **4.0 s** (needs < 2.2 s). The adversary
moved **0.0 m** in every seed, and the route completed with DS 100.
**Why it's a benchmark issue:** in right-hand traffic, a right turn never crosses an oncoming straight-going
vehicle, so this route tests no emergency braking for any agent. An agent going straight would be a different route.
**How we treat it:** scored as official. In ability analysis, a 6673 pass is reported as "hazard not engaged".
**Evidence:** `docs/evidence/phase1_emergency_brake_replays.json`; tools `scripts/diag/check_6673_trigger.py`,
`scripts/diag/eb_analyze.py`.

## KI-2: ParkingCrossingPedestrian's pedestrian sometimes doesn't move (24519)
**What happens:** an instrumented rerun (logging the scenario's trigger and `KeepVelocity` atomics in memory) shows
that in **every seed** the trigger fires at t = 7.1 s (ego 16.65 m from the crossing at 7.8 m/s, TTA ≈ 2.1 s) and
the walker is commanded to walk at 2.0 m/s across the lane. In **seeds 0 and 1 the walker never moves** (speed
0.0 for the whole 4 s `KeepVelocity`; seed 0 reproduced twice, identically). In seed 2 it walks out, and B0 hits it.
**Likely cause (not proven):** the scenario RNG (2000 + seed) picks the blocker vehicle and walker blueprint;
seeds 0–1 got a Mini Cooper blocker, seed 2 a Mercedes coupe. The walker probably can't move from its spawn
position next to the blocker. We stopped investigating here.
**Effect:** for seeds where it doesn't move, the route is a free pass. **Seed 0 is the official protocol**, so
published agents evaluated with the official seed likely also got this route without a crossing pedestrian.
**How we treat it:** scored as official. Reported per seed as "hazard not engaged" in ability analysis.
**Evidence:** `docs/evidence/phase1_emergency_brake_replays.json` (`route_24519_instrumented`); tool
`scripts/diag/inject_24519/sitecustomize.py`.

## KI-3: VehicleTurningRoutePedestrian double-counts collisions (9 of 220 routes)
**What happens:** the route's criteria tree contains the route-level `CollisionTest`
(`leaderboard/scenarios/route_scenario.py:424`), and the route adds each scenario's own criteria to the same
tree (lines 359–365). The statistics apply a penalty for every event of every criterion
(`leaderboard/utils/statistics_manager.py:385`). All scenarios that define their own `CollisionTest` return no
criteria in route mode (`if self.route_mode: return []`), **except `VehicleTurningRoutePedestrian`**
(`srunner/scenarios/object_crash_intersection.py`), which always returns `[CollisionTest(ego)]`. So any collision
while that scenario is active is registered by two criteria. `CollisionTest`'s own de-duplication (same actor
within 5 s, or within 5 m) only works *within* one instance.
**Measured (b0_dev, route 10791):** seeds 0 and 2: one collision recorded twice, with an identical actor id and
location to the millimetre → penalty 0.36 instead of 0.6 (DS 36 instead of 60). Seed 1: 2 collisions, 4 records.
**Reproduced in b0_dev_v2** (fresh processes, chunked): identical records in all three seeds (seed 0: 2 records /
1 unique; seed 1: 4 / 2; seed 2: 2 / 1). KI-1 and KI-2 also reproduce exactly (6673 DS 100 ×3; 24519 DS 100, 100, 50).
**Affected routes:** the 9 VehicleTurningRoutePedestrian routes of v0.0.4 (dev: 10791). No other scenario type
in the file adds a collision criterion in route mode.
**How we treat it:** scored as official (headline numbers unchanged). Our infraction-per-km tables count records as
the official tools do. Failure analysis may additionally report de-duplicated collision counts, clearly labelled.

## KI-4: Leaderboard parked cars report a wrong bounding box (`static.prop.mesh`)
**What:** Bench2Drive's route scenario spawns parked cars near the ego as `static.prop.mesh` with a parked-car mesh
at scale 0.9 (`leaderboard/scenarios/route_scenario.py:205–238`). For these actors, CARLA 0.9.15's
`bounding_box.extent` has the car's long axis on local **y** (1.83–2.28 m) and an x extent of 1.17–1.51 m, which is
0.3–0.6 m wider than any car's real half-width (0.80–0.97 m, measured on the same models spawned as drivable
vehicles). The slot yaw is aligned with the lane, so a consumer that reads (extent.x, extent.y) as
(half-length, half-width), as for `vehicle.*` actors, gets every parked car standing sideways about 1 m into the
driving lane.
**Impact here:** our oracle BEV drew them that way and the B1 lattice planner stalled behind them on route 10791 in
all 3 b1_dev seeds (RC ≈ 52–54 %); in one smoke run it swerved into the oncoming lane to get round them and was hit.
Scoring is unaffected (collisions use the physical mesh: B0 has 0 collisions with them in 60 dev route-runs).
**How we treat it:** fixed in our oracle (D-034, `bev/parked.py`): parked meshes are stationary vehicles with the
measured model dimensions. Official scoring unchanged.

## KI-5: Traffic cars stop at −15 to −25 m/s² in queues (beyond physical braking)
**What:** CARLA traffic cars (and HardBreakRoute's lead) in stop-and-go queues go from ~6 m/s to < 1 m/s in about
0.3 s, then pull away again. Measured from the oracle's get_velocity as the safety layer's 0.25 s speed slope (D-048):
in smoke 3, 134 episodes below −10 m/s², minimum −25.6 m/s² (22983); in b3_dev, 2.22 % of in-lane-lead ticks with an
estimate are below −10 m/s². Real cars brake at about −10 m/s² at most (tyre friction ≈ 1 g).
**Impact here:** none on B3 behaviour (the prediction stops at zero, where the lead really stops; no override in any
of the 134 episodes). **Realism claims:** following in dev20 queues is harder than in real traffic in this one respect,
so don't present the braking-lead numbers as real-world stopping behaviour. **B4 tracker:** a constant-acceleration
state must tolerate these near-instant stops (process noise / acceleration limits tuned on real values would lag them).

## KI-6: AI-controlled walkers are invisible to the LiDAR (CARLA 0.9.15)
**What:** walkers driven by `controller.ai.walker` get no ray-cast or semantic-LiDAR hits: 0 points in 12 of 12
probes, and rays at their position hit the sidewalk. They also report velocity 0 while walking. Walkers without an AI
controller (moved with `carla.WalkerControl`) get 49–62 points at ~10 m. Found while collecting Phase 4 data (D-051);
source B now steers its walkers itself.
**Check on the 220 evaluation routes (2026-11-29, read-only):** none contain one.
- B3 recorder logs, seed 0: 200 held-out routes (`results/b3_heldout`) + dev20 (`results/b3_dev/seed0`). No
  `controller.ai.walker` actor in any of the 220. The recorder does store non-physical actors (the hero's
  `sensor.other.collision` appears), so a spawned controller would have shown up. 22 routes contain walkers.
- Code: Bench2Drive's scenario walkers are moved by `WaypointFollower` with a plain `WalkerControl` (the "use the
  WalkerAIController" comment there is stale). The two atomics that do spawn `controller.ai.walker` (`WalkerFlow`,
  `AIWalkerBehavior`) are not used by any scenario in `srunner/scenarios/`, and the leaderboard never spawns one.
- Caveat: recordings only show scenarios that B3 triggered. The code check covers the untriggered ones.
**How we treat it:** B4 failure analysis keeps a label 'simulator: invisible walker' for any infraction involving an
AI-controlled walker, never 'perception miss'. On this benchmark it is expected to be empty. Any future route set or
traffic generator must be re-checked the same way.
