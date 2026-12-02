# Review questions

Questions per phase, grounded in what actually happened (real numbers, bugs and decisions).
Model answers are collapsed. Try answering out loud first. These get used in the
end-of-project review session (Phase 6).

---

## Phase 0: System audit and environment

### Q0.1 Simulated time vs wall-clock time
On Town03, seed 0, a 1,610.5 m drive took **337.3 s of simulated time** but only **26.1 s of
wall-clock time** with 0 NPCs, and **52.3 s** with 40 NPCs. Why can simulated and wall time
differ? Why did adding NPCs double the wall time but leave simulated time unchanged?

<details><summary>Model answer</summary>

- In **synchronous mode** with `fixed_delta_seconds = 0.05`, every `world.tick()` advances the
  simulation by exactly 50 ms, however long the tick takes to compute. 337.3 s ÷ 0.05 =
  **6,746 ticks**.
- **Simulated time** depends on the car's *behaviour*: how many ticks it needs to finish the route
  (average speed 1,610.5 / 337.3 ≈ 4.8 m/s, with junction slow-downs from a 30 km/h target).
- **Wall time** depends on *compute per tick*. With no rendering-heavy sensors the server ran about
  **13×** faster than real time (6,746 ticks in 26 s ≈ 260 ticks/s).
- 40 NPCs make each tick more expensive (vehicle physics and Traffic Manager decisions for 40
  cars), so it dropped to about **6.5×**. The ego's behaviour was the same (BasicAgent never had to
  stop for traffic on this route), so the tick count and the simulated time stayed the same.
- Caveat: if traffic had *made the ego wait*, simulated time would also rise. That's a behaviour
  change, not a compute change.
- Related measurement from Phase 1: Bench2Drive's DummyAgent (three 800×600 cameras + LiDAR + radar)
  ran at only **1.11×**, because sensor rendering dominates tick cost.
</details>

### Q0.2 CARLA's coordinate frame
A car is at CARLA position (10, 3) relative to the ego (ego at the origin, yaw 0). Is it on the
left or the right? What are its coordinates in a ROS (REP-103) frame, and what else has to flip?

<details><summary>Model answer</summary>

- CARLA (Unreal) is **left-handed**: x forward, **y right**, z up. So (10, 3) is 10 m ahead,
  **3 m to the right**.
- ROS REP-103 is right-handed: x forward, **y left**, z up, so the car is at **(10, −3)**.
- Conversion: y → −y **and yaw → −yaw** (and the steering sign: CARLA's positive steer = right).
- The classic bug is flipping y but not yaw: everything looks fine on straight roads and breaks
  in turns. That's why `tests/test_pure_pursuit.py` has a test with the car at yaw = 90°,
  where −x is on its *right*.
</details>

### Q0.3 Is "0 collisions" evidence of safety?
With CARLA's BasicAgent (which brakes for lead vehicles and red lights) we measured **0 vehicle
collisions** on 3 Town03 routes with 40 NPCs. With those checks disabled (`--blind`) we measured
**9 over 2,863.6 m (≈ 3.1/km)**. What does this suggest for B0 vs B3, and why shouldn't you trust
these numbers much?

<details><summary>Model answer</summary>

- **Suggests:** even a crude "brake if something's ahead" rule eliminates most collisions in plain
  traffic, so B3's safety layer should cut collisions sharply versus B0. But Driving Score =
  route completion × penalty, so a timid car that stops and gets **blocked** loses RC. The net
  DS effect has to be measured, not assumed.
- **Why it's weak evidence:**
  - Tiny sample: 3 routes × 1 seed. Collisions are rare, lumpy events. Seed 2 alone had 4.
  - "0 of 3" bounds almost nothing: the exact 95 % upper bound on a per-route rate with 0 events
    in n trials is 1 − 0.05^(1/n) = **63 %** for n = 3. (The "rule of three", 3/n, is a
    large-n approximation and gives a meaningless 100 % here.)
  - No hard scenarios: plain TM traffic, which is designed to avoid the ego, vs Bench2Drive's
    cut-ins, pedestrians and blocked lanes.
  - Different code: BasicAgent isn't our B0 or B3; it only indicates a direction.
  - Definition matters: on seed 2, three of the four "collisions" were the *same* Audi TT,
    re-hit after gaps of several seconds. One crash or three? From Phase 1 we use Bench2Drive's
    infraction rules.
- **Fix (already in the plan):** many routes, multiple seeds, mean ± spread, per-km rates.
</details>

### Q0.4 Debugging "it works, but on the wrong GPU"
CARLA launched, the client connected and the map loaded fine. How did we find out it wasn't
rendering on the RTX, what was the root cause, and how did we *prove* the fix?

<details><summary>Model answer</summary>

- **Symptom:** nothing failed. But `nvidia-smi` showed **14 MiB used, 0 % utilisation** while
  CARLA ran. A UE4 game on the dGPU should use gigabytes.
- **Evidence:** `/proc/<pid>/maps` showed the process had loaded *every* Vulkan driver (Intel,
  lvp/llvmpipe, nouveau, NVIDIA). That's the Vulkan loader enumerating all installed ICDs. Later
  `vulkaninfo --summary` showed the **order: device 0 = Intel iGPU**, 1 = RTX, 2 = llvmpipe.
  UE4 took device 0.
- **Fix:** `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json`, so the loader sees only the
  NVIDIA driver. It's process-local, with no sudo and no system change (D-002).
- **Proof:** **5,655 MiB** on the RTX at **99 %** utilisation right after the fix; a **13.6-minute
  soak** (13 drives, 0 failures, peak **9,001 MiB**, 64 °C); `check_setup.sh` now asserts that with
  the ICD pinned, Vulkan sees exactly one device, the RTX.
- **Lesson:** "it runs" is not "it runs correctly". Check a resource metric that *should* move.
  The 9 GB peak also set the project's VRAM budget (about 3 GB left for anything else).
</details>

### Q0.5 The metric bug
The first `--blind` run reported **91 vehicle collisions** on one route; after a fix it reported **3**.
What was wrong, how was it fixed, and how do we stop that class of bug from coming back?

<details><summary>Model answer</summary>

- CARLA's collision sensor fires **once per physics frame of contact**, not once per crash. The ego
  shoved one BMW for **64.8 s** (≈ 1,300 frames).
- The first de-duplication merged callbacks within 1 s, but measured the window from the **first**
  frame of an event. During a continuous shove, every second started a "new" collision, so one
  shove became about 60 collisions.
- **Fix (D-004):** group by **actor id**, and start a new event only after contact with that actor
  has been **broken for more than 1 s, measured from the last contact frame**. Contact duration
  is kept as a separate field, because a 65 s shove and a 0.2 s graze are different failures.
- **Prevention:** a unit test for the *definition* ("a continuous 60 s push = 1 event of 60 s"),
  plus a plausibility check of counts against durations. Any metric you compute yourself needs a
  test of what it means, not just that it runs.
</details>

---

## Phase 1: Bench2Drive agent + B0

### Q1.1 Why does a car that sees nothing score 55?
B0 follows the route with exact pose and a speed profile, and never reacts to other actors or lights.
On the 20 dev routes it scored **DS 54.90 ± 1.75** (3 seeds), with **RC 90.4 %** but **SR 23.3 %**
and 11.7 infractions/km. Route 25134 completed 100 % of its route in all three seeds yet averaged DS 21.6.
Explain how the Driving Score is computed, and why DS and SR tell such different stories here.

<details><summary>Model answer</summary>

- Per route, **DS = RC × P**, where RC is route completion (%) and P is the product of penalty
  coefficients, one factor per infraction: vehicle collision 0.60, pedestrian 0.50, layout 0.65,
  red light 0.70, and so on. The run's DS is the mean over routes, with missing routes counted as 0.
- A route that finishes with one car hit and one red light run scores 100 × 0.6 × 0.7 = **42**.
  25134 (T-junction, Town10HD) had 9 vehicle collisions over 3 seeds, i.e. ×0.6 three times per
  seed (≈ 21.6).
- **SR** only counts routes that finish with *no* penalised infraction, so it measures driving
  *correctly*, not just *arriving*. B0 completed 15/20 routes per seed but most with collisions → SR 23 %.
- The lesson: DS heavily rewards completion. A blind follower that keeps moving collects most of RC.
  *Comfortably Stuck* found the same: a constant-velocity route follower scored 48.6 on Dev10.
  So B1–B5 gains must be judged against ~55, not against 0, and SR/infractions per km matter as much as DS.
- Also: these are **privileged, dev-only** numbers (exact pose, dense route, speed limit). They are
  not comparable to published baselines.
</details>

### Q1.2 "53 % Emergency_Brake" for a car that never brakes for anything
B0's Emergency_Brake ability was **53.3 %** (3/5, 3/5, 2/5 routes passed). Yet B0 has no perception.
What actually happened on the passed routes, and what does this teach you about ability scores?

<details><summary>Model answer</summary>

- An ability score is just the **success rate on routes whose scenario is tagged** with that ability.
  It says nothing about whether the hazard ever interacted with the car.
- Recorder replays of every Emergency_Brake route-run showed:
  - **6673 OppositeVehicleRunningRedLight (pass ×3):** the red-light runner waits in the *oncoming* lane
    and our route turns right. The scenario computes its collision point as a straight-line intersection
    of two near-antiparallel lanes, landing 40 m past the junction entry, in the adversary's own lane.
    Our car never came closer than 27.2 m (trigger needs < 12 m) or below TTA 4.0 s (needs < 2.2 s), so the
    adversary never moved. No hazard, free pass.
  - **23469 ControlLoss (pass ×3):** no other actor. The scenario injects steering/throttle noise
    (3 bursts of ~0.6 s). Pure pursuit recovered. A real control test, but not a braking test.
  - **24519 ParkingCrossingPedestrian:** an instrumented rerun showed the trigger fires at t = 7.1 s in *every*
    seed (TTA ≈ 2.1 s) and the walker is commanded to 2 m/s. In seeds 0 and 1 it never moves (speed 0.0, reproduced
    twice for seed 0), and our car passed 3.55 m from it at 7.8 m/s → pass. In seed 2 (different blocker vehicle
    and walker blueprint from the scenario RNG) it walks out, and we hit it → fail.
  - **10791** (hit a background car in the junction) and **22983** (rear-ended the hard-braking lead car)
    failed in every seed.
- So **0 of 8 passes involved braking**. Before trusting any ability number, check in the replay
  whether the hazard actually engaged. This is a concrete argument for the failure-analysis tooling in Phase 4.
</details>

### Q1.3 What does "seed" mean in a Bench2Drive run?
Bench2Drive's scripts pass `--traffic-manager-seed`. We additionally set the scenario RNG to
2000 + k, and call seed 0 "the official protocol". Why both, and why does seed 0 matter?

<details><summary>Model answer</summary>

- `--traffic-manager-seed` only seeds CARLA's **Traffic Manager** (background vehicle behaviour).
- Scenario-level randomness (which vehicle/walker blueprints spawn, some timings) comes from
  `CarlaDataProvider._random_seed`, which the evaluator **resets to 2000 at every route**. So with only the
  TM seed varied, scenarios are identical across "seeds" and you under-estimate variance.
- Seed k → TM seed k and scenario RNG 2000 + k. **Seed 0 reproduces the official setting exactly**
  (TM 0, RNG 2000), so it's the only seed whose numbers are comparable to how baselines were run;
  seeds 1–2 measure robustness.
- Evidence the scenario RNG matters: route 24519 used a Mini Cooper blocker in seeds 0–1 but a Mercedes
  coupe in seed 2, and the outcome flipped from pass to pedestrian collision.
</details>

### Q1.4 A simulator crash that scored differently in two seeds
Route 24906 crashed CARLA (segfault in `load_world`) in seed 0 and in seed 2 of b0_dev. Seed 0 lost ≈ 1 DS
to it; seed 2 lost nothing. Why? How did we find out what triggers the crash, and what did we change?

<details><summary>Model answer</summary>

- **Why the scores differed:** in seed 0 the client timed out and the evaluator *recorded*
  `Failed - Simulation crashed` → 0 by the official rule. In seed 2 the evaluator process itself died
  before recording, so our resume re-ran the route on a fresh CARLA, where it ran normally (DS 20.91). The same
  fault was scored by *where it was noticed*, not by the agent.
- **Diagnosis, ruling out one cause at a time:** journal: no OOM killer, no NVIDIA Xid. VRAM logged at 1 Hz in a
  rerun that crashed again: 6.4 GB of 12 at the moment of the crash, so not GPU memory. Fresh CARLA Town04→Town03:
  0/8 crashes, so not the map pair. Bare `load_world` replays of the 20-town sequence: 0 crashes in 76 loads
  (though VRAM drifted 8.3 → 10.4 GB). The real evaluator sequence: 3 crashes in 4 runs, always as the 20th route
  in one process; 0 crashes on fresh processes. So it's state built up from running routes in one server.
- **Changes (D-021, D-022):** at most 10 routes per CARLA process (measured restart cost 33.7 s), one retry of
  `Simulation crashed` routes on a fresh CARLA with both attempts kept and the retry count reported, never
  retrying agent crashes, and `--timeout` 600 → 180 s (it only detects hangs; the slowest whole route was 95 s).
- **Process lesson:** Bench2Drive's own resume rewinds to the first failed record and overwrites it, so
  "just resume" would silently drop first attempts and re-run agent crashes. Read the evaluator before trusting it.
</details>

### Q1.5 Does the car actually receive your controls?
A paper on Bench2Drive (arXiv 2610.21741) reports that baseline agents' steering is partly overridden
by a PID controller. How did we verify that our B0 numbers reflect *our* controller, and what did
the check find?

<details><summary>Model answer</summary>

- **Static check:** the override is in Bench2DriveZoo's `team_code/pid_controller.py` (used by UniAD/VAD
  agents), not in the evaluator. Our agent imports nothing from `team_code`, and `run_step` returns
  `carla.VehicleControl` from our own pure pursuit + PID. The evaluator applies it unchanged
  (`ego.apply_control`, scenario_manager line 199).
- **Runtime check:** compared the CARLA recorder's per-frame ego controls with our tick logs for all
  20 routes (seed 1). After aligning a fixed **11-frame** recorder lead-in, **19/20 routes matched
  exactly on every frame** (26,447 frames, max difference 0.0).
- The exception, **ControlLoss route 23469**: 34 of 370 frames differed (steer ≤ 0.10, throttle ≤ 0.053,
  brake never) in 3 bursts of 11–12 frames. That's the scenario's own noise injection, which runs *after*
  the agent's control each tick. Intended, and the same for every agent.
- Why it matters: comparing a stack whose steering is silently overridden to one whose isn't would
  not be like-with-like.
</details>

## Phase 2: Oracle BEV + lattice planner + MPC

### Q2.1 A better controller, a worse score
B2 swapped pure pursuit for an MPC (lateral only). Tracking error p95 halved (0.061 → 0.032 m) and lateral
jerk halved, yet Driving Score fell from 64.6 to 57.1. How can both be true, and what does it tell you about
evaluating a component inside a closed loop?

<details><summary>Model answer</summary>

- The MPC tracks **the trajectory it is given** better. DS measures whether the whole system gets through the
  route. 73 % of the loss came from two routes (23469, 26370) that timed out on all 3 seeds: the car stopped
  close behind a stopped vehicle, every lattice candidate failed the collision check, and the emergency
  fallback held until the 4 000-tick limit.
- On 26370 the MPC car drifted to +0.36 m off the route centre (B1: +0.07 m) while matching its own plan to
  ~0.01 m. That offset changed which overtake candidates were collision-free. Hypothesis (untested): the
  planner replans from the measured offset, and a tight tracker never pulls the car back toward the centre at low speed.
- Lesson: a component metric (tracking error) can improve while the system metric gets worse, because the
  modules interact. Report both, and read the failing route-runs before trusting an aggregate.
  (D-046.)
</details>

### Q2.2 Three bugs in one controller swap
Before B2 could be judged, it was 1.3–2× slower than B1 on the same routes. Name the three causes found
(D-043, D-044, D-045) and the ablation that isolated the last one.

<details><summary>Model answer</summary>

- **D-043:** the MPC marched its speed reference along the path from the rear axle. At 0.3 m/s it never got
  past the car's own bonnet within the 2 s horizon, so it saw a flat profile and crawled at ~0.9 m/s. Fix:
  index the reference by **time** from the plan.
- **D-044:** the speed PID tracked the MPC's own planned speed. The acceleration-rate cost made that lag, so
  from standstill the throttle stayed below CARLA's breakaway. Fix: the PID tracks the plan 0.5 s ahead,
  the same target as B1. This also made B2 a lateral-only change.
- **D-045:** one line zeroed the target whenever the plan's speed at 0.2 s was ≤ 0.05, even if it then
  accelerated. That's 155 standstill ticks in smoke 3. **Ablation:** running `mpc_only` (no stop fix) on the
  same 8 routes was also slow, which ruled out the stop fix. The logs showed the same pace as B1 on most of
  each route, which ruled out steering. What remained was the gate.
- A unit test reproduces each bug and failed before its fix.
</details>

### Q2.3 Where do you stop at a red light?
B1 v3 still got red-light infractions although the car stopped "at the light". Why, and how was it fixed?

<details><summary>Model answer</summary>

- The evaluator's `RunningRedLightTest` uses its own stop line, built from the light's trigger-volume
  waypoints advanced to the junction. On 11658 that line is **3 m beyond** `tl.get_stop_waypoints()`. The
  infraction fires when the car's tail segment crosses that line while the light is red. So *where* you
  wait, and any creep while waiting, matters (D-038).
- Measured: B1 v4 rested +0.9 m past its own stop point on 11658. That's PID creep: 1 632 ticks where the
  planner said stop but the PID still throttled. The B2 stop fix (no throttle when the target is ~0, minimum
  brake 0.2) gives 0 creep ticks and 9 stops with max overshoot 0.00 m.
- Measurement pitfall: my own overshoot metric first reported +3.9 m on 34183. That was a light the car had
  already passed on green. No infraction; the definition was fixed with a test.
</details>

### Q2.4 The 50 ms budget
The acceptance criterion says planner + MPC must fit in the 50 ms tick. Stack p95 is 60–65 ms. Did the
phase fail, and why is it acceptable to proceed?

<details><summary>Model answer</summary>

- Measured (dev20 × 3 seeds): BEV p50/p95 ≈ 10/17 ms; planner ≈ 19–23/43–49 ms; MPC 2.5/3.4 ms (pure pursuit
  0.1 ms); stack p95 63.5 (B1), 64.8 (`mpc_only`), 60.2 ms (`b2`). 12–20 % of ticks exceed 50 ms. So the
  criterion is **not met**. The MPC isn't the problem; the lattice's collision checks are, worst when every
  candidate collides (stalls).
- Why proceed: CARLA runs synchronously, so a slow tick doesn't change what the simulator sees. D-031 tested
  this directly: B0 with an added 65 ms per tick changed 0 of 60 route-runs. The deviation is documented, not hidden.
- What would fix it on a real car: lazy/batched checks are already in (D-033). Next steps are a C++
  collision checker (Section 7) or fewer candidates in stalls.
</details>

### Q2.5 Tuning set vs held-out
All B1/B2 numbers so far come from the 20 dev routes that were also used to fix bugs. Why does that matter,
and what is the plan?

<details><summary>Model answer</summary>

- Every fix (D-036…D-040, D-043…D-045) was chosen by looking at dev routes. The dev scores are therefore
  optimistic **tuning-set** numbers, like training accuracy (D-039).
- A single route can swing DS by ~35 points (25134: 1 m difference in where the car stopped). With 20 routes,
  2–3 routes can dominate a comparison (D-046: two routes = 73 % of B1 → B2).
- Plan: after B3 is frozen, run B0–B3 on the 200 held-out routes of `bench2drive_0.0.4_val.xml` and report
  those as the headline. Compare with published baselines only on the same route file with the PRIVILEGED label (D-015/D-016).
</details>

## Phase 3: Tracking + TTC safety layer → B3

### Q3.1 Why isn't a forward TTC enough?
Three of B1 v4's five dev collisions came from behind or the side (36792: a car merging from behind-left; 26023: a rear car during a lane change). What does the classic TTC = gap / closing speed miss, and how did our layer generalise it? Which of those collisions can a slow-down-only layer still not prevent, and why?

<details><summary>Model answer</summary>

- Classic TTC is 1-D: one lead car, one gap, current speeds. Crossing or merging traffic has no single "gap" in our lane.
- Ours moves both bodies through time: the ego along the planned path under 5 speed profiles (plan, hold, −2, −4, −8 m/s²), others along their predicted paths, and takes the first circle overlap. Picks the gentlest conflict-free profile, else the latest conflict.
- It can only brake. A car that merges in *behind* us and closes (36792, a fifth merging car at 10 m/s vs our 8.4) is a rear-end: braking makes contact earlier. Followers in our own lane are also ignored by design (Nitin's rule; CV prediction would make every profile conflict). 36792 stayed at 3 of 3 seeds.
</details>

### Q3.2 The braking lead and the threshold trade-off
With constant-velocity prediction, a lead braking at −8 m/s² from 13.9 m/s caused a crash for start gaps up to 14.5 m in the 1-D test; constant-acceleration prediction cut that to 3.0 m. Why did CV fail, why did the fix then create false alarms, and why did we end with a −3.5 m/s² threshold rather than persistence? What did that cost?

<details><summary>Model answer</summary>

- CV makes a braking lead look "nearly fine": each tick the gentlest conflict-free profile is too gentle, and it escalates too late.
- CA for any braking vehicle (threshold −1) misread short speed dips of crossing/adjacent cars (−3.4 m/s² for 0.25 s, the same on three cars: a scenario-controller pattern) as braking: override events 6 → 35 on 8 routes.
- Fix (ii): CA only for the in-lane lead. The lead can dip too, so the dip-replay test still failed. Persistence needed 6 ticks (0.3 s) and worsened the crash onset to 6.0 / 4.0 m (> 1 m rule); threshold −3.5 passed with onset unchanged (3.0 / 2.0 m).
- Cost: a lead braking at −3 m/s² is CV again (onset 15.0 m at 13.9 m/s), and −3.5 has zero margin to the replayed dip. Accepted: gentle braking is left to the planner's following, the layer covers hard braking.
</details>

### Q3.3 247 overrides on one route
On 26023 seed 1 the layer logged 247 one-tick override events while the car stood still. What caused them, and why does it matter for how we report override rates?

<details><summary>Model answer</summary>

- Every profile conflicted with an adjacent car at 1.1–1.8 s. At ~0 m/s all profiles are nearly identical, so `choose_profile` often returned 0 (the plan had the latest conflict), and the `k == 0` branch reset the hold, defeating the 10-tick hysteresis. Active and inactive ticks alternated; v_target toggled 0.6 ↔ 0.
- A rising-edge counter turns one episode into hundreds of events: dev 277 raw (53.7 / km) vs 74 merged < 0.5 s (14.3 / km); held-out 734 raw vs 311 merged, 518 raw on four routes.
- Report both counts and say how events are defined. Fixed later only with its own D-entry (B3 is frozen).
</details>

### Q3.4 What does the held-out B3 − B1 result say?
Held-out, single seed: B3 − B1 mean paired ΔDS = −0.56, 95 % bootstrap CI [−1.70, +0.34], with 180 of 200 routes identical; collisions/km 0.90 → 0.75. What can you claim, what can't you, and what does the CI not include?

<details><summary>Model answer</summary>

- Claim: the safety layer doesn't change DS measurably on held-out, and it removes a couple of collisions (11 → 9). Most routes never trigger a decisive override.
- Can't claim it improves DS, or that it makes the stack safe: collisions remain, and rear-ends are outside what it can do.
- The CI resamples routes, so it captures route-to-route variation only, not seed noise (a single seed). On dev20, 3 seeds gave std 4.0 for B3 vs 1.56 for B1, so seed noise is not small.
</details>

### Q3.5 Where does B1 lose its held-out Driving Score?
B1 loses 65 % of its held-out DS to TickRuntime timeouts and 30 % to "Agent got blocked"; only 5 % to completed routes with infractions. 19 routes end at RC < 1 %, mostly ParkingExit and *TwoWays obstacles, where B0 reaches 71 % RC. What does that tell you about the next bottleneck, and why does it matter for B4?

<details><summary>Model answer</summary>

- The planner, not perception or safety, limits the score: it can't leave a boxed-in parking spot (the D-046 close-quarters deadlock) or borrow the oncoming lane to pass an obstacle, so it waits until a timeout. B0 just drives through (and collides: 13.3 / km).
- For B4, the perception gap is measured against B3, which already loses most DS to not finishing. A learned BEV mostly changes infractions and blocking on routes that B3 finishes, so the comparison should look at per-route ΔDS and the failure-cause breakdown, not only the mean.
</details>

## Phase 4: Learned BEV → B4

**Q1.** Held-out ΔDS B4 − B3 was +1.0 [−1.7, +3.9], yet collisions per km went from 0.75 to 2.31. How can both be true, and what would you report?
<details><summary>Model answer</summary>

DS = route completion × product of infraction penalties, so a stall that hits the tick cap and a collision can cost about the same. B3 stalls in front of construction props (no collision, RC ≈ 30); B4 drives a bit further, hits one prop, and takes the 0.65 penalty. On those 22 routes B4 actually *loses* (−6.3 [−10.6, −1.4]); elsewhere it gains slightly (+1.9, CI includes 0). Report DS with its CI **and** collisions per km, with and without props (1.11 vs 2.31), and the per-pocket breakdown, never DS alone.
</details>

**Q2.** Smoke 1 with a constant-acceleration tracker scored DS 49.6 with 248 overrides. What was wrong, how did you find it, and what did the fix cost?
<details><summary>Model answer</summary>

Blob-centre jitter of a few tenths of a metre became velocity and acceleration: 28 % of parked cars were reported as moving, and 17 % of lead ticks showed phantom hard braking, so the safety layer kept firing. A 2 Hz replay hid it (the 3-hit gate is 1.5 s there); a 20 Hz replay of dumped grids exposed it. The fix: a CV model, σ_z 0.5, chosen by a pre-fixed rule (1.9 % / 0.5 %). The cost: real braking leads are now mostly reported late, which is part of why side and merge cases got worse (D-054).
</details>

**Q3.** Why did the merge_side override fire so much less in B4 (active ticks 8,063 → 1,060), and why is "less flicker" the wrong explanation?
<details><summary>Model answer</summary>

Flicker would cut raw on/off events but keep the episode count and active time roughly the same. Here merged episodes fell 46 % and active time 87 %, and 10 routes lost merge_side entirely. The side cars were in the BEV (vehicle IoU 0.6–0.9 in the 2 s before each impact), but merge_side needs the car's velocity and predicted lane path. With zero-initialised velocity, a 3-hit gate and a smooth CV filter, a car cutting in looks slower or later than it is. So: seen but not predicted. The likely mechanism is that B4 crept into the merge zone where B3 held earlier, and the side car moved into a slow or stopped ego (7 of 11 impacts at ≤ 0.5 m/s). Inferred; whole-grid IoU can't prove one particular car was present).
</details>

**Q4.** Research question 3: is offline IoU related to the closed-loop drop? What did we measure, and why is the answer what it is?
<details><summary>Model answer</summary>

With one model, the test is per route: online vehicle IoU vs ΔDS gave Spearman 0.11 (p 0.12), −0.07 excluding construction; pedestrians 0.14. So: no detectable per-route relationship (one seed, noisy ΔDS). Not proof that IoU is irrelevant; one model and one seed can't show a weak link. IoU is a cell average dominated by large, easy, nearby cars. The failures came from a class that was never trained (props: a few cells of the vehicle channel) and from velocity/prediction errors, which IoU doesn't measure at all. Closed-loop evaluation is needed because the planner cares about specific objects at specific moments, not average pixel overlap.
</details>

**Q5.** The dev subset gave ΔDS −7.5 [−12.8, −2.6], held-out +1.0. Why might the dev subset be biased, and in which direction?
<details><summary>Model answer</summary>

The 20 dev routes were used to tune B1–B3 (cost weights, safety thresholds), so B3 is fitted to them: its score there is optimistic, which makes any change look worse. They're also only 20 routes with 3 Town13 routes, so the CIs are wide. Held-out routes were never used for tuning; that's the number to report, with dev as a sanity check.
</details>

## Phase 5: TensorRT → B5

**Q1.** The first FP16 engine dropped pedestrian IoU from 0.34 to 0.15, though activations never exceeded about 4,400. What was wrong, how did we prove TensorRT itself wasn't at fault, and what's the fix?
<details><summary>Model answer</summary>

A BatchNorm layer (`dec.0.1`) stored running variances up to 1.93e5, above FP16's maximum of 65,504. Cast to half, 235 became inf, so the BN scale γ/√(σ²+ε) became 0 and those channels died. Proof: running the same model in plain PyTorch FP16 reproduced TensorRT's numbers exactly, so the engine was faithful and the precision was the problem. Fix: fold Conv+BN in FP32 (the folded scale is ≈ 0.002, fine in FP16), then cast. B4 never saw this because bf16 has FP32's exponent range and autocast keeps BN in FP32. A regression test covers it.
</details>

**Q2.** State the "B5 ≈ B4" rule. Why was it fixed before running, and why did dev come out "inconclusive" while held-out said "≈"?
<details><summary>Model answer</summary>

Paired ΔDS per route, bootstrap 95 % CI; inside [−3, +3] means equivalent, excluding 0 means different, otherwise inconclusive. Fixing it in advance stops you choosing the test that gives the answer you want after seeing the data. Held-out: +0.11 [−1.63, +1.84], inside ±3. Dev: +2.97 [−0.24, +7.12]: only 20 routes, so the CI is ~7 points wide and can't fit inside ±3 unless the mean is near 0. Note "not different" ≠ "equivalent": equivalence needs a narrow CI, not just one that includes 0.
</details>

**Q3.** The engines give 0.0008 % different cells, yet 77 of 200 held-out routes changed DS. Why?
<details><summary>Model answer</summary>

Closed-loop driving is chaotic: one flipped cell or a slightly different tick time can change one plan, the car ends up a few cm elsewhere, and from then on every sensor frame differs. Results scatter both ways (40 better, 37 worse), which is what noise looks like; a systematic regression would skew one way. That's why we compare with a paired CI over many routes rather than per-route equality, and why B4's own seed-to-seed spread (54.3–58.5 dev DS) is the yardstick.
</details>

**Q4.** The U-Net got 2.6× faster next to CARLA (p50 1.92 → 0.73 ms), but the whole tick only went 31.9 → 30.9 ms. Why, and what would you optimise next?
<details><summary>Model answer</summary>

Amdahl's law: the networks were ~2–3 ms of a ~31 ms tick. The BEV step is dominated by the map rasteriser (~9 ms, CPU), plus light-image JPEG decode and preprocessing, pillars and the tracker. The p95 hardly moved because the tail is CPU-side and GPU contention with CARLA's renderer (U-Net p95 3.2 ms next to CARLA vs 0.26 ms alone). Next: cache or vectorise the map rasteriser (e.g. pre-render map tiles and crop/rotate per tick), measured with the same tick logs.
</details>

**Q5.** The light network was 4× faster in the micro-benchmark, but `lat_light_ms` only went 2.92 → 2.86 ms (dev p50). Explain.
<details><summary>Model answer</summary>

The metric times the whole light step, not the network. 85 % of ticks have no light within range, so they only do the route projection and light lookup (≈ 1.3 ms dev); that's where the p50 lands, and TensorRT can't touch it. On the 15 % of light ticks (~11 ms), preprocessing dominates: three JPEG round trips (kept so live images match the training cache) plus two image→tensor conversions, ≈ 5.3 ms offline; the network is 1.07 → 0.27 ms. Saving 0.8 ms on 15 % of ticks ≈ 0.12 ms on average, matching what we measured. The plumbing test's 0.21 ms was a route with no lights. Lesson: know exactly what a timer brackets before reading it.
</details>
