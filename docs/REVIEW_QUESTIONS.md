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
