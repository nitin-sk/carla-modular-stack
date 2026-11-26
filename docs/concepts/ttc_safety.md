# TTC safety layer (Phase 3, D-048)

## Intuition
The planner is the driver who decides *where* to go. The safety layer is the driving instructor with a second brake
pedal. It never grabs the wheel; it only looks at the line the driver chose and asks "if we keep going like this, do
we touch anybody in the next 4 seconds?" If yes, it tries progressively harder braking until it finds the gentlest one
that avoids contact.

You already know the basic TTC: **time until collision if everyone keeps their current speed**. Our layer uses
exactly that idea, generalised in two ways:
1. **Not just the car ahead.** Classic TTC is gap ÷ closing speed to the lead car. We move *both* bodies through time
   (ours along the planned path, theirs along their predicted path) and take the first moment they overlap. That
   covers crossing traffic and cars merging from the side or behind, which have no single "gap".
2. **Several "what ifs".** We compute TTC for five speed profiles (plan, hold, yield −2, comfort −4,
   emergency −8 m/s²) and pick one.

## The math
Classic (1-D, lead car ahead):

    TTC = gap / (v_ego − v_lead)        if v_ego > v_lead, else ∞
    gap = distance between our front bumper and its rear bumper [m]

Generalised (what `planning/safety.py` computes), for profile k with speeds v_k(t):

    v_k(t)   = min( v_plan(t), cap_k(t) ),   cap = ∞, v0, v0−2t, v0−4t, v0−8t   (never faster than the planner)
    s_k(t)   = s0 + ∫ v_k dt                  ego position along the planner's path
    TTC_k    = min { t ∈ [0, 4 s] : clearance(ego body at s_k(t), object body at pred(t)) < margin }   (∞ if none)
    choice   = first k with TTC_k = ∞ (gentlest), else argmax_k TTC_k (latest contact; ties → gentler)

Bodies are 4 circles along the car's length (same as the lattice). Margins are smaller than the planner's (vehicle
0.2 m vs 0.4, pedestrian 0.5 vs 1.0), so the layer fires on predicted contact, not on discomfort.

### RSS (Responsibility-Sensitive Safety, Mobileye 2017) for comparison
RSS asks a different question: **"is the gap big enough that I can always stop, even if the car ahead slams on its
brakes right now?"** It assumes the worst case on purpose:

    d_min = v_r·ρ + ½·a_acc·ρ² + (v_r + ρ·a_acc)² / (2·a_brake,min) − v_f² / (2·a_brake,max)

- v_r, v_f: rear (us) and front car speeds [m/s]
- ρ: our response time [s]. During it we might still be accelerating at a_acc.
- a_brake,min: the braking *we* are sure to manage; a_brake,max: the hardest the car ahead could brake.

**Worked example** (both at 13.9 m/s = 50 km/h; ρ = 0.5 s, a_acc = 2, a_brake,min = 4, a_brake,max = 8 m/s²):

    v_r·ρ                      = 13.9 × 0.5            =  6.95 m   (distance before we react)
    ½·a_acc·ρ²                 = 0.5 × 2 × 0.25        =  0.25 m   (we were still speeding up)
    (13.9 + 1.0)² / (2 × 4)    = 222.0 / 8             = 27.75 m   (our braking distance from 14.9 m/s)
    − 13.9² / (2 × 8)          = −193.2 / 16           = −12.08 m  (the lead also needs room to stop)
    d_min                                              = 22.88 m   (computed; at 8.33 m/s: 10.96 m)

**What our layer does in the same situation** (`scripts/diag/braking_lead_1d.py`; ego plan = keep 13.9 m/s, lead
brakes at −8 m/s² from t = 0, ego applies the chosen profile **instantly**, **no PID lag, no planner**, so the
real thresholds differ; the B3 tick columns `lead_gap_m`/`lead_speed` are the real measurement). First, the layer
as built (constant-velocity prediction, `--no-ca`):

| bumper gap at t = 0 | first override | minimum gap |
|---|---|---|
| 30 m | yield at 0.85 s | 1.6 m |
| 22.9 m (= RSS d_min) | yield at 0.65 s | 1.5 m |
| 15 m | yield at 0.45 s | 1.5 m |
| 10 m | yield at 0.30 s | **collision** |
| 6 m | yield at 0.15 s | **collision** |

Crash onset (largest start gap that ends in contact): **14.5 m at 13.9 m/s, 6.0 m at 8.3 m/s.**

**After D-048 update (a)**, constant-acceleration prediction for vehicles that are clearly braking (speed slope over
0.25 s below −1 m/s², held at standstill):

| speed | crash onset before (a) | after (a) | first override after (a) |
|---|---|---|---|
| 13.9 m/s | 14.5 m | 3.0 m | 0.15 s, comfort (≥ 22.9 m gap) or emergency (≤ 15 m) |
| 8.3 m/s | 6.0 m | 2.0 m | 0.15 s, yield (≥ 22.9 m), comfort (10–15 m), emergency (6 m) |

0.15 s is three 20 Hz samples, the minimum the estimator needs. Below ~2–3 m even an instant emergency stop is too
late, because the 0.15 s of detection already eats the gap.

The difference: RSS is **worst-case and proactive**. It keeps a distance at which a hard brake ahead is survivable,
and it says nothing about crossing or merging traffic. Our layer is **most-likely-case and reactive**. It predicts
that everyone keeps their *current* velocity, so a lead that has just started braking still looks "nearly fine". Each
tick it picks the gentlest profile that clears that optimistic prediction (yield), and it escalates only as the lead
slows further. Above ~15 m that is enough; at 10 m it is not. In the full stack the lattice also keeps a following
distance and reacts, so this table is the safety layer's behaviour on its own, not the stack's.

## Diagram

    time →  0 s          1 s          2 s          3 s          4 s
    plan    E====>       E====>       E====>  X  contact at 2.1 s   (TTC_plan = 2.1)
    yield   E===>        E===>        E==> X     contact at 2.5 s
    comfort E==>         E=>          E·         no contact         ← chosen (gentlest with TTC = ∞)
    other   car merging from behind-left: .  .  .  ./ ./ ./ into our lane
    (36792 seed 0 geometry: 10 m/s, 10 m behind, 4.6 m left, 5° towards us; ego 6.9 m/s; measured TTCs)

## How it maps to our code
- `planning/safety.py`: `TTCSafetyLayer.check` (per tick); `_profiles` (v_k); `_ttc` (circle clearance over time, per
  profile); `choose_profile` (rule, pure function); `in_path_pedestrian`; `_relevant` (which objects: followers in our
  lane dropped, judged with the lattice's `lane_ref`); `_reason` (front / crossing / merge_side / oncoming /
  pedestrian / pedestrian_in_path); `_override` (rewrites `traj.v` with the lattice's 0.5 s preview convention).
- `planning/lattice.py`: `_predicted_poses` and `_prediction_cutoffs` (shared predictor); `_lane_ref` (physical
  lateral offsets, D-036).
- `agent/b2d_agent.py`: planner → safety → controller; per-tick columns `safety_active, safety_profile,
  safety_reason, safety_obj, ttc_planned, ttc_chosen, lat_safety_ms`.
- Tests: `tests/test_safety.py`.

## Common pitfalls (the ones we hit)
1. **Followers break CV-based TTC.** A faster car behind us in our lane, extrapolated at constant velocity, hits our
   bumper under *every* profile, so every profile "conflicts" and the layer chooses nonsense. Followers in our own
   lane are ignored (they must avoid us). Followers in *another* lane are kept, because one merging into us is the
   36792 collision (Nitin's change 1).
2. **Kerbside pedestrians.** A "pedestrian near our path → stop" rule stops for everyone waiting at a crossing. The
   rule only counts pedestrians on drivable cells or inside the car's own footprint (Nitin's change 2).
3. **Constant velocity underestimates a braking lead** (table above): the gentlest-conflict-free rule then picks
   too gentle a profile, tick after tick. Fixed by (a): predict braking vehicles with constant acceleration, but only
   when they are clearly braking (< −1 m/s²), so steady or accelerating leads are predicted exactly as before
   (tested). Not by an RSS floor, which would fire whenever we follow closer than 22.9 m at 50 km/h.
   **Then (a) caused its own false alarms** (smoke 2): crossing-flow cars whose speed dips −3.4 m/s² for 0.25 s and
   recovers looked like braking. Fix (a, ii): CA only for the in-lane lead, threshold −3.5 m/s². Trade-off: a gentle
   brake and a dip look the same for the first 0.25 s, so a lead braking at −3 m/s² is CV again (crash onset 15.0 m
   at 13.9 m/s, as before (a)); requiring persistence instead would cost 3 m of onset at −8 m/s².
5. **A slow-down-only layer cannot prevent a rear-end.** 36792 (smoke 1): it yielded to four merging cars, then a
   fifth merged in *behind* us and hit us. Once within 1.75 m laterally it counts as a follower and is ignored. Even
   when it was flagged, braking only made contact earlier.
4. **The layer can only slow down.** Every profile is min(plan, profile). So it cannot soften the planner's own
   emergency stop (26023 seed 2: emergency-braked mid-lane-change in front of a closing car). That case stays
   uncovered.

## Explain it in 60 seconds
"Between my planner and controller sits a safety layer that never steers; it only brakes. Each tick it takes the
planned path and five speed profiles, from 'as planned' to an 8 m/s² emergency stop, and moves the car along the
path under each one against everyone's predicted motion for 4 seconds. The first moment of contact is a generalised
time-to-collision that also works for crossing and merging traffic, not just the car ahead. It picks the gentlest
profile with no contact, or, if contact is unavoidable, the one that delays it most. I built it after finding that
three of my five collisions came from behind or the side, which a forward TTC can't see. Compared with RSS, it's
predictive rather than worst-case: a lead car that brakes hard from a short gap is exactly where RSS is stronger."
