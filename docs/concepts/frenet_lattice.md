# Frenet lattice planning

## Intuition
Instead of inventing one clever trajectory, generate a **fan of simple candidates** ("keep lane at 100 %, 70 %,
40 % speed", "drift 0.5 m left", "change lane right in 3.5 s", "stop at the red line in 4 s"…), throw away the
ones that are impossible or unsafe, and pick the cheapest of the rest. Repeat 20 times a second. It's like a chess
engine that only looks at sensible moves one step ahead, but re-thinks every 50 ms, so it rarely needs to look
further. Working in **Frenet coordinates** (s along the road, d across it) makes every road look straight, so
"change lane" is always "move d by 3.5 m", whatever the road shape.

## The math
**Frenet state** of the ego (planning/frenet.py), with route heading θ(s), curvature κ(s) (> 0 = right bend) and
d > 0 to the right (CARLA's y-right frame):

    ṡ = v cos Δψ / (1 − κ d),   ḋ = v sin Δψ,   Δψ = ψ − θ(s)
    position:  p(s, d) = r(s) + d · (−sin θ, cos θ)

**Lateral profile**: a quintic d(t) from (d0, ḋ0, d̈0) to (d_target, 0, 0) in T: the minimum-jerk curve between
those states. For a lane change from rest to rest: d(t) = D(10τ³ − 15τ⁴ + 6τ⁵), τ = t/T.

**Longitudinal profile**: a *quartic* s(t) to a target **speed** (end position free) for driving/following, or a
*quintic* to a **stop point** (end position fixed, speed and acceleration zero).

**Cost** (planning/costs.py): w·[lateral jerk², longitudinal jerk², offset², (v_ref − ṡ)², proximity,
consistency, lane change]. v_ref is B0's speed profile (speed limit, √(a_lat/|κ|) in bends, backward braking pass),
so B0 → B1 changes the planner, not the speed policy.

## Worked example: lane change numbers
D = 3.5 m in T = 4 s: peak lateral speed 1.875·D/T = **1.64 m/s** at t = 2 s; peak lateral acceleration
(10/√3)·D/T² = **1.26 m/s²** (tests/test_quintic.py checks both).
In T = 2 s the same change needs 5.05 m/s², above our 4 m/s² lateral limit at speed, so at higher speeds only the
3.5 s version survives feasibility.

```
d [m]
 −3.5 ┤                ╭──────────   lane change left (T = 3.5 s)
 −1.0 ┤        ╭───────────────────  nudge
  0.0 ┼────────────────────────────  keep lane
 +0.5 ┤        ╰───────────────────  nudge right
      └──┬──────┬──────┬──────┬─────> t [s]
         0      1      2      3.5
   × longitudinal: keep {100, 70, 40 %} × {2, 4 s}, follow lead, stop {2, 3, 4, 5 s} per stop target, emergency
   ≈ 15 lateral × 7–14 longitudinal ≈ 105–195 candidates per tick
```

## How it maps to our code
- `planning/quintic.py`: `quintic_coefficients`, `quartic_coefficients`, `Poly`
- `planning/frenet.py`: `ReferenceLine.to_cartesian`, `.from_cartesian`, `path_kinematics`
- `planning/lattice.py`: `LatticePlanner.plan` → `_stop_targets`, `_lead_speeds`, `_generate`, `_evaluate`
  (limits → curvature → drivable footprint → stop lines → `_collision`), `_to_trajectory`
- `planning/costs.py`: `CostWeights`, `candidate_cost`
- Logs: per tick in the tick CSV (`n_candidates`, `n_feasible`, `chosen_kind`, `rejects`, `stops`, `fallback`);
  every candidate's cost terms in `<route>_candidates.npz`.

## Common pitfalls (the ones we actually hit)
1. **"Squeeze past" the pedestrian.** With a pure position-at-time collision check, the planner accelerated to
   12 m/s to pass *before* a crossing pedestrian arrived: legal geometrically, terrible driving. Fix: a temporal
   buffer: the ego at t must clear where the object will be anywhere in t ± 1.5 s (pedestrians) or ± 0.5 s (vehicles).
2. **Stopping half a cell late.** A line found by sampling the route through the grid is only detected once the
   sample is inside the cell, up to one cell (0.5 m) past its edge. The detected line is moved back one cell.
3. **The controller tracked the current speed forever.** Our pure pursuit + PID reads the target speed at the rear
   axle's projection. A lattice trajectory starts at the current speed, so the target never changed. The plan's
   speeds are handed over shifted 0.5 s ahead in time (and 2 m of path is kept behind the car).
4. **Speed.** Re-sampling shared polynomials per candidate cost ~2,100 polynomial evaluations per tick; caching
   the ~30 distinct profiles brought planning from 13 → 11 ms (empty road) and 25 → 20 ms (9 objects).
5. **Red lights you can't stop for.** If stopping needs more than the max deceleration, crossing the line is
   allowed (dilemma zone) instead of an impossible emergency stop.

## Explain it in 60 seconds
"My planner samples around 150 candidate trajectories every 50 ms in Frenet coordinates: quintic polynomials
sideways (keep lane, nudge, change lane) times quartic or quintic profiles along the road (keep speed, follow,
stop at a line or behind an obstacle, emergency brake). It rejects any candidate that's too harsh, leaves the
road, runs a red light it could stop for, or comes too close to another road user predicted at constant velocity,
with a time buffer so it can't squeeze past a pedestrian. Then it picks the cheapest by jerk, lane offset, speed
error and proximity. Replanning every tick is what makes such a simple prediction model workable."
