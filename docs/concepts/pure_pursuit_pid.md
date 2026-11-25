# Pure pursuit (steering) + PID (speed)

B0's controller splits driving into two independent problems:
- **lateral** (where to point the wheels) → **pure pursuit**
- **longitudinal** (how fast to go) → **PID** on speed error

That split is a simplification. MPC (Phase 2) handles both together.

---

## Pure pursuit

### Intuition

Hold a stick out in front of you and walk so its tip is always over a line on the floor. You
don't think about the line's curvature; you just keep **chasing a point a fixed distance ahead**.
Pure pursuit does exactly that: every tick it picks a point on the path **L_d metres ahead**
(the *look-ahead*) and computes the one circular arc that takes the car from where it is to that point.
Next tick it picks a new point and a new arc. (Same idea as "replan every tick" that comes
back with the lattice planner and MPC: commit to a plan for 50 ms, then redo it.)

### The math (kinematic bicycle model)

Collapse the car to a bicycle: one rear wheel, one steerable front wheel, distance **L**
(wheelbase) apart. At low speed with no tyre slip, the rear axle moves on a circle of radius
**R** and

$$ \tan\delta = \frac{L}{R} = L\,\kappa \qquad (\kappa = 1/R \text{ is curvature}) $$

Put the rear axle at the origin, facing +x. Any circle **tangent to the heading** through the
origin has its centre on the y-axis. Let the target be at distance **L_d** and angle **α** from
the heading. The tangent–chord theorem says the chord (origin → target) subtends **2α** at the
centre, so

$$ L_d = 2R\sin\alpha \;\;\Rightarrow\;\; \kappa = \frac{2\sin\alpha}{L_d} \;\;\Rightarrow\;\; \boxed{\delta = \arctan\!\left(\frac{2L\sin\alpha}{L_d}\right)} $$

```
                    target
                   ●  (L_d away, angle α off the heading)
                 ╱
          L_d  ╱  ← chord
             ╱  α
   rear axle ●──────────────► heading (+x)
             │
             │ R  (centre of the arc is on this perpendicular)
             ▼
             ◎ centre        chord subtends 2α at the centre ⇒ L_d = 2R sin α
```

### Worked example
L = 2.9 m. Target on a circle of R = 20 m, 30° of arc ahead → target (10.0, 2.68) in the car frame.
α = atan2(2.68, 10.0) = 15.0°, L_d = 10.35 m. κ = 2·sin15°/10.35 = 0.0500 = 1/20 ✓.
δ = atan(2.9 · 0.05) = **0.144 rad (8.25°)**, exactly atan(L/R), as geometry demands.

### CARLA's frame (the trap)
CARLA is left-handed: **+y is to the car's right** and **positive steer = right**. If you compute
α in CARLA's own coordinates, a target on the right gives α > 0 and δ > 0. The signs line up
*without* any flip, as long as you rotate into the car frame using CARLA's convention:
x_local = dx·cos ψ + dy·sin ψ,  y_local = −dx·sin ψ + dy·cos ψ.
Then map δ to CARLA's control: `steer = clip(δ / δ_max, -1, 1)`, where δ_max is the vehicle's
max front-wheel angle (read it from the vehicle's physics control, never hard-code it).

### Choosing L_d (the one real tuning knob)
- **Small L_d** → tight tracking, but it overreacts to small offsets, so it oscillates at speed.
- **Large L_d** → smooth, but it **cuts corners**: it aims at a point past the bend.
- Standard fix: **speed-scheduled** L_d = clip(k · v, L_min, L_max), e.g. k ≈ 0.8–1.0 s.
  Then L_d behaves like a "time headway", like following distance.

### The frame rotation (the step to study)
World → car frame is a rotation by **−ψ**:
```
x_l =  cos ψ · dx + sin ψ · dy      (metres ahead)
y_l = −sin ψ · dx + cos ψ · dy      (metres to the right, in CARLA)
```
Worked check (the frame-trap test): ψ = 90° (car faces world +y), target offset (dx, dy) = (−2, 10) →
x_l = 10, y_l = +2: 10 m ahead, 2 m to the **right** → steer right. In a right-handed textbook
frame you'd expect world −x to be on the *left* of a car facing +y. That intuition is wrong in CARLA.
Self-test: what are (x_l, y_l) for ψ = 180°, target offset (−5, 1)? (Answer: (5, −1), 5 m ahead, 1 m left.)

### Pitfalls
- Target **behind** the car: sin α is symmetric about 90°, so a point 5 m behind gives the
  *same* steering as its mirror 5 m ahead (same circle). Always search for the target *ahead*.
- Using the **car centre** instead of the rear axle adds a bias in turns (CARLA's actor location
  is the bounding-box centre, about L/2 ahead of the rear axle).
- A **sparse path**: Bench2Drive gives route points about 50 m apart, so the "point L_d ahead" must
  be interpolated (see closed_loop_eval.md, gotcha 3).

---

## PID for speed (brief, since you know PID)

u = Kp·e + Ki·∫e dt + Kd·de/dt, with e = v_target − v. Map u > 0 → throttle, u < 0 → brake.

CARLA-specific points:
- **Anti-windup**: when the car is held at a red light, e stays large for many seconds, so clamp
  the integral (or freeze it while the output saturates). Otherwise the car lurches forward on green.
- **Derivative on measurement** (−Kd·dv/dt) avoids a "derivative kick" when the target speed
  jumps from 0 to 30 km/h.
- **Throttle/brake asymmetry**: braking is much stronger than throttle. A small dead-band around 0
  stops the car flickering between the two.
- dt is the **simulation** step (0.05 s), never wall-clock time.
- **Anti-windup isn't enough at a commanded stop (we hit this, D-038/D-041).** Crawling towards a red light at
  0.8 m/s with target 2 m/s for ~10 s fills the integral to its cap (+0.3). When the target drops to 0 at 0.9 m/s,
  u = 0.25·(−0.9) + 0.3 = +0.075 → **throttle**, and the hold brake only engages below 0.3 m/s. In B1, 76 % of
  "stop commanded while rolling" ticks had throttle on. Fix (B2 only, so B0/B1 stay frozen): when the target is
  ~0, drop the positive integral and never throttle.

---

## How it maps to our code
| Concept | Where |
|---|---|
| Arc geometry | `control/pure_pursuit.py::pure_pursuit_steer` (exercise skipped; implemented with line-by-line comments, **study step 2, the frame rotation**) + `tests/test_pure_pursuit.py` |
| Rear-axle position, look-ahead point (along the path), δ → steer, PID → throttle/brake | `control/pp_pid.py::PurePursuitPID.step` + `tests/test_pp_pid.py` |
| Vehicle geometry (wheelbase, rear-axle offset, max steer) read from CARLA physics | `agent/b2d_agent.py::vehicle_geometry`. Measured: L = 2.86 m, rear axle −1.38 m, δ_max = 70° |
| Speed PID (anti-windup, derivative on measurement) | `control/pid.py::PID` + `tests/test_pid.py` |
| Target speed: limit cap, curve limit √(a_lat/|κ|), backward braking pass | `planning/route_follow.py::RouteFollower.plan` + `tests/test_route_follow.py` |
| Dense route, arc-length resampling, windowed projection, curvature | `planning/route.py` + `tests/test_route.py` (D-007) |

## Explain it in 60 seconds
"Pure pursuit is a geometric steering law. Every tick you pick a point on the path a
look-ahead distance ahead, and compute the unique circular arc from the rear axle, tangent to
the current heading, that passes through it. Its curvature is 2 sin α over the look-ahead
distance, and the bicycle model turns that into a steering angle, atan of wheelbase times
curvature. The only real knob is the look-ahead. Too short and it oscillates; too long and it
cuts corners, so you scale it with speed. Speed is a separate PID loop with anti-windup.
It's the classic baseline because it's stable, cheap and explainable, but it ignores dynamics
and constraints, and that's what MPC adds in the next stage."
