# Model Predictive Control (MPC)

## Intuition
Pure pursuit asks "which single arc reaches the point 6 m ahead?" MPC asks "which *sequence* of steering and
acceleration over the next 2 s keeps me closest to the plan, without violating the wheel's limits?", applies only
the first command, then asks again 50 ms later. It's the lattice planner's idea one level down: plan a short
horizon with a simple model, re-plan constantly, so the model's errors never accumulate.

## The math (control/mpc.py)
**State** (about the rear axle, relative to the planner's trajectory): e_y lateral error (+ = right), e_ψ heading
error, v speed. **Inputs:** front-wheel angle δ, acceleration a.

Kinematic bicycle in path coordinates (κ_r = path curvature, + = right bend, L = wheelbase):

    ė_y = v sin e_ψ          ė_ψ = v tan δ / L − v κ_r          v̇ = a

Linearised around the reference with δ = δ_ff + δ̃, δ_ff = atan(L κ_r) (the steering that exactly follows the
curve), and forward Euler with dt = 0.1 s:

    e_y⁺ = e_y + dt·v_r·e_ψ      e_ψ⁺ = e_ψ + dt·(v_r/L)·sec²(δ_ff)·δ̃      v⁺ = v + dt·a

**QP** over N = 20 steps (2 s), decision variables z = [x_0 … x_N, u_0 … u_{N−1}] (103 variables):

    min Σ q_y e_y² + q_ψ e_ψ² + q_v (v − v_ref)² + r_δ δ̃² + r_a a² + r_Δδ (Δδ)² + r_Δa (Δa)²
    s.t. dynamics,  |δ_ff + δ̃| ≤ δ_max,  |Δδ| ≤ δ̇_max·Δt,  −6 ≤ a ≤ 3 m/s²

Δa is a jerk proxy: r_Δa directly targets B0's p95 longitudinal jerk of 11.2 m/s³ (D-020). OSQP solves it in
**≈ 1 ms** (p95 1.5 ms in tests).

**Throttle/brake.** The MPC's planned speed 0.3 s ahead becomes the target of the *same* PID speed loop B0/B1 use.
This cascade avoids calibrating CARLA's throttle→acceleration map, and keeps B1 → B2 a pure "pure pursuit →
MPC" change in steering and speed shaping.

## Worked example
R = 30 m right bend, L = 2.9 m → δ_ff = atan(2.9/30) = **0.0964 rad (5.5°)**, positive = right. In the closed-loop
test the MPC settles at exactly that angle (median within 0.02 rad) and stays within 0.3 m of the circle.
Steering-rate limit 0.6 rad/s → at most 0.03 rad change per 20 Hz tick.

## How it maps to our code
- `control/mpc.py`: `MPCConfig`, `MPCController.step` (reference sampling `_reference`, QP build, OSQP solve)
- `control/pp_pid.py`: `LongitudinalPID` (shared speed loop)
- `tests/test_mpc.py`: offset convergence, curve steady state = feedforward, rate limit, solve time
- `configs/b2.yaml`: weights and limits

## Common pitfalls (the ones we actually hit)
1. **Model step ≠ control period.** The rate limit was written per model step (0.1 s), but the first input is applied
   every 0.05 s tick: the wheel could turn at **1.2 rad/s, twice the limit**. The first step's bound now uses the tick
   period (caught by `test_steering_rate_limit_is_respected`).
2. **Linearising at zero speed** removes steering authority (ė_ψ ∝ v): the model uses max(v_ref, 1 m/s).
3. **Rate costs must be on the absolute angle** (δ_ff + δ̃), not the correction, or curvature changes along the path
   look like steering effort.
4. **Path-marched speed reference (D-043).** Walking along the path at the reference speed to find "the speed at step
   k" never leaves the car's own bonnet at 0.3 m/s: the reference looks flat and the car crawls. Index it by **time**.
5. **Cascade lag (D-044).** A PID chasing the MPC's own smoothed speed asks for too little from standstill, below
   CARLA's throttle breakaway. In B2 the PID gets B1's target (the plan 0.5 s ahead) and the MPC only steers.
6. **One-sample gates (D-045).** `if v_ref[0] <= 0.05: target = 0` fired on plans that started slowly and then
   accelerated. That's hold brake plus integral reset at every pull-away.
7. **Better tracking ≠ better driving (D-046).** Track error p95 halved (0.061 → 0.032 m) but DS fell 64.6 → 57.1:
   on 26370 the car drifted to 0.36 m off the centre while matching its replanned trajectory, and the planner then
   found no way past a parked car. A tight tracker plus a planner that replans from the measured state may never
   pull the car back (hypothesis).

## Explain it in 60 seconds
"For B2 I replaced pure pursuit with a linear MPC: a kinematic bicycle model in path-error coordinates, linearised
around the path's own curvature so the feedforward steering is exact, solved as a 103-variable QP with OSQP in 2.5 ms
p50 / 3.4 ms p95 (build + solve, in the simulator). It optimises 2 s of steering and acceleration with hard limits on steering angle, steering rate and
acceleration, and costs on their rates, which is what improves comfort. Only the first command is applied, then it
re-plans, exactly like the lattice planner above it. In the end I used it for steering only. It halved tracking error
and lateral jerk but lost 7.5 Driving Score points, mostly on two routes where a small lateral offset left the
planner with no collision-free way past a parked car."
