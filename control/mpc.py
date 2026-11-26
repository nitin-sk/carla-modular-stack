"""Linearised kinematic-bicycle MPC (B2+), solved as a QP with OSQP. See docs/concepts/mpc.md.

Model (rear-axle reference point, path-error coordinates along the planner's trajectory):
    ė_y = v sin e_ψ                  lateral error, + = right of the path (CARLA frame, same as the route CTE)
    ė_ψ = v tan δ / L − v κ_r        heading error, κ_r = path curvature (+ = right bend)
    v̇   = a
Linearised around the reference (v_r(k), κ_r(k)) with steering split into feedforward + correction,
δ = δ_ff + δ̃, δ_ff = atan(L κ_r) (exactly the steering that follows the path's curvature):
    e_y[k+1] = e_y + dt · v_r e_ψ
    e_ψ[k+1] = e_ψ + dt · (v_r / L) sec²(δ_ff) δ̃
    v[k+1]   = v + dt · a
Cost over N steps: q_y e_y² + q_ψ e_ψ² + q_v (v − v_ref)² + r_δ δ̃² + r_a a² + r_dδ (Δδ)² + r_da (Δa)²   (Δ = per step)
Constraints: |δ_ff + δ̃| ≤ δ_max, |Δδ| ≤ δ̇_max dt (incl. the step from the last applied steer), a_min ≤ a ≤ a_max.

Output: steer = δ[0] / δ_max (CARLA's [−1, 1]); throttle/brake from the SAME speed PID as B0/B1
(control/pp_pid.LongitudinalPID), fed the speed the MPC plans `speed_preview` steps ahead. That cascade avoids
calibrating CARLA's throttle→acceleration map; the MPC still shapes the speed profile within its acceleration and
acceleration-rate limits.

Replanning every tick with only the first input applied ("receding horizon") is the same idea as replanning the
lattice every tick: a short, simple model is fine because mistakes are corrected 50 ms later.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import osqp
import scipy.sparse as sp

from control.pid import PIDConfig
from control.pp_pid import LongitudinalPID, PPPIDConfig, VehicleGeometry
from core.types import Control, EgoState, Trajectory
from planning.route import project


@dataclass
class MPCConfig:
    horizon: int = 20  # steps
    dt: float = 0.1  # [s] model step (2 s horizon)
    q_y: float = 1.0
    q_psi: float = 2.0
    q_v: float = 0.5
    r_delta: float = 0.1
    r_a: float = 0.05
    r_ddelta: float = 20.0
    r_da: float = 2.0
    steer_rate_max: float = 0.6  # [rad/s] front-wheel angle rate
    a_min: float = -6.0  # [m/s²]
    a_max: float = 3.0
    speed_preview: int = 3  # steps: PID target = MPC-planned speed this far ahead (0.3 s)
    # longitudinal low-level controller (identical to B0/B1)
    pid: PIDConfig = field(default_factory=lambda: PIDConfig(kp=0.25, ki=0.05, kd=0.02, i_limit=0.3))
    throttle_max: float = 0.75
    sim_dt: float = 0.05
    # D-041: B2's longitudinal stop fix (see PPPIDConfig); false = B1's PID exactly (ablation B2a)
    no_throttle_when_stopping: bool = False
    stop_brake_min: float = 0.2
    # D-043: speed reference indexed by TIME from the planner's plan (traj.info t_plan / v_plan) instead of marching
    # along the path at the reference's own speed. The march started at the rear axle and, at low speed, never got
    # past the car's centre in 2 s, so the MPC saw a flat speed profile and the car crawled (b2smoke1). Offset: B1's
    # pure pursuit tracks the plan 0.5 s ahead (lattice preview_s); the PID here gets the MPC's speed speed_preview
    # steps (0.3 s) ahead, so the reference is shifted by the remaining 0.2 s. Without a plan: the old march.
    plan_time_reference: bool = True
    plan_time_offset_s: float = 0.2
    # D-044: what the speed PID tracks. "reference" = the reference speed at step speed_preview (with D-043 exactly
    # the plan's speed 0.5 s ahead, the same target B1's pure pursuit gives its PID): the MPC steers, the PID handles
    # speed. "mpc" = the MPC's own planned speed there (D-029); its acceleration-rate cost made that target lag the
    # plan, and from standstill the throttle stayed below CARLA's breakaway (b2smoke2: 2× the ticks per route).
    pid_target: str = "reference"

    def __post_init__(self):
        if isinstance(self.pid, dict):
            self.pid = PIDConfig(**self.pid)


class MPCController:
    """Implements the Controller protocol."""

    def __init__(self, cfg: MPCConfig, geom: VehicleGeometry):
        self.cfg = cfg
        self.geom = geom
        self._lon = LongitudinalPID(PPPIDConfig(pid=cfg.pid, throttle_max=cfg.throttle_max, dt=cfg.sim_dt,
                                             no_throttle_when_stopping=cfg.no_throttle_when_stopping,
                                             stop_brake_min=cfg.stop_brake_min))
        self._delta_prev = 0.0
        self._a_prev = 0.0
        self.debug: dict[str, float] = {}

    # ---- reference along the trajectory -----------------------------------------------------------------------
    def _reference(self, traj: Trajectory, s0: float, v0: float):
        c = self.cfg
        xy, s = traj.xy, traj.s
        heading = np.unwrap(np.arctan2(np.gradient(xy[:, 1], s), np.gradient(xy[:, 0], s)))
        kappa = np.gradient(heading, s)
        sk = np.empty(c.horizon + 1)
        sk[0] = s0
        info = traj.info or {}
        if c.plan_time_reference and "t_plan" in info and "v_plan" in info:
            # time-indexed: where the plan puts the car at t = k·dt (moving at the plan's own speed, no preview), and
            # the plan's speed plan_time_offset_s later (see MPCConfig)
            tk = np.arange(c.horizon + 1) * c.dt
            tp, vp = np.asarray(info["t_plan"], float), np.maximum(np.asarray(info["v_plan"], float), 0.0)
            vk = np.interp(tk + c.plan_time_offset_s, tp, vp)
            v_pos = np.interp(tk, tp, vp)
            sk[1:] = s0 + np.cumsum(v_pos[:-1] * c.dt)
            return sk, vk, np.interp(sk, s, kappa), np.interp(sk, s, heading)
        # fallback (trajectory without a time-parametrised plan): march along the path at the planned speed
        vk = np.empty(c.horizon + 1)
        for k in range(c.horizon + 1):
            vk[k] = float(np.interp(sk[k], s, traj.v))
            if k < c.horizon:
                sk[k + 1] = sk[k] + max(vk[k], 0.0) * c.dt
        return sk, vk, np.interp(sk, s, kappa), np.interp(sk, s, heading)

    # ---- QP ----------------------------------------------------------------------------------------------------
    def step(self, traj: Trajectory, ego: EgoState) -> Control:
        c, g = self.cfg, self.geom
        t0 = time.perf_counter()
        N, dt, L = c.horizon, c.dt, g.wheelbase
        rear = (ego.x + g.rear_offset * math.cos(ego.yaw), ego.y + g.rear_offset * math.sin(ego.yaw))
        pr = project(traj.xy, traj.s, rear)
        _, v_ref, kap, head = self._reference(traj, pr.s, ego.speed)
        e_y0 = pr.cte
        e_psi0 = (ego.yaw - head[0] + math.pi) % (2 * math.pi) - math.pi
        v0 = ego.speed
        d_ff = np.arctan(L * kap)  # feedforward steering per step
        v_lin = np.maximum(v_ref, 1.0)  # linearisation speed (≥ 1 m/s so the model keeps steering authority)

        nx, nu = 3, 2
        n_x, n_u = nx * (N + 1), nu * N
        n = n_x + n_u

        def xi(k, j):
            return nx * k + j

        def ui(k, j):
            return n_x + nu * k + j

        # cost: 0.5 zᵀ P z + qᵀ z
        P = sp.lil_matrix((n, n))
        q = np.zeros(n)
        for k in range(1, N + 1):
            P[xi(k, 0), xi(k, 0)] += 2 * c.q_y
            P[xi(k, 1), xi(k, 1)] += 2 * c.q_psi
            P[xi(k, 2), xi(k, 2)] += 2 * c.q_v
            q[xi(k, 2)] += -2 * c.q_v * v_ref[k]
        for k in range(N):
            P[ui(k, 0), ui(k, 0)] += 2 * c.r_delta
            P[ui(k, 1), ui(k, 1)] += 2 * c.r_a
        # Rate costs on the ABSOLUTE input (steer δ = d_ff + δ̃; acceleration a has no feedforward), including the
        # step from the last APPLIED input. With off_k = ff_k − ff_{k−1}:
        #   w (u_k − u_{k−1} + off_k)² → P[k,k] += 2w, P[k−1,k−1] += 2w, P[k,k−1] = P[k−1,k] −= 2w,
        #                                q[k] += 2w·off_k, q[k−1] −= 2w·off_k
        #   k = 0: w (u_0 + ff_0 − prev)² → P[0,0] += 2w, q[0] += 2w (ff_0 − prev)
        for j, w, ff, prev in ((0, c.r_ddelta, d_ff, self._delta_prev), (1, c.r_da, np.zeros(N + 1), self._a_prev)):
            P[ui(0, j), ui(0, j)] += 2 * w
            q[ui(0, j)] += 2 * w * (ff[0] - prev)
            for k in range(1, N):
                a_, b_, off = ui(k, j), ui(k - 1, j), ff[k] - ff[k - 1]
                P[a_, a_] += 2 * w
                P[b_, b_] += 2 * w
                P[a_, b_] += -2 * w
                P[b_, a_] += -2 * w
                q[a_] += 2 * w * off
                q[b_] += -2 * w * off
        P = sp.triu(P.tocsc(), format="csc")

        # constraints l ≤ A z ≤ u
        rows, cols, vals, lo, hi = [], [], [], [], []
        r = 0

        def add(entries, lb, ub):
            nonlocal r
            for cidx, v in entries:
                rows.append(r)
                cols.append(cidx)
                vals.append(v)
            lo.append(lb)
            hi.append(ub)
            r += 1

        # initial state
        for j, val in enumerate((e_y0, e_psi0, v0)):
            add([(xi(0, j), 1.0)], val, val)
        # dynamics
        for k in range(N):
            gain = dt * v_lin[k] / L / math.cos(d_ff[k]) ** 2
            add([(xi(k + 1, 0), 1.0), (xi(k, 0), -1.0), (xi(k, 1), -dt * v_lin[k])], 0.0, 0.0)
            add([(xi(k + 1, 1), 1.0), (xi(k, 1), -1.0), (ui(k, 0), -gain)], 0.0, 0.0)
            add([(xi(k + 1, 2), 1.0), (xi(k, 2), -1.0), (ui(k, 1), -dt)], 0.0, 0.0)
        # input bounds (steer bound on the absolute angle; acceleration)
        dmax, rate = g.max_steer, c.steer_rate_max * dt
        for k in range(N):
            add([(ui(k, 0), 1.0)], -dmax - d_ff[k], dmax - d_ff[k])
            add([(ui(k, 1), 1.0)], c.a_min, c.a_max)
        # steering-rate bounds on the absolute angle. The FIRST step is what gets applied, and it is applied every
        # simulation tick (0.05 s), not every model step (0.1 s): bounding it by rate·dt let the wheel turn at twice
        # the limit (caught by tests/test_mpc.py), so it uses the tick period.
        rate0 = c.steer_rate_max * c.sim_dt
        add([(ui(0, 0), 1.0)], self._delta_prev - rate0 - d_ff[0], self._delta_prev + rate0 - d_ff[0])
        for k in range(1, N):
            off = d_ff[k] - d_ff[k - 1]
            add([(ui(k, 0), 1.0), (ui(k - 1, 0), -1.0)], -rate - off, rate - off)
        A = sp.csc_matrix((vals, (rows, cols)), shape=(r, n))

        solver = osqp.OSQP()
        solver.setup(P, q, A, np.array(lo), np.array(hi), verbose=False, warm_starting=True, polishing=False,
                     eps_abs=1e-4, eps_rel=1e-4, max_iter=4000, time_limit=0.02)
        res = solver.solve()
        ok = res.info.status in ("solved", "solved inaccurate")
        if ok:
            z = res.x
            delta = float(z[ui(0, 0)] + d_ff[0])
            a_cmd = float(z[ui(0, 1)])
            v_plan = z[xi(min(c.speed_preview, N), 2)]
        else:  # keep the last command's steering, follow the reference speed (logged)
            delta, a_cmd, v_plan = self._delta_prev, 0.0, float(v_ref[min(c.speed_preview, N)])
        self._delta_prev, self._a_prev = delta, a_cmd
        steer = float(np.clip(delta / g.max_steer, -1.0, 1.0))
        if c.pid_target == "reference":
            # D-045: exactly B1's target (the plan 0.5 s ahead), with no gate on the first sample: a plan that really
            # stops is ≈ 0 there, so the PID's hold brake / stop fix still engage; one that starts slowly is not zeroed
            v_target = max(float(v_ref[min(c.speed_preview, N)]), 0.0)
        elif c.pid_target == "mpc":
            v_target = max(float(v_plan), 0.0) if float(v_ref[0]) > 0.05 else 0.0
        else:
            raise ValueError(f"pid_target must be 'reference' or 'mpc', not {c.pid_target!r}")
        throttle, brake = self._lon(v_target, ego.speed)
        self.debug = {"v_target": v_target, "lookahead": float("nan"), "delta": delta, "a_cmd": a_cmd,
                      "cte_rear": e_y0, "e_psi": e_psi0, "solve_ms": (time.perf_counter() - t0) * 1e3,
                      "status": res.info.status, "iters": res.info.iter}
        return Control(steer=steer, throttle=throttle, brake=brake)
