"""Discrete PID with anti-windup and derivative-on-measurement. See docs/concepts/pure_pursuit_pid.md."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PIDConfig:
    kp: float
    ki: float = 0.0
    kd: float = 0.0
    i_limit: float = 1.0  # |integral contribution| cap (anti-windup), in output units
    out_min: float = -1.0
    out_max: float = 1.0


class PID:
    """u = kp·e + ki·∫e dt − kd·d(measurement)/dt, clamped to [out_min, out_max].

    Two classic fixes are built in:
    - **Anti-windup:** the integral *contribution* (ki·∫e) is clamped to ±i_limit, and the
      integrator doesn't integrate further while the output is saturated in the same direction
      (conditional integration). Without this, 20 s held at a red light with e = +8 m/s would build up
      a huge integral and the car would lurch forward on green.
    - **Derivative on measurement:** −kd·dy/dt instead of kd·de/dt. Same thing while the setpoint is
      constant, but a setpoint *jump* (target 0 → 8 m/s) doesn't cause a one-tick spike ("derivative kick").
    """

    def __init__(self, cfg: PIDConfig):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self._i = 0.0  # integral contribution (already multiplied by ki)
        self._prev_meas: float | None = None

    def step(self, setpoint: float, measurement: float, dt: float) -> float:
        if dt <= 0:
            raise ValueError("dt must be positive (use the simulation step, not wall time)")
        c = self.cfg
        e = setpoint - measurement
        d = 0.0 if self._prev_meas is None else -(measurement - self._prev_meas) / dt
        self._prev_meas = measurement

        p_term, d_term = c.kp * e, c.kd * d
        i_candidate = max(-c.i_limit, min(c.i_limit, self._i + c.ki * e * dt))
        u_unclamped = p_term + i_candidate + d_term
        # Conditional integration: only accept the new integral if it doesn't push further into saturation.
        saturating_high = u_unclamped > c.out_max and e > 0
        saturating_low = u_unclamped < c.out_min and e < 0
        if not (saturating_high or saturating_low):
            self._i = i_candidate
        u = p_term + self._i + d_term
        return max(c.out_min, min(c.out_max, u))
