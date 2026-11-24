"""Lattice cost terms and weights (docs/concepts/frenet_lattice.md). Every weight change goes in DECISIONS.md.

Cost of a feasible candidate (all terms are per-sample means over the horizon, so they don't grow with horizon):
  lat_jerk     mean (d⃛)²                      comfort sideways          [m²/s⁶]
  lon_jerk     mean (s⃛)²                      comfort along the route   [m²/s⁶]
  offset       mean d²                        stay near the lane centre [m²]
  speed        mean (v_ref(s) − ṡ)²           make progress at the B0 reference speed [m²/s²]
  proximity    max_t,objects exp(−clearance/σ) keep a margin beyond the hard limit (σ = 1 m, 2 m for pedestrians)
  consistency  (d_target − previous d_target)² don't flip between plans tick to tick [m²]
  lane_change  1 if |d_target − d0| > 1 m      a fixed price for leaving the lane

Initial weights (v0) are hand-set so that, at a typical 8 m/s urban reference speed:
  - waiting behind a STOPPED obstacle (speed term ≈ 64 if we'd otherwise drive at 8 m/s) loses to going around it
    (offset ≈ 3.5² × ~0.6 of the horizon ≈ 7 × w_offset 2 + lane change 5 ≈ 20), so the car overtakes blockers;
  - following a lead at 6 m/s (speed term ≈ 4) beats a lane change (≈ 20), so it doesn't overtake moving traffic.
They are a starting point; tuning happens on the dev subset only, each change logged as a decision.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CostWeights:
    lat_jerk: float = 0.05
    lon_jerk: float = 0.02
    offset: float = 2.0
    speed: float = 1.0
    proximity: float = 5.0
    consistency: float = 0.5
    lane_change: float = 5.0


def _jerk(x: np.ndarray, dt: float) -> np.ndarray:
    return np.diff(x, 3) / dt**3 if len(x) > 3 else np.zeros(1)


def candidate_cost(k, v_ref_t: np.ndarray, proximity: float, prev_d_target: float, d0: float,
                   w: CostWeights, dt: float) -> tuple[float, dict[str, float]]:
    terms = {
        "lat_jerk": float(np.mean(_jerk(k.d_t, dt) ** 2)),
        "lon_jerk": float(np.mean(_jerk(k.s_t, dt) ** 2)),
        "offset": float(np.mean(k.d_t**2)),
        "speed": float(np.mean((v_ref_t - k.sd_t) ** 2)),
        "proximity": float(proximity),
        "consistency": float((k.d_target - prev_d_target) ** 2),
        "lane_change": 1.0 if abs(k.d_target - d0) > 1.0 else 0.0,
    }
    cost = sum(getattr(w, name) * value for name, value in terms.items())
    return float(cost), terms
