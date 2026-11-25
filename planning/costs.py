"""Lattice cost terms and weights (docs/concepts/frenet_lattice.md). Every weight change goes in DECISIONS.md.

Cost of a feasible candidate (all terms are per-sample means over the horizon, so they don't grow with horizon):
  lat_jerk     mean (d⃛)²                      comfort sideways          [m²/s⁶]
  lon_jerk     mean (s⃛)²                      comfort along the route   [m²/s⁶]
  offset       mean d²                        stay near the lane centre [m²]
  speed        mean (v_ref(s) − ṡ)²           track the B0 reference speed, capped at the speed of a moving lead in
                                              the candidate's TARGET lane (smooth following) [m²/s²]
  progress     mean (v_des(s) − lane cap)₊²   how SLOW the candidate's target lane is: 0 for a free lane,
                                              (v_des − v_lead)² behind a moving lead. A property of the lane, not of
                                              the candidate's acceleration (so free lanes aren't charged twice for
                                              speeding up; D-030 update) [m²/s²]
  proximity    max_t,objects exp(−clearance/σ) keep a margin beyond the hard limit (σ = 1 m, 2 m for pedestrians)
  consistency  (d_target − previous d_target)² don't flip between plans tick to tick [m²]
  lane_change  1 if |d_target − d0| > 1 m      a fixed price for leaving the lane
  oncoming     share of the path on drivable cells whose lane runs AGAINST the ego (same_direction channel, D-030)

Initial weights (v0) are hand-set so that, at a typical 8 m/s urban reference speed:
  - waiting behind a STOPPED obstacle (speed term ≈ 64 if we'd otherwise drive at 8 m/s) loses to going around it
    (offset ≈ 3.5² × ~0.6 of the horizon ≈ 7 × w_offset 2 + lane change 5 ≈ 20), so the car overtakes blockers;
  - following a moving lead costs ≈ 0 on `speed` (capped per target lane) but 1.0 × (v_des − v_lead)² on `progress`:
    4 m/s under a 13.9 m/s limit ≈ 98 → passing in a free same-direction lane (≈ 49 incl. its acceleration) wins;
    6 m/s under an urban 8.3 m/s limit ≈ 5 → it stays behind (no weaving through ordinary traffic). It passes only
    traffic ≳ 5.5 m/s slower than it wants to go.
  - oncoming lanes are only ALLOWED to get around a stopped obstacle (hard rule in lattice._evaluate); there
    `oncoming` (w = 20) adds ≈ 12, still far below waiting, as the "TwoWays" scenarios require.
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
    oncoming: float = 20.0
    progress: float = 1.0


def _jerk(x: np.ndarray, dt: float) -> np.ndarray:
    return np.diff(x, 3) / dt**3 if len(x) > 3 else np.zeros(1)


def candidate_cost(k, v_ref_t: np.ndarray, proximity: float, prev_d_target: float, d0: float,
                   w: CostWeights, dt: float, oncoming: float = 0.0, v_des_t: np.ndarray | None = None,
                   lane_cap: float = float("inf")) -> tuple[float, dict[str, float]]:
    terms = {
        "lat_jerk": float(np.mean(_jerk(k.d_t, dt) ** 2)),
        "lon_jerk": float(np.mean(_jerk(k.s_t, dt) ** 2)),
        "offset": float(np.mean(k.d_t**2)),
        "speed": float(np.mean((v_ref_t - k.sd_t) ** 2)),
        "proximity": float(proximity),
        "consistency": float((k.d_target - prev_d_target) ** 2),
        "lane_change": 1.0 if abs(k.d_target - d0) > 1.0 else 0.0,
        "oncoming": float(oncoming),
        "progress": float(np.mean(np.maximum((v_des_t if v_des_t is not None else v_ref_t) - lane_cap, 0.0) ** 2)),
    }
    cost = sum(getattr(w, name) * value for name, value in terms.items())
    return float(cost), terms
