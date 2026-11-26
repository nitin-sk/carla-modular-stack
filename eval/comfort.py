"""Our own comfort metrics from the 20 Hz tick logs (D-020).

Why not Bench2Drive's Comfort number: arXiv 2610.21741 shows its implementation assumes 10 Hz while CARLA
logs at 20 Hz (jerk ×2 / ×4 errors), treats yaw in degrees as radians (×57), and uses time segments that
reward standing still. So we compute physically defined quantities ourselves, with units from the data.

Signals (all SI, CARLA frame, from agent/b2d_agent.py tick CSVs):
    t [s]  (dt taken from the log, never assumed)
    speed  [m/s]  signed forward speed (speedometer sensor)
    yaw    [rad]  (the agent logs radians; unwrapped here before differentiating)

Definitions:
    a_lon  = d(speed)/dt                     longitudinal acceleration  [m/s²]
    j_lon  = d²(speed)/dt²                   longitudinal jerk          [m/s³]
    a_lat  = speed · d(yaw)/dt               lateral acceleration       [m/s²]  (planar kinematics: a_n = v·ψ̇)
    j_lat  = d(a_lat)/dt                     lateral jerk               [m/s³]

Differentiation: Savitzky–Golay derivative filter (local cubic least-squares fit over `window_s`, default
0.55 s = 11 samples at 20 Hz). It returns the EXACT derivatives of any polynomial up to the fit order,
which is what the unit tests use, while damping the noise that plain finite differences blow up twice.

Summaries per route: p95 and max of |a_lat|, |j_lon|, |j_lat| (+ max |a_lon|). One-frame collision impulses dominate
max values, so max is reported for completeness, not as a comfort score.

HEADLINE for comparing configs (D-020 update): `p95_moving_*`, the p95 over samples with speed > MOVING_SPEED
(1 m/s). The whole-route p95 counts standstill samples (≈ 0 jerk), so a config that stalls more looks more
comfortable (B1 stalls far more than B0). Derivatives are still taken on the full, gap-free signal; only the
percentile is restricted. The whole-route p95 is kept alongside for continuity.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

DEFAULT_WINDOW_S = 0.55
MOVING_SPEED = 1.0  # [m/s] samples above this count as 'moving' for the headline p95 (D-020 update)
POLYORDER = 3


def _dt(t: np.ndarray) -> float:
    d = np.diff(t)
    if len(d) == 0 or np.any(d <= 0):
        raise ValueError("timestamps must be strictly increasing")
    dt = float(np.median(d))
    if np.max(np.abs(d - dt)) > 1e-3 * dt:
        raise ValueError(f"non-uniform sampling (dt from {d.min():.4f} to {d.max():.4f} s); resample first")
    return dt


def _window(n: int, dt: float, window_s: float) -> int:
    w = max(POLYORDER + 2, round(window_s / dt))
    w += (w + 1) % 2  # odd
    if w > n:
        raise ValueError(f"route too short for comfort metrics ({n} samples < window {w})")
    return w


def signals(t, speed, yaw, window_s: float = DEFAULT_WINDOW_S) -> dict[str, np.ndarray]:
    """Per-sample a_lon, j_lon, a_lat, j_lat [SI]."""
    t, v, psi = (np.asarray(x, dtype=float) for x in (t, speed, yaw))
    dt = _dt(t)
    w = _window(len(t), dt, window_s)
    sg = {"window_length": w, "polyorder": POLYORDER, "delta": dt, "mode": "interp"}
    a_lon = savgol_filter(v, deriv=1, **sg)
    j_lon = savgol_filter(v, deriv=2, **sg)
    yaw_rate = savgol_filter(np.unwrap(psi), deriv=1, **sg)
    v_s = savgol_filter(v, deriv=0, **sg)
    a_lat = v_s * yaw_rate
    j_lat = savgol_filter(a_lat, deriv=1, **sg)
    return {"dt": np.full_like(t, dt), "a_lon": a_lon, "j_lon": j_lon, "a_lat": a_lat, "j_lat": j_lat}


def summary(t, speed, yaw, window_s: float = DEFAULT_WINDOW_S) -> dict[str, float]:
    s = signals(t, speed, yaw, window_s)

    def p95(x):
        return float(np.percentile(np.abs(x), 95))

    moving = np.asarray(speed, dtype=float) > MOVING_SPEED

    def p95_moving(x):
        return float(np.percentile(np.abs(x[moving]), 95)) if moving.any() else float("nan")

    return {
        "dt_s": float(s["dt"][0]),
        "moving_fraction": float(moving.mean()),
        "p95_moving_abs_a_lat": p95_moving(s["a_lat"]), "p95_moving_abs_j_lon": p95_moving(s["j_lon"]),
        "p95_moving_abs_j_lat": p95_moving(s["j_lat"]),
        "p95_abs_a_lat": p95(s["a_lat"]), "max_abs_a_lat": float(np.max(np.abs(s["a_lat"]))),
        "p95_abs_j_lon": p95(s["j_lon"]), "max_abs_j_lon": float(np.max(np.abs(s["j_lon"]))),
        "p95_abs_j_lat": p95(s["j_lat"]), "max_abs_j_lat": float(np.max(np.abs(s["j_lat"]))),
        "max_abs_a_lon": float(np.max(np.abs(s["a_lon"]))),
    }


def summary_from_tick_csv(path: str | Path, window_s: float = DEFAULT_WINDOW_S) -> dict[str, float]:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    t = [float(r["t"]) for r in rows]
    return summary(t, [float(r["speed"]) for r in rows], [float(r["yaw"]) for r in rows], window_s)
