"""1-D braking-lead test of the safety layer (D-048 finding and update (a)). Offline, no CARLA.

Ego plan = keep v; a lead in our lane, `gap` m ahead (bumper to bumper), brakes at a_lead from t = 0; each 0.05 s
tick the ego applies the chosen profile's deceleration INSTANTLY. No PID lag and no planner, so these are the layer's
thresholds on their own, not the stack's: the real ones differ. The B3 tick logs' lead_gap_m / lead_speed columns are
the real measurement.

Prints, for each speed: the first override and the minimum bumper gap per start gap, and the crash onset = the
largest start gap (0.5 m scan, 0.5–40 m) that ends in contact; then the crash onset for gentler lead braking
(−3/−4/−6/−8 m/s²), which shows the cost of the −3.5 m/s² threshold (D-048 update (a, ii)).

Usage (repo root):
  python scripts/diag/braking_lead_1d.py            # with constant-acceleration prediction (D-048 update a)
  python scripts/diag/braking_lead_1d.py --no-ca    # the layer before (a): constant-velocity prediction only
  python scripts/diag/braking_lead_1d.py --threshold -1.0   # update (a) as first built (before (a, ii))
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core.types import BEV, EgoState, Track, Trajectory  # noqa: E402
from planning.safety import SafetyConfig, TTCSafetyLayer  # noqa: E402

ACC = {"plan": 0.0, "hold": 0.0, "yield": 2.0, "comfort": 4.0, "emergency": 8.0}
DT = 0.05


def straight_traj(x0: float, v0: float, length: float = 300.0) -> Trajectory:
    """Lattice-like output (speed sampled 0.5 s ahead, D-042) for a constant-speed plan along +x from x0."""
    t = np.arange(0.0, 5.0 + 1e-9, 0.1)
    vp = np.full_like(t, v0)
    xs = np.arange(-2.0, length, 0.5)
    return Trajectory(xy=np.column_stack([x0 + xs, np.zeros_like(xs)]), s=xs - xs[0], v=np.full(len(xs), v0),
                      info={"t_plan": t, "v_plan": vp, "s_plan": v0 * t})


def sim(gap: float, v: float, ca: bool, a_lead: float = 8.0, thr: float | None = None) -> tuple[tuple | None, float]:
    cfg = SafetyConfig(lead_accel_prediction=ca)
    if thr is not None:
        cfg.accel_threshold = thr
    layer = TTCSafetyLayer(cfg)
    xe, ve, xl, vl = 0.0, v, gap + 4.9, v
    first, gmin = None, math.inf
    for k in range(int(15 / DT)):
        t = k * DT
        lead = [Track(id=1, x=xl, y=0.0, vx=vl, vy=0.0, length=4.9, width=2.1, kind="vehicle")]
        b = BEV(grid=np.zeros((1, 10, 10), np.float32), resolution=0.5, channels=("vehicles",), objects=lead)
        layer.check(straight_traj(xe, ve), b, lead, EgoState(x=xe, y=0.0, yaw=0.0, speed=ve, t=t, speed_limit=13.9))
        p = layer.debug["safety_profile"]
        if p != "plan" and first is None:
            first = (round(t, 2), p)
        ve = max(ve - ACC[p] * DT, 0.0)
        xe += ve * DT
        vl = max(vl - a_lead * DT, 0.0)
        xl += vl * DT
        gmin = min(gmin, xl - xe - 4.9)
        if gmin < 0 or (ve == 0 and vl == 0):
            break
    return first, gmin


def crash_onset(v: float, ca: bool, a_lead: float = 8.0, thr: float | None = None) -> float | None:
    crash = [g for g in np.arange(0.5, 40.01, 0.5) if sim(g, v, ca, a_lead, thr)[1] < 0]
    return float(max(crash)) if crash else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ca", action="store_true", help="constant-velocity prediction only (before D-048 (a))")
    ap.add_argument("--threshold", type=float, default=None, help="accel_threshold [m/s²] (default: SafetyConfig's)")
    a = ap.parse_args()
    ca, thr = not a.no_ca, a.threshold
    shown = thr if thr is not None else SafetyConfig().accel_threshold
    print(f"constant-acceleration prediction for the braking lead: {'ON' if ca else 'OFF'}"
          + (f" (threshold {shown} m/s²)" if ca else ""))
    for v in (13.9, 8.3):
        print(f"== ego and lead at {v} m/s; lead brakes at -8 m/s² from t = 0")
        for g in (30, 22.9, 15, 10, 6, 3):
            f, m = sim(g, v, ca, thr=thr)
            print(f"  gap {g:5} m: first override {f}; min gap {'collision' if m < 0 else f'{m:.2f} m'}")
        on = crash_onset(v, ca, thr=thr)
        print(f"  crash onset: start gaps <= {on} m end in contact" if on else "  crash onset: none in 0.5-40 m")
    print("== crash onset [m] by lead deceleration (ego and lead at the same start speed)")
    for v in (13.9, 8.3):
        row = {al: crash_onset(v, ca, al, thr) for al in (3.0, 4.0, 6.0, 8.0)}
        print(f"  {v} m/s: " + ", ".join(f"-{al:g} m/s²: {on}" for al, on in row.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
