"""Multi-object tracker (Phase 3 task 1): detections (positions, boxes, no velocity) → Tracks with velocity.

Why: the planner's prediction and the safety layer's TTC need every object's velocity. The oracle BEV reads it from
the simulator (B1–B3). A learned BEV (B4/B5) gives occupancy only, so velocity must be *estimated* from how detections
move between ticks. That is this module.

Method (the classic, explainable baseline; docs/concepts/ttc_safety.md):
  1. Predict every track forward to the new timestamp with a constant-velocity (CV) Kalman filter,
     state [x, y, vx, vy]; process noise = white acceleration (σ_a), so velocity may change, slowly.
  2. Associate detections to tracks greedily by distance, nearest pair first, only within a gate and only between
     the same kind (a pedestrian never updates a car track).
  3. Update matched tracks with the measured position (measurement noise σ_z); unmatched detections start TENTATIVE
     tracks; unmatched tracks count a miss.
  4. Output CONFIRMED tracks (≥ `confirm_hits` hits; a single-frame false positive is never output) that have missed
     at most `max_misses` updates; delete the rest.
Velocity of a brand-new track is initialised from its first two detections (a one-step finite difference), not 0, so
a car that appears already moving does not read as stationary for its first second.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from core.types import Track


@dataclass(frozen=True)
class Detection:
    x: float
    y: float
    yaw: float
    length: float
    width: float
    kind: str


@dataclass
class TrackerConfig:
    sigma_a: float = 3.0  # [m/s²] white-acceleration process noise (CV model; braking at −8 is ~3σ)
    sigma_z: float = 0.15  # [m] position measurement noise (0.5 m BEV cells → ~0.15 m std)
    gate_m: float = 3.0  # [m] association gate around the predicted position
    confirm_hits: int = 2
    max_misses: int = 5  # 0.25 s at 20 Hz


@dataclass
class _T:
    id: int
    x: np.ndarray  # [x, y, vx, vy]
    P: np.ndarray
    det: Detection
    t: float
    hits: int = 1
    misses: int = 0
    first: tuple[float, float, float] | None = None  # (x, y, t) of the first detection
    init_v: bool = False  # velocity initialised from two detections


class MultiObjectTracker:
    def __init__(self, cfg: TrackerConfig):
        self.cfg = cfg
        self.tracks: list[_T] = []
        self._ids = itertools.count(1)
        self.H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        self.R = np.eye(2) * cfg.sigma_z ** 2

    def _predict(self, tr: _T, t: float) -> None:
        dt = t - tr.t
        if dt <= 0:
            return
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = self.cfg.sigma_a ** 2
        # discrete white-acceleration noise for one axis: [[dt⁴/4, dt³/2], [dt³/2, dt²]]·q
        G = np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]]) * q
        Q = np.zeros((4, 4))
        Q[np.ix_([0, 2], [0, 2])] = G
        Q[np.ix_([1, 3], [1, 3])] = G
        tr.x = F @ tr.x
        tr.P = F @ tr.P @ F.T + Q
        tr.t = t

    def _update(self, tr: _T, d: Detection, t: float) -> None:
        if not tr.init_v and tr.first is not None and t > tr.first[2]:
            # second detection: velocity by finite difference, then let the filter refine it
            dt = t - tr.first[2]
            tr.x = np.array([d.x, d.y, (d.x - tr.first[0]) / dt, (d.y - tr.first[1]) / dt])
            sv = 2 * self.cfg.sigma_z / dt
            tr.P = np.diag([self.cfg.sigma_z ** 2] * 2 + [sv ** 2] * 2)
            tr.init_v = True
        else:
            z = np.array([d.x, d.y])
            S = self.H @ tr.P @ self.H.T + self.R
            K = tr.P @ self.H.T @ np.linalg.inv(S)
            tr.x = tr.x + K @ (z - self.H @ tr.x)
            tr.P = (np.eye(4) - K @ self.H) @ tr.P
        tr.det, tr.hits, tr.misses = d, tr.hits + 1, 0

    def update(self, detections: list[Detection], t: float) -> list[Track]:
        c = self.cfg
        for tr in self.tracks:
            self._predict(tr, t)
        # greedy nearest-neighbour association within the gate, same kind only
        pairs = sorted(
            (math.hypot(d.x - tr.x[0], d.y - tr.x[1]), i, j)
            for i, tr in enumerate(self.tracks) for j, d in enumerate(detections)
            if d.kind == tr.det.kind
        )
        used_t, used_d = set(), set()
        for dist, i, j in pairs:
            if dist > c.gate_m:
                break
            if i in used_t or j in used_d:
                continue
            used_t.add(i)
            used_d.add(j)
            self._update(self.tracks[i], detections[j], t)
        for i, tr in enumerate(self.tracks):
            if i not in used_t:
                tr.misses += 1
        for j, d in enumerate(detections):
            if j not in used_d:
                P0 = np.diag([c.sigma_z ** 2] * 2 + [10.0 ** 2] * 2)  # velocity unknown until the second hit
                self.tracks.append(_T(id=next(self._ids), x=np.array([d.x, d.y, 0.0, 0.0]), P=P0, det=d, t=t,
                                      first=(d.x, d.y, t)))
        self.tracks = [tr for tr in self.tracks if tr.misses <= c.max_misses]
        return [
            Track(id=tr.id, x=float(tr.x[0]), y=float(tr.x[1]), vx=float(tr.x[2]), vy=float(tr.x[3]),
                  length=tr.det.length, width=tr.det.width, kind=tr.det.kind, yaw=tr.det.yaw)
            for tr in self.tracks if tr.hits >= c.confirm_hits
        ]
