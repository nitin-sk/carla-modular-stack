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

B4 options (D-051 section 6, D-053; defaults keep the behaviour above):
  - init_velocity="zero" + velocity_after_hits=3 (fix 1): the two-point difference of 0.15 m-noisy positions 0.05 s
    apart has σ ≈ 4 m/s, a phantom speed that the safety layer turns into braking. Instead start at 0 with a large
    covariance (the filter then forms a least-squares fit over the hits) and report the track as static until it
    has 3 hits.
  - no_reverse (with fix 3): the CA filter overshoots a hard stop (it keeps braking past zero, by 2-3 m/s on the
    synthetic −20 m/s² stop); a vehicle's velocity against its established direction of travel is clamped to 0.
  - motion="ca" (fix 3): state [x, y, vx, vy, ax, ay] with white-jerk process noise, so the speed follows CARLA's
    near-instant queue stops (−15 to −25 m/s², KI-5) instead of lagging behind a constant-velocity model. The
    acceleration decays towards 0 with time constant tau_a (a Singer model): without it the filter keeps braking
    after the car has stopped and the speed overshoots below zero (a phantom reversing lead).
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
    motion: str = "cv"  # "cv" | "ca" (B4)
    sigma_j: float = 10.0  # [m/s³] CA white-jerk noise: synthetic sweep 10-60 (D-053); lowest jitter, stop lag ≤ 0.1 s
    tau_a: float = 1.0  # [s] CA acceleration decay time constant
    init_velocity: str = "two_point"  # "two_point" | "zero" (B4)
    velocity_after_hits: int = 0  # report velocity 0 until a track has this many hits (B4: 3)
    no_reverse: bool = False  # vehicles: a velocity against the established direction of travel is clamped to 0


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
    heading: np.ndarray | None = None  # unit direction of travel, set once the track moves at > 1 m/s


class MultiObjectTracker:
    def __init__(self, cfg: TrackerConfig):
        self.cfg = cfg
        self.tracks: list[_T] = []
        self._ids = itertools.count(1)
        self.n = 6 if cfg.motion == "ca" else 4  # state: x, y, vx, vy[, ax, ay]
        self.H = np.zeros((2, self.n))
        self.H[0, 0] = self.H[1, 1] = 1.0
        self.R = np.eye(2) * cfg.sigma_z ** 2

    def _predict(self, tr: _T, t: float) -> None:
        dt = t - tr.t
        if dt <= 0:
            return
        if self.n == 4:
            F1 = np.array([[1.0, dt], [0.0, 1.0]])
            q = self.cfg.sigma_a ** 2
            # discrete white-acceleration noise for one axis: [[dt⁴/4, dt³/2], [dt³/2, dt²]]·q
            G = np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]]) * q
            axes = ([0, 2], [1, 3])
        else:
            al = math.exp(-dt / self.cfg.tau_a)
            F1 = np.array([[1.0, dt, dt * dt / 2], [0.0, 1.0, dt], [0.0, 0.0, al]])
            q = self.cfg.sigma_j ** 2
            # discrete white-jerk noise for one axis (position, velocity, acceleration)
            G = np.array([[dt ** 5 / 20, dt ** 4 / 8, dt ** 3 / 6], [dt ** 4 / 8, dt ** 3 / 3, dt ** 2 / 2],
                          [dt ** 3 / 6, dt ** 2 / 2, dt]]) * q
            axes = ([0, 2, 4], [1, 3, 5])
        F, Q = np.eye(self.n), np.zeros((self.n, self.n))
        for ax in axes:
            F[np.ix_(ax, ax)] = F1
            Q[np.ix_(ax, ax)] = G
        tr.x = F @ tr.x
        tr.P = F @ tr.P @ F.T + Q
        tr.t = t

    def _update(self, tr: _T, d: Detection, t: float) -> None:
        if self.cfg.init_velocity == "two_point" and not tr.init_v and tr.first is not None and t > tr.first[2]:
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
            tr.P = (np.eye(self.n) - K @ self.H) @ tr.P
        tr.det, tr.hits, tr.misses = d, tr.hits + 1, 0
        if self.cfg.no_reverse and d.kind == "vehicle":
            v = tr.x[2:4]
            sp = float(np.hypot(*v))
            if tr.heading is not None and float(v @ tr.heading) < 0.0:
                # overshoot of a hard stop: the car has stopped, it isn't reversing towards us
                tr.x[2:] = 0.0
            elif sp > 1.0 and tr.hits >= self.cfg.velocity_after_hits:
                tr.heading = v / sp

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
                # velocity (and acceleration) unknown: large prior variance
                P0 = np.diag([c.sigma_z ** 2] * 2 + [10.0 ** 2] * 2 + [10.0 ** 2] * (self.n - 4))
                self.tracks.append(_T(id=next(self._ids), x=np.r_[d.x, d.y, np.zeros(self.n - 2)], P=P0, det=d, t=t,
                                      first=(d.x, d.y, t)))
        self.tracks = [tr for tr in self.tracks if tr.misses <= c.max_misses]
        out = []
        for tr in self.tracks:
            if tr.hits < c.confirm_hits:
                continue
            vx, vy = (float(tr.x[2]), float(tr.x[3])) if tr.hits >= c.velocity_after_hits else (0.0, 0.0)
            out.append(Track(id=tr.id, x=float(tr.x[0]), y=float(tr.x[1]), vx=vx, vy=vy, length=tr.det.length,
                             width=tr.det.width, kind=tr.det.kind, yaw=tr.det.yaw))
        return out
