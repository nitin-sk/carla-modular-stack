"""Frame filters and label targets for the learned-BEV dataset build (Phase 4, D-051).

Why each exists:
  - ego_contact: B0 (the source A/C driver) drives into cars and keeps pushing them; those frames teach "a car
    inside our footprint" and are dropped.
  - object_targets: the visibility filter. Objects with < min_points LiDAR points are IGNORED in the loss (masked
    out), never labelled background: telling the net "nothing here" where a car is merely occluded would teach it
    to miss cars. Recall is still evaluated against all objects, so occlusion shows up as a failure cause.
  - implausible_speed: collisions can fling the ego (one Town01 frame logged 22.4 m/s on a 8.3 m/s road); the
    half-sweep merge assumes plausible motion, so those frames' LiDAR is smeared.
  - light_label_keep: the route-based light label can pick the wrong light far from the junction; CARLA's own
    "light affecting the hero" is only known near the stop line, and is then the truth for the whole approach.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from bev.rasterize import GridSpec, ego_to_grid, fill_convex

EGO_HALF_LENGTH, EGO_HALF_WIDTH = 2.45, 1.05  # lincoln.mkz_2020 bounding-box extent (the leaderboard ego)
MIN_FOOTPRINT_M = 1.0  # pedestrians/cyclists drawn at least 1 m x 1 m, as in bev/oracle.py


def _corners(f: float, r: float, yaw: float, hl: float, hw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    loc = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]])
    return np.stack([f + c * loc[:, 0] - s * loc[:, 1], r + s * loc[:, 0] + c * loc[:, 1]], axis=1)


def _overlap(a: np.ndarray, b: np.ndarray) -> bool:
    """Separating-axis test for two convex quads: they are disjoint iff some edge normal separates them."""
    for poly in (a, b):
        for i in range(4):
            e = poly[(i + 1) % 4] - poly[i]
            ax = np.array([-e[1], e[0]])
            pa, pb = a @ ax, b @ ax
            if pa.max() < pb.min() or pb.max() < pa.min():
                return False
    return True


_EGO = _corners(0.0, 0.0, 0.0, EGO_HALF_LENGTH, EGO_HALF_WIDTH)


def ego_contact(objects: np.ndarray) -> bool:
    """True if any vehicle/pedestrian/cyclist footprint overlaps the ego's."""
    for o in objects:
        if int(o["kind"]) > 2 or math.hypot(o["f"], o["r"]) > 8.0:
            continue
        if _overlap(_EGO, _corners(float(o["f"]), float(o["r"]), float(o["yaw"]), o["length"] / 2, o["width"] / 2)):
            return True
    return False


def object_targets(objects: np.ndarray, spec: GridSpec, min_points: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """(target, ignore), each (2, H, W) float32: channel 0 vehicles, 1 pedestrians + cyclists. Visible objects
    (>= min_points) are 1 in target; the rest are 1 in ignore. Where both overlap, the visible label wins."""
    target = np.zeros((2, spec.height, spec.width), np.float32)
    ignore = np.zeros_like(target)
    for o in objects:
        kind = int(o["kind"])
        if kind > 2:
            continue
        ch = 0 if kind == 0 else 1
        L, W = float(o["length"]), float(o["width"])
        if ch == 1:
            L, W = max(L, MIN_FOOTPRINT_M), max(W, MIN_FOOTPRINT_M)
        poly = ego_to_grid(_corners(float(o["f"]), float(o["r"]), float(o["yaw"]), L / 2, W / 2), spec)
        fill_convex(target[ch] if int(o["n_points"]) >= min_points else ignore[ch], [poly])
    ignore[target > 0] = 0.0
    return target, ignore


def masked_bce_with_logits(logits, target, ignore, pos_weight=None):
    """Mean binary cross-entropy over the cells that are NOT ignored (torch tensors (B, C, H, W)). pos_weight: one
    factor per channel on the positive term (rare pedestrians, D-052)."""
    import torch.nn.functional as F

    keep = 1.0 - ignore
    pw = None if pos_weight is None else pos_weight.to(logits.device, logits.dtype).view(1, -1, 1, 1)
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none", pos_weight=pw)
    return (loss * keep).sum() / keep.sum().clamp(min=1.0)


def implausible_speed(speed: np.ndarray, speed_limit: np.ndarray, max_ratio: float = 1.5,
                      max_jump: float = 5.0) -> np.ndarray:
    """Per saved frame (one episode, in time order): speed > max_ratio x limit (where the limit is known), or a
    change > max_jump [m/s] from the previous saved frame (0.5 s apart at 2 Hz: > 10 m/s², beyond braking)."""
    speed = np.asarray(speed, float)
    limit = np.asarray(speed_limit, float)
    bad = np.zeros(len(speed), bool)
    if not len(speed):
        return bad
    with np.errstate(invalid="ignore"):
        bad |= np.nan_to_num(speed > max_ratio * limit, nan=False).astype(bool)
    bad[1:] |= np.abs(np.diff(speed)) > max_jump
    return bad


def light_label_keep(route_ids: Sequence, hero_ids: Sequence) -> np.ndarray:
    """Keep mask over one episode's saved frames (time order). A frame is dropped if CARLA's hero light disagrees
    with the route label, or if it lies on the approach to a hero-confirmed light h but carries a different route
    light: walking back from h, the approach ends at a frame with no route light or one with another hero light."""
    n = len(route_ids)
    keep = np.ones(n, bool)
    for i in range(n):
        h = hero_ids[i]
        if h is None:
            continue
        if route_ids[i] != h:
            keep[i] = False
        j = i - 1
        while j >= 0 and route_ids[j] is not None and hero_ids[j] in (None, h):
            if route_ids[j] != h:
                keep[j] = False
            j -= 1
    return keep
