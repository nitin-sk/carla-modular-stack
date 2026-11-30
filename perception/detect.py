"""From the learned grid to objects (Phase 4 step 6, D-051 section 6, D-053).

detections_from_grid: connected components of each thresholded channel. Vehicle blobs -> oriented boxes by PCA of
the cell centres (the major axis is the heading, ambiguous by 180°), sizes clamped to real car dimensions (a blob
cut by occlusion is still a whole car); single-cell specks are dropped. Pedestrian blobs -> 1 m x 1 m footprints at
the blob centre, as in the oracle.

attach_paths (tracker fix 2): lane-following prediction for tracked vehicles through the SAME function and speed
rule as the oracle (bev/oracle.py: vehicles at >= 0.5 m/s), so B3 -> B4 changes perception, not prediction (D-032).
The heading comes from the tracked velocity, which also resolves the box's 180° ambiguity.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable

import numpy as np
from scipy import ndimage

from bev.rasterize import GridSpec, grid_to_ego
from core.types import Track
from planning.tracking import Detection

CAR_LENGTH_M = (3.6, 12.0)  # small car .. bus (blobs of queued cars can merge: a bus-length cap, not more)
CAR_WIDTH_M = (1.7, 3.0)
PED_SIZE_M = 1.0
MIN_VEHICLE_CELLS = 3
# Blob boxes come out larger than the car: median (detected - true) on the selection split (ped_b, 10,355 matched
# vehicles with >= 20 points) was length +0.17 m, width +0.15 m; removed before clamping (D-053 step 7).
SIZE_BIAS_M = (0.17, 0.15)
MIN_PATH_SPEED = 0.5  # the oracle's rule for lane-following prediction


def _to_world(rc: np.ndarray, pose, spec: GridSpec) -> np.ndarray:
    fr = grid_to_ego(rc + 0.5, spec)  # cell centres
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([x + c * fr[:, 0] - s * fr[:, 1], y + s * fr[:, 0] + c * fr[:, 1]], axis=1)


def detections_from_grid(grid: np.ndarray, pose, spec: GridSpec, thr: float = 0.5) -> list[Detection]:
    """grid: (2, H, W) probabilities [vehicles, pedestrians] in the ego grid; pose: ego (x, y, yaw) in the world."""
    out: list[Detection] = []
    eight = np.ones((3, 3))
    lab, n = ndimage.label(grid[0] > thr, structure=eight)
    for k in range(1, n + 1):
        rc = np.argwhere(lab == k).astype(float)
        if len(rc) < MIN_VEHICLE_CELLS:
            continue
        w = _to_world(rc, pose, spec)
        ctr = w.mean(axis=0)
        evals, evecs = np.linalg.eigh(np.cov((w - ctr).T))
        major = evecs[:, np.argmax(evals)]
        yaw = math.atan2(major[1], major[0])
        u = (w - ctr) @ major
        v = (w - ctr) @ np.array([-major[1], major[0]])
        L = float(np.clip(u.max() - u.min() + spec.res - SIZE_BIAS_M[0], *CAR_LENGTH_M))
        W = float(np.clip(v.max() - v.min() + spec.res - SIZE_BIAS_M[1], *CAR_WIDTH_M))
        # the box centre is the middle of the blob's extent, not its mean (a half-occluded car is lopsided)
        cx = ctr + major * (u.max() + u.min()) / 2 + np.array([-major[1], major[0]]) * (v.max() + v.min()) / 2
        out.append(Detection(x=float(cx[0]), y=float(cx[1]), yaw=yaw, length=L, width=W, kind="vehicle"))
    lab, n = ndimage.label(grid[1] > thr, structure=eight)
    for k in range(1, n + 1):
        c = _to_world(np.argwhere(lab == k).astype(float), pose, spec).mean(axis=0)
        out.append(Detection(x=float(c[0]), y=float(c[1]), yaw=0.0, length=PED_SIZE_M, width=PED_SIZE_M,
                             kind="pedestrian"))
    return out


def attach_paths(tracks: list[Track], lane_paths_fn: Callable) -> list[Track]:
    """lane_paths_fn(x, y, yaw, speed) -> branches (or None); in the agent a closure over bev.prediction.lane_paths
    with the HD map, the ego's z, the horizon and the prediction config the oracle uses."""
    out = []
    for t in tracks:
        speed = math.hypot(t.vx, t.vy)
        if t.kind != "vehicle" or speed < MIN_PATH_SPEED:
            out.append(t)
            continue
        yaw = math.atan2(t.vy, t.vx)
        br = lane_paths_fn(t.x, t.y, yaw, speed)
        out.append(dataclasses.replace(t, yaw=yaw, paths=tuple(br) if br else ()))
    return out
