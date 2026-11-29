"""LiDAR -> BEV pillar features on the oracle's grid (Phase 4, D-052).

Each 0.5 m cell is a "pillar": every point that falls in it, whatever its height, is summarised by a few numbers.
Why these: a car is a dense blob 0.2-2 m high; a pedestrian a small, tall, sparse one; the ground (z < 0.2 m) tells
the net where the LiDAR could see (no ground hits behind a car = occlusion shadow). Counts are log-scaled because
density falls with range squared (a car at 5 m has ~3,000 points, at 40 m ~15).

Input points: (N, 4) [f, r, z, intensity] in the ego frame, z above the ego's ground (perception/collect_data.py).
"""

from __future__ import annotations

import numpy as np

from bev.rasterize import GridSpec

FEATURES = ("log_count", "log_ground", "log_low", "log_mid", "log_high", "max_z", "mean_intensity")
N_FEATURES = len(FEATURES)
Z_MIN, Z_MAX = -0.5, 4.0  # drop points far below the road (noise) and above roofs/trees beyond a bus
BANDS = (0.2, 1.0, 2.0)  # ground < 0.2 <= low < 1.0 <= mid < 2.0 <= high


def pillar_features(points: np.ndarray, spec: GridSpec) -> np.ndarray:
    """(N_FEATURES, H, W) float32."""
    H, W = spec.height, spec.width
    out = np.zeros((N_FEATURES, H * W), np.float32)
    p = np.asarray(points, np.float32)
    if len(p) == 0:
        return out.reshape(N_FEATURES, H, W)
    row = np.floor(spec.ego_row - p[:, 0] / spec.res).astype(np.int64)
    col = np.floor(spec.ego_col + p[:, 1] / spec.res).astype(np.int64)
    z = p[:, 2]
    ok = (row >= 0) & (row < H) & (col >= 0) & (col < W) & (z >= Z_MIN) & (z < Z_MAX)
    idx, z, inten = row[ok] * W + col[ok], z[ok], p[ok, 3]
    n = H * W
    count = np.bincount(idx, minlength=n).astype(np.float32)
    out[0] = np.log1p(count)
    g, lo, mi = BANDS
    for k, sel in enumerate((z < g, (z >= g) & (z < lo), (z >= lo) & (z < mi), z >= mi), start=1):
        out[k] = np.log1p(np.bincount(idx[sel], minlength=n))
    above = z >= g
    mz = np.zeros(n, np.float32)
    np.maximum.at(mz, idx[above], z[above])
    out[5] = mz
    out[6] = np.bincount(idx, weights=inten, minlength=n) / np.maximum(count, 1.0)
    return out.reshape(N_FEATURES, H, W)
