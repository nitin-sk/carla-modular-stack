"""Offline evaluation of the learned BEV (Phase 4 step 5, D-052).

Two views, because they answer different questions:
  - per-channel IoU (cell level): how well the grid matches the label; ignored (occluded-object) cells excluded.
  - object level, by distance band: recall = share of objects whose footprint is at least `cover` predicted
    (against ALL objects, so occlusion shows up as misses, and against the visible ones the net was trained on);
    precision = share of predicted blobs (connected components) that touch a real object of that class (any
    object, visible or not, dilated by one cell for the half-sweep smear: a blob on an occluded car is not a ghost).
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from bev.rasterize import GridSpec, ego_to_grid, fill_convex, grid_to_ego
from perception.dataset_filters import MIN_FOOTPRINT_M, _corners

CHANNELS = ("vehicles", "pedestrians")
BANDS = ((0, 10), (10, 20), (20, 40), (40, 64))


def channel_of(kind: int) -> int | None:
    return 0 if kind == 0 else 1 if kind in (1, 2) else None


def channel_iou(pred: np.ndarray, tgt: np.ndarray, ignore: np.ndarray) -> tuple[int, int]:
    """(intersection, union) over the cells that are not ignored; sum these over frames, then divide."""
    keep = ~ignore.astype(bool)
    p, t = pred.astype(bool) & keep, tgt.astype(bool) & keep
    return int(np.count_nonzero(p & t)), int(np.count_nonzero(p | t))


def footprint(o, spec: GridSpec) -> np.ndarray:
    L, W = float(o["length"]), float(o["width"])
    if channel_of(int(o["kind"])) == 1:
        L, W = max(L, MIN_FOOTPRINT_M), max(W, MIN_FOOTPRINT_M)
    m = np.zeros((spec.height, spec.width), np.float32)
    fill_convex(m, [ego_to_grid(_corners(float(o["f"]), float(o["r"]), float(o["yaw"]), L / 2, W / 2), spec)])
    return m > 0


def _band(d: float, bands) -> str | None:
    for lo, hi in bands:
        if lo <= d < hi:
            return f"{lo}-{hi}"
    return None


def object_metrics(pred: np.ndarray, objects: np.ndarray, spec: GridSpec, bands=BANDS, min_points: int = 5,
                   cover: float = 0.25) -> dict:
    """pred: (2, H, W) bool. Returns {channel: {recall_all|recall_visible|recall_any_channel|precision:
    {band: (hits, total)}}}; recall_any_channel counts an object found in either channel (against all objects)."""
    keys = [f"{lo}-{hi}" for lo, hi in bands]
    out = {c: {k: {b: (0, 0) for b in keys} for k in ("recall_all", "recall_visible", "recall_any_channel", "precision")} for c in CHANNELS}

    def add(ch, kind, band, hit):
        h, n = out[CHANNELS[ch]][kind][band]
        out[CHANNELS[ch]][kind][band] = (h + int(hit), n + 1)

    union = np.zeros((2, spec.height, spec.width), bool)
    for o in objects:
        ch = channel_of(int(o["kind"]))
        if ch is None:
            continue
        fp = footprint(o, spec)
        n = int(fp.sum())
        if n == 0:
            continue  # outside the grid
        union[ch] |= fp
        band = _band(math.hypot(float(o["f"]), float(o["r"])), bands)
        if band is None:
            continue
        hit = int(np.count_nonzero(pred[ch][fp])) >= max(1, math.ceil(cover * n))
        add(ch, "recall_all", band, hit)
        any_hit = int(np.count_nonzero((pred[0] | pred[1])[fp])) >= max(1, math.ceil(cover * n))
        add(ch, "recall_any_channel", band, any_hit)  # e.g. a pedestrian seen as a vehicle is still an obstacle
        if int(o["n_points"]) >= min_points:
            add(ch, "recall_visible", band, hit)
    for ch in range(2):
        lab, k = ndimage.label(pred[ch], structure=np.ones((3, 3)))
        if k == 0:
            continue
        near = ndimage.binary_dilation(union[ch], iterations=1)
        cents = ndimage.center_of_mass(pred[ch], lab, range(1, k + 1))
        touches = ndimage.maximum(near, lab, range(1, k + 1))
        for (r, c), t in zip(cents, np.atleast_1d(touches)):
            f, rr = grid_to_ego(np.array([[r + 0.5, c + 0.5]]), spec)[0]
            band = _band(math.hypot(f, rr), bands)
            if band is not None:
                add(ch, "precision", band, bool(t))
    return out


def merge(acc: dict | None, m: dict) -> dict:
    if acc is None:
        return m
    for c, mc in m.items():
        for k, mk in mc.items():
            for b, (h, n) in mk.items():
                h0, n0 = acc[c][k][b]
                acc[c][k][b] = (h0 + h, n0 + n)
    return acc
