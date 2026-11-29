"""Phase 4 steps 3-5 (D-052): pillar features, light classes, object-level metrics. Written before the code.

Grid as bev/rasterize.py: row = ego_row - f / res, col = W/2 + r / res; cell index = floor of that.
"""

import math

import numpy as np

from bev.rasterize import GridSpec
from perception.collect_data import OBJ_DTYPE
from perception.dataset import LIGHT_CLASSES, light_class
from perception.eval_iou import channel_iou, object_metrics
from perception.pillars import N_FEATURES, pillar_features


def _cell(spec, f, r):
    return math.floor(spec.ego_row - f / spec.res), math.floor(spec.ego_col + r / spec.res)


def test_pillar_features_put_points_in_the_right_cell_and_height_band():
    spec = GridSpec()
    pts = np.array([[10.1, 2.1, 0.05, 0.5],  # ground hit
                    [10.2, 2.2, 0.5, 0.2],  # low band
                    [10.3, 2.3, 1.5, 0.4],  # mid band
                    [10.4, 2.4, 1.5, 0.4],
                    [-20.0, 0.0, 1.0, 0.1],  # behind the grid: dropped
                    [5.0, 40.0, 1.0, 0.1]], np.float32)  # beyond the side: dropped
    x = pillar_features(pts, spec)
    assert x.shape == (N_FEATURES, spec.height, spec.width) and x.dtype == np.float32
    rc = _cell(spec, 10.25, 2.25)
    assert all(_cell(spec, f, r) == rc for f, r in [(10.1, 2.1), (10.2, 2.2), (10.3, 2.3), (10.4, 2.4)])
    assert np.isclose(x[0][rc], np.log1p(4))  # all points
    assert np.allclose([x[k][rc] for k in range(1, 5)], [np.log1p(1), np.log1p(1), np.log1p(2), 0.0])  # ground/low/mid/high
    assert x[5][rc] == np.float32(1.5)  # max height above ground
    assert np.isclose(x[6][rc], (0.5 + 0.2 + 0.4 + 0.4) / 4)  # mean intensity
    assert np.count_nonzero(x[0]) == 1


def test_light_class_maps_states_to_stop_go_none():
    assert LIGHT_CLASSES == ("stop", "go", "none")
    assert light_class({"id": 3, "state": "red"}) == 0 and light_class({"id": 3, "state": "yellow"}) == 0
    assert light_class({"id": 3, "state": "green"}) == 1
    assert light_class({"id": None, "state": "none"}) == 2 and light_class({"id": 3, "state": "off"}) == 2


def _objs(rows):
    return np.array([(i, k, f, r, 0.0, L, W, 0.0, 0.0, n) for i, k, f, r, L, W, n in rows], dtype=OBJ_DTYPE)


def test_object_metrics_recall_vs_all_and_visible_and_blob_precision():
    spec = GridSpec()
    objs = _objs([(1, 0, 8.0, 0.0, 4.0, 2.0, 300),  # visible car, predicted
                  (2, 0, 30.0, 4.0, 4.0, 2.0, 1),  # occluded car, missed
                  (3, 1, 15.0, -3.0, 0.5, 0.5, 40)])  # visible pedestrian, missed
    pred = np.zeros((2, spec.height, spec.width), bool)
    r0, c0 = _cell(spec, 8.0, 0.0)
    pred[0, r0 - 3:r0 + 3, c0 - 1:c0 + 2] = True  # covers car 1
    r1, c1 = _cell(spec, 50.0, -10.0)
    pred[0, r1:r1 + 4, c1:c1 + 2] = True  # ghost car at ~50 m
    m = object_metrics(pred, objs, spec, bands=((0, 20), (20, 64)), min_points=5)
    v = m["vehicles"]
    assert v["recall_all"]["0-20"] == (1, 1) and v["recall_all"]["20-64"] == (0, 1)  # (detected, total)
    assert v["recall_visible"]["20-64"] == (0, 0)  # the occluded car isn't a visible target
    assert v["precision"]["0-20"] == (1, 1) and v["precision"]["20-64"] == (0, 1)  # (true blobs, blobs)
    assert m["pedestrians"]["recall_all"]["0-20"] == (0, 1) and m["pedestrians"]["precision"]["0-20"] == (0, 0)


def test_channel_iou_excludes_ignored_cells():
    pred = np.array([[1, 1, 0, 0]], bool)
    tgt = np.array([[1, 0, 0, 0]], bool)
    ign = np.array([[0, 1, 0, 0]], bool)  # the false positive sits on an ignored (occluded-object) cell
    assert channel_iou(pred, tgt, ign) == (1, 1)  # (intersection, union) -> IoU 1.0
    assert channel_iou(pred, tgt, np.zeros_like(ign)) == (1, 2)
