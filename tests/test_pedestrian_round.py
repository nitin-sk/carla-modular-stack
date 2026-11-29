"""Pedestrian round (D-052): selection split, pedestrian pos_weight, either-channel recall. Written before the code."""

import math

import numpy as np
import pytest

from bev.rasterize import GridSpec
from perception.collect_data import OBJ_DTYPE
from perception.dataset import episode_group, selection_split
from perception.eval_iou import object_metrics


def test_episode_group_ties_source_a_seeds_of_the_same_route_together():
    a0 = "data/collect/A/seed0/part01/frames/RouteScenario_5_rep0_Town12_AccidentTwoWays_1_2_11_28_13_23_02/000100.npz"
    a1 = "data/collect/A/seed1/part01/frames/RouteScenario_5_rep0_Town12_AccidentTwoWays_1_2_11_29_02_10_44/000300.npz"
    b = "data/collect/B/seed0/frames/Town01_s0_ep003/000040.npz"
    assert episode_group(a0) == episode_group(a1) == "A:RouteScenario_5"
    assert episode_group(b) == "B:Town01_s0_ep003"


def test_selection_split_holds_out_whole_groups_per_stratum():
    index = []
    for r in range(20):  # 20 A routes in Town12, 2 seeds each, 10 frames each
        for s in (0, 1):
            index += [{"path": f"data/collect/A/seed{s}/p/frames/RouteScenario_{r}_rep0_Town12_X_{s}/{t:06d}.npz",
                       "source": "A", "town": "Town12"} for t in range(10)]
    for town in ("Town01", "Town02"):
        for e in range(10):
            index += [{"path": f"data/collect/B/seed0/frames/{town}_s0_ep{e:03d}/{t:06d}.npz", "source": "B",
                       "town": town} for t in range(10)]
    sel = selection_split(index, frac=0.1, seed=0)
    groups_sel = {episode_group(r["path"]) for r, s in zip(index, sel) if s}
    groups_tr = {episode_group(r["path"]) for r, s in zip(index, sel) if not s}
    assert not groups_sel & groups_tr  # no group on both sides (A's two seeds stay together)
    for src, town, n in (("A", "Town12", 20), ("B", "Town01", 10), ("B", "Town02", 10)):
        k = sum(1 for g in groups_sel if g.startswith(src) and any(
            episode_group(r["path"]) == g and r["town"] == town for r in index))
        assert k == max(1, round(0.1 * n))
    assert (selection_split(index, 0.1, 0) == sel).all()  # deterministic


def test_pedestrian_pos_weight_scales_only_the_positive_pedestrian_term():
    torch = pytest.importorskip("torch")
    from perception.dataset_filters import masked_bce_with_logits

    logits = torch.zeros(1, 2, 1, 2)
    target = torch.tensor([[[[1.0, 0.0]], [[1.0, 0.0]]]])
    ign = torch.zeros_like(target)
    base = masked_bce_with_logits(logits, target, ign)
    w = masked_bce_with_logits(logits, target, ign, pos_weight=torch.tensor([1.0, 5.0]))
    # 4 cells of log 2 each -> base; with the pedestrian positive x5: (1 + 1 + 5 + 1) / 4 x log 2
    assert base.item() == pytest.approx(math.log(2))
    assert w.item() == pytest.approx(8 / 4 * math.log(2))


def test_pedestrian_predicted_as_vehicle_counts_in_either_channel_recall():
    spec = GridSpec()
    objs = np.array([(1, 1, 8.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 40)], dtype=OBJ_DTYPE)
    pred = np.zeros((2, spec.height, spec.width), bool)
    r, c = math.floor(spec.ego_row - 8.0 / spec.res), math.floor(spec.ego_col)
    pred[0, r - 1:r + 1, c - 1:c + 1] = True  # seen, but as a vehicle
    m = object_metrics(pred, objs, spec, bands=((0, 20),))
    assert m["pedestrians"]["recall_all"]["0-20"] == (0, 1)
    assert m["pedestrians"]["recall_any_channel"]["0-20"] == (1, 1)
