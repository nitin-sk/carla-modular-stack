"""perception/dataset_filters.py (Phase 4 dataset build, D-051): the frame filters and label targets. Written before
the code.

Object rows use perception.collect_data.OBJ_DTYPE (ego frame: f forward, r right, metres; yaw relative to the ego).
"""

import math

import numpy as np
import pytest

from bev.rasterize import GridSpec
from perception.collect_data import OBJ_DTYPE
from perception.dataset_filters import (
    ego_contact,
    implausible_speed,
    light_label_keep,
    masked_bce_with_logits,
    object_targets,
)


def _objs(rows):
    """rows: (id, kind, f, r, yaw, length, width, n_points)"""
    return np.array([(i, k, f, r, y, L, W, 0.0, 0.0, n) for i, k, f, r, y, L, W, n in rows], dtype=OBJ_DTYPE)


# ---- contact filter ---------------------------------------------------------------------------------------------------
def test_contact_is_true_box_overlap_not_a_neighbour_in_the_next_lane():
    assert ego_contact(_objs([(1, 0, 4.8, 0.2, 0.0, 5.2, 2.1, 900)]))  # car pushed ahead: rear bumper 0.15 m into us
    assert not ego_contact(_objs([(1, 0, 0.0, 3.5, 0.0, 4.9, 2.1, 900)]))  # car level with us in the next lane
    assert not ego_contact(_objs([(1, 0, 5.5, 0.0, 0.0, 5.2, 2.1, 900)]))  # 0.45 m gap
    assert ego_contact(_objs([(1, 0, 3.4, 1.6, math.radians(45), 4.6, 2.0, 900)]))  # rotated corner into our nose
    assert not ego_contact(_objs([]))


# ---- (a) visibility filter: invisible objects are IGNORED in the loss, never background --------------------------------
def test_objects_under_the_point_threshold_are_masked_out_not_background():
    spec = GridSpec()
    objs = _objs([(1, 0, 10.0, 0.0, 0.0, 4.0, 2.0, 120),  # visible car 10 m ahead
                   (2, 0, 30.0, -6.0, 0.0, 4.0, 2.0, 2),  # occluded car: 2 points
                   (3, 1, 6.0, 4.0, 0.0, 0.5, 0.5, 0)])  # unseen pedestrian
    target, ignore = object_targets(objs, spec, min_points=5)
    assert target.shape == ignore.shape == (2, spec.height, spec.width)
    row = lambda f: int(spec.ego_row - f / spec.res)
    col = lambda r: int(spec.ego_col + r / spec.res)
    assert target[0, row(10.0), col(0.0)] == 1 and ignore[0, row(10.0), col(0.0)] == 0
    assert target[0, row(30.0), col(-6.0)] == 0 and ignore[0, row(30.0), col(-6.0)] == 1
    assert target[1, row(6.0), col(4.0)] == 0 and ignore[1, row(6.0), col(4.0)] == 1  # ≥ 1 m footprint like the oracle
    assert ignore[0].sum() > 0 and ignore[1].sum() >= 4  # 1 m x 1 m at 0.5 m/cell
    assert target[:, row(50.0), col(8.0)].tolist() == [0, 0] and ignore[:, row(50.0), col(8.0)].tolist() == [0, 0]


def test_visible_label_wins_where_a_visible_and_an_invisible_box_overlap():
    spec = GridSpec()
    objs = _objs([(1, 0, 10.0, 0.0, 0.0, 4.0, 2.0, 50), (2, 0, 11.0, 0.5, 0.0, 4.0, 2.0, 1)])
    target, ignore = object_targets(objs, spec)
    assert not np.any((target == 1) & (ignore == 1))


def test_masked_bce_ignores_masked_cells_entirely():
    torch = pytest.importorskip("torch")
    logits = torch.tensor([[[[5.0, -5.0], [5.0, 0.0]]]])  # (B, C, H, W)
    target = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    ignore = torch.tensor([[[[0.0, 0.0], [1.0, 0.0]]]])  # cell (1,0): confident "object" on a masked cell
    full = masked_bce_with_logits(logits, target, torch.zeros_like(ignore))
    masked = masked_bce_with_logits(logits, target, ignore)
    assert masked < full  # the masked cell's large penalty is gone
    expected = torch.nn.functional.binary_cross_entropy_with_logits(
        torch.tensor([5.0, -5.0, 0.0]), torch.tensor([1.0, 0.0, 1.0]))  # mean over the 3 unmasked cells only
    assert masked.item() == pytest.approx(expected.item(), rel=1e-5)


# ---- (b) implausible ego speed -----------------------------------------------------------------------------------------
def test_implausible_speed_flags_overspeed_and_jumps_between_saved_frames():
    speed = np.array([8.0, 8.2, 22.4, 8.1, 8.0, 12.0, 0.0])
    limit = np.array([8.33, 8.33, 8.33, 8.33, 8.33, 8.33, np.nan])
    bad = implausible_speed(speed, limit, max_ratio=1.5, max_jump=5.0)
    # 22.4 > 1.5 x 8.33 and jumps in; 8.1 jumps back out of it; 12.0 < 12.5 and jumps by 4.0: fine;
    # 0.0 jumps by 12 (unknown limit: only the jump test applies)
    assert bad.tolist() == [False, False, True, True, False, False, True]
    assert implausible_speed(np.array([]), np.array([])).tolist() == []


# ---- (d) light labels: CARLA's hero light near the stop line is the truth for the whole approach -----------------------
def test_light_label_keep_drops_direct_disagreements_and_propagates_back_over_the_approach():
    route = [None, 7, 7, 7, 7, 9, 9, 9, 9]
    hero = [None, None, None, None, 8, None, None, 9, None]
    # frame 4: hero says 8, route says 7 -> drop; frames 1-3 are the same approach (route 7, no other hero light) -> drop
    # frames 5-8: route 9, hero confirms 9 at frame 7 -> keep; frame 0 has no light label at all -> keep
    assert light_label_keep(route, hero).tolist() == [True, False, False, False, False, True, True, True, True]


def test_light_propagation_stops_at_the_previous_confirmed_light_and_at_unlabelled_frames():
    route = [5, 5, None, 7, 7, 7]
    hero = [5, None, None, None, None, 8]
    # back from frame 5 (truth 8): frames 4, 3 dropped; frame 2 has no route light -> approach starts there
    assert light_label_keep(route, hero).tolist() == [True, True, True, False, False, False]
    route = [6, 6, 6]
    hero = [6, None, 8]  # frame 1 is between a confirmed 6 and a confirmed 8: propagation from 8 stops at frame 0's 6
    assert light_label_keep(route, hero).tolist() == [True, False, False]
