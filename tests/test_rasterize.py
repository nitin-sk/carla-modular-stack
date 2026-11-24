"""BEV geometry: CARLA's left-handed frame → ego-up grid (bev/rasterize.py). Every direction is checked explicitly."""

import math

import numpy as np
import pytest

from bev.rasterize import (
    GridSpec,
    box_corners,
    draw_polylines,
    fill_convex,
    grid_to_ego,
    world_to_ego,
    world_to_grid,
)

SPEC = GridSpec()  # 0.5 m/cell, 160 × 96, 16 m behind → ego_row 128, ego_col 48


def test_spec_numbers():
    assert SPEC.ego_row == 128 and SPEC.ego_col == 48
    assert SPEC.ego_row * SPEC.res == 64.0  # metres visible ahead


@pytest.mark.parametrize("yaw_deg, world_offset, expect_fr", [
    (0, (10, 0), (10, 0)),      # facing +x: +x is ahead
    (0, (0, 2), (0, 2)),        # CARLA +y is to the RIGHT
    (90, (0, 10), (10, 0)),     # facing +y (yaw +90° = turned right): +y is ahead
    (90, (10, 0), (0, -10)),    # … and +x is now to the LEFT
    (180, (-5, 0), (5, 0)),
    (-90, (3, 0), (0, 3)),      # facing −y: +x is to the right
])
def test_world_to_ego_left_handed(yaw_deg, world_offset, expect_fr):
    fr = world_to_ego(np.array([world_offset]) + (100.0, -50.0), 100.0, -50.0, math.radians(yaw_deg))
    assert fr[0] == pytest.approx(expect_fr, abs=1e-9)


def test_ahead_is_up_and_right_is_right():
    rc = world_to_grid(np.array([[10.0, 0.0], [0.0, 2.0], [-4.0, 0.0]]), 0, 0, 0.0, SPEC)
    assert rc[0] == pytest.approx((128 - 20, 48))   # 10 m ahead → 20 rows up
    assert rc[1] == pytest.approx((128, 48 + 4))    # 2 m right → 4 cols right
    assert rc[2] == pytest.approx((128 + 8, 48))    # 4 m behind → 8 rows down


def test_grid_round_trip():
    fr = np.array([[12.3, -4.5], [0.0, 0.0], [-10.0, 20.0]])
    rc = world_to_grid(fr, 0, 0, 0.0, SPEC)
    assert grid_to_ego(rc, SPEC) == pytest.approx(fr)


def test_box_corners_rotate_clockwise_in_carla_frame():
    c = box_corners(0, 0, math.radians(90), 2.0, 1.0)  # facing +y
    # facing +y in CARLA's left-handed frame, "right" is −x: front-right corner = (−1, +2)
    assert c[0] == pytest.approx((-1.0, 2.0))
    fr = world_to_ego(c, 0, 0, math.radians(90))
    assert sorted(map(tuple, np.round(fr, 9))) == sorted([(2, 1), (2, -1), (-2, -1), (-2, 1)])


def test_fill_box_ahead_covers_expected_cells():
    ch = np.zeros((SPEC.height, SPEC.width), np.float32)
    # a 4 m × 2 m car centred 10 m ahead, aligned with the ego
    poly = world_to_grid(box_corners(10.0, 0.0, 0.0, 2.0, 1.0), 0, 0, 0.0, SPEC)
    fill_convex(ch, [poly])
    rows, cols = np.nonzero(ch)
    assert rows.min() == 128 - 24 and rows.max() == 128 - 17   # 8 m to 12 m ahead → rows 104..111 (exactly 8)
    assert cols.min() == 46 and cols.max() == 49               # −1 m to +1 m → cols 46..49
    assert ch.sum() == 8 * 4                                    # 4 m / 0.5 × 2 m / 0.5 cells


def test_offgrid_polygon_is_clipped_not_wrapped():
    ch = np.zeros((SPEC.height, SPEC.width), np.float32)
    poly = world_to_grid(box_corners(200.0, 0.0, 0.0, 2.0, 1.0), 0, 0, 0.0, SPEC)
    fill_convex(ch, [poly])
    assert ch.sum() == 0


def test_polyline_draws_thin_line():
    ch = np.zeros((SPEC.height, SPEC.width), np.float32)
    line = world_to_grid(np.array([[0.0, 0.0], [20.0, 0.0]]), 0, 0, 0.0, SPEC)
    draw_polylines(ch, [line], width_cells=1.2)
    rows, _ = np.nonzero(ch)
    # 1-cell-wide line along col boundary 48.0: centres 47.5/48.5 are 0.5 cells away → on the edge; use 1.2 cells
    assert rows.min() == 88 and rows.max() == 127


def test_rotated_box_area_is_preserved():
    ch = np.zeros((SPEC.height, SPEC.width), np.float32)
    poly = world_to_grid(box_corners(10.0, 3.0, math.radians(30), 2.4, 1.0), 0, 0, 0.0, SPEC)
    fill_convex(ch, [poly])
    assert ch.sum() * SPEC.res**2 == pytest.approx(4.8 * 2.0, rel=0.1)   # area within 10 % at 0.5 m cells
