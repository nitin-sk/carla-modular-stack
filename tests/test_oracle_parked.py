"""Leaderboard parked cars (static.prop.mesh) get measured dims, long axis along the yaw (D-034)."""
from bev.parked import PARKED_MESH_HALF_DIMS, parked_half_dims


def test_known_parked_mesh_uses_the_measured_model_dims():
    p = "/Game/Carla/Static/Car/4Wheeled/ParkedVehicles/NissanPatrol2021/SM_NissanPatrol2021_parked.SM_NissanPatrol2021_parked"
    assert parked_half_dims(p, 1.51, 2.28) == PARKED_MESH_HALF_DIMS["NissanPatrol2021"] == (2.50, 0.97)


def test_every_known_parked_car_is_longer_than_wide_and_car_sized():
    for hl, hw in PARKED_MESH_HALF_DIMS.values():
        assert 1.8 < hl < 2.7 and 0.7 < hw < 1.0


def test_unknown_mesh_falls_back_to_the_long_axis_as_length():
    assert parked_half_dims("/Game/Something/Else", 1.3, 2.1) == (2.1, 1.3)
