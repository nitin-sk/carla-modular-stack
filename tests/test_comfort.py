"""Unit tests for eval/comfort.py on synthetic trajectories with KNOWN accelerations and jerks."""

import numpy as np
import pytest

from eval.comfort import signals, summary


def t20(duration=20.0, dt=0.05):
    return np.arange(0.0, duration + 1e-9, dt)


def test_constant_longitudinal_jerk_is_recovered_exactly():
    # v(t) = 5 + 1.0 t + ½·0.8 t²  →  a = 1.0 + 0.8 t,  jerk = 0.8 m/s³ everywhere (incl. the edges).
    t = t20()
    v = 5 + 1.0 * t + 0.5 * 0.8 * t**2
    s = signals(t, v, np.zeros_like(t))
    assert np.allclose(s["j_lon"], 0.8, atol=1e-9)
    assert np.allclose(s["a_lon"], 1.0 + 0.8 * t, atol=1e-9)
    assert np.allclose(s["a_lat"], 0.0) and np.allclose(s["j_lat"], 0.0)


def test_circle_gives_v2_over_r_and_zero_lateral_jerk():
    # Constant speed 10 m/s on a circle of R = 50 m: yaw rate = v/R = 0.2 rad/s → a_lat = v²/R = 2.0 m/s².
    t = t20()
    v = np.full_like(t, 10.0)
    yaw = (10.0 / 50.0) * t
    s = signals(t, v, yaw)
    assert np.allclose(s["a_lat"], 2.0, atol=1e-9)
    assert np.allclose(s["j_lat"], 0.0, atol=1e-9)


def test_clothoid_gives_constant_lateral_jerk():
    # Curvature grows linearly with arc length: κ = c·s, s = v t. Then a_lat = v²κ = c v³ t and
    # j_lat = c v³. With v = 10 m/s and c = 0.001 1/m² → j_lat = 1.0 m/s³. Yaw = ∫κ ds = c (v t)² / 2.
    t = t20(10.0)
    v, c = 10.0, 0.001
    yaw = c * (v * t) ** 2 / 2
    s = signals(t, np.full_like(t, v), yaw)
    assert np.allclose(s["a_lat"], c * v**3 * t, atol=1e-9)
    assert np.allclose(s["j_lat"], 1.0, atol=1e-9)


def test_right_turn_is_positive_lateral_acceleration_in_carla_frame():
    # CARLA yaw increases when turning right, so a right turn gives a_lat > 0 (sign convention).
    t = t20(5.0)
    s = signals(t, np.full_like(t, 8.0), +0.3 * t)
    assert np.all(s["a_lat"] > 0)


def test_sampling_rate_comes_from_the_data_not_assumed():
    # Same physical trajectory sampled at 20 Hz and at 10 Hz → same jerk (the Bench2Drive bug assumed 10 Hz).
    for dt in (0.05, 0.1):
        t = np.arange(0.0, 20.0 + 1e-9, dt)
        v = 3 + 0.5 * t + 0.5 * 0.6 * t**2
        assert summary(t, v, np.zeros_like(t))["p95_abs_j_lon"] == pytest.approx(0.6, abs=1e-9)
        assert summary(t, v, np.zeros_like(t))["dt_s"] == pytest.approx(dt)


def test_yaw_wrap_around_does_not_create_fake_lateral_spikes():
    # Yaw crossing ±π (as CARLA reports it) must be unwrapped before differentiating.
    t = t20(10.0)
    yaw_true = np.pi - 0.5 + 0.2 * t  # passes through π at t = 2.5 s
    yaw_wrapped = (yaw_true + np.pi) % (2 * np.pi) - np.pi
    s = signals(t, np.full_like(t, 10.0), yaw_wrapped)
    assert np.allclose(s["a_lat"], 10.0 * 0.2, atol=1e-9)


def test_noise_is_damped_relative_to_finite_differences():
    rng = np.random.default_rng(0)
    t = t20()
    v = 8.0 + 0.01 * rng.standard_normal(len(t))  # 1 cm/s speedometer noise, no real jerk
    naive = np.diff(np.diff(v)) / 0.05**2
    ours = summary(t, v, np.zeros_like(t))["p95_abs_j_lon"]
    assert ours < 0.1 * np.percentile(np.abs(naive), 95)


def test_rejects_bad_sampling():
    with pytest.raises(ValueError):
        signals([0.0, 0.05, 0.05, 0.1], [1, 1, 1, 1], [0, 0, 0, 0])
    with pytest.raises(ValueError):
        signals(np.r_[np.arange(0, 1, 0.05), np.arange(1, 2, 0.1)], np.ones(30), np.zeros(30))


def test_moving_only_p95_is_not_diluted_by_standstill():
    # 60 % of the log standing still, then a circle at 10 m/s, R = 50 m (a_lat = 2.0 m/s²). The whole-route p95 of
    # |a_lat| depends on how long the car stood; the moving-only p95 doesn't (D-020 update).
    dt = 0.05
    t = np.arange(0.0, 50.0 + 1e-9, dt)
    moving = t >= 30.0
    v = np.where(moving, 10.0, 0.0)
    v = np.convolve(v, np.ones(41) / 41, mode="same")  # a smooth 2 s pull-away, not a step
    v[-20:] = 10.0
    yaw = np.cumsum(v / 50.0 * dt)
    s = summary(t, v, yaw)
    assert s["moving_fraction"] == pytest.approx(0.41, abs=0.03)
    assert s["p95_moving_abs_a_lat"] == pytest.approx(2.0, abs=0.01)
    longer_stop = summary(np.arange(0.0, 80.0 + 1e-9, dt), np.r_[np.zeros(600), v], np.r_[np.zeros(600), yaw])
    assert longer_stop["p95_moving_abs_a_lat"] == pytest.approx(s["p95_moving_abs_a_lat"], abs=1e-6)
