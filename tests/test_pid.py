"""Tests for control/pid.py."""

import pytest

from control.pid import PID, PIDConfig

DT = 0.05


def test_proportional_only():
    pid = PID(PIDConfig(kp=0.5, out_min=-10, out_max=10))
    assert pid.step(10.0, 6.0, DT) == pytest.approx(2.0)


def test_integral_accumulates_with_dt():
    pid = PID(PIDConfig(kp=0.0, ki=1.0, i_limit=100, out_min=-100, out_max=100))
    for _ in range(20):  # 1 s of constant error 2.0  ->  integral 2.0
        u = pid.step(2.0, 0.0, DT)
    assert u == pytest.approx(2.0)


def test_integral_clamped_by_i_limit():
    pid = PID(PIDConfig(kp=0.0, ki=1.0, i_limit=0.3, out_min=-10, out_max=10))
    for _ in range(1000):
        u = pid.step(5.0, 0.0, DT)
    assert u == pytest.approx(0.3)


def test_no_windup_while_saturated_red_light_scenario():
    # Held at a "red light": target 8 m/s, speed 0 for 20 s, output saturated at 1.0.
    cfg = PIDConfig(kp=0.5, ki=0.2, i_limit=0.5, out_min=-1, out_max=1)
    pid = PID(cfg)
    for _ in range(400):
        assert pid.step(8.0, 0.0, DT) == pytest.approx(1.0)
    # The integral must not have grown while saturated: P alone already saturates (0.5*8=4 > 1).
    assert pid._i == pytest.approx(0.0)
    # Once we reach the target, output should fall straight to ~0 (no stored-up push).
    assert pid.step(8.0, 8.0, DT) == pytest.approx(0.0, abs=1e-9)


def test_derivative_on_measurement_no_kick_on_setpoint_jump():
    pid = PID(PIDConfig(kp=0.0, kd=1.0, out_min=-100, out_max=100))
    pid.step(0.0, 3.0, DT)
    assert pid.step(8.0, 3.0, DT) == pytest.approx(0.0)  # setpoint jumped, measurement didn't
    assert pid.step(8.0, 3.5, DT) == pytest.approx(-10.0)  # measurement rising damps the output


def test_output_clamped_and_reset():
    pid = PID(PIDConfig(kp=10.0, ki=1.0, out_min=-1, out_max=1))
    assert pid.step(5.0, 0.0, DT) == 1.0
    assert pid.step(-5.0, 0.0, DT) == -1.0
    pid.reset()
    assert pid._i == 0.0 and pid._prev_meas is None


def test_rejects_non_positive_dt():
    with pytest.raises(ValueError):
        PID(PIDConfig(kp=1.0)).step(1.0, 0.0, 0.0)
