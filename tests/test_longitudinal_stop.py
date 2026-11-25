"""PID creep at a commanded stop (D-038 → D-041, B2 longitudinal control).

D-038: approaching a red light at ~1 m/s, the planner commanded v_target = 0 but the shared speed PID kept
throttle 0.04 → 0.13 with brake 0 while the car slowed from 0.96 to 0.37 m/s. The integral built up during the
slow approach (speed a little below target for seconds) outweighs the P term of the new, small negative error, and
the hold brake only engages below 0.3 m/s. b1_dev_v3: throttle > 0 in 76 % of the 2 324 ticks with v_target < 0.05
and speed ≥ 0.3 m/s.
"""

from control.pp_pid import LongitudinalPID, PPPIDConfig


def wound_up(cfg: PPPIDConfig) -> LongitudinalPID:
    lon = LongitudinalPID(cfg)
    # ~10 s crawling well below target (stop:route_end / emergency alternation in the 11658 log): the integral
    # reaches its 0.3 cap, as in D-038 (throttle 0.13 at 0.37 m/s with kp 0.25 implies I ≈ 0.22)
    for _ in range(200):
        lon(2.0, 0.8)
    assert lon.pid._i > 0.25
    return lon


def test_default_reproduces_the_d038_creep():
    # B0/B1 behaviour, kept byte-identical (the flag is off by default)
    throttle, brake = wound_up(PPPIDConfig())(0.0, 0.9)
    assert throttle > 0.0 and brake == 0.0


def test_stop_fix_never_throttles_when_a_stop_is_commanded():
    cfg = PPPIDConfig(no_throttle_when_stopping=True)
    lon = wound_up(cfg)
    for v in (0.9, 0.7, 0.5, 0.35):
        throttle, brake = lon(0.0, v)
        assert throttle == 0.0 and brake >= cfg.stop_brake_min, (v, throttle, brake)
    assert lon(0.0, 0.1) == (0.0, cfg.hold_brake)  # standstill: unchanged hold brake


def test_stop_fix_does_not_change_normal_tracking():
    a, b = wound_up(PPPIDConfig()), wound_up(PPPIDConfig(no_throttle_when_stopping=True))
    for vt, v in ((1.0, 0.8), (5.0, 4.0), (3.0, 3.5), (8.0, 8.3)):
        assert a(vt, v) == b(vt, v)


def test_after_the_stop_the_car_pulls_away_without_a_lurch():
    # the positive integral was dropped at the stop, so the first throttle on "go" is P-dominated
    lon = wound_up(PPPIDConfig(no_throttle_when_stopping=True))
    lon(0.0, 0.9)
    throttle, _ = lon(1.0, 0.9)
    assert throttle <= PPPIDConfig().pid.kp * 0.1 + 0.01


def test_mpc_passes_a_commanded_stop_to_the_fixed_pid():
    # B2 path: MPC → LongitudinalPID. The planner's speed at the car is 0, so the PID target must be 0 and, with the
    # fix, the wound-up integral must not produce throttle
    import numpy as np

    from control.mpc import MPCConfig, MPCController
    from control.pp_pid import VehicleGeometry
    from core.types import EgoState, Trajectory

    geom = VehicleGeometry(wheelbase=2.9, rear_offset=-1.4, max_steer=1.22)
    xs = np.arange(-10.0, 60.0, 0.5)
    stop = Trajectory(xy=np.column_stack([xs, np.zeros_like(xs)]), s=xs - xs[0], v=np.zeros_like(xs), id=0)
    for fix, want_throttle in ((False, True), (True, False)):
        mpc = MPCController(MPCConfig(no_throttle_when_stopping=fix), geom)
        mpc._lon = wound_up(mpc._lon.cfg)
        ctrl = mpc.step(stop, EgoState(x=0.0, y=0.0, yaw=0.0, speed=0.9, t=0.0, speed_limit=8.33))
        assert mpc.debug["v_target"] == 0.0
        assert (ctrl.throttle > 0.0) == want_throttle, (fix, ctrl)
