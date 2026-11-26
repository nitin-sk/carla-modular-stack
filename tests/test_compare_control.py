"""eval/compare_control.py: the per-tick definitions behind D-041/D-042 and the B2 comparison."""

import csv
import json
import math

import numpy as np

from eval.compare_control import creep_ticks, report, route_metrics, stop_overshoots


def test_creep_counts_only_throttle_while_a_stop_is_commanded_and_rolling():
    vt = [0.0, 0.0, 0.0, 1.0, 0.0]
    v = [0.9, 0.9, 0.2, 0.9, 0.5]
    th = [0.1, 0.0, 0.1, 0.2, 0.05]
    assert creep_ticks(vt, v, th) == 2  # ticks 0 and 4 (tick 2 too slow, tick 3 not a stop)


def test_stop_overshoot_is_measured_at_rest_per_episode():
    rl = lambda ahead: json.dumps([["red_light", ahead], ["route_end", 80.0]])
    stops = [rl(10.0), rl(2.0), rl(0.5), rl(-0.4), rl(-0.9), rl(-0.9), "[]",  # stop 1: rests 0.9 m past
             rl(1.0), rl(0.3), rl(0.3), json.dumps([["route_end", 50.0]])]   # stop 2: rests 0.3 m short
    speed = [5.0, 2.0, 1.0, 0.3, 0.0, 0.0, 2.0, 0.5, 0.0, 0.0, 1.0]
    assert stop_overshoots(stops, speed) == [0.9, -0.3]
    assert stop_overshoots([rl(0.5), rl(0.2)], [1.0, 0.5]) == []  # never came to rest: not a stop
    assert stop_overshoots([json.dumps([["stop_sign", 0.1]]), json.dumps([["stop_sign", -0.2]])], [0.0, 0.0]) == [0.2]


def test_a_light_already_behind_the_car_is_not_a_stop_episode():
    """b2_dev 34183: crossed on green, queued in the junction while the passed light (3.9 m behind) turned red;
    no red-light infraction, but the old definition reported a +3.9 m overshoot."""
    rl = lambda ahead: json.dumps([["red_light", ahead]])
    assert stop_overshoots([rl(-3.9)] * 5, [0.5, 0.0, 0.0, 0.02, 0.0]) == []
    assert stop_overshoots([rl(0.4), rl(0.1), "[]", rl(-3.9), rl(-3.9)], [0.5, 0.0, 3.0, 0.0, 0.0]) == [-0.1]


def _write_ticks(path, n=200, moving_from=100, a_lat=2.0, ctrl_ms=1.0):
    t = np.arange(n) * 0.05
    v = np.where(np.arange(n) >= moving_from, 10.0, 0.0)
    v = np.convolve(v, np.ones(21) / 21, mode="same")
    v[-10:] = 10.0
    yaw = np.cumsum(v * (a_lat / 100.0) * 0.05)  # R = 100/a_lat·… : a_lat = v·ψ̇ = v²·a_lat/100 = a_lat at 10 m/s
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "speed", "yaw", "v_target", "throttle", "track_err", "lat_controller_ms", "lat_total_ms",
                    "route_s"])
        for i in range(n):
            w.writerow([t[i], v[i], yaw[i], 10.0, 0.2, 0.1, ctrl_ms, 30.0, i * 0.5])


def test_route_metrics_without_lattice_columns_and_paired_report(tmp_path):
    for run, ms in (("A", 0.1), ("B", 2.0)):
        d = tmp_path / run / "seed0" / "part01" / "ticks"
        d.mkdir(parents=True)
        _write_ticks(d / "RouteScenario_334_rep0_Town07_x.csv", ctrl_ms=ms)
    d = tmp_path / "A" / "seed0" / "part01" / "ticks"
    _write_ticks(d / "RouteScenario_999_rep0_Town01_x.csv")  # only in A: must not be compared
    m = route_metrics(d / "RouteScenario_334_rep0_Town07_x.csv")
    assert m["stop_overshoots"] == [] and m["creep_ticks"] == 0  # B0-style log (no `stops` column)
    assert m["p95_moving_abs_a_lat"] > m["p95_abs_a_lat"] or math.isclose(m["p95_moving_abs_a_lat"], 2.0, abs_tol=0.05)
    md, js = report([str(tmp_path / "A"), str(tmp_path / "B")], ["0"], set())
    assert "1 paired route-runs" in md
    assert js["aggregate"]["A"]["ctrl_ms_p50"] == 0.1 and js["aggregate"]["B"]["ctrl_ms_p50"] == 2.0
