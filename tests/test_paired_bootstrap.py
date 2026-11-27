"""eval/paired_bootstrap.py: paired ΔDS and its bootstrap CI over routes."""

import pytest

from eval.paired_bootstrap import paired_bootstrap


def test_constant_shift_gives_a_zero_width_interval_and_only_common_routes_are_paired():
    a = {str(i): 50.0 + i for i in range(20)}
    b = {str(i): 55.0 + i for i in range(20)} | {"999": 0.0}
    r = paired_bootstrap(a, b)
    assert r["n_routes"] == 20 and r["mean_delta"] == pytest.approx(5.0)
    assert r["ci95"] == pytest.approx((5.0, 5.0)) and r["n_better"] == 20


def test_interval_contains_the_mean_and_is_reproducible():
    a = {str(i): 50.0 for i in range(30)}
    b = {str(i): 50.0 + (40.0 if i < 3 else -1.0) for i in range(30)}
    r1, r2 = paired_bootstrap(a, b), paired_bootstrap(a, b)
    assert r1 == r2
    assert r1["ci95"][0] < r1["mean_delta"] < r1["ci95"][1]
    assert r1["n_better"] == 3 and r1["n_worse"] == 27
