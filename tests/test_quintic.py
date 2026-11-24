"""Quintic/quartic boundary-value polynomials (planning/quintic.py). Written BEFORE the implementation (§3.5)."""

import numpy as np
import pytest

from planning.quintic import Poly, quartic_coefficients, quintic_coefficients


@pytest.mark.parametrize("bc", [
    (0.0, 0.0, 0.0, 3.5, 0.0, 0.0, 4.0),      # lane change: 0 → 3.5 m lateral in 4 s, at rest laterally at both ends
    (1.2, -0.4, 0.3, -0.5, 0.1, -0.2, 2.5),   # arbitrary start/end state
    (10.0, 8.0, -1.0, 40.0, 6.0, 0.0, 3.0),   # longitudinal: brake from 8 to 6 m/s while covering 30 m
])
def test_quintic_meets_all_six_boundary_conditions(bc):
    x0, v0, a0, x1, v1, a1, T = bc
    p = Poly(quintic_coefficients(*bc))
    assert p.x(0) == pytest.approx(x0) and p.dx(0) == pytest.approx(v0) and p.ddx(0) == pytest.approx(a0)
    assert p.x(T) == pytest.approx(x1) and p.dx(T) == pytest.approx(v1) and p.ddx(T) == pytest.approx(a1)


def test_quintic_closed_form_lane_change_numbers():
    # From rest to rest over distance D in time T, the minimum-jerk profile is
    # x(t) = D (10 τ³ − 15 τ⁴ + 6 τ⁵), τ = t/T  →  c3 = 10D/T³, c4 = −15D/T⁴, c5 = 6D/T⁵.
    D, T = 3.5, 4.0
    c = quintic_coefficients(0, 0, 0, D, 0, 0, T)
    assert c == pytest.approx([0, 0, 0, 10 * D / T**3, -15 * D / T**4, 6 * D / T**5])
    p = Poly(c)
    assert p.dx(T / 2) == pytest.approx(1.875 * D / T)          # peak lateral speed 1.64 m/s at mid-manoeuvre
    assert np.max(np.abs(p.ddx(np.linspace(0, T, 401)))) == pytest.approx(10 / np.sqrt(3) * D / T**2, rel=1e-3)


def test_quintic_rejects_nonpositive_duration():
    with pytest.raises(ValueError):
        quintic_coefficients(0, 0, 0, 1, 0, 0, 0.0)


def test_quartic_velocity_keeping():
    # accelerate from 5 to 10 m/s in 4 s, starting and ending with zero acceleration
    p = Poly(quartic_coefficients(0.0, 5.0, 0.0, 10.0, 0.0, 4.0))
    assert p.dx(0) == pytest.approx(5.0) and p.dx(4.0) == pytest.approx(10.0)
    assert p.ddx(0) == pytest.approx(0.0) and p.ddx(4.0) == pytest.approx(0.0)
    assert p.x(4.0) == pytest.approx(30.0)  # symmetric S-curve: mean speed 7.5 m/s × 4 s
