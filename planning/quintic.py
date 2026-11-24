"""Quintic and quartic polynomials for lattice trajectories (docs/concepts/frenet_lattice.md).

Why polynomials: a lattice candidate must start EXACTLY in the ego's current state (position, velocity,
acceleration: otherwise the controller sees a jump) and end in a chosen target state. A quintic
x(t) = c0 + c1 t + c2 t² + c3 t³ + c4 t⁴ + c5 t⁵ has 6 coefficients, exactly enough for 3 start + 3 end conditions,
and among all such curves it minimises the integral of squared jerk (Takahashi et al. 1989), which is why it's the
standard choice for comfortable lateral motion d(t). For velocity keeping we don't care where the car ends up, only
its end speed and acceleration, so 5 conditions → a quartic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def quintic_coefficients(x0: float, v0: float, a0: float, x1: float, v1: float, a1: float, T: float) -> np.ndarray:
    """Coefficients c (length 6, c[k] multiplies t**k) of the quintic with
        x(0) = x0, x'(0) = v0, x''(0) = a0,   x(T) = x1, x'(T) = v1, x''(T) = a1.

    The first three coefficients follow directly from the start conditions:
        c0 = x0, c1 = v0, c2 = a0 / 2.
    The remaining c3, c4, c5 solve a 3×3 linear system from the end conditions (write x(T), x'(T), x''(T) out
    and move the known terms to the right-hand side).

    Raises ValueError if T <= 0.
    (Exercise offered to Nitin in Phase 2; he chose to skip it, so implemented here.)
    """
    if T <= 0:
        raise ValueError("T must be positive")
    c0, c1, c2 = x0, v0, a0 / 2.0
    # End conditions with the known part (c0 + c1 T + c2 T², …) moved to the right-hand side:
    #   x(T)   : c3 T³  +  c4 T⁴  +  c5 T⁵  = x1 − (c0 + c1 T + c2 T²)
    #   x'(T)  : 3c3 T² + 4c4 T³  +  5c5 T⁴ = v1 − (c1 + 2 c2 T)
    #   x''(T) : 6c3 T  + 12c4 T² + 20c5 T³ = a1 − 2 c2
    A = np.array([[T**3, T**4, T**5],
                  [3 * T**2, 4 * T**3, 5 * T**4],
                  [6 * T, 12 * T**2, 20 * T**3]])
    b = np.array([x1 - (c0 + c1 * T + c2 * T**2), v1 - (c1 + 2 * c2 * T), a1 - 2 * c2])
    c3, c4, c5 = np.linalg.solve(A, b)
    return np.array([c0, c1, c2, c3, c4, c5])


def quartic_coefficients(x0: float, v0: float, a0: float, v1: float, a1: float, T: float) -> np.ndarray:
    """Coefficients (length 5) of the quartic with x(0)=x0, x'(0)=v0, x''(0)=a0, x'(T)=v1, x''(T)=a1.
    Used for velocity keeping: the end POSITION is free."""
    if T <= 0:
        raise ValueError("T must be positive")
    c0, c1, c2 = x0, v0, a0 / 2.0
    A = np.array([[3 * T**2, 4 * T**3], [6 * T, 12 * T**2]])
    b = np.array([v1 - c1 - 2 * c2 * T, a1 - 2 * c2])
    c3, c4 = np.linalg.solve(A, b)
    return np.array([c0, c1, c2, c3, c4])


@dataclass(frozen=True)
class Poly:
    """A polynomial in t with its first three derivatives (position, velocity, acceleration, jerk)."""

    c: np.ndarray  # c[k] multiplies t**k

    def x(self, t):
        return np.polyval(self.c[::-1], t)

    def dx(self, t):
        return np.polyval(np.polyder(self.c[::-1], 1), t)

    def ddx(self, t):
        return np.polyval(np.polyder(self.c[::-1], 2), t)

    def dddx(self, t):
        return np.polyval(np.polyder(self.c[::-1], 3), t)
