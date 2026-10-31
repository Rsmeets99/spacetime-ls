"""Smooth verification example with a forced, moving Gaussian potential."""

import ngsolve as ng
import numpy as np

from ..problem import Problem

EPSILON = 0.12
SPEED = 13 / 20


def factors(x, y, t):
    """A, Ax, Axx, At, Att, B, By, Byy for psi=t² A(x,t) B(y)."""
    exp = ng.exp if any(isinstance(a, ng.CoefficientFunction) for a in (x, y, t)) else np.exp
    r, s, e2 = x - (1 / 4 + SPEED * t), y - 1 / 2, EPSILON**2
    ex, ey = exp(-(r**2) / e2), exp(-(s**2) / e2)
    q = y**2 * (1 - y) ** 2
    qp, qpp = 2 * y - 6 * y**2 + 4 * y**3, 2 - 12 * y + 12 * y**2
    a = x * ex
    ax = (1 - 2 * x * r / e2) * ex
    axx = (-4 * r / e2 + x * (4 * r**2 / e2**2 - 2 / e2)) * ex
    at = 2 * SPEED * r / e2 * a
    att = SPEED**2 * (4 * r**2 / e2**2 - 2 / e2) * a
    b = q * ey
    by = (qp - 2 * s * q / e2) * ey
    byy = (qpp - 4 * s * qp / e2 + (4 * s**2 / e2**2 - 2 / e2) * q) * ey
    return a, ax, axx, at, att, b, by, byy


def exact(x, y, t):
    a, ax, _, at, _, b, by, _ = factors(x, y, t)
    return (2 * t * a + t**2 * at) * b, t**2 * ax * b, t**2 * a * by


def forcing(x, y, t):
    a, _, axx, at, att, b, _, byy = factors(x, y, t)
    f0 = (2 * a + 4 * t * at + t**2 * (att - axx)) * b - t**2 * a * byy
    return f0, 0 * x, 0 * x


def initial(x, y, t):
    return 0 * x, 0 * x, 0 * x


def make_problem(alpha):
    def absorbing(x, y, t):
        v, s1, _ = exact(1 + 0 * x, y, t)
        return s1 + alpha * v

    return Problem("smooth", alpha, forcing, initial, absorbing, exact)
