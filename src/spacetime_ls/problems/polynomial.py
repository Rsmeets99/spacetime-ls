"""Small verification example: psi=t² x (1+y²(1-y)²)."""

from ..problem import Problem


def exact(x, y, t):
    q = 1 + y**2 * (1 - y) ** 2
    qp = 2 * y - 6 * y**2 + 4 * y**3
    return 2 * t * x * q, t**2 * q, t**2 * x * qp


def forcing(x, y, t):
    q = 1 + y**2 * (1 - y) ** 2
    qpp = 2 - 12 * y + 12 * y**2
    return x * (2 * q - t**2 * qpp), 0 * x, 0 * x


def initial(x, y, t):
    return 0 * x, 0 * x, 0 * x


def make_problem(alpha):
    def absorbing(x, y, t):
        v, s1, _ = exact(1 + 0 * x, y, t)
        return s1 + alpha * v

    return Problem("polynomial", alpha, forcing, initial, absorbing, exact)
