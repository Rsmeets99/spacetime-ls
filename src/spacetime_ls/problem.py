"""Problem data on the unit spatial square; coordinates are (x,y,t)."""

from collections.abc import Callable
from dataclasses import dataclass

NAMES = ("heated_channel", "smooth", "polynomial")


@dataclass(frozen=True)
class Problem:
    name: str
    alpha: float
    forcing: Callable
    initial: Callable
    absorbing: Callable
    exact: Callable | None = None
    final_time: float = 1.0
    # Diagonal entries in M U_t + K U + N U; the time term is not (M U)_t.
    coefficients: Callable = lambda x, y, t: ((1, 1, 1), (0, 0, 0))
    material_coefficients: tuple = ()
    x_interfaces: tuple = ()
    y_interfaces: tuple = ()
    reference_settings: object = None


def load_problem(name="heated_channel", alpha=None, reference_settings=None):
    if name == "heated_channel":
        from .problems.heated_channel import make_problem
        return make_problem(alpha, reference_settings)
    from .problems import smooth, polynomial
    if reference_settings is not None:
        raise ValueError("Reference settings apply only to the heated channel")
    if name == "smooth":
        return smooth.make_problem(1.0 if alpha is None else alpha)
    if name == "polynomial":
        return polynomial.make_problem(1.0 if alpha is None else alpha)
    raise ValueError(f"Unknown problem {name!r}; choose from {NAMES}")
