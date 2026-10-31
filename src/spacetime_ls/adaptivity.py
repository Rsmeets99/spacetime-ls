"""Weighted residual estimator and total squared Dörfler marking."""

import ngsolve as ng
import numpy as np

from .solver import initial_weight, inverse_weight, operator, volume_coefficients, weighted_product


def mark(indicators2: np.ndarray, theta: float = 0.25) -> np.ndarray:
    eta = np.asarray(indicators2, dtype=float)
    if not 0 < theta <= 1 or eta.ndim != 1 or not np.all(np.isfinite(eta)):
        raise ValueError("Invalid theta or indicators")
    if np.any(eta < 0):
        raise ValueError("Squared indicators must be nonnegative")
    if eta.sum() == 0:
        return np.array([], dtype=int)
    order = np.argsort(-eta, kind="stable")
    count = min(len(eta), np.searchsorted(np.cumsum(eta[order]), theta * eta.sum()) + 1)
    return order[:count]



def residuals(mesh, solution, problem, quadrature, owners, *, volume_residual=None):
    u = solution.components
    pair = volume_coefficients(mesh, problem)
    m, _ = pair
    m0 = initial_weight(mesh, problem)
    if volume_residual is None:
        residual = operator(u, problem, pair) - ng.CF(problem.forcing(ng.x, ng.y, ng.z))
        rvol, degree = weighted_product(residual, residual, inverse_weight(m)).Compile(), quadrature.volume
    else:
        rvol, degree = volume_residual
    initial = ng.CF(tuple(u[i]-problem.initial(ng.x, ng.y, 0)[i] for i in range(3)))
    rinit = weighted_product(initial, initial, m0).Compile()
    rabs = ((u[1] + problem.alpha*u[0] - problem.absorbing(ng.x, ng.y, ng.z))**2/problem.alpha).Compile()
    eta2 = np.array(ng.Integrate(rvol, mesh, order=degree, element_wise=True))
    components = {"volume": float(eta2.sum())}
    exterior = owners >= 0
    for name, expr, degree in [("initial", rinit, quadrature.initial), ("x1", rabs, quadrature.absorbing)]:
        face_values = np.array(ng.Integrate(expr, mesh, definedon=mesh.Boundaries(name),
                                          order=degree, element_wise=True))
        if face_values.shape != owners.shape or np.any(face_values[~exterior] != 0):
            raise ValueError("Invalid boundary integration indices or internal boundary residual")
        np.add.at(eta2, owners[exterior], face_values[exterior])
        channel = "initial" if name == "initial" else "absorbing"
        components[channel] = float(face_values.sum())
    total = sum(components.values())
    defect = float(abs(eta2.sum()-total))
    if defect > 1e-11*max(1, total) or np.min(eta2) < -1e-14 or total < 0:
        raise ValueError("Local/global residual conservation failed")
    eta2 = np.maximum(eta2, 0)
    metrics = {f"eta_{name}": float(np.sqrt(value)) for name, value in components.items()}
    metrics.update({f"share_{name}": value/total if total else None for name, value in components.items()})
    metrics.update(eta=float(np.sqrt(total)), J=total/2, localization_defect=defect)
    return eta2, metrics
