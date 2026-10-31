"""Sparse P1 normal equations and one geometric-multigrid PCG route."""

from dataclasses import dataclass

import ngsolve as ng
import numpy as np

from .mesh import spaces


@dataclass(frozen=True)
class Quadrature:
    volume: int = 10
    initial: int = 10
    absorbing: int = 12

    def measure(self, domain):
        if domain == "volume":
            return ng.dx(intrules={ng.TET: ng.IntegrationRule(ng.TET, self.volume)})
        degree = self.initial if domain == "initial" else self.absorbing
        return ng.ds(domain, intrules={ng.TRIG: ng.IntegrationRule(ng.TRIG, degree)})


def operator(u, problem, coefficients=None):
    if isinstance(u, ng.CoefficientFunction):
        g = ng.grad(u)
        v, s1, s2 = (g[i, :] for i in range(3))
    else:
        v, s1, s2 = (ng.grad(c) for c in u)
    m, n = coefficients if coefficients is not None else problem.coefficients(ng.x, ng.y, ng.z)
    return ng.CF((m[0]*v[2] - s1[0] - s2[1] + n[0]*u[0],
                  m[1]*s1[2] - v[0] + n[1]*u[1],
                  m[2]*s2[2] - v[1] + n[2]*u[2]))


def weighted_product(u, w, diagonal):
    """Diagonal material weight, including both vector components."""
    return sum(diagonal[i]*u[i]*w[i] for i in range(3))


def inverse_weight(diagonal):
    return tuple(1/value for value in diagonal)


def volume_coefficients(mesh, problem, time=ng.z):
    """Select discontinuous coefficients by volume material, including interface points."""
    if not problem.material_coefficients:
        return problem.coefficients(ng.x, ng.y, time)
    if len(problem.material_coefficients) != len(mesh.GetMaterials()):
        raise ValueError("Coefficient parts must match the mesh materials")
    pairs = [function(ng.x, ng.y, time) for function in problem.material_coefficients]
    return tuple(tuple(ng.CF([pair[block][i] for pair in pairs]) for i in range(3))
                 for block in range(2))


def initial_weight(mesh, problem):
    return tuple(ng.BoundaryFromVolumeCF(ng.CF(c)) for c in volume_coefficients(mesh, problem, 0)[0])


def heat_products(u, w, tau, mass, inverse):
    """Expand the Cattaneo volume product into constant and variable weights."""
    du, dw = ng.grad(u), ng.grad(w)
    balance = (du[0, 2]-du[1, 0]-du[2, 1]) * (dw[0, 2]-dw[1, 0]-dw[2, 1])
    constant = balance - sum(
        (du[i, 2]+u[i]/tau)*dw[0, i-1] + (dw[i, 2]+w[i]/tau)*du[0, i-1]
        for i in (1, 2))
    variable = sum(
        mass[i-1]*(du[i, 2]+u[i]/tau)*(dw[i, 2]+w[i]/tau)
        + inverse[i-1]*du[0, i-1]*dw[0, i-1] for i in (1, 2))
    return constant, variable


class System:
    """Retain the nested spaces and coarse matrices required by built-in multigrid.

    The coarse direct solve is always on the original mesh. Symmetric forward/
    backward Gauss-Seidel on vertex blocks and Galerkin transfers give an SPD
    V-cycle for PCG. Each block groups the free components at one vertex.
    """

    def __init__(self, mesh, problem, quadrature, *, uniform=False):
        self.fes = spaces(mesh)
        self.solution = ng.GridFunction(self.fes, nested=True)
        u, w = self.fes.TrialFunction(), self.fes.TestFunction()
        alpha = problem.alpha
        self.a = ng.BilinearForm(self.fes, symmetric=True)
        pair = volume_coefficients(mesh, problem)
        m, _ = pair
        m0 = initial_weight(mesh, problem)
        lu, lw = operator(u, problem, pair), operator(w, problem, pair)
        boundary_rules = {ng.TRIG: ng.IntegrationRule(ng.TRIG, 2)}
        self.moments = []
        if problem.name == "heated_channel":
            self.tau = problem.reference_settings.tau
            # P1 derivative products are constant; value products are quadratic.
            # L2 moments preserve their integrals with the original high-order rule.
            for order, values in ((2, m[1:]), (0, tuple(1/value for value in m[1:]))):
                field = ng.GridFunction(ng.L2(mesh, order=order, dim=2, autoupdate=False))
                self.moments.append((field, ng.CF(tuple(values)), quadrature.volume-2*order))
            constant, variable = heat_products(u, w, self.tau, self.moments[0][0], self.moments[1][0])
            self.a += constant * ng.dx(intrules={ng.TET: ng.IntegrationRule(ng.TET, 2)})
            self.a += variable.Compile() * ng.dx(intrules={ng.TET: ng.IntegrationRule(ng.TET, 4)})
        elif problem.material_coefficients:
            if len(problem.material_coefficients) != len(mesh.GetMaterials()):
                raise ValueError("Coefficient parts must match the mesh materials")
            for material, coefficients in zip(mesh.GetMaterials(), problem.material_coefficients):
                pair = coefficients(ng.x, ng.y, ng.z)
                lhs, rhs = operator(u, problem, pair), operator(w, problem, pair)
                measure = ng.dx(definedon=mesh.Materials(material),
                                intrules={ng.TET: ng.IntegrationRule(ng.TET, quadrature.volume)})
                self.a += weighted_product(lhs, rhs, inverse_weight(pair[0])).Compile() * measure
        else:
            self.a += weighted_product(lu, lw, inverse_weight(m)).Compile() * quadrature.measure("volume")
        # BoundaryFromVolumeCF selects the adjacent material even on interface edges.
        self.a += weighted_product(u, w, m0) * quadrature.measure("initial")
        self.a += (u[1] + alpha * u[0]) * (w[1] + alpha * w[0]) / alpha * ng.ds(
            "x1", intrules=boundary_rules
        )
        self.f = ng.LinearForm(self.fes)
        forcing = problem.forcing(ng.x, ng.y, ng.z)
        initial = problem.initial(ng.x, ng.y, 0)
        absorbing = ng.CF(problem.absorbing(ng.x, ng.y, ng.z)).Compile()
        for data, test, weight, domain in ((forcing, lw, inverse_weight(m), "volume"),
                                           (initial, w, m0, "initial")):
            if not all(isinstance(value, (int, float)) and value == 0 for value in data):
                self.f += weighted_product(ng.CF(data).Compile(), test, weight) * quadrature.measure(domain)
        self.f += absorbing * (w[1] + alpha * w[0]) / alpha * quadrature.measure("x1")
        self.pre = ng.Preconditioner(
            self.a,
            "multigrid",
            smoother="block",
            blocktype=["vertex"],
            smoothingsteps=2 if uniform else 1,
            cycle=1,
            coarsetype="direct",
            inverse="sparsecholesky",
            not_register_for_auto_update=True,
        )

    def assemble(self, rhs=True):
        self.fes.Update()
        self.solution.Update()
        for field, coefficient, bonus in self.moments:
            field.space.Update()
            field.Update()
            field.Set(coefficient, bonus_intorder=bonus)
        self.a.Assemble()
        if rhs:
            self.f.Assemble()

    def setup(self):
        self.pre.Update()

    def volume_residual(self):
        """Equivalent element integrals for the unforced heated-channel residual."""
        if not self.moments:
            return None
        constant, variable = heat_products(
            self.solution, self.solution, self.tau, self.moments[0][0], self.moments[1][0])
        return (constant+variable).Compile(), 4

    def solve(self, tolerance, maxiter, progress):
        u = self.solution
        iterations = 0

        def callback(i, residual):
            nonlocal iterations
            iterations += 1
            if iterations % 25 == 0:
                progress.message(f"iteration={iterations} CG_residual={residual:.3e}")

        # The backend includes the initial residual check in its iteration count.
        # A fixed RHS-based absolute threshold avoids oversolving a warm start.
        pre_rhs = self.f.vec.CreateVector()
        pre_rhs.data = self.pre.mat * self.f.vec
        threshold = tolerance * np.sqrt(abs(ng.InnerProduct(self.f.vec, pre_rhs)))
        inverse = ng.CGSolver(self.a.mat, self.pre.mat, atol=threshold,
                             maxiter=maxiter + 1, callback=callback)
        inverse.Solve(self.f.vec, u.vec, initialize=False)
        free = ng.Projector(self.fes.FreeDofs(), True)
        residual = self.f.vec.CreateVector()
        residual.data = free * self.f.vec
        rhs_norm = ng.Norm(residual)
        residual.data = free * (self.a.mat * u.vec - self.f.vec)
        absolute = ng.Norm(residual)
        relative = float(absolute / rhs_norm) if rhs_norm else float(absolute)
        if not np.isfinite(relative) or relative > max(1e-9, 100 * tolerance):
            raise RuntimeError(f"Solve rejected: free-DOF relative residual {relative:g}")
        residuals = inverse.residuals
        if (
            not residuals
            or not np.isfinite(residuals[-1])
            or residuals[-1] > threshold
        ):
            raise RuntimeError("PCG did not reach its tolerance within the iteration budget")
        progress.message(f"iterations={iterations} free_relative_residual={relative:.3e}")
        return u, dict(
            solver_status="converged",
            iterations=iterations,
            algebraic_relative_residual=relative,
            coarse_total_dofs=self.fes.GetNDofLevel(0),
        )
