"""Weighted state error and the manuscript's graph-error identities."""

import ngsolve as ng
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from .solver import volume_coefficients, weighted_product


ERROR_COLUMNS = ('E_M', 'e_X', 'e_X_G', 'eta_over_e_X', 'eta_over_e_X_G',
                 'e_X_G_over_e_X', 'reference_state_bound',
                 'e_X_reference_uncertainty', 'e_X_G_reference_uncertainty')

DEFINITIONS = dict(
    E_M='sqrt(integral_Q (U_h-U)^T M (U_h-U)); all three state components',
    e_X='sqrt(E_M^2 + eta_volume^2 + eta_initial^2)',
    e_X_G='sqrt(e_X^2 + eta_absorbing^2) = sqrt(E_M^2 + eta^2)',
    eta_over_e_X='estimator / X-norm error; need not be <= 1',
    eta_over_e_X_G='estimator / X_G-norm error; <= 1',
    e_X_G_over_e_X='ratio of the two graph errors',
    reference_uncertainty='maximum graph-error change when E_M varies by reference_state_bound '
        '(reference discretization plus state-table interpolation allowance); '
        'excludes FE quadrature and algebraic errors',
    interpretation='For a numerical reference, E_M uses U_ref and the graph errors use the '
        'exact-solution residual identities. These are estimates of errors to U, not direct '
        'graph norms of U_h-U_ref. Quadrature is numerical for all problems.',
)


class ErrorDiagnostics:
    def __init__(self, problem, order, threads=1):
        self.problem, self.order, self.threads = problem, order, threads
        self.reference = None
        if problem.reference_settings is not None:
            from .heated_reference import HeatedReference
            from .reference_values import ReferenceValues
            full = HeatedReference(problem.reference_settings)
            reference_info = full.diagnostics()
            self.reference = ReferenceValues(full)
            reference_info['state_tabulation'] = self.reference.report
            self.bound = reference_info['state_error_bound']+self.reference.report['state_error_allowance']
        else:
            reference_info = dict(kind='analytic exact state', state_error_bound=0.)
            self.bound = 0.
        self.metadata = dict(definitions=DEFINITIONS, quadrature_order=order,
                             integration_threads=threads, reference=reference_info)

    def state_error_squared(self, mesh, solution, progress=None):
        if self.reference is None:
            exact = ng.CF(self.problem.exact(ng.x, ng.y, ng.z))
            error = solution-exact
            weight = volume_coefficients(mesh, self.problem)[0]
            return float(ng.Integrate(weighted_product(error, error, weight).Compile(),
                                      mesh, order=self.order))
        # Affine P1 interpolation and batched reference evaluation keep memory bounded.
        # VectorH1 component coefficients are indexed by the native mesh vertices.
        coords = mesh.ngmesh.Coordinates()
        cells = mesh.ngmesh.Elements3D().NumPy()['nodes'][:, :4]
        values = np.column_stack([c.vec.FV().NumPy() for c in solution.components])
        if values.shape != (mesh.nv, 3):
            raise ValueError('State-error integration requires three vertex P1 components')
        rule = ng.IntegrationRule(ng.TET, self.order)
        points = np.array([p.point for p in rule])
        bary = np.column_stack((1-points.sum(axis=1), points))
        weights = np.array([p.weight for p in rule])
        batch_size = 2048
        def integrate(start):
            ids = cells[start:start+batch_size]-1
            vertices = coords[ids]
            points = np.einsum('qi,eij->eqj', bary, vertices)
            numerical = np.einsum('qi,eij->eqj', bary, values[ids])
            x,y,t = points.reshape(-1,3).T
            error = numerical-self.reference.state(x,y,t).reshape(points.shape)
            mass = self.problem.coefficients(x,y,t)[0]
            integrand = sum(np.broadcast_to(mass[i], x.shape).reshape(points.shape[:2])*error[:,:,i]**2
                            for i in range(3))
            jacobian = abs(np.linalg.det(vertices[:,1:]-vertices[:,:1]))
            return float(jacobian@(integrand@weights))
        total = 0.
        next_update = perf_counter()+5
        # Mesh/solution data are read-only NumPy views here. Worker threads only
        # call NumPy/SciPy; no NGSolve mesh operations occur inside the pool.
        pool = ThreadPoolExecutor(max_workers=self.threads)
        try:
            for i, value in enumerate(pool.map(integrate, range(0, len(cells), batch_size)), 1):
                total += value
                if progress is not None and perf_counter() >= next_update:
                    progress.message(f"integrated {min(i*batch_size,len(cells)):,}/{len(cells):,} elements")
                    next_update = perf_counter()+5
        finally:
            # Ctrl+C waits only for active batches, not every queued element.
            pool.shutdown(wait=True, cancel_futures=True)
        return total

    def evaluate(self, mesh, solution, residuals, progress=None):
        em2 = self.state_error_squared(mesh, solution, progress)
        if not np.isfinite(em2) or em2 < 0:
            raise ValueError('Invalid weighted state-error integral')
        em = np.sqrt(em2)
        rx2 = residuals['eta_volume']**2+residuals['eta_initial']**2
        eta2 = residuals['eta']**2
        ex, exg = np.sqrt(em2+rx2), np.sqrt(em2+eta2)
        def ratio(a,b):
            return float(a/b) if b else None
        def uncertainty(residual2, norm):
            lower = np.sqrt(max(0.,em-self.bound)**2+residual2)
            upper = np.sqrt((em+self.bound)**2+residual2)
            return float(max(norm-lower,upper-norm))
        return dict(E_M=float(em), e_X=float(ex), e_X_G=float(exg),
                    eta_over_e_X=ratio(residuals['eta'],ex),
                    eta_over_e_X_G=ratio(residuals['eta'],exg), e_X_G_over_e_X=ratio(exg,ex),
                    reference_state_bound=self.bound,
                    e_X_reference_uncertainty=uncertainty(rx2,ex),
                    e_X_G_reference_uncertainty=uncertainty(eta2,exg))
