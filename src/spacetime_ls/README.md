# Implementation

The [main README](../../README.md) describes running and plotting;
[configs/README.md](../../configs/README.md) specifies the three problems.
Coordinates are `(x,y,t)` and the state is `(v,sigma_x,sigma_y)`.
`check_installation.py` supplies the installed-package check,
`python -m spacetime_ls.check_installation`.

## Discretization

`mesh.py` builds shared-vertex Kuhn tetrahedra fitted to the material planes.
It audits orientation, volumes, face ownership, material labels and conformity.
Continuous vector P1 fields constrain only `v` at x=0 and `sigma_y` at y=0,1.
The initial, terminal and right-temperature traces remain free.

`solver.py` assembles the unchanged least-squares functional:

```text
L U = M U_t + (-div sigma, -grad v) + N U
eta² = integral_Q (L U-f)^T M^(-1) (L U-f)
     + integral_initial (U-U0)^T M(0) (U-U0)
     + integral_x1 (sigma_x+alpha*v-g_A)²/alpha = 2J
```

Material-side weights are also used on initial faces. PCG uses symmetric geometric
multigrid, vertex-block Gauss–Seidel and a coarse sparse Cholesky solve. Nested
solutions provide warm starts; a free-DoF algebraic residual independently checks
convergence. Uniform/adaptive hierarchies use two/one smoothing sweeps.

For the heated channel, `solver.py` first computes elementwise coefficient
moments with the configured volume quadrature. Quadratic moments of the flux
weights and constant moments of their inverses suffice for P1 value and derivative
products. Their matrix contractions use exact degree-four quadrature, avoiding
repeated high-order integration during assembly. The same moments evaluate the
volume indicators. This preserves the quadrature-defined matrix and residual;
it changes neither the functional nor its coefficient weights. The temporary
coefficient fields store 22 doubles per tetrahedron. Other problems use direct
symbolic integration.

`adaptivity.py` localizes the volume, initial and absorbing residuals. Each exterior
face contributes once to its adjacent tetrahedron. Dörfler marking captures 25%
of the **total squared** indicators; conformity closure may refine more parents.
The solve ceiling applies to total DoFs and is checked before assembly.
The paper adaptive ceiling is 3,000,000; a refinement above it is not solved.

## Data, output and reference

`problem.py` selects `heated_channel`, `smooth` or `polynomial`. Each has a module
under `problems/`, providing coefficients, forcing, initial and boundary data.
The coefficient callback returns the diagonal entries of M and N separately.
Material callbacks avoid ambiguous coefficient values on interfaces. The smooth
and polynomial examples provide analytic exact fields for errors and the optional GIF.

`heated_reference.py` computes temperature and both physical heat fluxes. It uses
symmetric transverse Neumann modes (including the constant), fitted high-order
x elements, the dynamic reservoir endpoint and a sparse BDF evolution. Quintic
Hermite polynomials interpolate the time history. Transverse flux solves its
relaxation ODE; longitudinal flux integrates heat balance from the reservoir.
This gives continuous fields and retains the Cattaneo relaxation term.
`modal.py` constructs the matched, L2-normalized transverse eigenfunctions.
All evaluation uses NumPy/SciPy.
The reference is numerical; the analytic reservoir datum is independent of its
resolution. Its cache under `local_dev/reference/` includes parameters, accuracy
settings, normalization, NumPy/SciPy versions and a source fingerprint.

## Graph errors

`errors.py` integrates the full state difference with the original material weights:

```math
E_M^2=\int_Q(U_h-U)^TM(U_h-U),\qquad
e_X^2=E_M^2+\eta_{\mathrm{vol}}^2+\eta_{\mathrm{init}}^2,
```

```math
e_{X_G}^2=e_X^2+\eta_A^2=E_M^2+\eta^2.
```

These identities hold for the true solution. Thus $`e_X\le e_{X_G}`$ and
$`\eta\le e_{X_G}`$; $`\eta/e_X`$ can exceed one. CSV columns `E_M`, `e_X`,
`e_X_G`, `eta_over_e_X`, `eta_over_e_X_G` and `e_X_G_over_e_X` report the norms
and explicitly oriented ratios. An undefined zero-denominator ratio is `nan`.

For the heated channel, $`E_M`$ uses the independent numerical reference, and the
graph errors are estimates obtained from the identities above. They are **not**
direct graph norms of $`U_h-U_{\mathrm{ref}}`$. The reference check differentiates
the actual interpolating polynomials and integrates their first-order PDE residual
and the absorbing residual against the original, unprojected datum. It also
repeats that integration at higher quadrature order.

With zero initial reference state, conservative boundary traces and
$`M_t-N-N^*\le0`$, the energy inequality gives the conservative allowance

```math
\delta_M^2=(e-1)\left(T^2\eta_{\mathrm{ref,vol}}^2+
\tfrac{T}{2}\eta_{\mathrm{ref},A}^2\right)
\quad\text{for }\lVert U-U_{\mathrm{ref}}\rVert_{L^2_M(Q)}^2.
```

Indeed, $`E'\le E/T+T\lVert Lw\rVert_{M^{-1}}^2+\lVert \beta w\rVert_G^2/2`$ for
$`w=U-U_{\mathrm{ref}}`$ and $`E(0)=0`$; integrate Gronwall over $`(0,T)`$.
`reference_state_bound` records $`\delta_M`$ plus the state-interpolation allowance
described below. The two `*_reference_uncertainty` columns vary the recorded
$`E_M`$ by this combined allowance
in the graph-error formulas. These are numerically integrated reference allowances,
not interval-certified bounds; they exclude FE quadrature and algebraic error.
Analytic verification examples have zero reference allowance.

State-error quadrature uses `error_order` (default 8), independently of assembly
and estimator quadrature. `reference_values.py` caches a cubic tensor spline
within each material rectangle, sampled from all reference modes with maximum
spacing 0.0125 in space and time. This avoids repeated modal sums at every FE
quadrature point. Independent Gauss integration at two resolutions measures its
weighted L2 discrepancy; twice the larger discrepancy is added to the reference
allowance. The default table discrepancy is about $`9.8\times10^{-6}`$. These
numerical allowances are not interval-certified bounds.

NumPy/SciPy integrate bounded batches using the configured number of threads;
workers share read-only arrays and perform no NGSolve mesh operations. Progress
is reported during long error integrations. Reference/table fingerprints,
accuracy checks, thread count and quadrature order are recorded in metadata.
The modal reference still supplies PDE checks and GIF values. The solve,
estimator, objective weights and marking are unchanged.

## Records and export

`io.py` validates configurations and saves atomic CSV/JSON records, durations,
software versions, source hashes and relevant machine specifications without
hostnames or private paths. Every terminal update reports total and current-level
elapsed time. Each completed level includes residuals, DoFs, mesh fingerprints,
solver convergence, requested marking, actual refinement growth, graph errors
and effectivities. Error diagnostics have a separate `errors_seconds` duration.

`cli.py` provides `run` and `export`. Resume replays completed refinements, checks
provenance, and reloads the last solution; without a saved solution it recomputes
that level for a warm start. An unfinished level is repeated. Overwrite replaces
only the selected study directory. Checkpoints are optional; the refinement
journal is always saved.

`figures.py` combines existing study CSVs into `convergence.csv` and creates
`convergence.pdf` and `convergence.svg`, with colour-blind-friendly colours and distinct markers.
The combined CSV includes both studies' error and effectivity columns; only the
estimator is plotted. Export copies saved diagnostics without recomputing errors.
The README displays `results/convergence.svg` linked to the PDF.
The dotted comparison line is labelled $`N^{-1/3}`$.
It supports either or both studies and warns about unreached targets. Metadata
is combined separately. `animation.py` is invoked by `export --gif`: it replays
the final adaptive checkpoint, or uniform if adaptive is absent, and writes
`comparison.gif` with the field and signed reference difference. Scales stay
fixed across time and include negative values. Plain export preserves an existing
GIF only while its source study is unchanged. Export does not solve an FE system.
