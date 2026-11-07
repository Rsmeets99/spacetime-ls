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

The public `results/history.csv` combines both study histories. The complete study
directories, including their CSV/JSON journals and checkpoints, remain ignored.
Reference caches are also ignored. The separate
[reproduction tools](#reproduction-and-sensitivity-audit) validate this journal,
reproduce the plot without importing this package, and audit saved solutions
without altering the run/resume provenance policy. Their volume-residual audit
uses direct integration with the original coefficients, bypassing the cached
moments when changing quadrature order.

`figures.py` copies both complete study CSVs into `history.csv`, adding a `mode`
column without recomputing or rounding their values. It also writes `convergence.csv` and creates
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

## Reproduction and sensitivity audit

All tools are in this package; paper outputs are stored under `results/`.
Audit outputs use `results/audit/`; CSV-only reproduction uses `results/reproduction/`.
The reproduction directory is ignored by Git.
The [main README](../../README.md#run-and-plot) gives the full sequence: uniform
and adaptive runs with `--checkpoints`, optional audit, then export.

### CSV-only reproduction

```sh
python src/spacetime_ls/postprocess.py --metadata results/metadata.json
```

Only NumPy and Matplotlib are required. This standalone script imports neither
the solver package nor NGSolve, Netgen or SciPy. Omit `--metadata` to read only
`results/convergence.csv`. Study directories and checkpoints are unnecessary.
Outputs in `results/reproduction/` are `convergence_reproduced.pdf`,
`convergence_reproduced.svg`, `reproduction.json` and `reproduction.md`;
baseline figures/data are not overwritten.

It checks required columns, positive ordered DoFs, trailing all-NaN padding,
residual decomposition, graph-error identities and ratios. It calculates the last
three uniform and last eight adaptive log–log fits, the last adaptive interval,
and the reduction at the final adaptive free-DoF count using log–log interpolation
of uniform data. Extrapolation is rejected. Final graph errors and reference
uncertainties are reported from the CSV. The dotted guide is not a fitted slope.

### Final-mesh sensitivity

```sh
python -m spacetime_ls.audit
```

The full installation is required. The audit reads each study's `history.csv`,
metadata/status, per-level records, `base.vol`, marking arrays and final
`solution.npy`. It does not require export or consult potentially stale combined
data. It evaluates **only the final completed mesh of each study**. Earlier meshes
and operators are replayed solely to rebuild multigrid; earlier solutions are
not re-solved or evaluated. Missing checkpoints are reported explicitly. A fresh
clone contains the combined public history, but neither private study directory.

| Variant | Solution | Volume / initial / absorbing / state orders | Solver tolerance |
|---|---|---|---|
| A | Saved final solution | Recorded: 12 / 4 / 16 / 8 | Recorded `1e-10`; no new solve |
| B | Same saved solution | 16 / 6 / 24 / 12 | No new solve |
| C | Tighter solve, same mesh and original assembled problem | Same as B | `1e-12` |

All volume evaluations integrate the original weighted residual directly,
**without cached coefficient moments**. The original absorbing datum and
material-side initial weights are retained. The reference and state table stay
fixed across A/B/C, with their hashes and separate allowance recorded. A must
reproduce the saved diagnostics. C retains the original assembly quadrature and
uses the checkpoint as its starting iterate.

The version-controlled outputs in `results/audit/` are `audit.csv` and the readable
tables in `audit.md`. A completed CSV contains six evaluation rows (mode, A/B/C,
final DoFs, quadrature, norms, effectivities, solver information and reference
allowance), together with overall and per-study status. Its `study_details_json`
column preserves complete provenance, configuration, input/code/cache hashes,
machine details, timing and comparison results as JSON within each CSV cell.
No separate metadata JSON file is produced. An interrupted audit with no completed
evaluations retains explicitly labelled `study` or `status` rows without numerical
values; only `record_type=evaluation` rows are measurements. Temporary worker
checkpoints and atomic-write files remain ignored; completed outputs are tracked.
B−A measures evaluation-quadrature sensitivity; C−B measures solver sensitivity.
New iteration counts are distinguished from saved counts. Separate processes
release memory between studies. Interruptions retain completed evaluations with
an incomplete status. Repeating the command replaces only `audit.*`.

Higher orders and tighter tolerance are configurable:

```sh
python -m spacetime_ls.audit --volume-order 18 --initial-order 8 --absorbing-order 28 --error-order 14 --tolerance 1e-13
```

Orders must exceed the recorded settings. There is no refinement-level selector:
both final meshes are always used. The default state rule uses 343 tetrahedral
points, versus 46 at order eight, so these integrations can be substantially slower
than the original error stage.

Numerical source hashes must match. The 7 November 2026 runs and audits have matching
source maps, with no source exceptions used. For older records, the audit permits
four named audit/post-processing/test modules and one reviewed export-only change,
restricted to an exact old/new hash pair. Any such additions or changes are
recorded explicitly. Other source, dependency, configuration, mesh, checkpoint
and reference mismatches are rejected. Normal resume retains its strict comparison
of the complete source map. Raw-vector hashes in audit rows differ from `.npy`
file hashes, which include a file header.

A ratio change of 0.0001 is 0.01 percentage points in `100 × (ratio − 1)`, not a
0.01% relative change in the small excess; the tables distinguish these quantities.
Small Euclidean algebraic residuals are not rigorous energy-error bounds. The audit
and reference allowances are not interval-certified. C does not test reassembly
at higher quadrature. Extra CSV digits describe computed estimates, not guaranteed
true-error accuracy.

### Completed audit — 7 November 2026

Both final meshes have completed A/B/C evaluations in
[audit.csv](../../results/audit/audit.csv), with the generated tables in
[audit.md](../../results/audit/audit.md). The audit metadata matches the rerun study
metadata. The reference cache and state-interpolation table were reused and kept
fixed. Direct evaluation A agrees with the saved residual/error diagnostics to
within $`4\times10^{-11}`$ relatively.

Absolute changes from the recorded audit are:

| Study | Comparison | Change in eta | Change in E_M | Largest change in either effectivity ratio |
|---|---|---:|---:|---:|
| Uniform | B−A: quadrature | 2.78e-14 | 5.36e-12 | 3.98e-12 |
| Adaptive | B−A: quadrature | 2.41e-14 | 1.17e-10 | 7.47e-11 |
| Uniform | C−B: algebraic | 6.94e-18 | 2.66e-12 | 1.96e-12 |
| Adaptive | C−B: algebraic | 3.47e-18 | 2.00e-13 | 2.37e-12 |

The two ratios here are $`\eta/e_X`$ and $`\eta/e_{X_G}`$. The largest changes
correspond to $`7.47\times10^{-9}`$ and $`2.37\times10^{-10}`$ percentage points,
respectively. The tighter solves required 27 uniform and 33 adaptive iterations;
their independently measured algebraic residuals were $`6.29\times10^{-12}`$ and
$`1.42\times10^{-11}`$. These residuals use a different normalization from the PCG
stopping criterion and need not equal its requested tolerance.

The unchanged reference-state allowance is $`1.37856\times10^{-4}`$, including
$`1.95900\times10^{-5}`$ for table interpolation. It induces graph-error allowances
of about $`4.03\times10^{-6}`$ uniform and $`2.55\times10^{-6}`$ adaptive, or up to
0.00011 in an effectivity ratio (0.011 percentage points). The tested quadrature
and algebraic changes are therefore negligible at the README's displayed precision;
the reference allowance limits the interpretation to roughly $`10^{-4}`$ in the
ratios. This supports the reported sub-percent comparisons, subject to that
allowance and the unchanged assembly quadrature; it is not interval certification.

### Current records and timing

The 7 November 2026 `results/history.csv` contains 41 rows: 5 uniform and 36 adaptive
levels. Every study-history field is copied verbatim; only the identifying `mode` column
is added. Convergence values agree with the combined convergence CSV and metadata.
Check the public history against convergence data and metadata with:

```sh
python -m spacetime_ls.study_records
```

This command requires no study directories and validates the currently exported
files, including after a fresh run. Each study records its configuration and source
provenance automatically; export includes the study metadata in
`results/metadata.json`. Evidence of an actual audit is recorded in
`results/audit/audit.csv`, including its completion status and the hashes of the
studied meshes, solutions and inputs. The run, audit and export commands regenerate
these records without a separately maintained manifest.

| Study | Sum of completed level times | Total session elapsed | Subsequent audit elapsed |
|---|---:|---:|---:|
| Uniform | 269.161344 s | 269.226268 s | 1522.620494 s |
| Adaptive | 1058.925263 s | 1081.393443 s | 1298.041835 s |

The main README uses total session elapsed from `metadata.json`; level times are
summed from `history.csv`. These runs used CPython 3.12.3, NGSolve/Netgen 6.2.2608,
NumPy 2.5.4, SciPy 1.18.1 and Matplotlib 3.11.2 on Ubuntu 24.04 under WSL2,
with eight NGSolve/diagnostic threads and one BLAS thread. Adaptive's final
unsolved refinement to 3,786,654 total DoFs is included in session time, without
a completed-level row. Level timers also end before saving each record. Audit
times include rebuilding the mesh hierarchy, A/B/C evaluations and the tighter
solve; neither audit nor export time is included in the study timings.

The current CSV gives a uniform slope of −0.332614 over levels 2–4
(64,972–3,941,680 free DoFs), and an adaptive slope of −0.347307 over levels 28–35
(475,490–2,882,995 free DoFs). The final adaptive interval has slope −0.248834.
At the final adaptive size, log–log interpolation gives uniform eta 0.0411438
versus adaptive eta 0.0245462, a 40.34% reduction. These fits describe the computed
range and do not establish adaptive optimality.

### Focused checks

```sh
python -m unittest spacetime_ls.test_reproducibility -v
```

These lightweight tests cover slopes, NaN padding, interpolation, input protection,
record consistency, provenance, audit bookkeeping/CSV merging and percentage points.
They do not run numerical audits. The plotting test blocks imports of the PDE
libraries and solver package. This test suite and CSV-only reproduction are
separate commands; their execution is not implied by the completed paper runs
or sensitivity audit.
