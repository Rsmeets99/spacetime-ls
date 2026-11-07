# Space-time least squares for evolution equations with boundary data

Companion code for the paper of the same title by **Robin Smeets**. The numerical
experiments use conforming P1 space-time least squares and compare uniform and
adaptive refinement. See [CITATION.cff](CITATION.cff) for citation information.

The paper example heats a composite plate from a boundary reservoir, with
anisotropic, time-dependent conductivity and a smoothly opening connector.
The [problem formulations](configs/README.md) specify the operators, boundary
conditions and verification examples.

[Install](INSTALL.md) · [Reproduce and audit](src/spacetime_ls/README.md#reproduction-and-sensitivity-audit) · [Implementation](src/spacetime_ls/README.md) · [MIT license](LICENSE)

<table>
  <tr>
    <td width="45%" valign="middle">
      <a href="results/convergence.pdf"><img src="results/convergence.svg" width="100%" alt="Uniform and adaptive convergence with an N to the minus one-third reference line"></a>
    </td>
    <td width="55%" valign="middle">
      <a href="results/comparison.gif"><img src="results/comparison.gif" width="100%" alt="Computed temperature and its signed difference from the numerical reference"></a>
    </td>
  </tr>
</table>

The convergence preview links to the PDF. The animation shows the computed
temperature beside its difference from an independently computed numerical reference.

**Results, rerun on 7 November 2026** ([CSV](results/convergence.csv)). Log–log fits of $`\eta`$ against free DoFs give slopes **−0.333**
(last three uniform levels) and **−0.347** (last eight adaptive levels), close
to the $`N^{-1/3}`$ comparison rate. The final adaptive interval flattens to
**−0.249**, so these data do not establish a better adaptive asymptotic rate.
At 2.883M free DoFs, adaptive reaches $`\eta=0.02455`$, about **40% smaller** than
uniform's 0.04114 at the same size (log–log interpolation).

**Graph errors.** Runs record $`E_M=\lVert U_h-U\rVert_{L^2_M(Q)}`$ for temperature and
both flux components, $`e_X`$, $`e_{X_G}`$, and the ratios $`\eta/e_X`$,
$`\eta/e_{X_G}`$ and $`e_{X_G}/e_X`$. For the true solution,
$`e_X^2=E_M^2+\eta^2-\eta_A^2`$ and $`e_{X_G}^2=E_M^2+\eta^2`$.
The heated channel uses a validated numerical reference with a recorded
reference-error allowance; see the [definitions](src/spacetime_ls/README.md#graph-errors).
State-error quadrature uses a validated, cached interpolant and parallel batches;
its interpolation allowance is included in the reported reference uncertainty.
At the final levels, the estimated $`\eta/e_X`$ is approximately **1.0022 uniform**
and **1.0008 adaptive**; $`\eta/e_{X_G}`$ is approximately **0.9996** and **0.9999**.
The reference allowance alone changes these ratios by up to about 0.00011
(0.011 percentage points when expressed as a percentage). Extra digits in the CSV
are retained for numerical comparisons, not asserted as true-error accuracy.

The [completed final-mesh audit](results/audit/audit.md) changed both effectivity
ratios by less than $`7.5\times10^{-11}`$ under higher evaluation quadrature and
$`2.4\times10^{-12}`$ under a tighter solve. These sensitivities are much smaller
than the reference allowance above; the audit keeps assembly quadrature fixed.

The recorded runs, including graph-error diagnostics, took **269 s uniform**
(5 levels) and **1,081 s adaptive** (36 levels), using total session elapsed time
on Linux/WSL2 with eight threads; see [metadata](results/metadata.json).
The subsequent audits took about **47 minutes** in total, separately from the runs.
Adaptive improves estimator accuracy per DoF here, but the full adaptive study
took longer.

## Run and plot

From the repository root, using the environment's Python (see [installation](INSTALL.md)):

```sh
python -m spacetime_ls run --config configs/paper.toml --mode uniform --overwrite --checkpoints
python -m spacetime_ls run --config configs/paper.toml --mode adaptive --overwrite --checkpoints
python -m spacetime_ls.audit
python -m spacetime_ls export --gif
```

These commands replace the existing local studies. The audit uses only their
final completed meshes and writes `audit.csv` (measurements and provenance) and
`audit.md` (readable tables) under `results/audit/`. Both reports are generated
automatically and distributed with the results they audit. The audit can run
before export and needs the saved checkpoints and refinement journals.

**All paper results are in `results/`:** `uniform/`, `adaptive/`,
`history.csv`, `convergence.csv`, `convergence.pdf`, `convergence.svg`, `metadata.json`,
`comparison.gif` and `audit/`. Adaptive solves have a
**3,000,000-total-DoF hard ceiling**; a refinement above it is not solved, so the
last completed level may be smaller. These runs finished at **2,884,353 total
DoFs adaptive** and **3,981,555 uniform**. The next adaptive mesh exceeded the
ceiling; this is the expected stopping condition.
Export plots completed levels, including studies that stopped below their target.
The plot uses free DoFs; its SVG provides the README preview. Error diagnostics
are computed during each run and copied from the study's `history.csv` into
`convergence.csv` by export; the plot continues to show only $`\eta`$.
Export also combines the full study histories into `results/history.csv`, with a
`mode` column identifying uniform and adaptive rows.

The `--gif` flag adds `results/comparison.gif`, using the final adaptive checkpoint (uniform
if adaptive is absent), with fixed scales across time. The heated-channel
reference is numerical. Saved checkpoints are required.
Plain `export` keeps an existing GIF when its source study is unchanged;
after rerunning that study, use `export --gif` to regenerate it.

`--resume` continues completed levels after Ctrl+C, repeating an unfinished level;
the numerical setup and source must match. `--overwrite` replaces the selected
study. `--no-checkpoints` omits solution arrays while retaining the resume journal;
a finished study without checkpoints needs `--overwrite --checkpoints` for a GIF.

For a bounded paper run, substitute `small.toml` for `paper.toml`: a 65,000-DoF target and
100,000-DoF ceiling in both modes, using the same `results/` paths.
`smooth.toml` and `polynomial.toml` are verification examples whose outputs go to
`local_dev/smooth/` and `local_dev/polynomial/`; export them with, for example,
`python -m spacetime_ls export --output local_dev/polynomial`.

## Distributed data and reproducibility

The repository's `results/` includes the current paper figures, convergence data,
metadata, completed audit and a single combined `history.csv`. The history retains every recorded
column, including iterations, algebraic residuals, mesh counts, timings and accuracy
diagnostics. `results/uniform/`, `results/adaptive/` and `results/reproduction/` are
local, ignored directories; reference caches are also excluded. A fresh clone can reproduce the plot
and numerical statements directly, with only NumPy and Matplotlib:

```sh
python src/spacetime_ls/postprocess.py --metadata results/metadata.json
```

This writes `convergence_reproduced.pdf`, `convergence_reproduced.svg`,
`reproduction.json` and `reproduction.md` under `results/reproduction/`, preserving
the original figures and data. These regenerated files are ignored by Git.
See the [implementation notes](src/spacetime_ls/README.md#reproduction-and-sensitivity-audit)
for audit settings, provenance validation, dependencies and timing conventions.
