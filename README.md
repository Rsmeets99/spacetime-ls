# Space-time least squares for evolution equations with mixed and absorbing boundary conditions

Companion code for the paper of the same title by **Robin Smeets**. The numerical
experiments use conforming P1 space-time least squares and compare uniform and
adaptive refinement. See [CITATION.cff](CITATION.cff) for citation information.

The paper example heats a composite plate from a boundary reservoir, with
anisotropic, time-dependent conductivity and a smoothly opening connector.
The [problem formulations](configs/README.md) specify the operators, boundary
conditions and verification examples.

[Install](INSTALL.md) · [Implementation](src/spacetime_ls/README.md) · [MIT license](LICENSE)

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

**Results** ([CSV](results/convergence.csv)). Log–log fits of $`\eta`$ against free DoFs give slopes **−0.333**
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
At the final levels, $`\eta/e_X`$ is **1.00217 uniform** and **1.00076 adaptive**;
$`\eta/e_{X_G}`$ is **0.999627** and **0.999877**, respectively.

The recorded runs, including graph-error diagnostics, took **233 s uniform**
(5 levels) and **965 s adaptive** (36 levels) on the machine documented in
[metadata](results/metadata.json).
Adaptive improves estimator accuracy per DoF here, but the full adaptive study
took longer.

## Run and plot

From the repository root, using the environment's Python (see [installation](INSTALL.md)):

```sh
python -m spacetime_ls run --config configs/paper.toml --mode uniform
python -m spacetime_ls run --config configs/paper.toml --mode adaptive
python -m spacetime_ls export
```

**All paper results are in `results/`:** `uniform/`, `adaptive/`,
`convergence.csv`, `convergence.pdf`, `convergence.svg` and `metadata.json`. Adaptive solves have a
**3,000,000-total-DoF hard ceiling**; a refinement above it is not solved, so the
last completed level may be smaller. These runs finished at **2,884,353 total
DoFs adaptive** and **3,981,555 uniform**. The next adaptive mesh exceeded the
ceiling; this is the expected stopping condition.
Export plots completed levels, including studies that stopped below their target.
The plot uses free DoFs; its SVG provides the README preview. Error diagnostics
are computed during each run and copied from the study's `history.csv` into
`convergence.csv` by export; the plot continues to show only $`\eta`$.

```sh
python -m spacetime_ls export --gif
```

This adds `results/comparison.gif`, using the final adaptive checkpoint (uniform
if adaptive is absent), with fixed scales across time. The heated-channel
reference is numerical. Saved checkpoints are required.
Plain `export` keeps an existing GIF when its source study is unchanged;
after rerunning that study, use `export --gif` to regenerate it.

`--resume` continues completed levels after Ctrl+C, repeating an unfinished level;
the numerical setup and source must match. `--overwrite` replaces the selected
study. `--no-checkpoints` omits solution arrays while retaining the resume journal;
a finished study without checkpoints needs `--overwrite --checkpoints` for a GIF.

For a bounded paper run, substitute `configs/small.toml`: a 65,000-DoF target and
100,000-DoF ceiling in both modes, using the same `results/` paths.
`smooth.toml` and `polynomial.toml` are verification examples whose outputs go to
`local_dev/smooth/` and `local_dev/polynomial/`; export them with, for example,
`python -m spacetime_ls export --output local_dev/polynomial`.
