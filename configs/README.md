# Paper setting and problem configurations

The paper *Space-time least squares for evolution equations with boundary data*,
by Robin Smeets, treats evolution problems with
time-dependent coefficients, spatial material interfaces and inhomogeneous
boundary data. The experiments use $`\Omega=(0,1)^2`$, $`Q=(0,T)\times\Omega`$ and
$`U=(v,\sigma_x,\sigma_y)`$ in the first-order formulation

```math
LU=M\partial_tU+KU+NU=f,\qquad U(0)=U_0,\qquad \beta U=g_A\ \text{on }\Sigma_A.
```

Here $`M`$ is the positive coefficient weight, $`N`$ is the zeroth-order operator,
and all examples use

```math
KU=\begin{pmatrix}-\nabla\cdot\sigma\\-\nabla v\end{pmatrix},\qquad
\beta U=\sigma_x+\alpha v,\qquad \Sigma_A=(0,T)\times\{x=1\}.
```

The homogeneous conservative conditions are $`v=0`$ at $`x=0`$ and $`\sigma_y=0`$
at $`y=0,1`$. Only these constrain the trial space. Initial and absorbing data
are imposed weakly through

```math
\eta^2=2J(U_h)=
\int_Q(LU_h-f)^TM^{-1}(LU_h-f)
+\int_\Omega(U_h(0)-U_0)^TM(0)(U_h(0)-U_0)
+\int_{\Sigma_A}\frac{\lvert\beta U_h-g_A\rvert^2}{\alpha}.
```

The discretization uses globally continuous vector P1 fields on conforming,
interface-fitted space-time tetrahedra. Standard Dörfler marking captures 25%
of the **total squared** cell indicators. The time term is $`MU_t`$; $`M_t`$ is
not added to $`N`$.

## `paper.toml` — reservoir-heated Cattaneo channel

The physical variables are temperature $`\theta`$ and heat flux $`\mathbf j`$, stored
as $`v=\theta`$ and $`\sigma=-\mathbf j`$. Choose $`T=2`$, $`\tau=0.08`$, $`\alpha=4`$,
$`f=0`$, $`U_0=0`$, the common $`K`$ above, and

```math
M=\mathrm{diag}\left(1,\frac{\tau}{\kappa_{xx}},\frac{\tau}{\kappa_{yy}}\right),\qquad
N=\mathrm{diag}\left(0,\frac{1}{\kappa_{xx}},\frac{1}{\kappa_{yy}}\right).
```

The resulting Cattaneo system is

```math
\theta_t+\nabla\cdot\mathbf j=0,\qquad
\tau\mathbf j_t+\mathbf j=-\kappa\nabla\theta,\qquad
\kappa=(1+0.15t)\mathrm{diag}(k_x,k_y).
```

Outside $`0.45\lt x\lt 0.55`$, $`k_x=0.12`$; inside,
$`k_x=0.03+0.09S((t-0.9)/0.6)`$. The transverse conductivity is $`k_y=0.006`$
for $`0.25\lt y\lt 0.75`$ and $`0.002`$ elsewhere. The clamped quintic
$`S(z)=10z^3-15z^4+6z^5`$ on $`(0,1)`$ is zero below and one above.

The plate starts with zero temperature and flux. Its left boundary is cold
($`\theta=0`$), its horizontal boundaries are insulated ($`j_y=0`$), and the right
reservoir supplies

```math
g_A=4S(t/0.5)B(y),\qquad
B(y)=\left[\max\left(1-((y-0.5)/0.25)^2,0\right)\right]^3,
\qquad j_x=4(\theta-g_A/4)\quad\text{at }x=1.
```

Thus boundary heating drives the initially cold plate while the resistive
connector opens smoothly. An independent numerical temperature/flux reference
supplies the weighted state and graph-error diagnostics, with a recorded reference
uncertainty, and the optional comparison GIF. The recorded paper runs use volume,
initial, absorbing and state-error quadrature orders **12, 4, 16 and 8**, respectively,
and PCG tolerance **`1e-10`**. `error_order` may be increased independently of
assembly and estimator quadrature. The [completed audit](../results/audit/audit.md)
evaluates the final solutions at orders **16, 6, 24 and 12**, then repeats with
PCG tolerance **`1e-12`** on the same assembled problem. Definitions and limitations
are in the [implementation notes](../src/spacetime_ls/README.md#graph-errors).

Outputs are in `results/`. Limits apply to **total DoFs**:

| Mode | Target | Hard ceiling |
|---|---:|---:|
| Uniform | 1,500,000 | 5,000,000 |
| Adaptive | 3,000,000 | 3,000,000 |

Uniform refinement jumps from 511,803 to 3,981,555 DoFs and completes that level.
The ceiling is checked before assembly and solve: adaptive may finish below
3M when the next refinement exceeds it. Export still plots all completed levels.
`--target-dofs` and `--max-dofs` override the selected limits.

## `small.toml` — bounded paper run

The operators $`K,M,N`$, state, forcing, initial data and reservoir condition are
identical to `paper.toml`. Only the limits change: a 65,000-total-DoF target and
a 100,000-DoF ceiling in both modes. This runs the same heated-channel experiment
at a smaller resolution, with the same `results/` paths.

## `smooth.toml` — smooth moving Gaussian

Choose $`T=1`$, $`M=I_3`$, $`N=0`$, $`\alpha=1`$, $`U_0=0`$ and the common $`K`$ above.
Use the potential

```math
\psi=t^2xy^2(1-y)^2\exp\!\left(-\frac{(x-1/4-13t/20)^2+(y-1/2)^2}{0.12^2}\right).
```

The exact state is $`U=(\psi_t,\psi_x,\psi_y)`$. With
$`f=(\psi_{tt}-\Delta\psi,0,0)`$, the resulting forced wave system is

```math
v_t-\nabla\cdot\sigma=\psi_{tt}-\Delta\psi,\qquad
\sigma_t-\nabla v=0.
```

The homogeneous conditions remain $`v\rvert_{x=0}=0`$ and $`\sigma_y\rvert_{y=0,1}=0`$;
at $`x=1`$, prescribe $`\sigma_x+v=g_A=(\psi_x+\psi_t)\rvert_{x=1}`$.
The Gaussian moves to the right and provides a smooth manufactured solution.
Outputs: `local_dev/smooth/`. Target/ceiling: 5,000/50,000 total DoFs.

## `polynomial.toml` — polynomial verification

Choose $`T=1`$, $`M=I_3`$, $`N=0`$, $`\alpha=1`$, $`U_0=0`$ and the common $`K`$ above.
Set $`H(y)=1+y^2(1-y)^2`$ and $`\psi=t^2xH(y)`$. Then

```math
U=(2txH,\ t^2H,\ t^2xH'),\qquad
f=\bigl(x(2H-t^2H''),0,0\bigr).
```

The resulting polynomial forced wave problem is

```math
v_t-\nabla\cdot\sigma=x(2H-t^2H''),\qquad
\sigma_t-\nabla v=0.
```

The homogeneous boundaries are again $`v\rvert_{x=0}=0`$ and $`\sigma_y\rvert_{y=0,1}=0`$;
the absorbing datum is $`g_A=(t^2+2t)H(y)`$ at $`x=1`$.
Outputs: `local_dev/polynomial/`. Target/ceiling: 1,000/10,000 total DoFs.
