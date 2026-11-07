Overall audit status: completed

# Uniform sensitivity audit

Saved final level 4; 3,981,555 total / 3,941,680 free DoFs. All rows below are NEW evaluations.

A: saved solution, original quadrature. B: same solution, higher quadrature. C: tighter solve of the same assembled problem, higher evaluation quadrature.

| Quantity | A | B | C |
|---|---:|---:|---:|
| eta | 0.0370633989189 | 0.0370633989189 | 0.0370633989189 |
| eta_volume | 0.0369549718842 | 0.0369549718842 | 0.036954971884 |
| eta_initial | 0.00103324851563 | 0.00103324851563 | 0.00103324851851 |
| eta_absorbing | 0.00263780021294 | 0.00263780021294 | 0.00263780021388 |
| E_M | 0.00101256241118 | 0.00101256240582 | 0.00101256240848 |
| e_X | 0.0369832777359 | 0.0369832777358 | 0.0369832777358 |
| e_X_G | 0.0370772278098 | 0.0370772278096 | 0.0370772278097 |
| eta_over_e_X | 1.0021664165 | 1.0021664165 | 1.0021664165 |
| eta_over_e_X_G | 0.999627024681 | 0.999627024685 | 0.999627024683 |
| e_X_G_over_e_X | 1.0025403393 | 1.0025403393 | 1.0025403393 |
| reference_state_bound | 0.000137856387856 | 0.000137856387856 | 0.000137856387856 |
| e_X_reference_uncertainty | 4.0310722217e-06 | 4.03107220173e-06 | 4.03107221164e-06 |
| e_X_G_reference_uncertainty | 4.0208589874e-06 | 4.02085896748e-06 | 4.02085897737e-06 |
| evaluation_quadrature | {'volume': 12, 'initial': 4, 'absorbing': 16, 'state': 8} | {'volume': 16, 'initial': 6, 'absorbing': 24, 'state': 12} | {'volume': 16, 'initial': 6, 'absorbing': 24, 'state': 12} |
| solver_tolerance | 1e-10 | 1e-10 | 1e-12 |
| iterations | None | None | 27 |
| algebraic_relative_residual | 6.076757439621448e-10 | 6.076757439621448e-10 | 6.286956002259054e-12 |

`iterations = None` means no solve was performed for that evaluation. Historical iteration counts are retained separately in the CSV.

## B minus A (quadrature)

| Quantity | Signed change | Absolute change | Relative change (%) | Ratio change (pp) |
|---|---:|---:|---:|---:|
| eta | -2.78041e-14 | 2.78041e-14 | -7.5018e-11 | — |
| eta_volume | -2.78944e-14 | 2.78944e-14 | -7.5482e-11 | — |
| eta_initial | 0 | 0 | 0 | — |
| eta_absorbing | 2.81893e-17 | 2.81893e-17 | 1.0687e-12 | — |
| E_M | -5.36363e-12 | 5.36363e-12 | -5.2971e-07 | — |
| e_X | -1.74721e-13 | 1.74721e-13 | -4.7243e-10 | — |
| e_X_G | -1.7427e-13 | 1.7427e-13 | -4.7002e-10 | — |
| eta_over_e_X | 3.98281e-12 | 3.98281e-12 | 3.9742e-10 | 3.98281e-10 |
| eta_over_e_X_G | 3.94862e-12 | 3.94862e-12 | 3.9501e-10 | 3.94862e-10 |
| e_X_G_over_e_X | 2.42029e-14 | 2.42029e-14 | 2.4142e-12 | 2.42029e-12 |
| reference_state_bound | 0 | 0 | 0 | — |
| e_X_reference_uncertainty | -1.99771e-14 | 1.99771e-14 | -4.9558e-07 | — |
| e_X_G_reference_uncertainty | -1.99216e-14 | 1.99216e-14 | -4.9546e-07 | — |

## C minus B (algebraic)

| Quantity | Signed change | Absolute change | Relative change (%) | Ratio change (pp) |
|---|---:|---:|---:|---:|
| eta | -6.93889e-18 | 6.93889e-18 | -1.8722e-14 | — |
| eta_volume | -1.47209e-13 | 1.47209e-13 | -3.9835e-10 | — |
| eta_initial | 2.87391e-12 | 2.87391e-12 | 2.7814e-07 | — |
| eta_absorbing | 9.36555e-13 | 9.36555e-13 | 3.5505e-08 | — |
| E_M | 2.66134e-12 | 2.66134e-12 | 2.6283e-07 | — |
| e_X | 6.05765e-15 | 6.05765e-15 | 1.6379e-11 | — |
| e_X_G | 7.2671e-14 | 7.2671e-14 | 1.96e-10 | — |
| eta_over_e_X | -1.64313e-13 | 1.64313e-13 | -1.6396e-11 | -1.64313e-11 |
| eta_over_e_X_G | -1.95943e-12 | 1.95943e-12 | -1.9602e-10 | -1.95943e-10 |
| e_X_G_over_e_X | 1.80078e-12 | 1.80078e-12 | 1.7962e-10 | 1.80078e-10 |
| reference_state_bound | 0 | 0 | 0 | — |
| e_X_reference_uncertainty | 9.91568e-15 | 9.91568e-15 | 2.4598e-07 | — |
| e_X_G_reference_uncertainty | 9.88792e-15 | 9.88792e-15 | 2.4592e-07 | — |

A ratio change of 0.0001 equals 0.01 percentage points in 100 × (ratio − 1); it is not a 0.01% relative change in that excess.

Reference allowance is held fixed and reported separately. These are sensitivity checks, not interval-certified bounds. A small Euclidean algebraic residual is not a rigorous energy-error bound. Assembly quadrature is unchanged in C; this audit does not re-solve a higher-order assembled problem.

# Adaptive sensitivity audit

Saved final level 35; 2,884,353 total / 2,882,995 free DoFs. All rows below are NEW evaluations.

A: saved solution, original quadrature. B: same solution, higher quadrature. C: tighter solve of the same assembled problem, higher evaluation quadrature.

| Quantity | A | B | C |
|---|---:|---:|---:|
| eta | 0.0245462186781 | 0.024546218678 | 0.024546218678 |
| eta_volume | 0.0245240855479 | 0.0245240855479 | 0.0245240855479 |
| eta_initial | 0.00015741730959 | 0.00015741730959 | 0.000157417309357 |
| eta_absorbing | 0.0010301937788 | 0.0010301937788 | 0.00103019377735 |
| E_M | 0.000384559749421 | 0.000384559632585 | 0.000384559632385 |
| e_X | 0.0245276056388 | 0.0245276056369 | 0.024527605637 |
| e_X_G | 0.0245492308962 | 0.0245492308943 | 0.0245492308943 |
| eta_over_e_X | 1.00075886084 | 1.00075886091 | 1.00075886091 |
| eta_over_e_X_G | 0.999877298882 | 0.999877298956 | 0.999877298957 |
| e_X_G_over_e_X | 1.00088167014 | 1.00088167014 | 1.00088167013 |
| reference_state_bound | 0.000137856387856 | 0.000137856387856 | 0.000137856387856 |
| e_X_reference_uncertainty | 2.54867771636e-06 | 2.54867705995e-06 | 2.54867705882e-06 |
| e_X_G_reference_uncertainty | 2.54643283575e-06 | 2.54643217991e-06 | 2.54643217879e-06 |
| evaluation_quadrature | {'volume': 12, 'initial': 4, 'absorbing': 16, 'state': 8} | {'volume': 16, 'initial': 6, 'absorbing': 24, 'state': 12} | {'volume': 16, 'initial': 6, 'absorbing': 24, 'state': 12} |
| solver_tolerance | 1e-10 | 1e-10 | 1e-12 |
| iterations | None | None | 33 |
| algebraic_relative_residual | 1.2962153495202477e-09 | 1.2962153495202477e-09 | 1.4161375921117115e-11 |

`iterations = None` means no solve was performed for that evaluation. Historical iteration counts are retained separately in the CSV.

## B minus A (quadrature)

| Quantity | Signed change | Absolute change | Relative change (%) | Ratio change (pp) |
|---|---:|---:|---:|---:|
| eta | -2.40676e-14 | 2.40676e-14 | -9.805e-11 | — |
| eta_volume | -2.40918e-14 | 2.40918e-14 | -9.8237e-11 | — |
| eta_initial | 0 | 0 | 0 | — |
| eta_absorbing | 9.54098e-18 | 9.54098e-18 | 9.2613e-13 | — |
| E_M | -1.16836e-10 | 1.16836e-10 | -3.0382e-05 | — |
| e_X | -1.85592e-12 | 1.85592e-12 | -7.5667e-09 | — |
| e_X_G | -1.85428e-12 | 1.85428e-12 | -7.5533e-09 | — |
| eta_over_e_X | 7.47427e-11 | 7.47427e-11 | 7.4686e-09 | 7.47427e-09 |
| eta_over_e_X_G | 7.45434e-11 | 7.45434e-11 | 7.4553e-09 | 7.45434e-09 |
| e_X_G_over_e_X | 1.33671e-13 | 1.33671e-13 | 1.3355e-11 | 1.33671e-11 |
| reference_state_bound | 0 | 0 | 0 | — |
| e_X_reference_uncertainty | -6.56409e-13 | 6.56409e-13 | -2.5755e-05 | — |
| e_X_G_reference_uncertainty | -6.55833e-13 | 6.55833e-13 | -2.5755e-05 | — |

## C minus B (algebraic)

| Quantity | Signed change | Absolute change | Relative change (%) | Ratio change (pp) |
|---|---:|---:|---:|---:|
| eta | -3.46945e-18 | 3.46945e-18 | -1.4134e-14 | — |
| eta_volume | 6.26096e-14 | 6.26096e-14 | 2.553e-10 | — |
| eta_initial | -2.32994e-13 | 2.32994e-13 | -1.4801e-07 | — |
| eta_absorbing | -1.45489e-12 | 1.45489e-12 | -1.4123e-07 | — |
| E_M | -1.99927e-13 | 1.99927e-13 | -5.1988e-08 | — |
| e_X | 5.7971e-14 | 5.7971e-14 | 2.3635e-10 | — |
| e_X_G | -3.13638e-15 | 3.13638e-15 | -1.2776e-11 | — |
| eta_over_e_X | -2.36544e-12 | 2.36544e-12 | -2.3636e-10 | -2.36544e-10 |
| eta_over_e_X_G | 1.27565e-13 | 1.27565e-13 | 1.2758e-11 | 1.27565e-11 |
| e_X_G_over_e_X | -2.49356e-12 | 2.49356e-12 | -2.4914e-10 | -2.49356e-10 |
| reference_state_bound | 0 | 0 | 0 | — |
| e_X_reference_uncertainty | -1.13104e-15 | 1.13104e-15 | -4.4378e-08 | — |
| e_X_G_reference_uncertainty | -1.12063e-15 | 1.12063e-15 | -4.4008e-08 | — |

A ratio change of 0.0001 equals 0.01 percentage points in 100 × (ratio − 1); it is not a 0.01% relative change in that excess.

Reference allowance is held fixed and reported separately. These are sensitivity checks, not interval-certified bounds. A small Euclidean algebraic residual is not a rigorous energy-error bound. Assembly quadrature is unchanged in C; this audit does not re-solve a higher-order assembled problem.
