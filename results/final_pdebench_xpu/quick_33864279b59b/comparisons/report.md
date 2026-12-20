# PDEBench diffusion–sorption comparison

Smoke test only. Do not interpret as research results.

Each relative L2 is the error norm divided by that profile's target norm, averaged over profiles and expressed in percent. RMSE is the square root of the mean squared error over all profiles and grid points, in concentration units. Both scores are computed for each run and averaged across runs. Lower is better.

All tables below use nonnegative projection. CSV files include raw scores and sample standard deviations. Full runs use five neural initializations and one deterministic interpolation result. Reduced runs use five nested subset orders containing both training extremes. Each order is paired with one neural seed, so reduced variability combines both effects. The fixed tuning set is additional supervision beyond each training count.

Full SIREN used a tuning search. Reduced SIREN used a preset to avoid full-pool tuning. POD ranks vary with sample count. Previously explored architectures and this validation set informed the study. This comparison concerns prediction accuracy for scalar initial concentrations, not equal compute budgets or arbitrary fields.

## Full training

![Relative L2](full_l2.png)

![RMSE](full_rmse.png)

### 128 training profiles

| Method | Mean L2 (%) | RMSE |
|---|---:|---:|
| POD-PCHIP | 0.118985 | 0.000433329 |
| Linear | 0.127462 | 0.000477603 |
| PCHIP | 0.130208 | 0.000489616 |
| POD-MLP | 3.54733 | 0.0151363 |
| POD-ResNet | 4.15625 | 0.016025 |
| POD-Fourier | 4.65206 | 0.0187655 |
| DeepONet | 63.6127 | 0.229363 |
| SIREN | 86.342 | 0.311224 |

## Reduced training

![Relative L2](reduced_l2.png)

![RMSE](reduced_rmse.png)

### 32 training profiles

| Method | Mean L2 (%) | RMSE |
|---|---:|---:|
| POD-PCHIP | 0.130025 | 0.000480603 |
| Linear | 0.130453 | 0.000485388 |
| PCHIP | 0.134883 | 0.000502515 |
| POD-MLP | 3.7298 | 0.0155827 |
| POD-ResNet | 4.30924 | 0.0165092 |
| POD-Fourier | 5.02464 | 0.0197569 |
| DeepONet | 61.5849 | 0.222019 |
| SIREN | 87.0708 | 0.313856 |

### 64 training profiles

| Method | Mean L2 (%) | RMSE |
|---|---:|---:|
| POD-PCHIP | 0.126684 | 0.000465517 |
| Linear | 0.134793 | 0.00050275 |
| PCHIP | 0.138406 | 0.000517578 |
| POD-MLP | 3.67379 | 0.0154477 |
| POD-ResNet | 4.21788 | 0.0162276 |
| POD-Fourier | 4.87945 | 0.0195234 |
| DeepONet | 61.9395 | 0.223253 |
| SIREN | 87.2557 | 0.314574 |

## Interpretation

Check whether both metrics favor the same method. Relative L2 weights each simulation by its own signal scale. RMSE gives more influence to large absolute errors. Local interpolation can exploit dense sampling along the single concentration axis. POD compresses trajectories but introduces truncation and coefficient prediction errors. SIREN and DeepONet learn joint field representations. These are possible explanations, not causal findings.

The separate gap study, out-of-range prediction and independent biological validation are outside this comparison.
