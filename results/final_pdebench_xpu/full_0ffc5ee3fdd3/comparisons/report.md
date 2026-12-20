# PDEBench diffusion–sorption comparison

Exploratory secondary validation on 936 profiles. No independent test claim.

Each relative L2 is the error norm divided by that profile's target norm, averaged over profiles and expressed in percent. RMSE is the square root of the mean squared error over all profiles and grid points, in concentration units. Both scores are computed for each run and averaged across runs. Lower is better.

All tables below use nonnegative projection. CSV files include raw scores and sample standard deviations. Full runs use five neural initializations and one deterministic interpolation result. Reduced runs use five nested subset orders containing both training extremes. Each order is paired with one neural seed, so reduced variability combines both effects. The fixed tuning set is additional supervision beyond each training count.

Full SIREN used a tuning search. Reduced SIREN used a preset to avoid full-pool tuning. POD ranks vary with sample count. Previously explored architectures and this validation set informed the study. This comparison concerns prediction accuracy for scalar initial concentrations, not equal compute budgets or arbitrary fields.

## Full training

![Relative L2](full_l2.png)

![RMSE](full_rmse.png)

### 8000 training profiles

| Method | Mean L2 (%) | RMSE |
|---|---:|---:|
| PCHIP | 0.00463507 | 5.37237e-05 |
| Linear | 0.00489794 | 5.24961e-05 |
| POD-PCHIP | 0.0049063 | 5.37235e-05 |
| POD-ResNet | 0.116304 | 0.000442636 |
| POD-MLP | 0.151148 | 0.000602884 |
| POD-Fourier | 0.331147 | 0.00146921 |
| SIREN | 0.896484 | 0.00342046 |
| DeepONet | 1.14338 | 0.00437407 |

Lowest observed mean relative L2 overall was achieved by **PCHIP**. The neural leader was **POD-ResNet**.

Lowest observed RMSE overall was achieved by **Linear**. The neural leader was **POD-ResNet**.

## Reduced training

![Relative L2](reduced_l2.png)

![RMSE](reduced_rmse.png)

### 32 training profiles

| Method | Mean L2 (%) | RMSE |
|---|---:|---:|
| Linear | 0.127786 | 0.000493738 |
| POD-PCHIP | 0.131687 | 0.00050949 |
| PCHIP | 0.132174 | 0.000511306 |
| POD-ResNet | 0.217798 | 0.000861764 |
| POD-MLP | 0.281439 | 0.00118118 |
| POD-Fourier | 1.10689 | 0.0054736 |
| DeepONet | 1.11075 | 0.00428868 |
| SIREN | 7.96928 | 0.0460507 |

Lowest observed mean relative L2 overall was achieved by **Linear**. The neural leader was **POD-ResNet**.

Lowest observed RMSE overall was achieved by **Linear**. The neural leader was **POD-ResNet**.

### 64 training profiles

| Method | Mean L2 (%) | RMSE |
|---|---:|---:|
| Linear | 0.116936 | 0.000462915 |
| POD-PCHIP | 0.12068 | 0.000478961 |
| PCHIP | 0.120862 | 0.000479765 |
| POD-ResNet | 0.166366 | 0.000651906 |
| POD-MLP | 0.234951 | 0.00101705 |
| POD-Fourier | 0.760258 | 0.00341601 |
| DeepONet | 1.15929 | 0.00443751 |
| SIREN | 2.4558 | 0.0116893 |

Lowest observed mean relative L2 overall was achieved by **Linear**. The neural leader was **POD-ResNet**.

Lowest observed RMSE overall was achieved by **Linear**. The neural leader was **POD-ResNet**.

### 128 training profiles

| Method | Mean L2 (%) | RMSE |
|---|---:|---:|
| Linear | 0.101194 | 0.000418366 |
| PCHIP | 0.10327 | 0.000429424 |
| POD-PCHIP | 0.103444 | 0.000430025 |
| POD-ResNet | 0.152395 | 0.000596041 |
| POD-MLP | 0.239802 | 0.00102498 |
| POD-Fourier | 0.582807 | 0.00268984 |
| DeepONet | 1.14539 | 0.00438058 |
| SIREN | 1.65624 | 0.00649795 |

Lowest observed mean relative L2 overall was achieved by **Linear**. The neural leader was **POD-ResNet**.

Lowest observed RMSE overall was achieved by **Linear**. The neural leader was **POD-ResNet**.

### 256 training profiles

| Method | Mean L2 (%) | RMSE |
|---|---:|---:|
| PCHIP | 0.0741055 | 0.000334092 |
| POD-PCHIP | 0.0744424 | 0.000335634 |
| Linear | 0.0747564 | 0.000332863 |
| POD-ResNet | 0.153865 | 0.000600436 |
| POD-MLP | 0.205652 | 0.000858109 |
| POD-Fourier | 0.506932 | 0.00224527 |
| DeepONet | 1.06008 | 0.00406813 |
| SIREN | 1.50758 | 0.00571797 |

Lowest observed mean relative L2 overall was achieved by **PCHIP**. The neural leader was **POD-ResNet**.

Lowest observed RMSE overall was achieved by **Linear**. The neural leader was **POD-ResNet**.

### 512 training profiles

| Method | Mean L2 (%) | RMSE |
|---|---:|---:|
| PCHIP | 0.0438462 | 0.000219433 |
| POD-PCHIP | 0.0439568 | 0.000220033 |
| Linear | 0.0460366 | 0.000225601 |
| POD-ResNet | 0.126049 | 0.000480569 |
| POD-MLP | 0.183992 | 0.00074541 |
| POD-Fourier | 0.405095 | 0.00180495 |
| DeepONet | 1.10134 | 0.00422929 |
| SIREN | 1.52581 | 0.00576613 |

Lowest observed mean relative L2 overall was achieved by **PCHIP**. The neural leader was **POD-ResNet**.

Lowest observed RMSE overall was achieved by **PCHIP**. The neural leader was **POD-ResNet**.

### 1024 training profiles

| Method | Mean L2 (%) | RMSE |
|---|---:|---:|
| PCHIP | 0.0230156 | 0.000129762 |
| POD-PCHIP | 0.0231531 | 0.00013014 |
| Linear | 0.0247351 | 0.000134616 |
| POD-ResNet | 0.118732 | 0.000452301 |
| POD-MLP | 0.157517 | 0.000648255 |
| POD-Fourier | 0.328916 | 0.00142471 |
| DeepONet | 1.14159 | 0.00435761 |
| SIREN | 1.54626 | 0.00584272 |

Lowest observed mean relative L2 overall was achieved by **PCHIP**. The neural leader was **POD-ResNet**.

Lowest observed RMSE overall was achieved by **PCHIP**. The neural leader was **POD-ResNet**.

### 2048 training profiles

| Method | Mean L2 (%) | RMSE |
|---|---:|---:|
| PCHIP | 0.0131748 | 9.14443e-05 |
| POD-PCHIP | 0.013413 | 9.18466e-05 |
| Linear | 0.0139777 | 9.16688e-05 |
| POD-ResNet | 0.112878 | 0.000426889 |
| POD-MLP | 0.166774 | 0.000672013 |
| POD-Fourier | 0.326195 | 0.0014271 |
| DeepONet | 1.11811 | 0.00431011 |
| SIREN | 1.35827 | 0.00511876 |

Lowest observed mean relative L2 overall was achieved by **PCHIP**. The neural leader was **POD-ResNet**.

Lowest observed RMSE overall was achieved by **PCHIP**. The neural leader was **POD-ResNet**.

### 4096 training profiles

| Method | Mean L2 (%) | RMSE |
|---|---:|---:|
| PCHIP | 0.00765134 | 6.79583e-05 |
| POD-PCHIP | 0.00789997 | 6.80014e-05 |
| Linear | 0.00808706 | 6.72088e-05 |
| POD-ResNet | 0.118511 | 0.000454722 |
| POD-MLP | 0.15987 | 0.000643905 |
| POD-Fourier | 0.288233 | 0.00128052 |
| DeepONet | 1.16547 | 0.00444735 |
| SIREN | 1.35792 | 0.00512135 |

Lowest observed mean relative L2 overall was achieved by **PCHIP**. The neural leader was **POD-ResNet**.

Lowest observed RMSE overall was achieved by **Linear**. The neural leader was **POD-ResNet**.

## Interpretation

Check whether both metrics favor the same method. Relative L2 weights each simulation by its own signal scale. RMSE gives more influence to large absolute errors. Local interpolation can exploit dense sampling along the single concentration axis. POD compresses trajectories but introduces truncation and coefficient prediction errors. SIREN and DeepONet learn joint field representations. These are possible explanations, not causal findings.

The separate gap study, out-of-range prediction and independent biological validation are outside this comparison.
