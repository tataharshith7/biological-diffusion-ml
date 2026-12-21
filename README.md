# Computational Diffusion Physics

**Computational Modelling of Diffusion Phenomena Using Numerical Methods and Scientific Machine Learning**  
Harshith Tata

[Research report (PDF)](report/Computational_Diffusion_Research_Report.pdf) · [All seed-level scores](report/PDEBench_all_seed_scores.csv) · [Winners by size and seed](report/PDEBench_winners.csv) · [Reproduction guide](REPRODUCING.md)

How much physics does a model need to predict diffusion? The answer depends on what the observations tell us.

- **Sparse observations.** For a one-dimensional diffusion problem with 100 noisy measurements, enforcing the governing equation reduced mean relative L2 error from **5.310% to 0.258%** across five seeds.
- **Unknown diffusivity.** A model could fit the concentration field closely while still estimating the spatially varying diffusion coefficient poorly.
- **Dense simulation data.** On PDEBench, a single scalar specifies the initial field. With 8,000 training profiles, **PCHIP** gave the lowest mean relative L2 error and **linear interpolation** gave the lowest RMSE. **POD-ResNet** led the five neural models on both measures.

## From the diffusion equation to a benchmark

For constant diffusivity $D$, concentration $C(x,t)$ evolves according to

$$
\frac{\partial C}{\partial t}=D\frac{\partial^2 C}{\partial x^2}.
$$

With zero concentration at both ends of the unit interval and $C(x,0)=\sin(\pi x)$, the exact solution is $C(x,t)=e^{-D\pi^2 t}\sin(\pi x)$. This gives a reference for checking a learned field at locations where no measurements were supplied.

![Analytical concentration field for the one-dimensional diffusion equation](figures/analytical_diffusion.png)

The later experiments use PDEBench simulations of nonlinear diffusion with sorption. Each initial concentration is spatially uniform. The task is to map that one value to an entire trajectory. Dense coverage of a single input axis makes nearby simulations useful predictors.

## Full training results

Each method predicts 101 time slices at 1,024 positions from one spatially uniform initial concentration. The table uses 8,000 training profiles, 64 tuning profiles and 936 secondary validation profiles. Predictions are clipped at zero before scoring. Lower is better for both metrics. Relative L2 measures error relative to each trajectory’s size. RMSE gives more weight to large absolute errors.

| Method | Mean relative L2 (%) | RMSE in concentration units |
| --- | ---: | ---: |
| PCHIP | **0.004635** | 0.000053724 |
| Linear interpolation | 0.004898 | **0.000052496** |
| POD-PCHIP | 0.004906 | 0.000053723 |
| POD-ResNet | 0.116304 | 0.000442636 |
| POD-MLP | 0.151148 | 0.000602884 |
| POD-Fourier | 0.331147 | 0.001469214 |
| SIREN | 0.896484 | 0.003420464 |
| DeepONet | 1.143381 | 0.004374074 |

Neural scores average five initializations. Each deterministic interpolator was evaluated once on the full training set. Its result repeats across the five comparison columns in the report. The [run-level tables and figures](results/final_pdebench_xpu/full_0ffc5ee3fdd3/comparisons/) include raw and projected errors.

## What happens with less training data?

![Mean relative L2 for eight predictors across training subsets from 32 to 4,096 profiles](results/final_pdebench_xpu/full_0ffc5ee3fdd3/comparisons/reduced_l2.png)

- At 32, 64 and 128 training profiles, linear interpolation won both metrics for every seed.
- At 256 profiles, all three interpolation methods reached a mean relative L2 below 0.1%. PCHIP led on relative L2 and linear interpolation led on RMSE.
- Among neural models, POD-ResNet won both metrics in 44 of the 45 size–seed comparisons. POD-MLP won at 32 profiles with seed 42.

[Reduced-data RMSE plot](results/final_pdebench_xpu/full_0ffc5ee3fdd3/comparisons/reduced_rmse.png) · [Reduced L2 table](results/final_pdebench_xpu/full_0ffc5ee3fdd3/comparisons/reduced_l2.csv) · [Reduced RMSE table](results/final_pdebench_xpu/full_0ffc5ee3fdd3/comparisons/reduced_rmse.csv)

### Scope of these findings

The input varies along a single concentration axis. Every validation input falls within the training range, and each reduced subset includes the two training extremes. These conditions favor interpolation. The experiments do not establish performance on unseen concentration ranges, arbitrary initial fields or biological measurements.

The results are **exploratory validation estimates**. Earlier development inspected the original test partition and reused some validation profiles. See the [integrity audit](results/integrity_audit/20261220_161204_634914/experimental_integrity_report.md) for the overlap and duplicate checks.

## Follow the experiments

| Question | Starting points |
| --- | --- |
| Can physical constraints help with noisy observations? | [Exact solution](src/analytical_solution.py), [MLP](src/train_mlp.py), [PINN](src/train_pinn.py), [physics ablation](src/run_physics_ablation_xpu.py) |
| Can the observations identify the diffusion coefficient? | [Scalar inverse problem](src/run_diffusion_coefficient_estimation_xpu.py), [spatial diffusivity](src/run_spatially_varying_diffusion_xpu.py), [Fourier inverse model](src/run_fourier_inverse_pinn_xpu.py) |
| Can one model predict a family of solutions? | [Parameterized MLP](src/run_mlp_surrogate_generalization_xpu.py), [DeepONet](src/train_deeponet_baseline_xpu.py) |
| How do sampling and physical constraints affect PDEBench predictions? | [Sampling](src/run_pdebench_spatiotemporal_sampling_xpu.py), [initial condition](src/run_pdebench_hard_ic_transform_xpu.py), [non-negativity](src/evaluate_pdebench_projection_xpu.py) |
| How many coefficients are needed for reconstruction? | [POD rank study](src/analyse_pod_rank_xpu.py), [coefficient predictors](src/benchmark_pod_coefficients_xpu.py), [sample efficiency](src/benchmark_pod_scarcity_xpu.py) |
| How do the final models compare? | [SIREN and shared evaluation code](src/train_siren_xpu.py), [final comparison report](results/final_pdebench_xpu/full_0ffc5ee3fdd3/comparisons/report.md) |

POD stands for proper orthogonal decomposition. It compresses each trajectory into coefficients that the model predicts from the initial concentration. PCHIP is a shape-preserving piecewise cubic interpolator. The [30-page report](report/Computational_Diffusion_Research_Report.pdf) explains the equations and includes all final size–seed tables on pages 21–29.

## Verify the results without a GPU

The CSV checker uses only the Python standard library. Skip large Git LFS downloads to review the results.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/tataharshith7/computational-diffusion-physics.git
cd computational-diffusion-physics
python3 tools/verify_results.py
```

The checker recalculates table means and winners from the committed run scores. It checks the arithmetic of 348 saved evaluations without rerunning training. See [REPRODUCING.md](REPRODUCING.md) for the dataset checksum, Intel XPU setup and training commands.

## Citation and license

The original source code is licensed under [Apache-2.0](LICENSE). This grant covers the original code only. The report, figures, data, generated results and model weights are outside that grant. Third-party materials retain their own terms.

Use [CITATION.cff](CITATION.cff) to cite this software. If you use the dataset, cite Takamoto et al., [PDEBench, NeurIPS 2022](https://arxiv.org/abs/2210.07182), and follow the [upstream dataset instructions](https://github.com/pdebench/PDEBench/blob/main/pdebench/data_download/README.md). The original HDF5 dataset is excluded from this repository.
