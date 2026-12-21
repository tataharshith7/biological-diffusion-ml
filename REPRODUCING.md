# Reproducing Computational Diffusion Physics

Run commands from the repository root. Use a separate working copy for new experiments so that archived outputs stay intact.

## Choose a starting point

| Goal | Requirements | Expected output |
| --- | --- | --- |
| Check the archived scores | Python 3 standard library | Counts and eight full-data scores |
| Plot the exact solution | NumPy and Matplotlib | Two PNG files |
| Train and compare models | Intel XPU, PyTorch and PDEBench | Training records and comparison tables |

The [research report](report/Computational_Diffusion_Research_Report.pdf) describes the validation protocol on pages 15–20. The final [per-seed scores](report/PDEBench_all_seed_scores.csv) and [winners](report/PDEBench_winners.csv) cover nine training sizes and five seed labels.

## Check the archived scores

```bash
python3 tools/verify_results.py
```

The verifier reads the archived [full and reduced runs](results/final_pdebench_xpu/full_0ffc5ee3fdd3/comparisons/) and the two [report tables](report/). It checks 348 distinct evaluations, 288 aggregate means, 360 paired method rows and 45 winner rows. It needs neither PyTorch nor the HDF5 file. A passing check establishes consistency between these files, not independent scientific validation.

## Plot the analytical solution

In an environment with NumPy and Matplotlib, run the following from the project root. This regenerates the two analytical figures, so use a working copy. The noninteractive backend also works without a desktop display.

```bash
mkdir -p figures
MPLBACKEND=Agg python3 src/analytical_solution.py
```

Inspect `figures/analytical_diffusion.png` and `figures/diffusion_profiles.png`. The boundaries stay at zero and the peak at the midpoint decays as the solution evolves. The script uses a normalized diffusivity of 0.1.

## Set up training

The reported run used PyTorch 2.16.0+xpu on Intel Graphics. Use Linux or WSL with an Intel GPU visible to PyTorch and a compatible driver. See [PyTorch on Intel GPUs](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html). The full [environment snapshot](requirements.txt) includes platform-specific packages. The following smaller setup targets the final comparison.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/xpu
python3 -m pip install numpy==2.5.5 scipy==1.18.1 pandas==3.1.2 h5py==3.16.0 matplotlib==3.11.2
python3 -c 'import torch; print(torch.__version__); print(torch.xpu.get_device_name(0))'
```

Choose a Python version supported by the wheels. The analytical example needs only NumPy and Matplotlib. Final training requires Intel XPU. The POD code runs QR and SVD on the CPU in double precision, and SciPy handles interpolation on the CPU.

The archived checkpoints and array files use Git LFS. To use them after a lightweight clone, install Git LFS, run `git lfs install` and fetch the artifacts you need. For example, `git lfs pull --include="data/diffusion_dataset.npz"` retrieves the early analytical data. The final training scripts fit their own models from the external HDF5 file.

## Get the PDEBench data

Download [1D_diff-sorp_NA_NA.h5](https://darus.uni-stuttgart.de/api/access/datafile/133020) using the [PDEBench download guide](https://github.com/pdebench/PDEBench/blob/main/pdebench/data_download/README.md). Place it under `data/pdebench/diff_sorp/`. The data used here contained 10,000 profiles and occupied 4,217,044,280 bytes. Verify the file against the [archived checksum](results/integrity_audit/20261220_161204_634914/checksums.csv).

```bash
echo '8e48ab3efd39ab63524d92e85a4e0db46347b72e7c5b05edf81e1c9637a3ab2d  data/pdebench/diff_sorp/1D_diff-sorp_NA_NA.h5' | sha256sum --check
```

## Run the final comparison

Start with a small pipeline check using 128 PDEBench training profiles, 8 tuning profiles and 12 validation profiles. Quick mode uses seed 21 and reduced sizes of 32 and 64. Its scores are for debugging only. The shell function stops if a stage fails.

```bash
run_diffusion_study() {
    python3 src/train_siren_xpu.py "$@" &&
    python3 src/compare_full_l2_xpu.py "$@" &&
    python3 src/compare_full_rmse_xpu.py "$@" &&
    python3 src/compare_reduced_l2_xpu.py "$@" &&
    python3 src/compare_reduced_rmse_xpu.py "$@"
}
run_diffusion_study --quick
```

Once the check passes, run `run_diffusion_study` without arguments in the same shell. Allow time and disk space for many training runs and saved bases. Completed scores are reused between L2 and RMSE. An interrupted fit may restart from its first epoch.

Find the new run in `results/final_pdebench_xpu/`. Quick and full results are separate. Each directory name depends on the device, PyTorch version, script hashes and data file metadata, including the modification time. A fresh download can therefore give a different directory name. The [archived protocol](results/final_pdebench_xpu/full_0ffc5ee3fdd3/protocol.json) records the original configuration. Some historical paths in experiment metadata are stored relative to the repository root for portability. Historical checksums describe the files as originally audited.

## Interpret the scores

- Mean relative L2 is the average of each profile's error norm divided by its target norm, expressed as a percentage.
- RMSE is the square root of the mean squared error across every evaluated profile, time and position, in concentration units.
- Metrics are calculated per run and averaged across runs. The main tables clamp negative predictions to zero. Raw results are also retained.
- Seeds 21, 42, 123, 456 and 789 pair network initialization with subset order in the reduced study. Each order includes both training extremes. The additional 64 tuning profiles are fixed.
- Full SIREN used a tuning search. Reduced SIREN used a preset. POD ranks are capped at the training count minus one. Performance changes reflect these choices as well as dataset size.
- The 936 validation profiles are distinct from the training pool. Earlier experiments inspected the test split. Independent confirmation would require new data.
