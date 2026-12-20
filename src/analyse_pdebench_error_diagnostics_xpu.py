
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

# Import the original training implementation.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_pdebench_sampling_intensity_sweep_xpu as base


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_DIR = (
    ROOT / "results/pdebench_hybrid_sampling_xpu"
)

OUTPUT_DIR = (
    ROOT / "results/pdebench_error_diagnostics_xpu"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

STRATEGIES = [
    "uniform",
    "early_70",
    "hybrid_A",
    "hybrid_B",
    "hybrid_C",
]

SEEDS = [21, 42, 123, 456, 789]

DEVICE = torch.device("xpu")

CHUNK_SIZE = 32768

if not torch.xpu.is_available():
    raise RuntimeError(
        "Intel XPU unavailable. CPU fallback is disabled."
    )


# ============================================================
# LOAD DATASET SPLIT
# ============================================================

def load_test_data():

    data = base.prepare_dataset()

    return data


# ============================================================
# MODEL PREDICTION
# ============================================================

@torch.no_grad()
def predict_profile(model, c0, x_grid, t_grid):

    nx = len(x_grid)
    nt = len(t_grid)

    x_min = float(x_grid.min())
    x_max = float(x_grid.max())

    t_min = float(t_grid.min())
    t_max = float(t_grid.max())

    xx, tt = np.meshgrid(
        x_grid,
        t_grid,
        indexing="xy"
    )

    x_normalized = (
        2.0 * (xx.reshape(-1) - x_min)
        / (x_max - x_min)
    ) - 1.0

    t_normalized = (
        tt.reshape(-1) - t_min
    ) / (t_max - t_min)

    x_tensor = torch.from_numpy(
        x_normalized.astype(np.float32)
    ).reshape(-1, 1)

    t_tensor = torch.from_numpy(
        t_normalized.astype(np.float32)
    ).reshape(-1, 1)

    predictions = []

    for start in range(0, len(x_tensor), CHUNK_SIZE):

        end = min(start + CHUNK_SIZE, len(x_tensor))

        x_batch = x_tensor[start:end].to(DEVICE)
        t_batch = t_tensor[start:end].to(DEVICE)

        c0_batch = torch.full(
            (end - start, 1),
            float(c0),
            dtype=torch.float32,
            device=DEVICE
        )

        output = model(
            c0_batch,
            x_batch,
            t_batch
        )

        predictions.append(
            output.squeeze(-1).cpu().numpy()
        )

    return np.concatenate(predictions).reshape(nt, nx)


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(actual, predicted, t_grid):

    error = predicted - actual

    nt = len(t_grid)

    # Temporal derivatives in physical time units.
    actual_dt = np.gradient(
        actual,
        t_grid,
        axis=0,
        edge_order=2
    )

    predicted_dt = np.gradient(
        predicted,
        t_grid,
        axis=0,
        edge_order=2
    )

    derivative_error = predicted_dt - actual_dt

    rows = []

    for ti in range(nt):

        actual_t = actual[ti]
        predicted_t = predicted[ti]
        error_t = error[ti]

        actual_derivative_t = actual_dt[ti]
        predicted_derivative_t = predicted_dt[ti]
        derivative_error_t = derivative_error[ti]

        target_norm = np.linalg.norm(actual_t)

        relative_l2 = (
            np.linalg.norm(error_t)
            / max(target_norm, 1e-12)
        )

        rows.append({

            "time_index": ti,
            "time": float(t_grid[ti]),

            # Concentration prediction metrics.
            "absolute_rmse": float(
                np.sqrt(np.mean(error_t ** 2))
            ),

            "relative_l2": float(relative_l2),

            "max_absolute_error": float(
                np.max(np.abs(error_t))
            ),

            "mean_absolute_error": float(
                np.mean(np.abs(error_t))
            ),

            # Concentration scale.
            "actual_rmse": float(
                np.sqrt(np.mean(actual_t ** 2))
            ),

            "actual_mean_concentration": float(
                np.mean(actual_t)
            ),

            # Physical non-negativity.
            "minimum_prediction": float(
                np.min(predicted_t)
            ),

            "negative_fraction": float(
                np.mean(predicted_t < 0)
            ),

            # Temporal derivative metrics.
            "derivative_rmse": float(
                np.sqrt(
                    np.mean(derivative_error_t ** 2)
                )
            ),

            "derivative_relative_l2": float(
                np.linalg.norm(derivative_error_t)
                / max(
                    np.linalg.norm(actual_derivative_t),
                    1e-12
                )
            ),

            "actual_derivative_rmse": float(
                np.sqrt(
                    np.mean(actual_derivative_t ** 2)
                )
            ),

            "predicted_derivative_rmse": float(
                np.sqrt(
                    np.mean(predicted_derivative_t ** 2)
                )
            )
        })

    return pd.DataFrame(rows)


# ============================================================
# TIME-WINDOW AGGREGATION
# ============================================================

def add_time_windows(df, t_min, t_max):

    normalized_time = (
        (df["time"] - t_min)
        / (t_max - t_min)
    )

    df = df.copy()

    df["normalized_time"] = normalized_time

    df["time_window"] = np.select(
        [
            normalized_time <= 0.20,
            normalized_time <= 0.60
        ],
        [
            "Early (0-20%)",
            "Intermediate (20-60%)"
        ],
        default="Late (60-100%)"
    )

    return df


# ============================================================
# MAIN DIAGNOSTIC
# ============================================================

def main():

    print("=" * 72)
    print("PDEBENCH ERROR DIAGNOSTICS")
    print("=" * 72)

    print("PyTorch:", torch.__version__)
    print("Device:", torch.xpu.get_device_name(0))

    data = load_test_data()

    x_grid = data["x_grid"]
    t_grid = data["t_grid"]
    test_ids = data["test_ids"]

    print("\nTest profiles:", len(test_ids))
    print("Spatial points:", len(x_grid))
    print("Temporal points:", len(t_grid))

    all_results = []

    # One HDF5 handle for all evaluations.
    with h5py.File(base.DATA_FILE, "r") as f:

        for strategy in STRATEGIES:

            for seed in SEEDS:

                print("\n" + "=" * 72)
                print(
                    f"Strategy: {strategy} | Seed: {seed}"
                )
                print("=" * 72)

                checkpoint_path = (
                    CHECKPOINT_DIR
                    / f"{strategy}_seed_{seed}_best.pt"
                )

                if not checkpoint_path.exists():
                    raise FileNotFoundError(
                        f"Checkpoint not found: {checkpoint_path}"
                    )

                checkpoint = torch.load(
                    checkpoint_path,
                    map_location="cpu",
                    weights_only=False
                )

                # Exact model architecture from original
                # training script.
                model = base.DeepONetHardIC(
                    data["c0_mean"],
                    data["c0_std"]
                ).to(DEVICE)

                model.load_state_dict(
                    checkpoint["model_state_dict"],
                    strict=True
                )

                model.eval()

                profile_results = []

                for i, pid in enumerate(test_ids, start=1):

                    pid = str(pid)

                    actual = np.asarray(
                        f[pid]["data"][:, :, 0],
                        dtype=np.float32
                    )

                    c0 = float(actual[0, 0])

                    predicted = predict_profile(
                        model,
                        c0,
                        x_grid,
                        t_grid
                    )

                    metrics = calculate_metrics(
                        actual,
                        predicted,
                        t_grid
                    )

                    metrics["profile_id"] = pid
                    metrics["c0"] = c0

                    profile_results.append(metrics)

                    if i % 100 == 0:
                        print(
                            f"Evaluated {i}/{len(test_ids)} profiles"
                        )

                profile_df = pd.concat(
                    profile_results,
                    ignore_index=True
                )

                profile_df["strategy"] = strategy
                profile_df["seed"] = seed

                profile_df = add_time_windows(
                    profile_df,
                    float(t_grid.min()),
                    float(t_grid.max())
                )

                profile_df.to_csv(
                    OUTPUT_DIR
                    / f"{strategy}_seed_{seed}_diagnostics.csv",
                    index=False
                )

                all_results.append(profile_df)

                del model
                torch.xpu.empty_cache()

    # ========================================================
    # AGGREGATE ALL RESULTS
    # ========================================================

    results = pd.concat(
        all_results,
        ignore_index=True
    )

    results.to_csv(
        OUTPUT_DIR / "all_profile_diagnostics.csv",
        index=False
    )

    # First average across profiles within each seed,
    # then summarize the five seed-level means.
    seed_time = (
        results
        .groupby(
            ["strategy", "seed", "time_index", "time"],
            as_index=False
        )
        .agg(
            absolute_rmse=("absolute_rmse", "mean"),
            relative_l2=("relative_l2", "mean"),
            max_absolute_error=("max_absolute_error", "mean"),
            actual_rmse=("actual_rmse", "mean"),
            negative_fraction=("negative_fraction", "mean"),
            derivative_rmse=("derivative_rmse", "mean"),
            derivative_relative_l2=(
                "derivative_relative_l2", "mean"
            ),
            actual_derivative_rmse=(
                "actual_derivative_rmse", "mean"
            )
        )
    )

    seed_time.to_csv(
        OUTPUT_DIR / "seed_time_metrics.csv",
        index=False
    )

    aggregate_time = (
        seed_time
        .groupby(
            ["strategy", "time_index", "time"],
            as_index=False
        )
        .agg({
            "absolute_rmse": ["mean", "std"],
            "relative_l2": ["mean", "std"],
            "max_absolute_error": ["mean", "std"],
            "actual_rmse": ["mean", "std"],
            "negative_fraction": ["mean", "std"],
            "derivative_rmse": ["mean", "std"],
            "derivative_relative_l2": ["mean", "std"],
            "actual_derivative_rmse": ["mean", "std"]
        })
    )

    aggregate_time.columns = [
        "_".join(
            str(part)
            for part in column
            if part
        )
        for column in aggregate_time.columns
    ]

    aggregate_time.to_csv(
        OUTPUT_DIR / "aggregate_time_metrics.csv",
        index=False
    )

    # ========================================================
    # TIME-WINDOW SUMMARY
    # ========================================================

    seed_windows = (
        results
        .groupby(
            ["strategy", "seed", "time_window"],
            as_index=False
        )
        .agg(
            absolute_rmse=("absolute_rmse", "mean"),
            relative_l2=("relative_l2", "mean"),
            derivative_rmse=("derivative_rmse", "mean"),
            derivative_relative_l2=(
                "derivative_relative_l2", "mean"
            ),
            negative_fraction=("negative_fraction", "mean")
        )
    )

    window_summary = (
        seed_windows
        .groupby(
            ["strategy", "time_window"],
            as_index=False
        )
        .agg({
            "absolute_rmse": ["mean", "std"],
            "relative_l2": ["mean", "std"],
            "derivative_rmse": ["mean", "std"],
            "derivative_relative_l2": ["mean", "std"],
            "negative_fraction": ["mean", "std"]
        })
    )

    window_summary.columns = [
        "_".join(
            str(part)
            for part in column
            if part
        )
        for column in window_summary.columns
    ]

    window_summary.to_csv(
        OUTPUT_DIR / "time_window_diagnostics.csv",
        index=False
    )

    # ========================================================
    # PLOT 1: ABSOLUTE RMSE
    # ========================================================

    fig, ax = plt.subplots(figsize=(11, 6))

    for strategy in STRATEGIES:

        subset = aggregate_time[
            aggregate_time["strategy"] == strategy
        ].sort_values("time")

        ax.plot(
            subset["time"],
            subset["absolute_rmse_mean"],
            label=strategy,
            linewidth=2
        )

    ax.set_xlabel("Time")
    ax.set_ylabel("Absolute RMSE")
    ax.set_title("Absolute concentration prediction error")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "absolute_rmse_vs_time.png",
        dpi=250
    )

    plt.close(fig)

    # ========================================================
    # PLOT 2: RELATIVE L2
    # ========================================================

    fig, ax = plt.subplots(figsize=(11, 6))

    for strategy in STRATEGIES:

        subset = aggregate_time[
            aggregate_time["strategy"] == strategy
        ].sort_values("time")

        ax.plot(
            subset["time"],
            subset["relative_l2_mean"] * 100,
            label=strategy,
            linewidth=2
        )

    ax.set_xlabel("Time")
    ax.set_ylabel("Relative L2 error (%)")
    ax.set_title("Relative L2 error vs time")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "relative_l2_vs_time.png",
        dpi=250
    )

    plt.close(fig)

    # ========================================================
    # PLOT 3: TEMPORAL DERIVATIVE ERROR
    # ========================================================

    fig, ax = plt.subplots(figsize=(11, 6))

    for strategy in STRATEGIES:

        subset = aggregate_time[
            aggregate_time["strategy"] == strategy
        ].sort_values("time")

        ax.plot(
            subset["time"],
            subset["derivative_rmse_mean"],
            label=strategy,
            linewidth=2
        )

    ax.set_xlabel("Time")
    ax.set_ylabel("Temporal derivative RMSE")
    ax.set_title("Error in predicted concentration rate")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "temporal_derivative_error.png",
        dpi=250
    )

    plt.close(fig)

    # ========================================================
    # PLOT 4: CONCENTRATION SCALE
    # ========================================================

    fig, ax = plt.subplots(figsize=(11, 6))

    for strategy in STRATEGIES:

        subset = aggregate_time[
            aggregate_time["strategy"] == strategy
        ].sort_values("time")

        ax.plot(
            subset["time"],
            subset["actual_rmse_mean"],
            label=strategy,
            linewidth=2
        )

    ax.set_xlabel("Time")
    ax.set_ylabel("Spatial concentration RMS")
    ax.set_title("Concentration scale over time")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "concentration_scale_vs_time.png",
        dpi=250
    )

    plt.close(fig)

    # ========================================================
    # PLOT 5: NEGATIVE PREDICTION FRACTION
    # ========================================================

    fig, ax = plt.subplots(figsize=(11, 6))

    for strategy in STRATEGIES:

        subset = aggregate_time[
            aggregate_time["strategy"] == strategy
        ].sort_values("time")

        ax.plot(
            subset["time"],
            subset["negative_fraction_mean"] * 100,
            label=strategy,
            linewidth=2
        )

    ax.set_xlabel("Time")
    ax.set_ylabel("Negative predictions (%)")
    ax.set_title("Non-negativity diagnostic")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "negative_predictions_vs_time.png",
        dpi=250
    )

    plt.close(fig)

    # ========================================================
    # FINAL OUTPUT
    # ========================================================

    print("\n" + "=" * 72)
    print("TIME-WINDOW DIAGNOSTICS")
    print("=" * 72)

    print(
        window_summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.7f}"
        )
    )

    print("\nSaved results to:")
    print(OUTPUT_DIR)

    print("\nDIAGNOSTIC ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
