
import sys
import time
import json
import random
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

# Import the original, tested training implementation.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_pdebench_sampling_intensity_sweep_xpu as base


# ============================================================
# 1. EXPERIMENT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = (
    ROOT / "results/pdebench_hybrid_sampling_xpu"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [21, 42, 123, 456, 789]

# Fractions of sampled points allocated to:
# early [0, 20%), intermediate [20, 60%),
# late [60, 100%).
STRATEGIES = {
    "uniform": (0.20, 0.40, 0.40),
    "early_70": (0.70, 0.15, 0.15),
    "hybrid_A": (0.50, 0.30, 0.20),
    "hybrid_B": (0.40, 0.35, 0.25),
    "hybrid_C": (0.50, 0.25, 0.25),
}

# Unique numeric identifiers passed through the original
# training functions. The patched sampler maps them to
# the strategy fractions above.
STRATEGY_IDS = {
    "uniform": 0.0,
    "early_70": 0.70,
    "hybrid_A": 0.41,
    "hybrid_B": 0.42,
    "hybrid_C": 0.43,
}

ID_TO_STRATEGY = {
    value: name
    for name, value in STRATEGY_IDS.items()
}

DEVICE = torch.device("xpu")

if not torch.xpu.is_available():
    raise RuntimeError(
        "Intel XPU unavailable. CPU fallback is disabled."
    )


# ============================================================
# 2. THREE-REGION TEMPORAL SAMPLER
# ============================================================

def hybrid_sample_time_indices(
    rng,
    n_points,
    n_time,
    intensity,
):
    strategy_name = ID_TO_STRATEGY[float(intensity)]

    early_fraction, middle_fraction, late_fraction = (
        STRATEGIES[strategy_name]
    )

    fractions = np.array([
        early_fraction,
        middle_fraction,
        late_fraction
    ])

    if not np.isclose(fractions.sum(), 1.0):
        raise ValueError(
            f"Fractions do not sum to 1: {fractions}"
        )

    # Match the original experiment's 20% early boundary.
    early_end = int(
        np.floor(base.EARLY_TIME_FRACTION * (n_time - 1))
    )

    middle_end = int(
        np.floor(0.60 * (n_time - 1))
    )

    regions = [
        np.arange(0, early_end + 1),
        np.arange(early_end + 1, middle_end + 1),
        np.arange(middle_end + 1, n_time),
    ]

    if any(len(region) == 0 for region in regions):
        raise RuntimeError(
            "A temporal sampling region is empty."
        )

    counts = np.floor(
        fractions * n_points
    ).astype(int)

    # Allocate rounding remainder to the final region.
    counts[-1] = n_points - counts[:-1].sum()

    sampled = []

    for region, count in zip(regions, counts):

        if count == 0:
            continue

        sampled.append(
            rng.choice(
                region,
                size=count,
                replace=True
            )
        )

    indices = np.concatenate(sampled)

    rng.shuffle(indices)

    return indices


# Replace only the sampling function used by the
# original training module. All other training code
# remains unchanged.
base.sample_time_indices = hybrid_sample_time_indices


# ============================================================
# 3. TIME-RESOLVED FULL-GRID EVALUATION
# ============================================================

@torch.no_grad()
def evaluate_time_resolved(model, data):

    model.eval()

    x_grid = data["x_grid"]
    t_grid = data["t_grid"]

    nx = len(x_grid)
    nt = len(t_grid)

    x_min = float(x_grid.min())
    x_max = float(x_grid.max())

    t_min = float(t_grid.min())
    t_max = float(t_grid.max())

    x_normalized = (
        2.0 * (x_grid - x_min) / (x_max - x_min)
    ) - 1.0

    t_normalized = (
        t_grid - t_min
    ) / (t_max - t_min)

    xx, tt = np.meshgrid(
        x_normalized,
        t_normalized,
        indexing="xy"
    )

    x_flat = xx.reshape(-1).astype(np.float32)
    t_flat = tt.reshape(-1).astype(np.float32)

    x_tensor = torch.from_numpy(
        x_flat
    ).reshape(-1, 1).to(DEVICE)

    t_tensor = torch.from_numpy(
        t_flat
    ).reshape(-1, 1).to(DEVICE)

    chunk_size = 32768

    records = []

    with h5py.File(base.DATA_FILE, "r") as f:

        for profile_number, pid in enumerate(
            data["test_ids"], start=1
        ):

            pid = str(pid)

            actual = np.asarray(
                f[pid]["data"][:, :, 0],
                dtype=np.float32
            )

            c0 = float(actual[0, 0])

            prediction_chunks = []

            for start in range(
                0, len(x_tensor), chunk_size
            ):

                end = min(
                    start + chunk_size,
                    len(x_tensor)
                )

                c0_tensor = torch.full(
                    (end - start, 1),
                    c0,
                    dtype=torch.float32,
                    device=DEVICE
                )

                prediction = model(
                    c0_tensor,
                    x_tensor[start:end],
                    t_tensor[start:end]
                )

                prediction_chunks.append(
                    prediction.squeeze(-1).cpu().numpy()
                )

            predicted = np.concatenate(
                prediction_chunks
            ).reshape(nt, nx)

            # Spatial relative L2 at each time point.
            numerator = np.linalg.norm(
                predicted - actual,
                axis=1
            )

            denominator = np.linalg.norm(
                actual,
                axis=1
            )

            errors = numerator / np.maximum(
                denominator,
                1e-12
            )

            normalized_times = (
                t_grid - t_min
            ) / (t_max - t_min)

            for ti in range(nt):

                records.append({
                    "profile_id": pid,
                    "c0": c0,
                    "time_index": ti,
                    "time": float(t_grid[ti]),
                    "normalized_time": float(
                        normalized_times[ti]
                    ),
                    "relative_l2": float(errors[ti])
                })

            if profile_number % 100 == 0:

                print(
                    f"  Evaluated "
                    f"{profile_number}/{len(data['test_ids'])}"
                )

    return pd.DataFrame(records)


# ============================================================
# 4. TIME-WINDOW METRICS
# ============================================================

def calculate_window_metrics(results):

    windows = {
        "early": (0.0, 0.20),
        "intermediate": (0.20, 0.60),
        "late": (0.60, 1.0)
    }

    rows = []

    for strategy in results["strategy"].unique():

        for seed in SEEDS:

            subset = results[
                (results["strategy"] == strategy)
                & (results["seed"] == seed)
            ]

            for window_name, (lower, upper) in windows.items():

                selected = subset[
                    (subset["normalized_time"] >= lower)
                    & (subset["normalized_time"] <= upper)
                ]

                profile_errors = (
                    selected
                    .groupby("profile_id")["relative_l2"]
                    .mean()
                )

                rows.append({
                    "strategy": strategy,
                    "seed": seed,
                    "window": window_name,
                    "mean_relative_l2": float(
                        profile_errors.mean()
                    )
                })

    return pd.DataFrame(rows)


# ============================================================
# 5. MAIN EXPERIMENT
# ============================================================

def main():

    print("=" * 72)
    print("PDEBENCH THREE-REGION HYBRID SAMPLING")
    print("=" * 72)

    print("PyTorch:", torch.__version__)
    print("Device:", torch.xpu.get_device_name(0))

    print("\nSampling strategies:")

    for name, fractions in STRATEGIES.items():

        print(
            f"{name:12s}: "
            f"early={fractions[0]:.0%}, "
            f"intermediate={fractions[1]:.0%}, "
            f"late={fractions[2]:.0%}"
        )

    data = base.prepare_dataset()

    validation = base.create_validation_samples(data)

    # Save exact split and experiment configuration.
    with open(
        OUTPUT_DIR / "experiment_config.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump({
            "strategies": STRATEGIES,
            "seeds": SEEDS,
            "epochs": base.EPOCHS,
            "profiles_per_epoch": base.PROFILES_PER_EPOCH,
            "profile_batch_size": base.PROFILE_BATCH_SIZE,
            "points_per_profile": base.POINTS_PER_PROFILE,
            "learning_rate": base.LEARNING_RATE,
            "early_time_fraction": base.EARLY_TIME_FRACTION,
            "split_seed": base.SPLIT_SEED,
            "device": torch.xpu.get_device_name(0)
        }, f, indent=2)

    all_time_results = []
    all_run_summaries = []

    total_runs = len(STRATEGIES) * len(SEEDS)
    run_number = 0

    for strategy_name, strategy_id in STRATEGY_IDS.items():

        for seed in SEEDS:

            run_number += 1

            print("\n" + "=" * 72)

            print(
                f"RUN {run_number}/{total_runs} | "
                f"Strategy: {strategy_name} | "
                f"Seed: {seed}"
            )

            print("=" * 72)

            # Original training function, with only the
            # temporal sampler replaced.
            model, history, train_info = base.train_one_run(
                data,
                strategy_id,
                seed,
                validation
            )

            # Save checkpoint in a separate directory.
            checkpoint_path = (
                OUTPUT_DIR
                / f"{strategy_name}_seed_{seed}_best.pt"
            )

            torch.save({
                "model_state_dict": {
                    key: value.detach().cpu()
                    for key, value in model.state_dict().items()
                },
                "strategy": strategy_name,
                "seed": seed,
                "training_info": train_info
            }, checkpoint_path)

            # Save training history.
            pd.DataFrame(history).to_csv(
                OUTPUT_DIR
                / f"{strategy_name}_seed_{seed}_history.csv",
                index=False
            )

            print("\nEvaluating complete test trajectories...")

            time_results = evaluate_time_resolved(
                model,
                data
            )

            time_results.insert(0, "seed", seed)
            time_results.insert(0, "strategy", strategy_name)

            time_results.to_csv(
                OUTPUT_DIR
                / f"{strategy_name}_seed_{seed}_time_errors.csv",
                index=False
            )

            all_time_results.append(time_results)

            # Overall mean profile error.
            profile_errors = (
                time_results
                .groupby("profile_id")["relative_l2"]
                .mean()
            )

            run_summary = {
                "strategy": strategy_name,
                "seed": seed,
                "mean_profile_relative_l2": float(
                    profile_errors.mean()
                ),
                "std_profile_relative_l2": float(
                    profile_errors.std()
                ),
                "best_epoch": train_info["best_epoch"],
                "best_validation_mse": train_info[
                    "best_validation_mse"
                ],
                "training_time_seconds": train_info[
                    "training_time_seconds"
                ]
            }

            all_run_summaries.append(run_summary)

            pd.DataFrame(all_run_summaries).to_csv(
                OUTPUT_DIR / "run_summary.csv",
                index=False
            )

            del model
            torch.xpu.empty_cache()

            print(
                f"\nCompleted {strategy_name}, seed={seed}"
            )

    # ========================================================
    # 6. AGGREGATE RESULTS
    # ========================================================

    results = pd.concat(
        all_time_results,
        ignore_index=True
    )

    results.to_csv(
        OUTPUT_DIR / "all_time_resolved_results.csv",
        index=False
    )

    run_summary = pd.DataFrame(all_run_summaries)

    run_summary.to_csv(
        OUTPUT_DIR / "run_summary.csv",
        index=False
    )

    # Seed-level mean error at every time point.
    seed_time = (
        results
        .groupby(
            ["strategy", "seed", "time_index", "time"]
        )["relative_l2"]
        .mean()
        .reset_index()
    )

    seed_time.to_csv(
        OUTPUT_DIR / "seed_time_summary.csv",
        index=False
    )

    # Mean and standard deviation across five seeds.
    aggregate_time = (
        seed_time
        .groupby(
            ["strategy", "time_index", "time"]
        )["relative_l2"]
        .agg(["mean", "std"])
        .reset_index()
    )

    aggregate_time.to_csv(
        OUTPUT_DIR / "aggregate_time_summary.csv",
        index=False
    )

    # Time-window errors.
    window_results = calculate_window_metrics(results)

    window_results.to_csv(
        OUTPUT_DIR / "time_window_seed_results.csv",
        index=False
    )

    window_aggregate = (
        window_results
        .groupby(["strategy", "window"])
        ["mean_relative_l2"]
        .agg(["mean", "std"])
        .reset_index()
    )

    window_aggregate.to_csv(
        OUTPUT_DIR / "time_window_aggregate.csv",
        index=False
    )

    # ========================================================
    # 7. OVERALL AGGREGATE
    # ========================================================

    overall_aggregate = (
        run_summary
        .groupby("strategy")
        .agg(
            mean_relative_l2=(
                "mean_profile_relative_l2", "mean"
            ),
            std_across_seeds=(
                "mean_profile_relative_l2", "std"
            ),
            mean_validation_mse=(
                "best_validation_mse", "mean"
            ),
            mean_training_time=(
                "training_time_seconds", "mean"
            )
        )
        .reset_index()
    )

    overall_aggregate.to_csv(
        OUTPUT_DIR / "overall_aggregate.csv",
        index=False
    )

    # ========================================================
    # 8. PLOTS
    # ========================================================

    # Time-resolved error.
    fig, ax = plt.subplots(figsize=(11, 6))

    for strategy in STRATEGIES:

        subset = aggregate_time[
            aggregate_time["strategy"] == strategy
        ].sort_values("time")

        ax.plot(
            subset["time"],
            subset["mean"] * 100,
            linewidth=2,
            label=strategy
        )

        std = subset["std"].fillna(0).to_numpy()

        ax.fill_between(
            subset["time"],
            np.maximum(
                0,
                subset["mean"].to_numpy() - std
            ) * 100,
            (
                subset["mean"].to_numpy() + std
            ) * 100,
            alpha=0.12
        )

    ax.set_xlabel("Time")
    ax.set_ylabel("Mean spatial relative L2 error (%)")
    ax.set_title("Hybrid sampling: time-resolved prediction error")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "time_resolved_comparison.png",
        dpi=300
    )

    plt.close(fig)

    # Time-window comparison.
    pivot = window_aggregate.pivot(
        index="window",
        columns="strategy",
        values="mean"
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(12, 6)
    )

    ax.set_ylabel("Mean relative L2 error")
    ax.set_title("Prediction error by temporal region")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "time_window_comparison.png",
        dpi=300
    )

    plt.close()

    # Overall performance.
    ordered = overall_aggregate.sort_values(
        "mean_relative_l2"
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        ordered["strategy"],
        ordered["mean_relative_l2"] * 100,
        yerr=ordered["std_across_seeds"] * 100,
        capsize=5
    )

    ax.set_ylabel("Mean profile relative L2 error (%)")
    ax.set_title("Overall performance across sampling strategies")
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "overall_strategy_comparison.png",
        dpi=300
    )

    plt.close(fig)

    # ========================================================
    # 9. FINAL REPORT
    # ========================================================

    print("\n" + "=" * 72)
    print("OVERALL RESULTS")
    print("=" * 72)

    print(
        overall_aggregate.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}"
        )
    )

    print("\n" + "=" * 72)
    print("TIME-WINDOW RESULTS")
    print("=" * 72)

    print(
        window_aggregate.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}"
        )
    )

    print("\nResults saved to:")
    print(OUTPUT_DIR)

    print("\nEXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
