
import sys
import time
import random
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_pdebench_sampling_intensity_sweep_xpu as base


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "results/pdebench_hybrid_refinement_xpu"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [21, 42, 123, 456, 789]

# Fractions: early [0,20%), intermediate [20,60%), late [60,100%].
# Hybrid A is retained as the reference.
STRATEGIES = {
    "hybrid_A":       (0.50, 0.30, 0.20),
    "hybrid_45_35_20": (0.45, 0.35, 0.20),
    "hybrid_45_30_25": (0.45, 0.30, 0.25),
    "hybrid_55_25_20": (0.55, 0.25, 0.20),
    "hybrid_55_30_15": (0.55, 0.30, 0.15),
}

STRATEGY_IDS = {
    name: 0.50 + i * 0.01
    for i, name in enumerate(STRATEGIES)
}

ID_TO_STRATEGY = {
    value: name for name, value in STRATEGY_IDS.items()
}

DEVICE = torch.device("xpu")
CHUNK_SIZE = 32768

if not torch.xpu.is_available():
    raise RuntimeError("Intel XPU unavailable. CPU fallback is disabled.")


# ============================================================
# TEMPORAL SAMPLER
# ============================================================

def refined_sample_time_indices(
    rng,
    n_points,
    n_time,
    intensity,
):
    strategy_name = ID_TO_STRATEGY[float(intensity)]
    fractions = np.asarray(STRATEGIES[strategy_name], dtype=float)

    if not np.isclose(fractions.sum(), 1.0):
        raise ValueError(f"Invalid fractions: {fractions}")

    early_end = int(
        np.floor(base.EARLY_TIME_FRACTION * (n_time - 1))
    )
    middle_end = int(np.floor(0.60 * (n_time - 1)))

    regions = [
        np.arange(0, early_end + 1),
        np.arange(early_end + 1, middle_end + 1),
        np.arange(middle_end + 1, n_time),
    ]

    if any(len(region) == 0 for region in regions):
        raise RuntimeError("A temporal sampling region is empty.")

    counts = np.floor(fractions * n_points).astype(int)
    counts[-1] = n_points - counts[:-1].sum()

    sampled = []

    for region, count in zip(regions, counts):
        if count:
            sampled.append(
                rng.choice(region, size=count, replace=True)
            )

    indices = np.concatenate(sampled)
    rng.shuffle(indices)

    return indices


# Replace only the sampler. Training implementation remains unchanged.
base.sample_time_indices = refined_sample_time_indices


# ============================================================
# FULL-TRAJECTORY EVALUATION
# ============================================================

@torch.no_grad()
def evaluate_model(model, data):
    model.eval()

    x_grid = data["x_grid"]
    t_grid = data["t_grid"]

    nx = len(x_grid)
    nt = len(t_grid)

    x_normalized = (
        2.0 * (x_grid - x_grid.min())
        / (x_grid.max() - x_grid.min())
    ) - 1.0

    t_normalized = (
        t_grid - t_grid.min()
    ) / (t_grid.max() - t_grid.min())

    xx, tt = np.meshgrid(
        x_normalized, t_normalized, indexing="xy"
    )

    x_tensor = torch.from_numpy(
        xx.reshape(-1).astype(np.float32)
    ).reshape(-1, 1).to(DEVICE)

    t_tensor = torch.from_numpy(
        tt.reshape(-1).astype(np.float32)
    ).reshape(-1, 1).to(DEVICE)

    records = []

    with h5py.File(base.DATA_FILE, "r") as f:
        for profile_number, pid in enumerate(data["test_ids"], 1):
            pid = str(pid)

            actual = np.asarray(
                f[pid]["data"][:, :, 0],
                dtype=np.float32
            )

            c0 = float(actual[0, 0])
            prediction_chunks = []

            for start in range(0, len(x_tensor), CHUNK_SIZE):
                end = min(start + CHUNK_SIZE, len(x_tensor))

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
            time_numerator = np.linalg.norm(
                predicted - actual, axis=1
            )
            time_denominator = np.linalg.norm(
                actual, axis=1
            )

            time_relative_l2 = (
                time_numerator /
                np.maximum(time_denominator, 1e-12)
            )

            # Full space-time relative L2 for this profile.
            full_grid_relative_l2 = (
                np.linalg.norm(predicted - actual)
                / max(np.linalg.norm(actual), 1e-12)
            )

            records.append({
                "profile_id": pid,
                "c0": c0,
                "mean_time_relative_l2": float(
                    time_relative_l2.mean()
                ),
                "full_grid_relative_l2": float(
                    full_grid_relative_l2
                ),
                "early_relative_l2": float(
                    time_relative_l2[
                        t_grid <= t_grid[0] +
                        0.20 * (t_grid[-1] - t_grid[0])
                    ].mean()
                ),
                "intermediate_relative_l2": float(
                    time_relative_l2[
                        (t_grid >= t_grid[0] +
                         0.20 * (t_grid[-1] - t_grid[0]))
                        &
                        (t_grid <= t_grid[0] +
                         0.60 * (t_grid[-1] - t_grid[0]))
                    ].mean()
                ),
                "late_relative_l2": float(
                    time_relative_l2[
                        t_grid >= t_grid[0] +
                        0.60 * (t_grid[-1] - t_grid[0])
                    ].mean()
                ),
            })

            if profile_number % 100 == 0:
                print(
                    f"  Evaluated {profile_number}/"
                    f"{len(data['test_ids'])}"
                )

    return pd.DataFrame(records)


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():
    print("=" * 72)
    print("PDEBENCH HYBRID SAMPLING REFINEMENT")
    print("=" * 72)

    print("PyTorch:", torch.__version__)
    print("Device:", torch.xpu.get_device_name(0))

    print("\nSampling strategies:")
    for name, fractions in STRATEGIES.items():
        print(
            f"{name:20s}: "
            f"early={fractions[0]:.0%}, "
            f"intermediate={fractions[1]:.0%}, "
            f"late={fractions[2]:.0%}"
        )

    data = base.prepare_dataset()
    validation = base.create_validation_samples(data)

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
            "split_seed": base.SPLIT_SEED,
            "device": torch.xpu.get_device_name(0),
        }, f, indent=2)

    all_results = []
    run_summaries = []

    total_runs = len(STRATEGIES) * len(SEEDS)
    run_number = 0

    for strategy_name, strategy_id in STRATEGY_IDS.items():
        for seed in SEEDS:
            run_number += 1

            print("\n" + "=" * 72)
            print(
                f"RUN {run_number}/{total_runs} | "
                f"{strategy_name} | Seed {seed}"
            )
            print("=" * 72)

            model, history, train_info = base.train_one_run(
                data,
                strategy_id,
                seed,
                validation
            )

            checkpoint_path = (
                OUTPUT_DIR /
                f"{strategy_name}_seed_{seed}_best.pt"
            )

            torch.save({
                "model_state_dict": {
                    key: value.detach().cpu()
                    for key, value in model.state_dict().items()
                },
                "strategy": strategy_name,
                "seed": seed,
                "training_info": train_info,
            }, checkpoint_path)

            pd.DataFrame(history).to_csv(
                OUTPUT_DIR /
                f"{strategy_name}_seed_{seed}_history.csv",
                index=False
            )

            print("\nEvaluating complete test trajectories...")
            results = evaluate_model(model, data)

            results.insert(0, "seed", seed)
            results.insert(0, "strategy", strategy_name)

            results.to_csv(
                OUTPUT_DIR /
                f"{strategy_name}_seed_{seed}_test_results.csv",
                index=False
            )

            all_results.append(results)

            run_summaries.append({
                "strategy": strategy_name,
                "seed": seed,
                "mean_time_relative_l2": results[
                    "mean_time_relative_l2"
                ].mean(),
                "full_grid_relative_l2": results[
                    "full_grid_relative_l2"
                ].mean(),
                "early_relative_l2": results[
                    "early_relative_l2"
                ].mean(),
                "intermediate_relative_l2": results[
                    "intermediate_relative_l2"
                ].mean(),
                "late_relative_l2": results[
                    "late_relative_l2"
                ].mean(),
                "best_epoch": train_info["best_epoch"],
                "best_validation_mse": train_info[
                    "best_validation_mse"
                ],
                "training_time_seconds": train_info[
                    "training_time_seconds"
                ],
            })

            pd.DataFrame(run_summaries).to_csv(
                OUTPUT_DIR / "run_summary.csv",
                index=False
            )

            del model
            torch.xpu.empty_cache()

    # ========================================================
    # AGGREGATE RESULTS
    # ========================================================

    all_results_df = pd.concat(
        all_results, ignore_index=True
    )

    all_results_df.to_csv(
        OUTPUT_DIR / "all_profile_results.csv",
        index=False
    )

    run_df = pd.DataFrame(run_summaries)
    run_df.to_csv(
        OUTPUT_DIR / "run_summary.csv",
        index=False
    )

    aggregate = (
        run_df.groupby("strategy")
        .agg(
            mean_time_relative_l2=(
                "mean_time_relative_l2", "mean"
            ),
            std_time_relative_l2=(
                "mean_time_relative_l2", "std"
            ),
            mean_full_grid_relative_l2=(
                "full_grid_relative_l2", "mean"
            ),
            std_full_grid_relative_l2=(
                "full_grid_relative_l2", "std"
            ),
            mean_early_error=("early_relative_l2", "mean"),
            mean_intermediate_error=(
                "intermediate_relative_l2", "mean"
            ),
            mean_late_error=("late_relative_l2", "mean"),
            mean_validation_mse=(
                "best_validation_mse", "mean"
            ),
            mean_training_time=(
                "training_time_seconds", "mean"
            ),
        )
        .reset_index()
        .sort_values("mean_time_relative_l2")
    )

    aggregate.to_csv(
        OUTPUT_DIR / "aggregate_summary.csv",
        index=False
    )

    # Paired comparison against Hybrid A, using the same
    # test profile IDs and seed for each strategy.
    paired_rows = []

    reference = all_results_df[
        all_results_df["strategy"] == "hybrid_A"
    ]

    metric_columns = [
        "mean_time_relative_l2",
        "full_grid_relative_l2",
    ]

    for strategy in STRATEGIES:
        if strategy == "hybrid_A":
            continue

        candidate = all_results_df[
            all_results_df["strategy"] == strategy
        ]

        merged = candidate.merge(
            reference,
            on=["seed", "profile_id"],
            suffixes=("_candidate", "_reference")
        )

        for metric in metric_columns:
            difference = (
                merged[f"{metric}_candidate"]
                - merged[f"{metric}_reference"]
            )

            paired_rows.append({
                "strategy": strategy,
                "metric": metric,
                "mean_difference_vs_hybrid_A": difference.mean(),
                "median_difference_vs_hybrid_A": difference.median(),
                "candidate_wins": int((difference < 0).sum()),
                "paired_profiles": len(difference),
            })

    paired = pd.DataFrame(paired_rows)
    paired.to_csv(
        OUTPUT_DIR / "paired_comparison_vs_hybrid_A.csv",
        index=False
    )

    print("\n" + "=" * 72)
    print("AGGREGATE RESULTS")
    print("=" * 72)
    print(aggregate.to_string(index=False))

    print("\n" + "=" * 72)
    print("PAIRED COMPARISON AGAINST HYBRID A")
    print("=" * 72)
    print(paired.to_string(index=False))

    print("\nResults saved to:")
    print(OUTPUT_DIR)
    print("\nEXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
