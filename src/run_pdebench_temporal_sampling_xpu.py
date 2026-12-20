
import os
import csv
import time
import random
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "data/pdebench/diff_sorp/1D_diff-sorp_NA_NA.h5"
OUTPUT_DIR = "results/pdebench_temporal_sampling_xpu"

SEEDS = [21, 42, 123, 456, 789]
STRATEGIES = [
    "baseline",
    "early_time_sampling",
    "early_time_weighted_loss",
]

SPLIT_SEED = 42

EPOCHS = 100
LEARNING_RATE = 1e-3

LATENT_DIM = 128
HIDDEN_DIM = 128

PROFILES_PER_EPOCH = 512
PROFILE_BATCH_SIZE = 8
POINTS_PER_PROFILE = 512

VALIDATION_PROFILES = 64
VALIDATION_POINTS_PER_PROFILE = 1024

FULL_GRID_CHUNK_SIZE = 16384

EARLY_TIME_FRACTION = 0.20
EARLY_SAMPLE_FRACTION = 0.70

TIME_WEIGHT_STRENGTH = 4.0
TIME_WEIGHT_SCALE = 0.10

DEVICE = torch.device("xpu")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.xpu.is_available():
        torch.xpu.manual_seed_all(seed)


# ============================================================
# DEVICE CHECK
# ============================================================

def check_device():
    if not torch.xpu.is_available():
        raise RuntimeError(
            "Intel XPU is unavailable. "
            "This experiment is configured to run on the Intel GPU."
        )

    print("PyTorch:", torch.__version__)
    print("Device:", torch.xpu.get_device_name(0))


# ============================================================
# DATASET PREPARATION
# ============================================================

def prepare_dataset():
    print("\nPreparing PDEBench dataset...")

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(DATA_PATH)

    with h5py.File(DATA_PATH, "r") as h5:
        group_ids = sorted(h5.keys())

        x_grid = np.asarray(
            h5[group_ids[0]]["grid"]["x"],
            dtype=np.float32,
        )

        t_grid = np.asarray(
            h5[group_ids[0]]["grid"]["t"],
            dtype=np.float32,
        )

        initial_values = np.zeros(
            len(group_ids),
            dtype=np.float32,
        )

        for i, group_id in enumerate(group_ids):
            initial_profile = np.asarray(
                h5[group_id]["data"][0, :, 0],
                dtype=np.float32,
            )

            initial_values[i] = np.mean(initial_profile)

    rng = np.random.default_rng(SPLIT_SEED)
    indices = rng.permutation(len(group_ids))

    n_total = len(indices)
    n_train = int(0.80 * n_total)
    n_val = int(0.10 * n_total)

    train_ids = indices[:n_train]
    validation_ids = indices[n_train:n_train + n_val]
    test_ids = indices[n_train + n_val:]

    c0_mean = float(np.mean(initial_values[train_ids]))
    c0_std = float(np.std(initial_values[train_ids]))

    if c0_std < 1e-8:
        raise RuntimeError("Initial-condition standard deviation is too small.")

    print("Total profiles:", n_total)
    print("Training profiles:", len(train_ids))
    print("Validation profiles:", len(validation_ids))
    print("Test profiles:", len(test_ids))
    print("Spatial points:", len(x_grid))
    print("Time points:", len(t_grid))
    print("Initial-condition mean:", c0_mean)
    print("Initial-condition std:", c0_std)

    return (
        group_ids,
        x_grid,
        t_grid,
        initial_values,
        train_ids,
        validation_ids,
        test_ids,
        c0_mean,
        c0_std,
    )


# ============================================================
# DEEPONET MODEL
# ============================================================

class MLP(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, HIDDEN_DIM),
            nn.Tanh(),

            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.Tanh(),

            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.Tanh(),

            nn.Linear(HIDDEN_DIM, output_dim),
        )

    def forward(self, x):
        return self.network(x)


class HardICDeepONet(nn.Module):
    """
    Branch input:
        Normalised initial concentration c0.

    Trunk input:
        Normalised spatial coordinate x and time coordinate t.

    Hard initial-condition constraint:
        u(x,t) = c0 + t * raw_output(x,t,c0)

    Therefore:
        u(x,0) = c0 exactly.
    """

    def __init__(self):
        super().__init__()

        self.branch = MLP(1, LATENT_DIM)
        self.trunk = MLP(2, LATENT_DIM)

        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, c0_normalised, c0_raw, coordinates):
        branch_output = self.branch(c0_normalised)
        trunk_output = self.trunk(coordinates)

        raw_output = torch.sum(
            branch_output * trunk_output,
            dim=1,
            keepdim=True,
        ) + self.bias

        time_coordinate = coordinates[:, 1:2]

        prediction = c0_raw + time_coordinate * raw_output

        return prediction


# ============================================================
# COORDINATE SAMPLING
# ============================================================

def sample_coordinates(
    rng,
    n_points,
    n_x,
    n_t,
    strategy,
):
    x_indices = rng.integers(
        0,
        n_x,
        size=n_points,
    )

    if strategy == "early_time_sampling":
        n_early = int(EARLY_SAMPLE_FRACTION * n_points)
        n_uniform = n_points - n_early

        early_limit = max(
            1,
            int(EARLY_TIME_FRACTION * n_t),
        )

        early_indices = rng.integers(
            0,
            early_limit,
            size=n_early,
        )

        uniform_indices = rng.integers(
            0,
            n_t,
            size=n_uniform,
        )

        t_indices = np.concatenate([
            early_indices,
            uniform_indices,
        ])

        rng.shuffle(t_indices)

    else:
        t_indices = rng.integers(
            0,
            n_t,
            size=n_points,
        )

    return x_indices, t_indices


# ============================================================
# LOAD A BATCH OF PROFILES
# ============================================================

def load_profile_batch(
    h5,
    group_ids,
    profile_indices,
    initial_values,
    x_grid,
    t_grid,
    c0_mean,
    c0_std,
    strategy,
    rng,
):
    n_x = len(x_grid)
    n_t = len(t_grid)

    all_c0_normalised = []
    all_c0_raw = []
    all_coordinates = []
    all_targets = []
    all_times = []

    for profile_index in profile_indices:
        group_id = group_ids[profile_index]

        trajectory = np.asarray(
            h5[group_id]["data"][:, :, 0],
            dtype=np.float32,
        )

        x_idx, t_idx = sample_coordinates(
            rng,
            POINTS_PER_PROFILE,
            n_x,
            n_t,
            strategy,
        )

        c0_value = initial_values[profile_index]

        c0_normalised = (c0_value - c0_mean) / c0_std

        coordinates = np.column_stack([
            x_grid[x_idx],
            t_grid[t_idx] / t_grid[-1],
        ])

        targets = trajectory[t_idx, x_idx]

        all_c0_normalised.append(
            np.full(
                POINTS_PER_PROFILE,
                c0_normalised,
                dtype=np.float32,
            )
        )

        all_c0_raw.append(
            np.full(
                POINTS_PER_PROFILE,
                c0_value,
                dtype=np.float32,
            )
        )

        all_coordinates.append(coordinates)
        all_targets.append(targets)
        all_times.append(t_grid[t_idx] / t_grid[-1])

    c0_normalised = torch.tensor(
        np.concatenate(all_c0_normalised)[:, None],
        dtype=torch.float32,
        device=DEVICE,
    )

    c0_raw = torch.tensor(
        np.concatenate(all_c0_raw)[:, None],
        dtype=torch.float32,
        device=DEVICE,
    )

    coordinates = torch.tensor(
        np.concatenate(all_coordinates),
        dtype=torch.float32,
        device=DEVICE,
    )

    targets = torch.tensor(
        np.concatenate(all_targets)[:, None],
        dtype=torch.float32,
        device=DEVICE,
    )

    times = torch.tensor(
        np.concatenate(all_times)[:, None],
        dtype=torch.float32,
        device=DEVICE,
    )

    return c0_normalised, c0_raw, coordinates, targets, times


# ============================================================
# LOSS FUNCTION
# ============================================================

def calculate_loss(
    prediction,
    target,
    times,
    strategy,
):
    squared_error = (prediction - target) ** 2

    if strategy == "early_time_weighted_loss":
        weights = (
            1.0
            + TIME_WEIGHT_STRENGTH
            * torch.exp(-times / TIME_WEIGHT_SCALE)
        )

        # Normalise weights so the overall loss scale remains
        # comparable to ordinary MSE.
        weights = weights / weights.mean()

        return torch.mean(weights * squared_error)

    return torch.mean(squared_error)


# ============================================================
# FIXED VALIDATION COORDINATES
# ============================================================

def prepare_validation_coordinates(
    validation_ids,
    x_grid,
    t_grid,
):
    """
    Coordinates are generated once and reused every epoch.

    The arrays are indexed by validation-set position,
    not by the original HDF5 profile ID.
    """

    rng = np.random.default_rng(SPLIT_SEED + 9000)

    n_profiles = min(
        VALIDATION_PROFILES,
        len(validation_ids),
    )

    n_x = len(x_grid)
    n_t = len(t_grid)

    fixed_x_indices = rng.integers(
        0,
        n_x,
        size=(n_profiles, VALIDATION_POINTS_PER_PROFILE),
    )

    fixed_t_indices = rng.integers(
        0,
        n_t,
        size=(n_profiles, VALIDATION_POINTS_PER_PROFILE),
    )

    return (
        validation_ids[:n_profiles],
        fixed_x_indices,
        fixed_t_indices,
    )


# ============================================================
# VALIDATION
# ============================================================

def evaluate_validation(
    model,
    h5,
    group_ids,
    validation_profile_ids,
    initial_values,
    x_grid,
    t_grid,
    c0_mean,
    c0_std,
    fixed_x_indices,
    fixed_t_indices,
):
    model.eval()
    losses = []

    n_profiles = len(validation_profile_ids)

    with torch.no_grad():
        for start in range(
            0,
            n_profiles,
            PROFILE_BATCH_SIZE,
        ):
            end = min(
                start + PROFILE_BATCH_SIZE,
                n_profiles,
            )

            batch_ids = validation_profile_ids[start:end]

            all_c0_normalised = []
            all_c0_raw = []
            all_coordinates = []
            all_targets = []

            for local_index, profile_index in enumerate(batch_ids):
                group_id = group_ids[profile_index]

                trajectory = np.asarray(
                    h5[group_id]["data"][:, :, 0],
                    dtype=np.float32,
                )

                # Correct indexing:
                # fixed coordinates use validation-set position.
                coordinate_index = start + local_index

                x_idx = fixed_x_indices[coordinate_index]
                t_idx = fixed_t_indices[coordinate_index]

                c0_value = initial_values[profile_index]

                all_c0_normalised.append(
                    np.full(
                        len(x_idx),
                        (c0_value - c0_mean) / c0_std,
                        dtype=np.float32,
                    )
                )

                all_c0_raw.append(
                    np.full(
                        len(x_idx),
                        c0_value,
                        dtype=np.float32,
                    )
                )

                all_coordinates.append(
                    np.column_stack([
                        x_grid[x_idx],
                        t_grid[t_idx] / t_grid[-1],
                    ])
                )

                all_targets.append(
                    trajectory[t_idx, x_idx]
                )

            c0_normalised = torch.tensor(
                np.concatenate(all_c0_normalised)[:, None],
                dtype=torch.float32,
                device=DEVICE,
            )

            c0_raw = torch.tensor(
                np.concatenate(all_c0_raw)[:, None],
                dtype=torch.float32,
                device=DEVICE,
            )

            coordinates = torch.tensor(
                np.concatenate(all_coordinates),
                dtype=torch.float32,
                device=DEVICE,
            )

            targets = torch.tensor(
                np.concatenate(all_targets)[:, None],
                dtype=torch.float32,
                device=DEVICE,
            )

            prediction = model(
                c0_normalised,
                c0_raw,
                coordinates,
            )

            losses.append(
                torch.mean((prediction - targets) ** 2).item()
            )

    model.train()

    return float(np.mean(losses))


# ============================================================
# TRAIN ONE MODEL
# ============================================================

def train_one_model(
    strategy,
    seed,
    dataset,
    validation_coordinates,
):
    (
        group_ids,
        x_grid,
        t_grid,
        initial_values,
        train_ids,
        validation_ids,
        test_ids,
        c0_mean,
        c0_std,
    ) = dataset

    (
        validation_profile_ids,
        fixed_x_indices,
        fixed_t_indices,
    ) = validation_coordinates

    set_seed(seed)

    model = HardICDeepONet().to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    best_validation_loss = float("inf")
    best_epoch = 0

    history = []

    checkpoint_path = os.path.join(
        OUTPUT_DIR,
        f"best_{strategy}_seed_{seed}.pt",
    )

    start_time = time.time()

    print("\n" + "=" * 65)
    print("Strategy:", strategy)
    print("Seed:", seed)
    print("=" * 65)

    with h5py.File(DATA_PATH, "r") as h5:

        for epoch in range(1, EPOCHS + 1):
            model.train()

            epoch_rng = np.random.default_rng(
                seed * 100000 + epoch
            )

            selected_profiles = epoch_rng.choice(
                train_ids,
                size=min(PROFILES_PER_EPOCH, len(train_ids)),
                replace=False,
            )

            epoch_losses = []

            for start in range(
                0,
                len(selected_profiles),
                PROFILE_BATCH_SIZE,
            ):
                batch_ids = selected_profiles[
                    start:start + PROFILE_BATCH_SIZE
                ]

                (
                    c0_normalised,
                    c0_raw,
                    coordinates,
                    targets,
                    times,
                ) = load_profile_batch(
                    h5,
                    group_ids,
                    batch_ids,
                    initial_values,
                    x_grid,
                    t_grid,
                    c0_mean,
                    c0_std,
                    strategy,
                    epoch_rng,
                )

                optimizer.zero_grad(set_to_none=True)

                prediction = model(
                    c0_normalised,
                    c0_raw,
                    coordinates,
                )

                loss = calculate_loss(
                    prediction,
                    targets,
                    times,
                    strategy,
                )

                loss.backward()
                optimizer.step()

                epoch_losses.append(loss.item())

            train_loss = float(np.mean(epoch_losses))

            # Fixed validation profiles and coordinates:
            # validation is comparable across epochs.
            validation_loss = evaluate_validation(
                model,
                h5,
                group_ids,
                validation_profile_ids,
                initial_values,
                x_grid,
                t_grid,
                c0_mean,
                c0_std,
                fixed_x_indices,
                fixed_t_indices,
            )

            history.append({
                "strategy": strategy,
                "seed": seed,
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
            })

            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_epoch = epoch

                torch.save({
                    "model_state_dict": model.state_dict(),
                    "strategy": strategy,
                    "seed": seed,
                    "epoch": epoch,
                    "best_validation_loss": best_validation_loss,
                    "c0_mean": c0_mean,
                    "c0_std": c0_std,
                }, checkpoint_path)

            if epoch == 1 or epoch % 10 == 0:
                print(
                    f"Epoch {epoch:03d}/{EPOCHS} | "
                    f"Train: {train_loss:.6e} | "
                    f"Validation: {validation_loss:.6e}"
                )

    training_time = time.time() - start_time

    history_df = pd.DataFrame(history)

    history_path = os.path.join(
        OUTPUT_DIR,
        f"history_{strategy}_seed_{seed}.csv",
    )

    history_df.to_csv(history_path, index=False)

    print("\nBest epoch:", best_epoch)
    print("Best validation MSE:", best_validation_loss)
    print("Training time:", training_time, "seconds")

    return {
        "strategy": strategy,
        "seed": seed,
        "checkpoint": checkpoint_path,
        "best_epoch": best_epoch,
        "best_validation_mse": best_validation_loss,
        "training_time_seconds": training_time,
        "history": history,
    }


# ============================================================
# FULL-GRID TEST EVALUATION
# ============================================================

def evaluate_full_grid(
    checkpoint_path,
    test_ids,
    dataset,
):
    (
        group_ids,
        x_grid,
        t_grid,
        initial_values,
        train_ids,
        validation_ids,
        _,
        c0_mean,
        c0_std,
    ) = dataset

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    model = HardICDeepONet().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    nx = len(x_grid)
    nt = len(t_grid)

    xx, tt = np.meshgrid(
        x_grid,
        t_grid / t_grid[-1],
    )

    full_coordinates = np.column_stack([
        xx.ravel(),
        tt.ravel(),
    ]).astype(np.float32)

    coordinates_tensor = torch.tensor(
        full_coordinates,
        dtype=torch.float32,
        device=DEVICE,
    )

    profile_results = []
    temporal_squared_errors = np.zeros(nt, dtype=np.float64)
    temporal_reference_squared = np.zeros(nt, dtype=np.float64)

    global_squared_error = 0.0
    global_absolute_error = 0.0
    global_reference_squared = 0.0
    total_values = 0

    print("\nStarting full-grid evaluation...")

    with h5py.File(DATA_PATH, "r") as h5:
        with torch.no_grad():

            for count, profile_index in enumerate(test_ids, start=1):
                group_id = group_ids[profile_index]

                reference = np.asarray(
                    h5[group_id]["data"][:, :, 0],
                    dtype=np.float32,
                )

                c0_value = initial_values[profile_index]
                c0_normalised_value = (
                    c0_value - c0_mean
                ) / c0_std

                predictions = []

                for start in range(
                    0,
                    len(full_coordinates),
                    FULL_GRID_CHUNK_SIZE,
                ):
                    end = min(
                        start + FULL_GRID_CHUNK_SIZE,
                        len(full_coordinates),
                    )

                    coordinate_chunk = coordinates_tensor[start:end]

                    n_chunk = len(coordinate_chunk)

                    c0_normalised = torch.full(
                        (n_chunk, 1),
                        c0_normalised_value,
                        dtype=torch.float32,
                        device=DEVICE,
                    )

                    c0_raw = torch.full(
                        (n_chunk, 1),
                        c0_value,
                        dtype=torch.float32,
                        device=DEVICE,
                    )

                    prediction = model(
                        c0_normalised,
                        c0_raw,
                        coordinate_chunk,
                    )

                    predictions.append(
                        prediction.squeeze(1).cpu().numpy()
                    )

                prediction = np.concatenate(predictions).reshape(nt, nx)

                error = prediction - reference

                squared_error = np.sum(error ** 2)
                reference_squared = np.sum(reference ** 2)

                relative_l2 = (
                    np.sqrt(squared_error)
                    / (np.sqrt(reference_squared) + 1e-12)
                )

                profile_results.append({
                    "profile_id": group_id,
                    "initial_concentration": float(c0_value),
                    "mse": float(np.mean(error ** 2)),
                    "mae": float(np.mean(np.abs(error))),
                    "relative_l2": float(relative_l2),
                })

                global_squared_error += squared_error
                global_absolute_error += np.sum(np.abs(error))
                global_reference_squared += reference_squared
                total_values += error.size

                temporal_squared_errors += np.sum(
                    error ** 2,
                    axis=1,
                )

                temporal_reference_squared += np.sum(
                    reference ** 2,
                    axis=1,
                )

                if count % 100 == 0:
                    print(
                        f"Evaluated {count}/{len(test_ids)} profiles"
                    )

    profile_df = pd.DataFrame(profile_results)

    global_mse = global_squared_error / total_values
    global_mae = global_absolute_error / total_values

    global_relative_l2 = (
        np.sqrt(global_squared_error)
        / (np.sqrt(global_reference_squared) + 1e-12)
    )

    temporal_relative_l2 = (
        np.sqrt(temporal_squared_errors)
        / (np.sqrt(temporal_reference_squared) + 1e-12)
    )

    summary = {
        "global_mse": float(global_mse),
        "global_mae": float(global_mae),
        "global_relative_l2": float(global_relative_l2),
        "mean_profile_relative_l2": float(profile_df["relative_l2"].mean()),
        "std_profile_relative_l2": float(profile_df["relative_l2"].std()),
        "median_profile_relative_l2": float(profile_df["relative_l2"].median()),
        "best_profile_relative_l2": float(profile_df["relative_l2"].min()),
        "worst_profile_relative_l2": float(profile_df["relative_l2"].max()),
    }

    return (
        summary,
        profile_df,
        temporal_relative_l2,
    )


# ============================================================
# SAVE COMPARISON FIGURES
# ============================================================

def save_comparison_figures(
    all_histories,
    all_summaries,
    all_profile_results,
    all_temporal_errors,
    t_grid,
):
    # --------------------------------------------------------
    # Validation curves
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    for strategy in STRATEGIES:
        curves = []

        for result in all_histories:
            if result["strategy"] == strategy:
                curves.append([
                    row["validation_loss"]
                    for row in result["history"]
                ])

        mean_curve = np.mean(curves, axis=0)

        plt.plot(
            np.arange(1, len(mean_curve) + 1),
            mean_curve,
            label=strategy,
        )

    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("Validation MSE")
    plt.title("Time-Aware DeepONet: Validation Comparison")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "validation_comparison.png"),
        dpi=200,
    )
    plt.close()

    # --------------------------------------------------------
    # Mean temporal relative L2 error
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    for strategy in STRATEGIES:
        curves = [
            result["temporal_error"]
            for result in all_temporal_errors
            if result["strategy"] == strategy
        ]

        mean_curve = np.mean(curves, axis=0)

        plt.plot(
            t_grid,
            mean_curve * 100.0,
            label=strategy,
        )

    plt.xlabel("Time")
    plt.ylabel("Relative L2 error (%)")
    plt.title("Temporal Error Comparison")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "temporal_error_comparison.png"),
        dpi=200,
    )
    plt.close()

    # --------------------------------------------------------
    # Mean profile error with standard deviation
    # --------------------------------------------------------

    summary_df = pd.DataFrame(all_summaries)

    grouped = summary_df.groupby("strategy")[
        "mean_profile_relative_l2"
    ]

    means = grouped.mean().reindex(STRATEGIES) * 100.0
    stds = grouped.std().reindex(STRATEGIES) * 100.0

    plt.figure(figsize=(9, 6))

    plt.bar(
        STRATEGIES,
        means.values,
        yerr=stds.values,
        capsize=5,
    )

    plt.ylabel("Mean profile relative L2 error (%)")
    plt.title("Effect of Time-Aware Training")
    plt.xticks(rotation=12)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "strategy_error_comparison.png"),
        dpi=200,
    )
    plt.close()

    # --------------------------------------------------------
    # Test profile error distributions
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    for strategy in STRATEGIES:
        values = [
            result["relative_l2"] * 100.0
            for result in all_profile_results
            if result["strategy"] == strategy
        ]

        plt.hist(
            values,
            bins=35,
            alpha=0.45,
            label=strategy,
        )

    plt.xlabel("Per-profile relative L2 error (%)")
    plt.ylabel("Number of profiles")
    plt.title("Test Profile Error Distribution")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "test_error_distribution.png"),
        dpi=200,
    )
    plt.close()


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():
    check_device()

    dataset = prepare_dataset()

    (
        group_ids,
        x_grid,
        t_grid,
        initial_values,
        train_ids,
        validation_ids,
        test_ids,
        c0_mean,
        c0_std,
    ) = dataset

    validation_coordinates = prepare_validation_coordinates(
        validation_ids,
        x_grid,
        t_grid,
    )

    all_histories = []
    all_summaries = []
    all_profile_results = []
    all_temporal_errors = []

    total_runs = len(STRATEGIES) * len(SEEDS)
    run_number = 0

    for strategy in STRATEGIES:
        for seed in SEEDS:
            run_number += 1

            print("\n")
            print("#" * 70)
            print(f"RUN {run_number}/{total_runs}")
            print("#" * 70)

            training_result = train_one_model(
                strategy,
                seed,
                dataset,
                validation_coordinates,
            )

            all_histories.append(training_result)

            (
                test_summary,
                profile_df,
                temporal_error,
            ) = evaluate_full_grid(
                training_result["checkpoint"],
                test_ids,
                dataset,
            )

            summary_row = {
                "strategy": strategy,
                "seed": seed,
                "best_epoch": training_result["best_epoch"],
                "best_validation_mse": training_result["best_validation_mse"],
                "training_time_seconds": training_result["training_time_seconds"],
                **test_summary,
            }

            all_summaries.append(summary_row)

            profile_df["strategy"] = strategy
            profile_df["seed"] = seed
            all_profile_results.append(profile_df)

            all_temporal_errors.append({
                "strategy": strategy,
                "seed": seed,
                "temporal_error": temporal_error,
            })

            print("\nFull-grid test results:")
            for key, value in test_summary.items():
                print(f"{key}: {value:.8f}")

            pd.DataFrame(all_summaries).to_csv(
                os.path.join(OUTPUT_DIR, "individual_run_summary.csv"),
                index=False,
            )

            pd.concat(
                all_profile_results,
                ignore_index=True,
            ).to_csv(
                os.path.join(OUTPUT_DIR, "per_profile_results.csv"),
                index=False,
            )

    # --------------------------------------------------------
    # Aggregate results
    # --------------------------------------------------------

    summary_df = pd.DataFrame(all_summaries)

    summary_df.to_csv(
        os.path.join(OUTPUT_DIR, "individual_run_summary.csv"),
        index=False,
    )

    aggregate_df = (
        summary_df
        .groupby("strategy")
        .agg({
            "global_mse": ["mean", "std"],
            "global_mae": ["mean", "std"],
            "global_relative_l2": ["mean", "std"],
            "mean_profile_relative_l2": ["mean", "std"],
            "std_profile_relative_l2": ["mean", "std"],
            "training_time_seconds": ["mean", "std"],
        })
    )

    aggregate_df.to_csv(
        os.path.join(OUTPUT_DIR, "summary.csv")
    )

    pd.concat(
        all_profile_results,
        ignore_index=True,
    ).to_csv(
        os.path.join(OUTPUT_DIR, "per_profile_results.csv"),
        index=False,
    )

    # --------------------------------------------------------
    # Save training histories
    # --------------------------------------------------------

    history_rows = []

    for result in all_histories:
        history_rows.extend(result["history"])

    pd.DataFrame(history_rows).to_csv(
        os.path.join(OUTPUT_DIR, "training_history.csv"),
        index=False,
    )

    # --------------------------------------------------------
    # Figures
    # --------------------------------------------------------

    save_comparison_figures(
        all_histories,
        all_summaries,
        all_profile_results,
        all_temporal_errors,
        t_grid,
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print("\n")
    print("=" * 75)
    print("PDEBENCH TIME-AWARE DEEPONET EXPERIMENT COMPLETE")
    print("=" * 75)

    print("\nAggregate results:")
    print(aggregate_df)

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nSaved files:")
    for filename in sorted(os.listdir(OUTPUT_DIR)):
        print(" -", filename)


if __name__ == "__main__":
    main()
