# src/run_pdebench_time_aware_deeponet_xpu.py

import copy
import csv
import json
import time
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = Path("data/pdebench/diff_sorp/1D_diff-sorp_NA_NA.h5")

OUTPUT_DIR = Path("results/pdebench_time_aware_deeponet_xpu")

SEED = 42

EPOCHS = 100
LEARNING_RATE = 1e-3

PROFILE_BATCH_SIZE = 8
PROFILES_PER_EPOCH = 512
COORDINATES_PER_PROFILE = 512

VALIDATION_PROFILES = 64
VALIDATION_COORDINATES = 1024

LATENT_DIM = 128
HIDDEN_DIM = 128

EARLY_TIME_FRACTION = 0.20
EARLY_TIME_SAMPLE_PROBABILITY = 0.70

EARLY_LOSS_STRENGTH = 4.0
EARLY_LOSS_TIMESCALE = 0.10

EVALUATION_CHUNK_SIZE = 16384

DEVICE = torch.device("xpu")

EXPERIMENTS = [
    "baseline",
    "early_time_sampling",
    "early_time_weighted_loss",
]


# ============================================================
# REPRODUCIBILITY AND DEVICE
# ============================================================

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.xpu.is_available():
        torch.xpu.manual_seed_all(seed)


def verify_device():
    if not torch.xpu.is_available():
        raise RuntimeError(
            "Intel XPU is unavailable. "
            "This experiment is configured to run on XPU only."
        )

    print(f"PyTorch: {torch.__version__}")
    print(f"Device: {torch.xpu.get_device_name(0)}")


# ============================================================
# DATASET INSPECTION AND SPLIT
# ============================================================

def inspect_dataset():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH.resolve()}"
        )

    print("\nInspecting PDEBench dataset...")

    with h5py.File(DATA_PATH, "r") as h5:
        profile_ids = sorted(h5.keys())

        first_data = h5[profile_ids[0]]["data"]

        num_times = first_data.shape[0]
        num_spaces = first_data.shape[1]

        x_grid = np.asarray(h5[profile_ids[0]]["grid"]["x"][:],
                            dtype=np.float32)

        t_grid = np.asarray(h5[profile_ids[0]]["grid"]["t"][:],
                            dtype=np.float32)

        initial_values = np.empty(
            len(profile_ids),
            dtype=np.float32
        )

        for i, profile_id in enumerate(profile_ids):
            initial = np.asarray(
                h5[profile_id]["data"][0, :, 0],
                dtype=np.float32
            )

            initial_values[i] = float(initial.mean())

    print(f"Profiles: {len(profile_ids)}")
    print(f"Spatial points: {num_spaces}")
    print(f"Time points: {num_times}")
    print(f"Initial concentration mean: {initial_values.mean():.8f}")
    print(f"Initial concentration std: {initial_values.std():.8f}")

    return profile_ids, x_grid, t_grid, initial_values


def create_split(profile_ids):
    rng = np.random.default_rng(SEED)

    shuffled = rng.permutation(len(profile_ids))

    train_indices = shuffled[:8000]
    validation_indices = shuffled[8000:9000]
    test_indices = shuffled[9000:]

    train_ids = [profile_ids[i] for i in train_indices]
    validation_ids = [profile_ids[i] for i in validation_indices]
    test_ids = [profile_ids[i] for i in test_indices]

    print("\nDataset split")
    print("------------------------------")
    print(f"Training profiles: {len(train_ids)}")
    print(f"Validation profiles: {len(validation_ids)}")
    print(f"Test profiles: {len(test_ids)}")

    return train_ids, validation_ids, test_ids


# ============================================================
# DEEPONET MODEL WITH HARD INITIAL CONDITION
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

    def __init__(self, initial_mean, initial_std):
        super().__init__()

        self.branch = MLP(1, LATENT_DIM)
        self.trunk = MLP(2, LATENT_DIM)

        self.output_bias = nn.Parameter(torch.zeros(1))

        self.register_buffer(
            "initial_mean",
            torch.tensor(initial_mean, dtype=torch.float32)
        )

        self.register_buffer(
            "initial_std",
            torch.tensor(initial_std, dtype=torch.float32)
        )

    def forward(self, initial_condition, coordinates):

        # Normalise the branch input.
        normalised_initial = (
            initial_condition - self.initial_mean
        ) / (self.initial_std + 1e-8)

        branch_output = self.branch(normalised_initial)
        trunk_output = self.trunk(coordinates)

        raw_output = (
            branch_output * trunk_output
        ).sum(dim=1, keepdim=True)

        raw_output = raw_output + self.output_bias

        # Hard initial-condition enforcement:
        # u(x, 0) = c0 exactly.
        c0 = initial_condition

        time = coordinates[:, 1:2]

        prediction = c0 + time * raw_output

        return prediction


# ============================================================
# TIME-COORDINATE SAMPLING
# ============================================================

def sample_coordinates(
    rng,
    num_points,
    num_times,
    num_spaces,
    experiment,
):
    space_indices = rng.integers(
        0,
        num_spaces,
        size=num_points
    )

    if experiment == "early_time_sampling":

        num_early = int(
            num_points * EARLY_TIME_SAMPLE_PROBABILITY
        )

        num_uniform = num_points - num_early

        early_end = max(
            2,
            int(num_times * EARLY_TIME_FRACTION)
        )

        early_indices = rng.integers(
            1,
            early_end + 1,
            size=num_early
        )

        uniform_indices = rng.integers(
            0,
            num_times,
            size=num_uniform
        )

        time_indices = np.concatenate(
            [early_indices, uniform_indices]
        )

        rng.shuffle(time_indices)

    else:
        time_indices = rng.integers(
            0,
            num_times,
            size=num_points
        )

    return time_indices, space_indices


# ============================================================
# PROFILE BATCH LOADING
# ============================================================

def load_profile_batch(
    h5,
    batch_ids,
    num_coordinates,
    rng,
    experiment,
    x_grid,
    t_grid,
):
    branch_values = []
    all_coordinates = []
    all_targets = []
    all_times = []

    num_times = len(t_grid)
    num_spaces = len(x_grid)

    x_max = float(x_grid[-1])
    t_max = float(t_grid[-1])

    for profile_id in batch_ids:

        # Read the full profile first.
        # NumPy then handles arbitrary paired indexing safely.
        trajectory = np.asarray(
            h5[profile_id]["data"][:, :, 0],
            dtype=np.float32
        )

        c0 = float(trajectory[0].mean())

        time_indices, space_indices = sample_coordinates(
            rng,
            num_coordinates,
            num_times,
            num_spaces,
            experiment,
        )

        targets = trajectory[
            time_indices,
            space_indices
        ]

        x_values = x_grid[space_indices] / x_max
        t_values = t_grid[time_indices] / t_max

        coordinates = np.column_stack(
            [x_values, t_values]
        ).astype(np.float32)

        branch = np.full(
            (num_coordinates, 1),
            c0,
            dtype=np.float32
        )

        branch_values.append(branch)
        all_coordinates.append(coordinates)
        all_targets.append(targets.reshape(-1, 1))
        all_times.append(t_values.reshape(-1, 1))

    branch_values = np.concatenate(branch_values, axis=0)
    all_coordinates = np.concatenate(all_coordinates, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    all_times = np.concatenate(all_times, axis=0)

    branch_tensor = torch.from_numpy(branch_values).to(DEVICE)
    coordinate_tensor = torch.from_numpy(all_coordinates).to(DEVICE)
    target_tensor = torch.from_numpy(all_targets).to(DEVICE)
    time_tensor = torch.from_numpy(all_times).to(DEVICE)

    return (
        branch_tensor,
        coordinate_tensor,
        target_tensor,
        time_tensor,
    )


# ============================================================
# LOSS FUNCTION
# ============================================================

def calculate_loss(
    prediction,
    target,
    time_values,
    experiment,
):
    squared_error = (prediction - target) ** 2

    if experiment == "early_time_weighted_loss":

        weights = (
            1.0
            + EARLY_LOSS_STRENGTH
            * torch.exp(
                -time_values / EARLY_LOSS_TIMESCALE
            )
        )

        # Normalise weights so the overall loss scale
        # remains comparable to ordinary MSE.
        weights = weights / weights.mean()

        return (weights * squared_error).mean()

    return squared_error.mean()


# ============================================================
# VALIDATION
# ============================================================

def evaluate_validation(
    model,
    h5,
    validation_ids,
    x_grid,
    t_grid,
    initial_mean,
    initial_std,
):
    model.eval()

    rng = np.random.default_rng(SEED + 9000)

    selected_ids = validation_ids[:VALIDATION_PROFILES]

    total_squared_error = 0.0
    total_points = 0

    with torch.no_grad():

        for start in range(
            0,
            len(selected_ids),
            PROFILE_BATCH_SIZE
        ):
            batch_ids = selected_ids[
                start:start + PROFILE_BATCH_SIZE
            ]

            branch, coordinates, targets, _ = load_profile_batch(
                h5,
                batch_ids,
                VALIDATION_COORDINATES,
                rng,
                "baseline",
                x_grid,
                t_grid,
            )

            predictions = model(branch, coordinates)

            squared_error = (
                predictions - targets
            ) ** 2

            total_squared_error += squared_error.sum().item()
            total_points += targets.numel()

    model.train()

    return total_squared_error / total_points


# ============================================================
# TRAINING
# ============================================================

def train_experiment(
    experiment,
    train_ids,
    validation_ids,
    x_grid,
    t_grid,
    initial_values,
    train_id_to_index,
):
    print("\n" + "=" * 65)
    print(f"EXPERIMENT: {experiment}")
    print("=" * 65)

    set_seed(SEED)

    train_initial_values = np.asarray(
        [
            initial_values[train_id_to_index[profile_id]]
            for profile_id in train_ids
        ],
        dtype=np.float32
    )

    initial_mean = float(train_initial_values.mean())
    initial_std = float(train_initial_values.std())

    model = HardICDeepONet(
        initial_mean,
        initial_std
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    print(
        f"Trainable parameters: "
        f"{sum(p.numel() for p in model.parameters() if p.requires_grad)}"
    )

    history = []

    best_validation_loss = float("inf")
    best_epoch = 0
    best_state = None

    start_time = time.time()

    rng = np.random.default_rng(
        SEED + EXPERIMENTS.index(experiment) * 1000
    )

    with h5py.File(DATA_PATH, "r") as h5:

        for epoch in range(1, EPOCHS + 1):

            model.train()

            epoch_profiles = rng.choice(
                train_ids,
                size=PROFILES_PER_EPOCH,
                replace=False
            )

            epoch_losses = []

            for start in range(
                0,
                PROFILES_PER_EPOCH,
                PROFILE_BATCH_SIZE
            ):
                batch_ids = epoch_profiles[
                    start:start + PROFILE_BATCH_SIZE
                ]

                (
                    branch,
                    coordinates,
                    targets,
                    time_values,
                ) = load_profile_batch(
                    h5,
                    batch_ids,
                    COORDINATES_PER_PROFILE,
                    rng,
                    experiment,
                    x_grid,
                    t_grid,
                )

                optimizer.zero_grad(set_to_none=True)

                predictions = model(
                    branch,
                    coordinates
                )

                loss = calculate_loss(
                    predictions,
                    targets,
                    time_values,
                    experiment,
                )

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite training loss in "
                        f"{experiment}, epoch {epoch}"
                    )

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0
                )

                optimizer.step()

                epoch_losses.append(loss.item())

            train_loss = float(np.mean(epoch_losses))

            validation_loss = evaluate_validation(
                model,
                h5,
                validation_ids,
                x_grid,
                t_grid,
                initial_mean,
                initial_std,
            )

            history.append({
                "epoch": epoch,
                "training_mse": train_loss,
                "validation_mse": validation_loss,
            })

            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_epoch = epoch

                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

            print(
                f"Epoch {epoch:03d}/{EPOCHS} | "
                f"Train loss: {train_loss:.7e} | "
                f"Validation MSE: {validation_loss:.7e}"
            )

    training_time = time.time() - start_time

    if best_state is None:
        raise RuntimeError("No valid model checkpoint was produced.")

    model.load_state_dict(best_state)
    model.eval()

    experiment_dir = OUTPUT_DIR / experiment
    experiment_dir.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": best_state,
            "initial_mean": initial_mean,
            "initial_std": initial_std,
            "best_epoch": best_epoch,
            "best_validation_mse": best_validation_loss,
            "experiment": experiment,
        },
        experiment_dir / "best_model.pt"
    )

    with open(
        experiment_dir / "training_history.csv",
        "w",
        newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "training_mse",
                "validation_mse",
            ]
        )

        writer.writeheader()
        writer.writerows(history)

    print(f"\nBest epoch: {best_epoch}")
    print(f"Best validation MSE: {best_validation_loss:.8e}")
    print(f"Training time: {training_time:.2f} seconds")

    return {
        "model": model,
        "initial_mean": initial_mean,
        "initial_std": initial_std,
        "best_epoch": best_epoch,
        "best_validation_mse": best_validation_loss,
        "training_time": training_time,
        "history": history,
    }


# ============================================================
# FULL-GRID TEST EVALUATION
# ============================================================

def evaluate_full_grid(
    experiment,
    model,
    test_ids,
    x_grid,
    t_grid,
):
    print("\nStarting full-grid evaluation:", experiment)

    model.eval()

    x_max = float(x_grid[-1])
    t_max = float(t_grid[-1])

    x_normalised = x_grid / x_max
    t_normalised = t_grid / t_max

    xx, tt = np.meshgrid(
        x_normalised,
        t_normalised
    )

    all_coordinates = np.column_stack(
        [xx.reshape(-1), tt.reshape(-1)]
    ).astype(np.float32)

    coordinate_tensor = torch.from_numpy(
        all_coordinates
    ).to(DEVICE)

    total_squared_error = 0.0
    total_absolute_error = 0.0
    total_reference_squared = 0.0

    profile_errors = []

    temporal_squared_error = np.zeros(
        len(t_grid),
        dtype=np.float64
    )

    temporal_reference_squared = np.zeros(
        len(t_grid),
        dtype=np.float64
    )

    profile_rows = []

    with h5py.File(DATA_PATH, "r") as h5:

        for profile_number, profile_id in enumerate(test_ids, start=1):

            reference = np.asarray(
                h5[profile_id]["data"][:, :, 0],
                dtype=np.float32
            )

            c0 = float(reference[0].mean())

            branch_values = np.full(
                (len(all_coordinates), 1),
                c0,
                dtype=np.float32
            )

            branch_tensor = torch.from_numpy(
                branch_values
            ).to(DEVICE)

            prediction_parts = []

            with torch.no_grad():

                for start in range(
                    0,
                    len(all_coordinates),
                    EVALUATION_CHUNK_SIZE
                ):
                    end = start + EVALUATION_CHUNK_SIZE

                    prediction_chunk = model(
                        branch_tensor[start:end],
                        coordinate_tensor[start:end]
                    )

                    prediction_parts.append(
                        prediction_chunk.cpu().numpy()
                    )

            prediction = np.concatenate(
                prediction_parts,
                axis=0
            ).reshape(len(t_grid), len(x_grid))

            error = prediction - reference

            squared_error = error ** 2

            reference_squared = reference ** 2

            profile_mse = float(
                np.mean(squared_error)
            )

            profile_relative_l2 = float(
                np.sqrt(
                    np.sum(squared_error)
                    / (np.sum(reference_squared) + 1e-12)
                )
            )

            profile_errors.append(profile_relative_l2)

            total_squared_error += float(
                np.sum(squared_error)
            )

            total_absolute_error += float(
                np.sum(np.abs(error))
            )

            total_reference_squared += float(
                np.sum(reference_squared)
            )

            temporal_squared_error += np.sum(
                squared_error,
                axis=1
            )

            temporal_reference_squared += np.sum(
                reference_squared,
                axis=1
            )

            profile_rows.append({
                "profile_id": profile_id,
                "initial_concentration": c0,
                "mse": profile_mse,
                "relative_l2": profile_relative_l2,
                "relative_l2_percent": profile_relative_l2 * 100.0,
            })

            if profile_number % 100 == 0:
                print(
                    f"Evaluated {profile_number}/{len(test_ids)} profiles"
                )

    profile_errors = np.asarray(
        profile_errors,
        dtype=np.float64
    )

    total_points = (
        len(test_ids) * len(t_grid) * len(x_grid)
    )

    global_mse = total_squared_error / total_points
    global_mae = total_absolute_error / total_points

    global_relative_l2 = np.sqrt(
        total_squared_error
        / (total_reference_squared + 1e-12)
    )

    temporal_relative_l2 = np.sqrt(
        temporal_squared_error
        / (temporal_reference_squared + 1e-12)
    )

    metrics = {
        "experiment": experiment,
        "test_profiles": len(test_ids),
        "global_mse": global_mse,
        "global_mae": global_mae,
        "global_relative_l2": global_relative_l2,
        "mean_profile_relative_l2": float(profile_errors.mean()),
        "std_profile_relative_l2": float(profile_errors.std()),
        "median_profile_relative_l2": float(np.median(profile_errors)),
        "best_profile_relative_l2": float(profile_errors.min()),
        "worst_profile_relative_l2": float(profile_errors.max()),
    }

    experiment_dir = OUTPUT_DIR / experiment

    with open(
        experiment_dir / "per_profile_results.csv",
        "w",
        newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(profile_rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(profile_rows)

    with open(
        experiment_dir / "temporal_error.csv",
        "w",
        newline=""
    ) as f:
        writer = csv.writer(f)

        writer.writerow([
            "time",
            "relative_l2",
            "relative_l2_percent",
        ])

        for time_value, error_value in zip(
            t_grid,
            temporal_relative_l2
        ):
            writer.writerow([
                float(time_value),
                float(error_value),
                float(error_value * 100.0),
            ])

    print("\nFull-grid results")
    print("------------------------------")

    for key, value in metrics.items():
        print(f"{key}: {value}")

    return metrics, profile_rows, temporal_relative_l2


# ============================================================
# PLOTTING
# ============================================================

def save_training_plot(results):
    plt.figure(figsize=(10, 6))

    for experiment, result in results.items():

        history = result["history"]

        epochs = [
            item["epoch"] for item in history
        ]

        validation = [
            item["validation_mse"] for item in history
        ]

        plt.plot(
            epochs,
            validation,
            label=experiment
        )

    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("Validation MSE")
    plt.title("Time-Aware DeepONet: Validation Comparison")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "validation_comparison.png",
        dpi=200
    )

    plt.close()


def save_test_comparison(metrics):
    names = [item["experiment"] for item in metrics]

    errors = [
        item["mean_profile_relative_l2"] * 100
        for item in metrics
    ]

    deviations = [
        item["std_profile_relative_l2"] * 100
        for item in metrics
    ]

    plt.figure(figsize=(10, 6))

    plt.bar(
        names,
        errors,
        yerr=deviations,
        capsize=6
    )

    plt.ylabel("Mean profile relative L2 error (%)")
    plt.title("Effect of Time-Aware Training")
    plt.xticks(rotation=12)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "full_grid_error_comparison.png",
        dpi=200
    )

    plt.close()


def save_temporal_comparison(temporal_results, t_grid):
    plt.figure(figsize=(10, 6))

    for experiment, temporal_error in temporal_results.items():

        plt.plot(
            t_grid,
            temporal_error * 100,
            label=experiment
        )

    plt.xlabel("Time")
    plt.ylabel("Relative L2 error (%)")
    plt.title("Temporal Error Comparison")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "temporal_error_comparison.png",
        dpi=200
    )

    plt.close()


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    verify_device()

    (
        profile_ids,
        x_grid,
        t_grid,
        initial_values,
    ) = inspect_dataset()

    (
        train_ids,
        validation_ids,
        test_ids,
    ) = create_split(profile_ids)

    train_id_to_index = {
        profile_id: index
        for index, profile_id in enumerate(profile_ids)
    }

    print("\nTraining initial-condition statistics")

    train_initial_values = np.asarray(
        [
            initial_values[train_id_to_index[profile_id]]
            for profile_id in train_ids
        ],
        dtype=np.float32
    )

    print(f"Mean: {train_initial_values.mean():.8f}")
    print(f"Std: {train_initial_values.std():.8f}")

    all_training_results = {}
    all_test_metrics = []
    all_temporal_results = {}

    for experiment in EXPERIMENTS:

        training_result = train_experiment(
            experiment,
            train_ids,
            validation_ids,
            x_grid,
            t_grid,
            initial_values,
            train_id_to_index,
        )

        metrics, profile_rows, temporal_error = evaluate_full_grid(
            experiment,
            training_result["model"],
            test_ids,
            x_grid,
            t_grid,
        )

        metrics["best_epoch"] = training_result["best_epoch"]
        metrics["best_validation_mse"] = (
            training_result["best_validation_mse"]
        )
        metrics["training_time_seconds"] = (
            training_result["training_time"]
        )

        all_training_results[experiment] = training_result
        all_test_metrics.append(metrics)
        all_temporal_results[experiment] = temporal_error

        del training_result["model"]

        if torch.xpu.is_available():
            torch.xpu.empty_cache()

    # Save combined metrics.
    summary_path = OUTPUT_DIR / "comparison_summary.csv"

    with open(summary_path, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(all_test_metrics[0].keys())
        )

        writer.writeheader()
        writer.writerows(all_test_metrics)

    save_training_plot(all_training_results)
    save_test_comparison(all_test_metrics)
    save_temporal_comparison(all_temporal_results, t_grid)

    print("\n" + "=" * 70)
    print("TIME-AWARE PDEBENCH DEEPONET EXPERIMENT COMPLETE")
    print("=" * 70)

    for metrics in all_test_metrics:

        print(f"\n{metrics['experiment']}")

        print(
            "Mean profile relative L2: "
            f"{metrics['mean_profile_relative_l2'] * 100:.4f}%"
        )

        print(
            "Std profile relative L2: "
            f"{metrics['std_profile_relative_l2'] * 100:.4f}%"
        )

        print(
            "Global relative L2: "
            f"{metrics['global_relative_l2'] * 100:.4f}%"
        )

        print(
            "Best validation MSE: "
            f"{metrics['best_validation_mse']:.8e}"
        )

    print(f"\nResults saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()