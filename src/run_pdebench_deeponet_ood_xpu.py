# src/run_pdebench_temporal_sampling_xpu.py

import copy
import csv
import json
import random
import time
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn


# ============================================================
# Configuration
# ============================================================

DATA_PATH = Path("data/pdebench/diff_sorp/1D_diff-sorp_NA_NA.h5")
OUTPUT_DIR = Path("results/pdebench_temporal_sampling_xpu")

SEEDS = [21, 42, 123, 456, 789]

SPLIT_SEED = 42
TRAIN_FRACTION = 0.80
VAL_FRACTION = 0.10

EPOCHS = 100
LEARNING_RATE = 1e-3

LATENT_DIM = 128
HIDDEN_DIM = 128
HIDDEN_LAYERS = 3

PROFILES_PER_EPOCH = 512
PROFILE_BATCH_SIZE = 8
POINTS_PER_PROFILE = 512

VAL_PROFILES = 64
VAL_POINTS_PER_PROFILE = 1024

FULL_GRID_CHUNK_SIZE = 32768

EARLY_TIME_FRACTION = 0.20
EARLY_SAMPLE_FRACTION = 0.70

EARLY_WEIGHT_AMPLITUDE = 4.0
EARLY_WEIGHT_DECAY = 0.10

STRATEGIES = [
    "baseline",
    "early_time_sampling",
    "early_time_weighted_loss",
]

DEVICE = torch.device("xpu")

# The branch network receives the normalised initial concentration.
# The hard initial condition is imposed as:
#
#     u(x,t) = c0 + t_normalised * raw_network_output(c0,x,t)
#
# Therefore u(x,0) = c0 exactly.


# ============================================================
# Reproducibility and device checks
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.xpu.is_available():
        torch.xpu.manual_seed_all(seed)


def check_device():
    if not torch.xpu.is_available():
        raise RuntimeError(
            "Intel XPU is unavailable. This experiment is configured "
            "to run on the Intel GPU and will not fall back to CPU."
        )

    print(f"PyTorch: {torch.__version__}")
    print(f"Device: {torch.xpu.get_device_name(0)}")


# ============================================================
# Dataset inspection and profile split
# ============================================================

def get_profile_ids(h5):
    return sorted(
        key for key in h5.keys()
        if isinstance(h5[key], h5py.Group) and "data" in h5[key]
    )


def read_initial_concentration(h5, profile_ids):
    values = np.empty(len(profile_ids), dtype=np.float32)

    for i, profile_id in enumerate(profile_ids):
        # Initial concentration is spatially constant, but use the
        # spatial mean to avoid relying on a single grid point.
        initial = np.asarray(
            h5[profile_id]["data"][0, :, 0],
            dtype=np.float32,
        )
        values[i] = float(initial.mean())

    return values


def make_profile_split(profile_ids):
    rng = np.random.default_rng(SPLIT_SEED)
    shuffled = np.array(profile_ids, dtype=object)
    rng.shuffle(shuffled)

    n_total = len(shuffled)
    n_train = int(TRAIN_FRACTION * n_total)
    n_val = int(VAL_FRACTION * n_total)

    train_ids = shuffled[:n_train].tolist()
    val_ids = shuffled[n_train:n_train + n_val].tolist()
    test_ids = shuffled[n_train + n_val:].tolist()

    return train_ids, val_ids, test_ids


def read_grids(h5, first_profile):
    x = np.asarray(h5[first_profile]["grid"]["x"], dtype=np.float32)
    t = np.asarray(h5[first_profile]["grid"]["t"], dtype=np.float32)

    x_norm = (x - x.min()) / (x.max() - x.min())
    t_norm = (t - t.min()) / (t.max() - t.min())

    return x, t, x_norm, t_norm


# ============================================================
# DeepONet with hard initial-condition enforcement
# ============================================================

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, hidden_layers, output_dim):
        super().__init__()

        layers = []
        current_dim = input_dim

        for _ in range(hidden_layers):
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.Tanh())
            current_dim = hidden_dim

        layers.append(nn.Linear(current_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class HardICDeepONet(nn.Module):
    def __init__(
        self,
        hidden_dim=HIDDEN_DIM,
        hidden_layers=HIDDEN_LAYERS,
        latent_dim=LATENT_DIM,
    ):
        super().__init__()

        self.branch = MLP(
            input_dim=1,
            hidden_dim=hidden_dim,
            hidden_layers=hidden_layers,
            output_dim=latent_dim,
        )

        self.trunk = MLP(
            input_dim=2,
            hidden_dim=hidden_dim,
            hidden_layers=hidden_layers,
            output_dim=latent_dim,
        )

        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, c0_normalised, coordinates, c0_raw):
        branch_output = self.branch(c0_normalised)
        trunk_output = self.trunk(coordinates)

        raw_output = torch.sum(
            branch_output * trunk_output,
            dim=1,
            keepdim=True,
        ) + self.bias

        # Exact initial condition at t_normalised = 0.
        t_normalised = coordinates[:, 1:2]
        prediction = c0_raw + t_normalised * raw_output

        return prediction


# ============================================================
# Sampling strategies
# ============================================================

def sample_coordinate_indices(rng, n_points, n_time, n_space, strategy):
    """
    Returns paired time and space indices.

    baseline:
        Uniform time and space sampling.

    early_time_sampling:
        70% of points from the first 20% of the time interval;
        remaining 30% from the complete time interval.

    early_time_weighted_loss:
        Uniform sampling. Early-time emphasis is applied in the loss.
    """

    if strategy == "early_time_sampling":
        n_early = int(EARLY_SAMPLE_FRACTION * n_points)
        n_uniform = n_points - n_early

        early_limit = max(1, int(np.ceil(EARLY_TIME_FRACTION * n_time)))

        early_t = rng.integers(
            low=0,
            high=early_limit,
            size=n_early,
        )

        uniform_t = rng.integers(
            low=0,
            high=n_time,
            size=n_uniform,
        )

        t_idx = np.concatenate([early_t, uniform_t])
        rng.shuffle(t_idx)

    else:
        t_idx = rng.integers(0, n_time, size=n_points)

    x_idx = rng.integers(0, n_space, size=n_points)

    return t_idx, x_idx


def make_early_time_weights(t_normalised):
    """
    Smoothly emphasises early-time observations.

    Raw weight:
        w(t) = 1 + A * exp(-t / tau)

    We normalise the weights to mean 1 within the batch so that
    the overall loss scale remains comparable across strategies.
    """

    weights = (
        1.0
        + EARLY_WEIGHT_AMPLITUDE
        * torch.exp(-t_normalised / EARLY_WEIGHT_DECAY)
    )

    weights = weights / weights.mean().clamp_min(1e-8)
    return weights


# ============================================================
# Loading sampled observations
# ============================================================

def load_profile_points(
    h5,
    profile_ids,
    c0_lookup,
    t_norm_grid,
    x_norm_grid,
    rng,
    strategy,
    points_per_profile,
    fixed_indices=None,
):
    """
    Loads sampled observations for a group of profiles.

    Important:
    HDF5 fancy indexing requires sorted indices. To avoid the
    unsorted-index error, each trajectory is first loaded into
    a NumPy array, then indexed in memory.
    """

    all_c0_raw = []
    all_c0_normalised = []
    all_coordinates = []
    all_targets = []

    n_time = len(t_norm_grid)
    n_space = len(x_norm_grid)

    for profile_id in profile_ids:
        trajectory = np.asarray(
            h5[profile_id]["data"][:, :, 0],
            dtype=np.float32,
        )

        c0 = float(c0_lookup[profile_id])

        if fixed_indices is None:
            t_idx, x_idx = sample_coordinate_indices(
                rng=rng,
                n_points=points_per_profile,
                n_time=n_time,
                n_space=n_space,
                strategy=strategy,
            )
        else:
            t_idx, x_idx = fixed_indices[profile_id]

        targets = trajectory[t_idx, x_idx]

        coordinates = np.column_stack(
            [
                x_norm_grid[x_idx],
                t_norm_grid[t_idx],
            ]
        ).astype(np.float32)

        all_c0_raw.append(
            np.full((len(t_idx), 1), c0, dtype=np.float32)
        )

        all_coordinates.append(coordinates)
        all_targets.append(targets.reshape(-1, 1))

    c0_raw = np.concatenate(all_c0_raw, axis=0)
    coordinates = np.concatenate(all_coordinates, axis=0)
    targets = np.concatenate(all_targets, axis=0)

    return c0_raw, coordinates, targets


def to_device_batch(c0_raw, coordinates, targets, c0_mean, c0_std):
    c0_raw_t = torch.as_tensor(
        c0_raw,
        dtype=torch.float32,
        device=DEVICE,
    )

    coordinates_t = torch.as_tensor(
        coordinates,
        dtype=torch.float32,
        device=DEVICE,
    )

    targets_t = torch.as_tensor(
        targets,
        dtype=torch.float32,
        device=DEVICE,
    )

    c0_normalised_t = (c0_raw_t - c0_mean) / c0_std

    return c0_raw_t, c0_normalised_t, coordinates_t, targets_t


# ============================================================
# Fixed validation samples
# ============================================================

def make_fixed_validation_indices(
    val_ids,
    seed,
    n_time,
    n_space,
):
    rng = np.random.default_rng(seed)
    selected_ids = list(val_ids)

    if len(selected_ids) > VAL_PROFILES:
        selected_ids = rng.choice(
            selected_ids,
            size=VAL_PROFILES,
            replace=False,
        ).tolist()

    fixed = {}

    for profile_id in selected_ids:
        t_idx = rng.integers(
            0,
            n_time,
            size=VAL_POINTS_PER_PROFILE,
        )
        x_idx = rng.integers(
            0,
            n_space,
            size=VAL_POINTS_PER_PROFILE,
        )

        fixed[profile_id] = (t_idx, x_idx)

    return selected_ids, fixed


# ============================================================
# Validation
# ============================================================

@torch.no_grad()
def evaluate_validation(
    model,
    h5,
    val_ids,
    fixed_indices,
    c0_lookup,
    c0_mean,
    c0_std,
    t_norm_grid,
    x_norm_grid,
    seed,
):
    model.eval()

    selected_ids = list(fixed_indices.keys())
    total_squared_error = 0.0
    total_points = 0

    rng = np.random.default_rng(seed)

    for start in range(0, len(selected_ids), PROFILE_BATCH_SIZE):
        batch_ids = selected_ids[start:start + PROFILE_BATCH_SIZE]

        c0_raw, coordinates, targets = load_profile_points(
            h5=h5,
            profile_ids=batch_ids,
            c0_lookup=c0_lookup,
            t_norm_grid=t_norm_grid,
            x_norm_grid=x_norm_grid,
            rng=rng,
            strategy="baseline",
            points_per_profile=VAL_POINTS_PER_PROFILE,
            fixed_indices=fixed_indices,
        )

        c0_raw_t, c0_norm_t, coordinates_t, targets_t = to_device_batch(
            c0_raw,
            coordinates,
            targets,
            c0_mean,
            c0_std,
        )

        predictions = model(
            c0_norm_t,
            coordinates_t,
            c0_raw_t,
        )

        squared_error = torch.sum((predictions - targets_t) ** 2)

        total_squared_error += float(squared_error.item())
        total_points += targets_t.numel()

    model.train()
    return total_squared_error / total_points


# ============================================================
# Training one strategy and seed
# ============================================================

def train_one_run(
    strategy,
    seed,
    h5,
    train_ids,
    val_ids,
    c0_lookup,
    c0_mean,
    c0_std,
    t_norm_grid,
    x_norm_grid,
    run_output_dir,
):
    set_seed(seed)

    model = HardICDeepONet().to(DEVICE)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    validation_ids, validation_indices = make_fixed_validation_indices(
        val_ids=val_ids,
        seed=SPLIT_SEED + 9000,
        n_time=len(t_norm_grid),
        n_space=len(x_norm_grid),
    )

    history = []
    best_val_mse = float("inf")
    best_epoch = -1
    best_state = None

    rng = np.random.default_rng(seed + 1000)

    start_time = time.perf_counter()

    print()
    print("=" * 70)
    print(f"Strategy: {strategy} | Seed: {seed}")
    print("=" * 70)

    for epoch in range(1, EPOCHS + 1):
        model.train()

        epoch_profile_ids = rng.choice(
            train_ids,
            size=min(PROFILES_PER_EPOCH, len(train_ids)),
            replace=False,
        ).tolist()

        rng.shuffle(epoch_profile_ids)

        epoch_loss_sum = 0.0
        epoch_points = 0

        for start in range(
            0,
            len(epoch_profile_ids),
            PROFILE_BATCH_SIZE,
        ):
            batch_ids = epoch_profile_ids[
                start:start + PROFILE_BATCH_SIZE
            ]

            c0_raw, coordinates, targets = load_profile_points(
                h5=h5,
                profile_ids=batch_ids,
                c0_lookup=c0_lookup,
                t_norm_grid=t_norm_grid,
                x_norm_grid=x_norm_grid,
                rng=rng,
                strategy=strategy,
                points_per_profile=POINTS_PER_PROFILE,
            )

            c0_raw_t, c0_norm_t, coordinates_t, targets_t = to_device_batch(
                c0_raw,
                coordinates,
                targets,
                c0_mean,
                c0_std,
            )

            optimizer.zero_grad(set_to_none=True)

            predictions = model(
                c0_norm_t,
                coordinates_t,
                c0_raw_t,
            )

            squared_errors = (predictions - targets_t) ** 2

            if strategy == "early_time_weighted_loss":
                t_normalised = coordinates_t[:, 1:2]
                weights = make_early_time_weights(t_normalised)
                loss = torch.mean(weights * squared_errors)
            else:
                loss = torch.mean(squared_errors)

            loss.backward()
            optimizer.step()

            batch_points = targets_t.numel()
            epoch_loss_sum += float(loss.item()) * batch_points
            epoch_points += batch_points

        train_mse = epoch_loss_sum / max(epoch_points, 1)

        val_mse = evaluate_validation(
            model=model,
            h5=h5,
            val_ids=validation_ids,
            fixed_indices=validation_indices,
            c0_lookup=c0_lookup,
            c0_mean=c0_mean,
            c0_std=c0_std,
            t_norm_grid=t_norm_grid,
            x_norm_grid=x_norm_grid,
            seed=SPLIT_SEED + 9000,
        )

        history.append(
            {
                "strategy": strategy,
                "seed": seed,
                "epoch": epoch,
                "train_loss": train_mse,
                "validation_mse": val_mse,
            }
        )

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch

            # Store a CPU copy so the checkpoint is independent
            # of subsequent parameter updates on the XPU.
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch:3d}/{EPOCHS} | "
                f"Train MSE: {train_mse:.7e} | "
                f"Val MSE: {val_mse:.7e} | "
                f"Best epoch: {best_epoch}"
            )

    training_time = time.perf_counter() - start_time

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")

    model.load_state_dict(best_state)
    model.eval()

    run_output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = run_output_dir / f"best_{strategy}_seed_{seed}.pt"

    torch.save(
        {
            "strategy": strategy,
            "seed": seed,
            "best_epoch": best_epoch,
            "best_validation_mse": best_val_mse,
            "model_state_dict": best_state,
            "c0_mean": float(c0_mean),
            "c0_std": float(c0_std),
            "architecture": {
                "latent_dim": LATENT_DIM,
                "hidden_dim": HIDDEN_DIM,
                "hidden_layers": HIDDEN_LAYERS,
                "hard_initial_condition": True,
            },
        },
        checkpoint_path,
    )

    return {
        "model": model,
        "history": history,
        "strategy": strategy,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_validation_mse": best_val_mse,
        "training_time_seconds": training_time,
        "parameter_count": sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
    }


# ============================================================
# Full-grid evaluation
# ============================================================

@torch.no_grad()
def evaluate_full_grid(
    model,
    h5,
    test_ids,
    c0_lookup,
    c0_mean,
    c0_std,
    x_norm_grid,
    t_norm_grid,
    output_dir,
    strategy,
    seed,
):
    model.eval()

    n_space = len(x_norm_grid)
    n_time = len(t_norm_grid)

    x_mesh, t_mesh = np.meshgrid(
        x_norm_grid,
        t_norm_grid,
        indexing="xy",
    )

    coordinates_all = np.column_stack(
        [
            x_mesh.reshape(-1),
            t_mesh.reshape(-1),
        ]
    ).astype(np.float32)

    per_profile_rows = []

    global_squared_error = 0.0
    global_absolute_error = 0.0
    global_target_squared = 0.0
    global_points = 0

    # Aggregate squared error and target energy independently
    # at each time across every held-out profile and spatial point.
    temporal_squared_error = np.zeros(n_time, dtype=np.float64)
    temporal_target_squared = np.zeros(n_time, dtype=np.float64)

    representative = {}

    print()
    print(f"Full-grid evaluation: {strategy}, seed {seed}")

    for profile_number, profile_id in enumerate(test_ids, start=1):
        reference = np.asarray(
            h5[profile_id]["data"][:, :, 0],
            dtype=np.float32,
        )

        c0 = float(c0_lookup[profile_id])

        c0_raw = np.full(
            (len(coordinates_all), 1),
            c0,
            dtype=np.float32,
        )

        prediction_parts = []

        for start in range(
            0,
            len(coordinates_all),
            FULL_GRID_CHUNK_SIZE,
        ):
            end = min(
                start + FULL_GRID_CHUNK_SIZE,
                len(coordinates_all),
            )

            coords_chunk = torch.as_tensor(
                coordinates_all[start:end],
                dtype=torch.float32,
                device=DEVICE,
            )

            c0_chunk = torch.as_tensor(
                c0_raw[start:end],
                dtype=torch.float32,
                device=DEVICE,
            )

            c0_norm_chunk = (c0_chunk - c0_mean) / c0_std

            prediction_chunk = model(
                c0_norm_chunk,
                coords_chunk,
                c0_chunk,
            )

            prediction_parts.append(
                prediction_chunk.squeeze(1).cpu().numpy()
            )

        prediction = np.concatenate(prediction_parts).reshape(
            n_time,
            n_space,
        )

        error = prediction - reference

        squared_error = error ** 2
        absolute_error = np.abs(error)

        profile_mse = float(np.mean(squared_error))
        profile_mae = float(np.mean(absolute_error))

        profile_relative_l2 = float(
            np.linalg.norm(error)
            / max(np.linalg.norm(reference), 1e-12)
        )

        per_profile_rows.append(
            {
                "strategy": strategy,
                "seed": seed,
                "profile_id": profile_id,
                "mse": profile_mse,
                "mae": profile_mae,
                "relative_l2": profile_relative_l2,
                "relative_l2_percent": 100.0 * profile_relative_l2,
            }
        )

        global_squared_error += float(np.sum(squared_error))
        global_absolute_error += float(np.sum(absolute_error))
        global_target_squared += float(np.sum(reference ** 2))
        global_points += reference.size

        temporal_squared_error += np.sum(
            squared_error,
            axis=1,
        )

        temporal_target_squared += np.sum(
            reference ** 2,
            axis=1,
        )

        if profile_number % 100 == 0:
            print(
                f"Evaluated {profile_number}/{len(test_ids)} profiles"
            )

        representative[profile_id] = {
            "reference": reference,
            "prediction": prediction,
            "relative_l2": profile_relative_l2,
        }

    profile_errors = np.array(
        [row["relative_l2"] for row in per_profile_rows],
        dtype=np.float64,
    )

    global_mse = global_squared_error / global_points
    global_mae = global_absolute_error / global_points
    global_relative_l2 = np.sqrt(
        global_squared_error / max(global_target_squared, 1e-12)
    )

    temporal_relative_l2 = np.sqrt(
        temporal_squared_error
        / np.maximum(temporal_target_squared, 1e-12)
    )

    best_index = int(np.argmin(profile_errors))
    worst_index = int(np.argmax(profile_errors))
    median_index = int(np.argsort(profile_errors)[len(profile_errors) // 2])

    best_id = per_profile_rows[best_index]["profile_id"]
    worst_id = per_profile_rows[worst_index]["profile_id"]
    median_id = per_profile_rows[median_index]["profile_id"]

    summary = {
        "strategy": strategy,
        "seed": seed,
        "test_profiles": len(test_ids),
        "global_mse": float(global_mse),
        "global_mae": float(global_mae),
        "global_relative_l2": float(global_relative_l2),
        "mean_profile_relative_l2": float(np.mean(profile_errors)),
        "std_profile_relative_l2": float(np.std(profile_errors)),
        "median_profile_relative_l2": float(np.median(profile_errors)),
        "best_profile_relative_l2": float(np.min(profile_errors)),
        "worst_profile_relative_l2": float(np.max(profile_errors)),
        "best_profile_id": best_id,
        "median_profile_id": median_id,
        "worst_profile_id": worst_id,
    }

    # Save per-profile metrics.
    profile_csv = output_dir / f"profiles_{strategy}_seed_{seed}.csv"

    with profile_csv.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(per_profile_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(per_profile_rows)

    # Save temporal error curve.
    temporal_csv = output_dir / f"temporal_error_{strategy}_seed_{seed}.csv"

    with temporal_csv.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["time_normalised", "relative_l2"])
        for t_value, error_value in zip(
            t_norm_grid,
            temporal_relative_l2,
        ):
            writer.writerow([float(t_value), float(error_value)])

    # Save representative full-grid predictions.
    for label, profile_id in [
        ("best", best_id),
        ("median", median_id),
        ("worst", worst_id),
    ]:
        np.savez_compressed(
            output_dir / f"{label}_{strategy}_seed_{seed}.npz",
            profile_id=profile_id,
            x=x_norm_grid,
            t=t_norm_grid,
            reference=representative[profile_id]["reference"],
            prediction=representative[profile_id]["prediction"],
        )

    print()
    print("-" * 68)
    print(f"FULL-GRID RESULTS: {strategy} | seed {seed}")
    print("-" * 68)
    print(f"Test profiles:              {len(test_ids)}")
    print(f"Global MSE:                  {global_mse:.8e}")
    print(f"Global MAE:                  {global_mae:.8e}")
    print(f"Global relative L2:          {global_relative_l2:.6%}")
    print(
        "Mean profile relative L2:   "
        f"{np.mean(profile_errors):.6%}"
    )
    print(
        "Std profile relative L2:    "
        f"{np.std(profile_errors):.6%}"
    )
    print(
        "Median profile relative L2: "
        f"{np.median(profile_errors):.6%}"
    )
    print(f"Best profile:                {best_id}")
    print(f"Worst profile:               {worst_id}")
    print("-" * 68)

    return summary, per_profile_rows, temporal_relative_l2


# ============================================================
# Plotting
# ============================================================

def save_training_plot(all_histories, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for strategy in STRATEGIES:
        matching = [
            row
            for row in all_histories
            if row["strategy"] == strategy
        ]

        if not matching:
            continue

        epochs = np.array(
            [row["epoch"] for row in matching],
            dtype=np.int32,
        )

        train_values = np.array(
            [row["train_loss"] for row in matching],
            dtype=np.float64,
        )

        val_values = np.array(
            [row["validation_mse"] for row in matching],
            dtype=np.float64,
        )

        axes[0].plot(
            epochs,
            train_values,
            label=strategy,
        )

        axes[1].plot(
            epochs,
            val_values,
            label=strategy,
        )

    axes[0].set_title("Training loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE")
    axes[0].set_yscale("log")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Fixed-sample validation MSE")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MSE")
    axes[1].set_yscale("log")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(
        output_dir / "training_validation_comparison.png",
        dpi=200,
    )
    plt.close(fig)


def save_temporal_comparison(temporal_results, t_grid, output_dir):
    fig, ax = plt.subplots(figsize=(10, 6))

    for strategy in STRATEGIES:
        curves = temporal_results[strategy]

        if not curves:
            continue

        values = np.stack(curves, axis=0)
        mean_curve = values.mean(axis=0)
        std_curve = values.std(axis=0)

        ax.plot(
            t_grid,
            100.0 * mean_curve,
            label=strategy,
        )

        ax.fill_between(
            t_grid,
            100.0 * np.maximum(mean_curve - std_curve, 0),
            100.0 * (mean_curve + std_curve),
            alpha=0.15,
        )

    ax.set_title("Full-grid temporal relative L2 error")
    ax.set_xlabel("Normalised time")
    ax.set_ylabel("Relative L2 error (%)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        output_dir / "temporal_error_comparison.png",
        dpi=200,
    )
    plt.close(fig)


def save_strategy_summary_plot(summary_rows, output_dir):
    fig, ax = plt.subplots(figsize=(9, 6))

    means = []
    stds = []

    for strategy in STRATEGIES:
        values = [
            row["mean_profile_relative_l2"] * 100.0
            for row in summary_rows
            if row["strategy"] == strategy
        ]

        means.append(float(np.mean(values)))
        stds.append(float(np.std(values)))

    ax.bar(
        STRATEGIES,
        means,
        yerr=stds,
        capsize=5,
    )

    ax.set_title("Effect of temporal sampling strategy")
    ax.set_ylabel("Mean profile relative L2 error (%)")
    ax.set_xlabel("Training strategy")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        output_dir / "strategy_comparison.png",
        dpi=200,
    )
    plt.close(fig)


# ============================================================
# CSV utilities
# ============================================================

def save_csv(path, rows):
    if not rows:
        return

    with path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# Main experiment
# ============================================================

def main():
    check_device()

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"PDEBench dataset not found: {DATA_PATH}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_histories = []
    all_run_summaries = []
    all_profile_rows = []

    temporal_results = {
        strategy: []
        for strategy in STRATEGIES
    }

    with h5py.File(DATA_PATH, "r") as h5:
        profile_ids = get_profile_ids(h5)

        if len(profile_ids) < 100:
            raise RuntimeError(
                f"Expected a large PDEBench dataset; found "
                f"only {len(profile_ids)} profiles."
            )

        print(f"Total profiles: {len(profile_ids)}")

        train_ids, val_ids, test_ids = make_profile_split(profile_ids)

        print(f"Training profiles:   {len(train_ids)}")
        print(f"Validation profiles: {len(val_ids)}")
        print(f"Test profiles:       {len(test_ids)}")

        x, t, x_norm_grid, t_norm_grid = read_grids(
            h5,
            profile_ids[0],
        )

        print(f"Spatial grid points: {len(x)}")
        print(f"Time grid points:    {len(t)}")
        print(f"Physical time range: {t.min()} to {t.max()}")

        initial_values = read_initial_concentration(
            h5,
            profile_ids,
        )

        c0_lookup = {
            profile_id: float(value)
            for profile_id, value in zip(
                profile_ids,
                initial_values,
            )
        }

        train_initial_values = np.array(
            [c0_lookup[profile_id] for profile_id in train_ids],
            dtype=np.float32,
        )

        c0_mean_value = float(train_initial_values.mean())
        c0_std_value = float(train_initial_values.std())

        if c0_std_value < 1e-8:
            raise RuntimeError(
                "Initial concentration standard deviation is too small."
            )

        c0_mean = torch.tensor(
            [[c0_mean_value]],
            dtype=torch.float32,
            device=DEVICE,
        )

        c0_std = torch.tensor(
            [[c0_std_value]],
            dtype=torch.float32,
            device=DEVICE,
        )

        print(f"Training c0 mean: {c0_mean_value:.8f}")
        print(f"Training c0 std:  {c0_std_value:.8f}")

        # Save experiment configuration and exact split IDs.
        config = {
            "dataset": str(DATA_PATH),
            "seeds": SEEDS,
            "strategies": STRATEGIES,
            "split_seed": SPLIT_SEED,
            "train_profiles": len(train_ids),
            "validation_profiles": len(val_ids),
            "test_profiles": len(test_ids),
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "profiles_per_epoch": PROFILES_PER_EPOCH,
            "profile_batch_size": PROFILE_BATCH_SIZE,
            "points_per_profile": POINTS_PER_PROFILE,
            "early_time_fraction": EARLY_TIME_FRACTION,
            "early_sample_fraction": EARLY_SAMPLE_FRACTION,
            "early_weight_amplitude": EARLY_WEIGHT_AMPLITUDE,
            "early_weight_decay": EARLY_WEIGHT_DECAY,
            "hard_initial_condition": "u = c0 + t_normalised * raw_output",
            "device": torch.xpu.get_device_name(0),
        }

        with (OUTPUT_DIR / "experiment_config.json").open("w") as file:
            json.dump(config, file, indent=4)

        with (OUTPUT_DIR / "profile_split.json").open("w") as file:
            json.dump(
                {
                    "train": train_ids,
                    "validation": val_ids,
                    "test": test_ids,
                },
                file,
                indent=2,
            )

        # Run all three strategies with identical profile splits.
        for strategy in STRATEGIES:
            for seed in SEEDS:
                run_output_dir = OUTPUT_DIR / strategy / f"seed_{seed}"

                training_result = train_one_run(
                    strategy=strategy,
                    seed=seed,
                    h5=h5,
                    train_ids=train_ids,
                    val_ids=val_ids,
                    c0_lookup=c0_lookup,
                    c0_mean=c0_mean,
                    c0_std=c0_std,
                    t_norm_grid=t_norm_grid,
                    x_norm_grid=x_norm_grid,
                    run_output_dir=run_output_dir,
                )

                all_histories.extend(training_result["history"])

                full_grid_start = time.perf_counter()

                test_summary, profile_rows, temporal_curve = evaluate_full_grid(
                    model=training_result["model"],
                    h5=h5,
                    test_ids=test_ids,
                    c0_lookup=c0_lookup,
                    c0_mean=c0_mean,
                    c0_std=c0_std,
                    x_norm_grid=x_norm_grid,
                    t_norm_grid=t_norm_grid,
                    output_dir=run_output_dir,
                    strategy=strategy,
                    seed=seed,
                )

                full_grid_time = (
                    time.perf_counter() - full_grid_start
                )

                run_summary = {
                    **test_summary,
                    "best_epoch": training_result["best_epoch"],
                    "best_validation_mse": training_result[
                        "best_validation_mse"
                    ],
                    "training_time_seconds": training_result[
                        "training_time_seconds"
                    ],
                    "full_grid_evaluation_seconds": full_grid_time,
                    "parameter_count": training_result["parameter_count"],
                }

                all_run_summaries.append(run_summary)
                all_profile_rows.extend(profile_rows)
                temporal_results[strategy].append(temporal_curve)

                print(
                    f"\nCompleted {strategy}, seed {seed}. "
                    f"Full-grid mean profile relative L2: "
                    f"{test_summary['mean_profile_relative_l2']:.6%}"
                )

                # Save incremental results in case a later run fails.
                save_csv(
                    OUTPUT_DIR / "run_summary.csv",
                    all_run_summaries,
                )

                save_csv(
                    OUTPUT_DIR / "training_history.csv",
                    all_histories,
                )

    # ========================================================
    # Aggregate results across seeds
    # ========================================================

    aggregate_rows = []

    for strategy in STRATEGIES:
        strategy_rows = [
            row
            for row in all_run_summaries
            if row["strategy"] == strategy
        ]

        for metric in [
            "global_mse",
            "global_mae",
            "global_relative_l2",
            "mean_profile_relative_l2",
            "std_profile_relative_l2",
            "median_profile_relative_l2",
            "training_time_seconds",
            "full_grid_evaluation_seconds",
        ]:
            values = np.array(
                [row[metric] for row in strategy_rows],
                dtype=np.float64,
            )

            aggregate_rows.append(
                {
                    "strategy": strategy,
                    "metric": metric,
                    "mean": float(values.mean()),
                    "std_across_seeds": float(values.std()),
                }
            )

    save_csv(
        OUTPUT_DIR / "aggregate_summary.csv",
        aggregate_rows,
    )

    save_csv(
        OUTPUT_DIR / "all_profile_results.csv",
        all_profile_rows,
    )

    save_training_plot(
        all_histories,
        OUTPUT_DIR,
    )

    save_temporal_comparison(
        temporal_results,
        t_norm_grid,
        OUTPUT_DIR,
    )

    save_strategy_summary_plot(
        all_run_summaries,
        OUTPUT_DIR,
    )

    print()
    print("=" * 76)
    print("FINAL PDEBENCH TEMPORAL SAMPLING EXPERIMENT")
    print("=" * 76)

    for strategy in STRATEGIES:
        rows = [
            row
            for row in all_run_summaries
            if row["strategy"] == strategy
        ]

        errors = np.array(
            [
                row["mean_profile_relative_l2"] * 100.0
                for row in rows
            ],
            dtype=np.float64,
        )

        print(
            f"{strategy:28s}: "
            f"{errors.mean():.4f}% ± {errors.std():.4f}%"
        )

    print()
    print(f"All results saved to: {OUTPUT_DIR.resolve()}")
    print("=" * 76)


if __name__ == "__main__":
    main()