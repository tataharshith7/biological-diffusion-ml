
from pathlib import Path
import json
import random
import time

import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "data/pdebench/diff_sorp/1D_diff-sorp_NA_NA.h5"
)

OUTPUT_DIR = (
    ROOT / "results/pdebench_sampling_intensity_sweep_xpu"
)

DEVICE = torch.device("xpu")

SEEDS = [21, 42, 123, 456, 789]

# Fraction of coordinates explicitly drawn from the early region.
INTENSITIES = [0.00, 0.25, 0.50, 0.70, 0.85]

EARLY_TIME_FRACTION = 0.20

EPOCHS = 100
LEARNING_RATE = 1e-3

PROFILES_PER_EPOCH = 512
PROFILE_BATCH_SIZE = 8
POINTS_PER_PROFILE = 512

VALIDATION_PROFILES = 64
VALIDATION_POINTS_PER_PROFILE = 1024

HIDDEN_DIM = 128
LATENT_DIM = 128

SPLIT_SEED = 42

TRAIN_FRACTION = 0.80
VALIDATION_FRACTION = 0.10

# Evaluate every test profile.
TEST_PROFILE_LIMIT = None


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    torch.xpu.manual_seed_all(seed)


# ============================================================
# 3. DATASET PREPARATION
# ============================================================

def prepare_dataset():

    if not torch.xpu.is_available():
        raise RuntimeError(
            "Intel XPU is unavailable. "
            "CPU fallback is intentionally disabled."
        )

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"PDEBench dataset not found: {DATA_FILE}"
        )

    print("Loading PDEBench metadata...")

    with h5py.File(DATA_FILE, "r") as f:

        profile_ids = sorted(
            key for key in f.keys()
            if key.isdigit()
        )

        if not profile_ids:
            raise RuntimeError(
                "No numerical profile groups found."
            )

        # IMPORTANT:
        # The grids are stored inside each profile group.
        first_profile = f[profile_ids[0]]

        if "grid" not in first_profile:
            raise KeyError(
                f"Profile {profile_ids[0]} has no grid group."
            )

        if "data" not in first_profile:
            raise KeyError(
                f"Profile {profile_ids[0]} has no data dataset."
            )

        x_grid = np.asarray(
            first_profile["grid"]["x"],
            dtype=np.float32,
        )

        t_grid = np.asarray(
            first_profile["grid"]["t"],
            dtype=np.float32,
        )

        first_data = first_profile["data"]

        if first_data.ndim != 3:
            raise ValueError(
                f"Unexpected data shape: {first_data.shape}"
            )

        n_time, n_space, n_channels = first_data.shape

        if n_channels != 1:
            raise ValueError(
                f"Expected one concentration channel, "
                f"found {n_channels}"
            )

        if len(x_grid) != n_space:
            raise ValueError(
                "Spatial grid size does not match data."
            )

        if len(t_grid) != n_time:
            raise ValueError(
                "Temporal grid size does not match data."
            )

        # Read initial concentrations.
        c0_values = np.asarray([
            f[pid]["data"][0, 0, 0]
            for pid in profile_ids
        ], dtype=np.float32)

    # --------------------------------------------------------
    # Fixed profile split
    # --------------------------------------------------------

    rng = np.random.default_rng(SPLIT_SEED)

    shuffled = np.asarray(profile_ids)
    rng.shuffle(shuffled)

    n_total = len(shuffled)

    n_train = int(n_total * TRAIN_FRACTION)
    n_val = int(n_total * VALIDATION_FRACTION)

    train_ids = shuffled[:n_train].tolist()

    val_ids_all = shuffled[
        n_train:n_train + n_val
    ].tolist()

    test_ids = shuffled[
        n_train + n_val:
    ].tolist()

    # Fixed validation subset.
    val_rng = np.random.default_rng(2026)

    val_ids = val_rng.choice(
        val_ids_all,
        size=min(VALIDATION_PROFILES, len(val_ids_all)),
        replace=False,
    ).tolist()

    if TEST_PROFILE_LIMIT is not None:
        test_ids = test_ids[:TEST_PROFILE_LIMIT]

    c0_mean = float(c0_values.mean())
    c0_std = float(c0_values.std())

    print(f"Total profiles: {n_total}")
    print(f"Training profiles: {len(train_ids)}")
    print(f"Validation profiles: {len(val_ids)}")
    print(f"Test profiles: {len(test_ids)}")

    print(f"Spatial points: {n_space}")
    print(f"Temporal points: {n_time}")

    print(f"Initial concentration mean: {c0_mean:.6f}")
    print(f"Initial concentration std: {c0_std:.6f}")

    print(
        f"Spatial domain: "
        f"[{x_grid.min():.4f}, {x_grid.max():.4f}]"
    )

    print(
        f"Temporal domain: "
        f"[{t_grid.min():.4f}, {t_grid.max():.4f}]"
    )

    return {
        "profile_ids": profile_ids,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
        "x_grid": x_grid,
        "t_grid": t_grid,
        "c0_mean": c0_mean,
        "c0_std": c0_std,
        "n_space": n_space,
        "n_time": n_time,
    }


# ============================================================
# 4. DEEPONET WITH HARD INITIAL CONDITION
# ============================================================

class DeepONetHardIC(nn.Module):

    def __init__(self, c0_mean, c0_std):

        super().__init__()

        self.register_buffer(
            "c0_mean",
            torch.tensor(c0_mean, dtype=torch.float32),
        )

        self.register_buffer(
            "c0_std",
            torch.tensor(
                max(c0_std, 1e-8),
                dtype=torch.float32,
            ),
        )

        self.branch = nn.Sequential(
            nn.Linear(1, HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(HIDDEN_DIM, LATENT_DIM),
        )

        self.trunk = nn.Sequential(
            nn.Linear(2, HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(HIDDEN_DIM, LATENT_DIM),
        )

        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, c0, x, t):

        c0_normalized = (
            (c0 - self.c0_mean) / self.c0_std
        )

        branch_features = self.branch(
            c0_normalized
        )

        coordinates = torch.cat(
            [x, t],
            dim=1,
        )

        trunk_features = self.trunk(
            coordinates
        )

        raw_output = (
            torch.sum(
                branch_features * trunk_features,
                dim=1,
                keepdim=True,
            ) / np.sqrt(LATENT_DIM)
            + self.bias
        )

        # Enforces u(x, 0; c0) = c0 exactly.
        return c0 + t * raw_output


# ============================================================
# 5. TEMPORAL SAMPLING
# ============================================================

def sample_time_indices(
    rng,
    n_points,
    n_time,
    intensity,
):
    """
    intensity = 0:
        Uniform sampling over the complete time domain.

    intensity > 0:
        A specified fraction is sampled from the early region.
        Remaining points are sampled from the late region.

    Early region: first 20% of the time domain.
    """

    if not 0.0 <= intensity <= 1.0:
        raise ValueError(
            f"Invalid sampling intensity: {intensity}"
        )

    # Uniform baseline.
    if intensity == 0.0:

        return rng.integers(
            0,
            n_time,
            size=n_points,
        )

    early_end = int(
        np.floor(
            EARLY_TIME_FRACTION * (n_time - 1)
        )
    )

    early_indices = np.arange(
        0,
        early_end + 1,
    )

    late_indices = np.arange(
        early_end + 1,
        n_time,
    )

    if len(late_indices) == 0:
        raise RuntimeError(
            "No late-time indices available."
        )

    n_early = int(
        round(n_points * intensity)
    )

    n_late = n_points - n_early

    early = rng.choice(
        early_indices,
        size=n_early,
        replace=True,
    )

    late = rng.choice(
        late_indices,
        size=n_late,
        replace=True,
    )

    indices = np.concatenate([
        early,
        late,
    ])

    rng.shuffle(indices)

    return indices


# ============================================================
# 6. PROFILE BATCH LOADING
# ============================================================

def load_profile_batch(
    h5_file,
    profile_ids,
    rng,
    n_space,
    n_time,
    t_grid,
    x_grid,
    intensity,
):
    all_c0 = []
    all_x = []
    all_t = []
    all_y = []

    for pid in profile_ids:

        pid = str(pid)

        trajectory = np.asarray(
            h5_file[pid]["data"][:, :, 0],
            dtype=np.float32,
        )

        c0 = float(trajectory[0, 0])

        time_indices = sample_time_indices(
            rng,
            POINTS_PER_PROFILE,
            n_time,
            intensity,
        )

        space_indices = rng.integers(
            0,
            n_space,
            size=POINTS_PER_PROFILE,
        )

        values = trajectory[
            time_indices,
            space_indices,
        ]

        x_values = x_grid[space_indices]
        t_values = t_grid[time_indices]

        all_c0.append(
            np.full(
                POINTS_PER_PROFILE,
                c0,
                dtype=np.float32,
            )
        )

        all_x.append(x_values)
        all_t.append(t_values)
        all_y.append(values)

    c0_array = np.concatenate(all_c0)
    x_array = np.concatenate(all_x)
    t_array = np.concatenate(all_t)
    y_array = np.concatenate(all_y)

    # Spatial normalisation to [-1, 1].
    x_min = float(x_grid.min())
    x_max = float(x_grid.max())

    x_array = (
        2.0 * (x_array - x_min) / (x_max - x_min)
    ) - 1.0

    # Temporal normalisation to [0, 1].
    t_min = float(t_grid.min())
    t_max = float(t_grid.max())

    t_array = (
        t_array - t_min
    ) / (
        t_max - t_min
    )

    arrays = [
        c0_array,
        x_array,
        t_array,
        y_array,
    ]

    tensors = [
        torch.from_numpy(a)
        .float()
        .reshape(-1, 1)
        .to(DEVICE)
        for a in arrays
    ]

    return tensors


# ============================================================
# 7. VALIDATION DATA
# ============================================================

def create_validation_samples(data):

    rng = np.random.default_rng(777)

    samples = []

    with h5py.File(DATA_FILE, "r") as f:

        for pid in data["val_ids"]:

            pid = str(pid)

            trajectory = np.asarray(
                f[pid]["data"][:, :, 0],
                dtype=np.float32,
            )

            c0 = float(trajectory[0, 0])

            flat_indices = rng.choice(
                data["n_space"] * data["n_time"],
                size=VALIDATION_POINTS_PER_PROFILE,
                replace=False,
            )

            ti = flat_indices // data["n_space"]
            xi = flat_indices % data["n_space"]

            y = trajectory[ti, xi]

            x_min = float(data["x_grid"].min())
            x_max = float(data["x_grid"].max())

            x = (
                2.0 * (data["x_grid"][xi] - x_min)
                / (x_max - x_min)
            ) - 1.0

            t_min = float(data["t_grid"].min())
            t_max = float(data["t_grid"].max())

            t = (
                data["t_grid"][ti] - t_min
            ) / (
                t_max - t_min
            )

            samples.append((
                np.full(
                    len(x),
                    c0,
                    dtype=np.float32,
                ),
                x.astype(np.float32),
                t.astype(np.float32),
                y.astype(np.float32),
            ))

    arrays = [
        np.concatenate([
            sample[i] for sample in samples
        ])
        for i in range(4)
    ]

    return [
        torch.from_numpy(a)
        .float()
        .reshape(-1, 1)
        .to(DEVICE)
        for a in arrays
    ]


def validation_loss(model, validation):

    model.eval()

    c0, x, t, y = validation

    with torch.no_grad():

        predictions = model(c0, x, t)

        loss = F.mse_loss(
            predictions,
            y,
        )

    return float(loss.item())


# ============================================================
# 8. TRAINING
# ============================================================

def train_one_run(
    data,
    intensity,
    seed,
    validation,
):

    set_seed(seed)

    model = DeepONetHardIC(
        data["c0_mean"],
        data["c0_std"],
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    rng = np.random.default_rng(seed + 1000)

    best_val = float("inf")
    best_epoch = 0
    best_state = None

    history = []

    start_time = time.time()

    with h5py.File(DATA_FILE, "r") as f:

        for epoch in range(1, EPOCHS + 1):

            model.train()

            epoch_losses = []

            selected_profiles = rng.choice(
                data["train_ids"],
                size=PROFILES_PER_EPOCH,
                replace=False,
            )

            for start in range(
                0,
                PROFILES_PER_EPOCH,
                PROFILE_BATCH_SIZE,
            ):

                batch_ids = selected_profiles[
                    start:start + PROFILE_BATCH_SIZE
                ]

                c0, x, t, y = load_profile_batch(
                    f,
                    batch_ids,
                    rng,
                    data["n_space"],
                    data["n_time"],
                    data["t_grid"],
                    data["x_grid"],
                    intensity,
                )

                predictions = model(
                    c0,
                    x,
                    t,
                )

                loss = F.mse_loss(
                    predictions,
                    y,
                )

                optimizer.zero_grad(
                    set_to_none=True
                )

                loss.backward()
                optimizer.step()

                epoch_losses.append(
                    float(loss.item())
                )

            train_loss = float(
                np.mean(epoch_losses)
            )

            val_loss = validation_loss(
                model,
                validation,
            )

            history.append({
                "epoch": epoch,
                "train_mse": train_loss,
                "validation_mse": val_loss,
            })

            if val_loss < best_val:

                best_val = val_loss
                best_epoch = epoch

                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

            if epoch == 1 or epoch % 10 == 0:

                print(
                    f"Epoch {epoch:03d}/{EPOCHS} | "
                    f"Train MSE: {train_loss:.7e} | "
                    f"Validation MSE: {val_loss:.7e} | "
                    f"Best epoch: {best_epoch}"
                )

    training_time = time.time() - start_time

    if best_state is None:
        raise RuntimeError(
            "Training did not produce a valid checkpoint."
        )

    model.load_state_dict(best_state)
    model.eval()

    train_info = {
        "best_epoch": best_epoch,
        "best_validation_mse": best_val,
        "training_time_seconds": training_time,
        "parameter_count": sum(
            p.numel() for p in model.parameters()
        ),
    }

    return model, history, train_info


# ============================================================
# 9. FULL-GRID TEST EVALUATION
# ============================================================

def evaluate_model(model, data):

    model.eval()

    x_grid = data["x_grid"]
    t_grid = data["t_grid"]

    X, T = np.meshgrid(
        x_grid,
        t_grid,
        indexing="xy",
    )

    x_min = float(x_grid.min())
    x_max = float(x_grid.max())

    t_min = float(t_grid.min())
    t_max = float(t_grid.max())

    x_flat = (
        2.0 * (X.reshape(-1) - x_min)
        / (x_max - x_min)
    ) - 1.0

    t_flat = (
        T.reshape(-1) - t_min
    ) / (
        t_max - t_min
    )

    x_tensor = torch.from_numpy(
        x_flat.astype(np.float32)
    ).reshape(-1, 1).to(DEVICE)

    t_tensor = torch.from_numpy(
        t_flat.astype(np.float32)
    ).reshape(-1, 1).to(DEVICE)

    profile_metrics = []

    with h5py.File(DATA_FILE, "r") as f:

        for i, pid in enumerate(data["test_ids"]):

            pid = str(pid)

            actual = np.asarray(
                f[pid]["data"][:, :, 0],
                dtype=np.float32,
            )

            c0 = float(actual[0, 0])

            c0_tensor = torch.full_like(
                x_tensor,
                c0,
            )

            with torch.no_grad():

                prediction = model(
                    c0_tensor,
                    x_tensor,
                    t_tensor,
                ).cpu().numpy().reshape(
                    len(t_grid),
                    len(x_grid),
                )

            error = prediction - actual

            relative_l2 = (
                np.linalg.norm(error)
                / (
                    np.linalg.norm(actual)
                    + 1e-12
                )
            )

            mse = float(
                np.mean(error ** 2)
            )

            profile_metrics.append({
                "profile_id": pid,
                "c0": c0,
                "relative_l2": float(relative_l2),
                "mse": mse,
            })

            if (i + 1) % 100 == 0:

                print(
                    f"Evaluated "
                    f"{i + 1}/{len(data['test_ids'])} profiles"
                )

    metrics = pd.DataFrame(
        profile_metrics
    )

    # Correct global relative L2:
    # aggregate squared error and squared target norms.
    global_relative_l2 = float(
        np.sqrt(
            np.sum(
                metrics["mse"].to_numpy()
            ) * len(t_grid) * len(x_grid)
        )
        / (
            np.sqrt(
                np.sum(
                    metrics["mse"].to_numpy() * 0
                )
            ) + 1e-12
        )
    )

    # Compute exact aggregate metric using profile norms.
    # Re-read test profiles to avoid storing all trajectories.
    sum_squared_error = 0.0
    sum_squared_target = 0.0

    with h5py.File(DATA_FILE, "r") as f:

        for pid in data["test_ids"]:

            actual = np.asarray(
                f[str(pid)]["data"][:, :, 0],
                dtype=np.float32,
            )

            c0 = float(actual[0, 0])

            c0_tensor = torch.full_like(
                x_tensor,
                c0,
            )

            with torch.no_grad():

                prediction = model(
                    c0_tensor,
                    x_tensor,
                    t_tensor,
                ).cpu().numpy().reshape(
                    len(t_grid),
                    len(x_grid),
                )

            sum_squared_error += float(
                np.sum((prediction - actual) ** 2)
            )

            sum_squared_target += float(
                np.sum(actual ** 2)
            )

    global_relative_l2 = float(
        np.sqrt(sum_squared_error)
        / (
            np.sqrt(sum_squared_target)
            + 1e-12
        )
    )

    summary = {
        "global_relative_l2": global_relative_l2,
        "mean_profile_relative_l2": float(
            metrics["relative_l2"].mean()
        ),
        "std_profile_relative_l2": float(
            metrics["relative_l2"].std(ddof=1)
        ),
        "median_profile_relative_l2": float(
            metrics["relative_l2"].median()
        ),
        "best_profile_relative_l2": float(
            metrics["relative_l2"].min()
        ),
        "worst_profile_relative_l2": float(
            metrics["relative_l2"].max()
        ),
        "global_mse": float(
            sum_squared_error
            / (
                len(data["test_ids"])
                * len(t_grid)
                * len(x_grid)
            )
        ),
    }

    return metrics, summary


# ============================================================
# 10. MAIN EXPERIMENT
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 72)
    print("PDEBENCH SAMPLING INTENSITY SWEEP")
    print("=" * 72)

    print("PyTorch:", torch.__version__)
    print("Device:", torch.xpu.get_device_name(0))

    data = prepare_dataset()

    validation = create_validation_samples(data)

    # Save exact split.
    with open(
        OUTPUT_DIR / "profile_split.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump({
            "train": data["train_ids"],
            "validation": data["val_ids"],
            "test": data["test_ids"],
        }, f, indent=2)

    config = {
        "intensities": INTENSITIES,
        "early_time_fraction": EARLY_TIME_FRACTION,
        "seeds": SEEDS,
        "epochs": EPOCHS,
        "profiles_per_epoch": PROFILES_PER_EPOCH,
        "profile_batch_size": PROFILE_BATCH_SIZE,
        "points_per_profile": POINTS_PER_PROFILE,
        "learning_rate": LEARNING_RATE,
        "hidden_dim": HIDDEN_DIM,
        "latent_dim": LATENT_DIM,
        "split_seed": SPLIT_SEED,
        "device": torch.xpu.get_device_name(0),
        "initial_condition": "hard",
    }

    with open(
        OUTPUT_DIR / "experiment_config.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(config, f, indent=2)

    all_summaries = []
    all_profiles = []
    all_histories = []

    total_runs = len(INTENSITIES) * len(SEEDS)
    run_number = 0

    for intensity in INTENSITIES:

        for seed in SEEDS:

            run_number += 1

            print("\n" + "=" * 72)

            print(
                f"RUN {run_number}/{total_runs} | "
                f"Intensity: {intensity:.0%} | "
                f"Seed: {seed}"
            )

            print("=" * 72)

            model, history, train_info = train_one_run(
                data,
                intensity,
                seed,
                validation,
            )

            metrics, test_summary = evaluate_model(
                model,
                data,
            )

            run_name = (
                f"intensity_{intensity:.2f}_seed_{seed}"
            )

            metrics.insert(
                0, "seed", seed
            )

            metrics.insert(
                0, "intensity", intensity
            )

            metrics.to_csv(
                OUTPUT_DIR / f"{run_name}_profiles.csv",
                index=False,
            )

            history_df = pd.DataFrame(history)

            history_df.insert(
                0, "seed", seed
            )

            history_df.insert(
                0, "intensity", intensity
            )

            history_df.to_csv(
                OUTPUT_DIR / f"{run_name}_history.csv",
                index=False,
            )

            # Save best checkpoint.
            checkpoint_path = (
                OUTPUT_DIR / f"{run_name}_best.pt"
            )

            torch.save(
                {
                    "model_state_dict": {
                        key: value.detach().cpu()
                        for key, value in model.state_dict().items()
                    },
                    "intensity": intensity,
                    "seed": seed,
                    "best_epoch": train_info["best_epoch"],
                    "best_validation_mse":
                        train_info["best_validation_mse"],
                },
                checkpoint_path,
            )

            result = {
                "intensity": intensity,
                "seed": seed,
                **train_info,
                **test_summary,
            }

            all_summaries.append(result)
            all_profiles.append(metrics)
            all_histories.append(history_df)

            print("\nTest results:")

            for key, value in test_summary.items():

                print(
                    f"{key}: {value:.8f}"
                )

            print(
                "Training time: "
                f"{train_info['training_time_seconds']:.2f}s"
            )

            del model

            torch.xpu.empty_cache()

            # Save progress after every run.
            pd.DataFrame(
                all_summaries
            ).to_csv(
                OUTPUT_DIR / "run_summary.csv",
                index=False,
            )

            pd.concat(
                all_profiles,
                ignore_index=True,
            ).to_csv(
                OUTPUT_DIR / "all_profile_results.csv",
                index=False,
            )

    # ========================================================
    # 11. AGGREGATE RESULTS
    # ========================================================

    summary_df = pd.DataFrame(
        all_summaries
    )

    aggregate = (
        summary_df.groupby("intensity")
        .agg(
            mean_relative_l2=(
                "mean_profile_relative_l2",
                "mean",
            ),
            std_across_seeds=(
                "mean_profile_relative_l2",
                "std",
            ),
            mean_global_relative_l2=(
                "global_relative_l2",
                "mean",
            ),
            std_global_relative_l2=(
                "global_relative_l2",
                "std",
            ),
            mean_validation_mse=(
                "best_validation_mse",
                "mean",
            ),
            mean_training_time=(
                "training_time_seconds",
                "mean",
            ),
        )
        .reset_index()
    )

    summary_df.to_csv(
        OUTPUT_DIR / "run_summary.csv",
        index=False,
    )

    aggregate.to_csv(
        OUTPUT_DIR / "aggregate_summary.csv",
        index=False,
    )

    pd.concat(
        all_profiles,
        ignore_index=True,
    ).to_csv(
        OUTPUT_DIR / "all_profile_results.csv",
        index=False,
    )

    pd.concat(
        all_histories,
        ignore_index=True,
    ).to_csv(
        OUTPUT_DIR / "all_training_histories.csv",
        index=False,
    )

    # ========================================================
    # 12. PLOTS
    # ========================================================

    # Mean error against intensity.
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.errorbar(
        aggregate["intensity"] * 100,
        aggregate["mean_relative_l2"] * 100,
        yerr=aggregate["std_across_seeds"] * 100,
        marker="o",
        capsize=5,
    )

    ax.set_xlabel(
        "Early-time sampling intensity (%)"
    )

    ax.set_ylabel(
        "Mean profile relative L2 error (%)"
    )

    ax.set_title(
        "DeepONet Performance vs Sampling Intensity"
    )

    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "intensity_vs_error.png",
        dpi=200,
    )

    plt.close(fig)

    # Individual seed performance.
    fig, ax = plt.subplots(figsize=(9, 5))

    for seed in SEEDS:

        subset = summary_df[
            summary_df["seed"] == seed
        ].sort_values("intensity")

        ax.plot(
            subset["intensity"] * 100,
            subset["mean_profile_relative_l2"] * 100,
            marker="o",
            label=f"Seed {seed}",
        )

    ax.set_xlabel(
        "Early-time sampling intensity (%)"
    )

    ax.set_ylabel(
        "Mean profile relative L2 error (%)"
    )

    ax.set_title(
        "Sampling Intensity Sensitivity Across Seeds"
    )

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "seed_sensitivity.png",
        dpi=200,
    )

    plt.close(fig)

    # ========================================================
    # 13. FINAL REPORT
    # ========================================================

    print("\n" + "=" * 72)
    print("FINAL SAMPLING INTENSITY SWEEP")
    print("=" * 72)

    print(
        aggregate.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print(
        f"\nResults saved to:\n{OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()
