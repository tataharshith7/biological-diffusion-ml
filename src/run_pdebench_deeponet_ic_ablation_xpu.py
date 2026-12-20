
import os
import csv
import time
import h5py
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "data/pdebench/diff_sorp/1D_diff-sorp_NA_NA.h5"

OUTPUT_DIR = "results/pdebench_deeponet_ic_ablation_xpu"

SEEDS = [21, 42, 123, 456, 789]

IC_WEIGHTS = {
    "baseline": 0.0,
    "ic_weight_1": 1.0,
    "ic_weight_10": 10.0
}

EPOCHS = 100
PROFILE_BATCH_SIZE = 8
POINTS_PER_PROFILE = 512
IC_POINTS_PER_PROFILE = 256

PROFILES_PER_EPOCH = 512

VALIDATION_PROFILES = 64
VALIDATION_POINTS = 1024

LATENT_DIM = 128
HIDDEN_DIM = 128

LEARNING_RATE = 1e-3

DEVICE = torch.device("xpu")

os.makedirs(OUTPUT_DIR, exist_ok=True)

if not torch.xpu.is_available():
    raise RuntimeError("Intel XPU unavailable. Aborting.")

print("PyTorch:", torch.__version__)
print("Device:", torch.xpu.get_device_name(0))


# ============================================================
# MODEL
# Keep architecture consistent with existing DeepONet.
# ============================================================

class DeepONet(nn.Module):

    def __init__(self):
        super().__init__()

        self.branch = nn.Sequential(
            nn.Linear(1, HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(HIDDEN_DIM, LATENT_DIM)
        )

        self.trunk = nn.Sequential(
            nn.Linear(2, HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(HIDDEN_DIM, LATENT_DIM)
        )

        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, c0, coordinates):

        branch_output = self.branch(c0)
        trunk_output = self.trunk(coordinates)

        return (
            torch.sum(
                branch_output * trunk_output,
                dim=-1,
                keepdim=True
            ) + self.bias
        )


# ============================================================
# LOAD DATASET METADATA AND REPRODUCE SPLIT
# ============================================================

print("\nInspecting dataset...")

with h5py.File(DATA_PATH, "r") as h5:

    profile_ids = sorted(h5.keys())

    x = np.asarray(
        h5["0000"]["grid"]["x"][:],
        dtype=np.float32
    )

    t = np.asarray(
        h5["0000"]["grid"]["t"][:],
        dtype=np.float32
    )

    nx = len(x)
    nt = len(t)

    t_normalized = t / t[-1]

    initial_values = np.empty(
        len(profile_ids),
        dtype=np.float32
    )

    for i, group_name in enumerate(profile_ids):

        initial_values[i] = np.mean(
            h5[group_name]["data"][0, :, 0]
        )

print("Profiles:", len(profile_ids))
print("Spatial points:", nx)
print("Time points:", nt)


# Reproduce the original split.
split_rng = np.random.default_rng(42)

indices = split_rng.permutation(len(profile_ids))

train_ids = indices[:8000]
val_ids = indices[8000:9000]
test_ids = indices[9000:]

train_mean = float(initial_values[train_ids].mean())
train_std = float(initial_values[train_ids].std())

if train_std < 1e-12:
    raise RuntimeError("Invalid initial concentration standard deviation.")

print("\nDataset split")
print("Training:", len(train_ids))
print("Validation:", len(val_ids))
print("Test:", len(test_ids))
print("Training c0 mean:", train_mean)
print("Training c0 std:", train_std)


# ============================================================
# DATA SAMPLING
# ============================================================

def load_profile_samples(
    h5,
    selected_ids,
    rng,
    points_per_profile
):
    """
    Randomly samples space-time observations from each profile.
    """

    all_c0 = []
    all_coordinates = []
    all_targets = []

    for profile_index in selected_ids:

        group_name = profile_ids[int(profile_index)]

        trajectory = np.asarray(
            h5[group_name]["data"][:, :, 0],
            dtype=np.float32
        )

        flat_indices = rng.integers(
            0,
            nt * nx,
            size=points_per_profile
        )

        time_indices = flat_indices // nx
        space_indices = flat_indices % nx

        sampled_x = x[space_indices]
        sampled_t = t_normalized[time_indices]

        targets = trajectory[
            time_indices,
            space_indices
        ]

        c0 = initial_values[int(profile_index)]

        normalized_c0 = (
            c0 - train_mean
        ) / train_std

        all_c0.append(
            np.full(
                points_per_profile,
                normalized_c0,
                dtype=np.float32
            )
        )

        all_coordinates.append(
            np.column_stack([
                sampled_x,
                sampled_t
            ]).astype(np.float32)
        )

        all_targets.append(
            targets.reshape(-1, 1)
        )

    return (
        np.concatenate(all_c0).reshape(-1, 1),
        np.concatenate(all_coordinates),
        np.concatenate(all_targets)
    )


def load_initial_samples(
    selected_ids,
    rng
):
    """
    Generates initial-condition observations:
    u(x, 0) = c0.
    """

    all_c0 = []
    all_coordinates = []
    all_targets = []

    for profile_index in selected_ids:

        c0 = float(
            initial_values[int(profile_index)]
        )

        normalized_c0 = (
            c0 - train_mean
        ) / train_std

        sampled_x = rng.uniform(
            x[0],
            x[-1],
            size=IC_POINTS_PER_PROFILE
        ).astype(np.float32)

        all_c0.append(
            np.full(
                IC_POINTS_PER_PROFILE,
                normalized_c0,
                dtype=np.float32
            )
        )

        all_coordinates.append(
            np.column_stack([
                sampled_x,
                np.zeros(
                    IC_POINTS_PER_PROFILE,
                    dtype=np.float32
                )
            ]).astype(np.float32)
        )

        all_targets.append(
            np.full(
                (IC_POINTS_PER_PROFILE, 1),
                c0,
                dtype=np.float32
            )
        )

    return (
        np.concatenate(all_c0).reshape(-1, 1),
        np.concatenate(all_coordinates),
        np.concatenate(all_targets)
    )


def to_device(array):
    return torch.from_numpy(array).to(DEVICE)


# ============================================================
# VALIDATION
# Fixed validation observations for every epoch.
# ============================================================

def evaluate_validation(model, h5, rng):

    selected = rng.choice(
        val_ids,
        size=VALIDATION_PROFILES,
        replace=False
    )

    c0, coordinates, targets = load_profile_samples(
        h5,
        selected,
        rng,
        VALIDATION_POINTS
    )

    predictions = []

    model.eval()

    with torch.no_grad():

        for start in range(0, len(c0), 16384):

            end = start + 16384

            output = model(
                to_device(c0[start:end]),
                to_device(coordinates[start:end])
            )

            predictions.append(
                output.cpu().numpy()
            )

    predictions = np.concatenate(predictions)

    mse = float(
        np.mean((predictions - targets) ** 2)
    )

    model.train()

    return mse


# ============================================================
# FULL-GRID TEST EVALUATION
# ============================================================

def evaluate_full_grid(model, h5):

    profile_results = []

    global_squared_error = 0.0
    global_squared_reference = 0.0

    coordinates = np.column_stack([
        np.tile(x, nt),
        np.repeat(t_normalized, nx)
    ]).astype(np.float32)

    model.eval()

    with torch.no_grad():

        for count, profile_index in enumerate(
            test_ids,
            start=1
        ):

            group_name = profile_ids[int(profile_index)]

            reference = np.asarray(
                h5[group_name]["data"][:, :, 0],
                dtype=np.float32
            )

            c0 = float(
                initial_values[int(profile_index)]
            )

            normalized_c0 = (
                c0 - train_mean
            ) / train_std

            predictions = []

            for start in range(
                0,
                len(coordinates),
                16384
            ):

                coordinate_chunk = to_device(
                    coordinates[start:start + 16384]
                )

                current_size = len(coordinate_chunk)

                branch_input = torch.full(
                    (current_size, 1),
                    normalized_c0,
                    dtype=torch.float32,
                    device=DEVICE
                )

                output = model(
                    branch_input,
                    coordinate_chunk
                )

                predictions.append(
                    output.squeeze(-1).cpu().numpy()
                )

            prediction = np.concatenate(
                predictions
            ).reshape(nt, nx)

            error = prediction - reference

            squared_error = float(
                np.sum(error ** 2)
            )

            squared_reference = float(
                np.sum(reference ** 2)
            )

            relative_l2 = (
                np.sqrt(squared_error)
                / (np.sqrt(squared_reference) + 1e-12)
            )

            profile_results.append({
                "profile_id": group_name,
                "initial_concentration": c0,
                "mse": float(np.mean(error ** 2)),
                "relative_l2": float(relative_l2)
            })

            global_squared_error += squared_error
            global_squared_reference += squared_reference

            if count % 200 == 0:
                print(
                    f"Full-grid evaluation: "
                    f"{count}/{len(test_ids)}"
                )

    global_mse = (
        global_squared_error
        / (len(test_ids) * nt * nx)
    )

    global_relative_l2 = (
        np.sqrt(global_squared_error)
        / (np.sqrt(global_squared_reference) + 1e-12)
    )

    profile_errors = np.asarray([
        item["relative_l2"]
        for item in profile_results
    ])

    return {
        "global_mse": float(global_mse),
        "global_relative_l2": float(global_relative_l2),
        "mean_profile_relative_l2": float(
            profile_errors.mean()
        ),
        "std_profile_relative_l2": float(
            profile_errors.std()
        ),
        "median_profile_relative_l2": float(
            np.median(profile_errors)
        ),
        "p90_profile_relative_l2": float(
            np.percentile(profile_errors, 90)
        ),
        "profile_results": profile_results
    }


# ============================================================
# TRAIN ONE CONFIGURATION
# ============================================================

def train_configuration(
    seed,
    config_name,
    ic_weight
):

    print("\n" + "=" * 65)
    print(f"Seed: {seed} | Configuration: {config_name}")
    print("IC weight:", ic_weight)
    print("=" * 65)

    np.random.seed(seed)
    torch.manual_seed(seed)

    if hasattr(torch, "xpu"):
        torch.xpu.manual_seed_all(seed)

    rng = np.random.default_rng(seed)

    model = DeepONet().to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_validation_mse = float("inf")
    best_epoch = 0

    history = []

    checkpoint_dir = os.path.join(
        OUTPUT_DIR,
        config_name,
        f"seed_{seed}"
    )

    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint_path = os.path.join(
        checkpoint_dir,
        "best_model.pt"
    )

    start_time = time.time()

    with h5py.File(DATA_PATH, "r") as h5:

        # Fixed validation profiles and coordinates.
        validation_rng = np.random.default_rng(900000 + seed)

        validation_ids = validation_rng.choice(
            val_ids,
            size=VALIDATION_PROFILES,
            replace=False
        )

        val_c0, val_coordinates, val_targets = load_profile_samples(
            h5,
            validation_ids,
            validation_rng,
            VALIDATION_POINTS
        )

        val_c0_t = to_device(val_c0)
        val_coordinates_t = to_device(val_coordinates)
        val_targets_t = to_device(val_targets)

        for epoch in range(1, EPOCHS + 1):

            model.train()

            epoch_data_loss = 0.0
            epoch_ic_loss = 0.0

            selected_profiles = rng.choice(
                train_ids,
                size=PROFILES_PER_EPOCH,
                replace=False
            )

            batches = [
                selected_profiles[i:i + PROFILE_BATCH_SIZE]
                for i in range(
                    0,
                    PROFILES_PER_EPOCH,
                    PROFILE_BATCH_SIZE
                )
            ]

            for batch_ids in batches:

                # --------------------------------------------
                # Supervised space-time observations
                # --------------------------------------------

                c0, coordinates, targets = load_profile_samples(
                    h5,
                    batch_ids,
                    rng,
                    POINTS_PER_PROFILE
                )

                c0_t = to_device(c0)
                coordinates_t = to_device(coordinates)
                targets_t = to_device(targets)

                prediction = model(
                    c0_t,
                    coordinates_t
                )

                data_loss = torch.mean(
                    (prediction - targets_t) ** 2
                )

                # --------------------------------------------
                # Initial-condition observations
                # --------------------------------------------

                if ic_weight > 0:

                    ic_c0, ic_coordinates, ic_targets = (
                        load_initial_samples(
                            batch_ids,
                            rng
                        )
                    )

                    ic_prediction = model(
                        to_device(ic_c0),
                        to_device(ic_coordinates)
                    )

                    ic_loss = torch.mean(
                        (ic_prediction - to_device(ic_targets)) ** 2
                    )

                else:

                    ic_loss = torch.zeros(
                        (),
                        dtype=torch.float32,
                        device=DEVICE
                    )

                # --------------------------------------------
                # Combined objective
                # --------------------------------------------

                total_loss = (
                    data_loss
                    + ic_weight * ic_loss
                )

                optimizer.zero_grad(set_to_none=True)

                total_loss.backward()

                optimizer.step()

                epoch_data_loss += data_loss.item()
                epoch_ic_loss += ic_loss.item()

            number_of_batches = len(batches)

            epoch_data_loss /= number_of_batches
            epoch_ic_loss /= number_of_batches

            # -----------------------------------------------
            # Fixed validation set
            # -----------------------------------------------

            model.eval()

            with torch.no_grad():

                validation_predictions = []

                for start in range(
                    0,
                    len(val_c0),
                    16384
                ):

                    end = start + 16384

                    output = model(
                        val_c0_t[start:end],
                        val_coordinates_t[start:end]
                    )

                    validation_predictions.append(
                        output
                    )

                validation_predictions = torch.cat(
                    validation_predictions,
                    dim=0
                )

                validation_mse = torch.mean(
                    (
                        validation_predictions
                        - val_targets_t
                    ) ** 2
                ).item()

            history.append({
                "epoch": epoch,
                "training_data_mse": epoch_data_loss,
                "training_ic_mse": epoch_ic_loss,
                "validation_mse": validation_mse
            })

            # Select checkpoint using data-only validation MSE.
            if validation_mse < best_validation_mse:

                best_validation_mse = validation_mse
                best_epoch = epoch

                torch.save({
                    "model_state_dict": model.state_dict(),
                    "latent_dim": LATENT_DIM,
                    "initial_mean": train_mean,
                    "initial_std": train_std,
                    "seed": seed,
                    "ic_weight": ic_weight,
                    "config_name": config_name,
                    "best_epoch": best_epoch
                }, checkpoint_path)

            if epoch == 1 or epoch % 10 == 0:

                print(
                    f"Epoch {epoch:03d}/{EPOCHS} | "
                    f"Data: {epoch_data_loss:.7e} | "
                    f"IC: {epoch_ic_loss:.7e} | "
                    f"Val: {validation_mse:.7e}"
                )

    training_time = time.time() - start_time

    # Save training history.
    with open(
        os.path.join(checkpoint_dir, "history.csv"),
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "training_data_mse",
                "training_ic_mse",
                "validation_mse"
            ]
        )

        writer.writeheader()
        writer.writerows(history)

    # Plot training history.
    epochs = [item["epoch"] for item in history]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5)
    )

    axes[0].plot(
        epochs,
        [item["training_data_mse"] for item in history],
        label="Training data MSE"
    )

    axes[0].plot(
        epochs,
        [item["validation_mse"] for item in history],
        label="Validation MSE"
    )

    axes[0].set_yscale("log")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE")
    axes[0].set_title("Data reconstruction")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        epochs,
        [item["training_ic_mse"] for item in history],
        label="Initial-condition MSE"
    )

    axes[1].set_yscale("log")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MSE")
    axes[1].set_title("Initial-condition constraint")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle(
        f"{config_name} | seed {seed}"
    )

    fig.tight_layout()

    fig.savefig(
        os.path.join(
            checkpoint_dir,
            "training_history.png"
        ),
        dpi=160
    )

    plt.close(fig)

    # Load best validation checkpoint.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    print("\nBest epoch:", best_epoch)
    print("Best validation MSE:", best_validation_mse)
    print("Training time:", training_time)

    # Full-grid evaluation.
    with h5py.File(DATA_PATH, "r") as h5:

        print("\nStarting full-grid test evaluation...")

        metrics = evaluate_full_grid(
            model,
            h5
        )

    # Save per-profile results.
    with open(
        os.path.join(
            checkpoint_dir,
            "per_profile_results.csv"
        ),
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "profile_id",
                "initial_concentration",
                "mse",
                "relative_l2"
            ]
        )

        writer.writeheader()
        writer.writerows(metrics["profile_results"])

    result = {
        "seed": seed,
        "configuration": config_name,
        "ic_weight": ic_weight,
        "best_epoch": best_epoch,
        "best_validation_mse": best_validation_mse,
        "training_time_seconds": training_time,
        "global_mse": metrics["global_mse"],
        "global_relative_l2": metrics["global_relative_l2"],
        "mean_profile_relative_l2": metrics[
            "mean_profile_relative_l2"
        ],
        "std_profile_relative_l2": metrics[
            "std_profile_relative_l2"
        ],
        "median_profile_relative_l2": metrics[
            "median_profile_relative_l2"
        ],
        "p90_profile_relative_l2": metrics[
            "p90_profile_relative_l2"
        ]
    }

    print("\nFull-grid results")

    for key, value in result.items():
        print(f"{key}: {value}")

    return result


# ============================================================
# RUN ALL CONFIGURATIONS
# ============================================================

all_results = []

for config_name, ic_weight in IC_WEIGHTS.items():

    for seed in SEEDS:

        result = train_configuration(
            seed,
            config_name,
            ic_weight
        )

        all_results.append(result)

        # Save intermediate results after every run.
        with open(
            os.path.join(OUTPUT_DIR, "individual_results.csv"),
            "w",
            newline=""
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=list(all_results[0].keys())
            )

            writer.writeheader()
            writer.writerows(all_results)


# ============================================================
# AGGREGATE RESULTS
# ============================================================

summary = []

for config_name in IC_WEIGHTS:

    rows = [
        item for item in all_results
        if item["configuration"] == config_name
    ]

    metrics = [
        "global_mse",
        "global_relative_l2",
        "mean_profile_relative_l2",
        "std_profile_relative_l2",
        "median_profile_relative_l2",
        "p90_profile_relative_l2",
        "best_validation_mse",
        "training_time_seconds"
    ]

    entry = {
        "configuration": config_name,
        "ic_weight": IC_WEIGHTS[config_name],
        "number_of_seeds": len(rows)
    }

    for metric in metrics:

        values = np.asarray([
            row[metric] for row in rows
        ])

        entry[f"{metric}_mean"] = float(values.mean())
        entry[f"{metric}_std"] = float(values.std())

    summary.append(entry)


with open(
    os.path.join(OUTPUT_DIR, "summary.csv"),
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(summary[0].keys())
    )

    writer.writeheader()
    writer.writerows(summary)


# ============================================================
# COMPARISON PLOT
# ============================================================

labels = [
    item["configuration"]
    for item in summary
]

relative_errors = [
    item["mean_profile_relative_l2_mean"] * 100
    for item in summary
]

relative_errors_std = [
    item["mean_profile_relative_l2_std"] * 100
    for item in summary
]

plt.figure(figsize=(9, 5))

plt.bar(
    labels,
    relative_errors,
    yerr=relative_errors_std,
    capsize=5
)

plt.ylabel("Mean profile relative L2 error (%)")
plt.title("Effect of Initial-Condition Loss Weight")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "ic_ablation_comparison.png"
    ),
    dpi=180
)

plt.close()

print("\n" + "=" * 65)
print("INITIAL-CONDITION ABLATION COMPLETED")
print("=" * 65)

for item in summary:

    print(
        f"{item['configuration']}: "
        f"{item['mean_profile_relative_l2_mean'] * 100:.4f}% "
        f"+/- "
        f"{item['mean_profile_relative_l2_std'] * 100:.4f}%"
    )

print("\nResults saved to:", OUTPUT_DIR)
