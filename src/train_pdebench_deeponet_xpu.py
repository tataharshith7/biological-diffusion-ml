
import os
import csv
import time
import random

import h5py
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = (
    "data/pdebench/diff_sorp/"
    "1D_diff-sorp_NA_NA.h5"
)

OUTPUT_DIR = "results/pdebench_deeponet_xpu"

SEED = 42

TRAIN_RATIO = 0.80
VAL_RATIO = 0.10

EPOCHS = 100
LEARNING_RATE = 1e-3

LATENT_DIM = 128

PROFILES_PER_EPOCH = 512
PROFILES_PER_BATCH = 8
POINTS_PER_PROFILE = 512

VALIDATION_PROFILES = 64
VALIDATION_POINTS_PER_PROFILE = 1024

TEST_PROFILES = 200
TEST_POINTS_PER_PROFILE = 4096

DEVICE = torch.device("xpu")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# REPRODUCIBILITY AND DEVICE
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if not torch.xpu.is_available():
    raise RuntimeError(
        "Intel XPU is unavailable. "
        "This experiment requires Intel GPU acceleration."
    )

print("PyTorch:", torch.__version__)
print("Device:", torch.xpu.get_device_name(0))


# ============================================================
# DEEPONET ARCHITECTURE
# ============================================================

class DeepONet(nn.Module):

    def __init__(self, latent_dim=128):

        super().__init__()

        self.branch = nn.Sequential(
            nn.Linear(1, 128),
            nn.Tanh(),

            nn.Linear(128, 128),
            nn.Tanh(),

            nn.Linear(128, latent_dim)
        )

        self.trunk = nn.Sequential(
            nn.Linear(2, 128),
            nn.Tanh(),

            nn.Linear(128, 128),
            nn.Tanh(),

            nn.Linear(128, latent_dim)
        )

        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, initial_condition, coordinates):

        branch_output = self.branch(initial_condition)
        trunk_output = self.trunk(coordinates)

        prediction = torch.sum(
            branch_output * trunk_output,
            dim=1,
            keepdim=True
        )

        return prediction + self.bias


# ============================================================
# DATASET METADATA AND SPLIT
# ============================================================

def prepare_dataset():

    if not os.path.isfile(DATA_PATH):
        raise FileNotFoundError(DATA_PATH)

    with h5py.File(DATA_PATH, "r") as h5:

        group_ids = sorted(h5.keys())

        first = h5[group_ids[0]]

        x = np.asarray(
            first["grid/x"],
            dtype=np.float32
        )

        t = np.asarray(
            first["grid/t"],
            dtype=np.float32
        )

        initial_values = np.empty(
            len(group_ids),
            dtype=np.float32
        )

        for i, group_id in enumerate(group_ids):

            initial_values[i] = float(
                np.asarray(
                    h5[group_id]["data"][0, :, 0]
                ).mean()
            )

    rng = np.random.default_rng(SEED)

    indices = rng.permutation(len(group_ids))

    n_train = int(TRAIN_RATIO * len(indices))
    n_val = int(VAL_RATIO * len(indices))

    train_ids = indices[:n_train]
    val_ids = indices[n_train:n_train + n_val]
    test_ids = indices[n_train + n_val:]

    train_mean = initial_values[train_ids].mean()
    train_std = initial_values[train_ids].std()

    if train_std <= 0:
        raise ValueError("Initial-condition variance is zero.")

    print("\nDataset summary")
    print("-------------------------------")
    print("Total profiles:", len(group_ids))
    print("Training profiles:", len(train_ids))
    print("Validation profiles:", len(val_ids))
    print("Test profiles:", len(test_ids))
    print("Spatial points:", len(x))
    print("Time points:", len(t))
    print("Initial concentration mean:", train_mean)
    print("Initial concentration std:", train_std)

    return (
        group_ids,
        initial_values,
        x,
        t,
        train_ids,
        val_ids,
        test_ids,
        train_mean,
        train_std
    )


# ============================================================
# COORDINATE PREPARATION
# ============================================================

def sample_coordinates(
    rng,
    x,
    t,
    count
):

    x_indices = rng.integers(
        0, len(x), size=count
    )

    t_indices = rng.integers(
        0, len(t), size=count
    )

    coordinates = np.column_stack([
        x[x_indices],
        t[t_indices] / t[-1]
    ]).astype(np.float32)

    return coordinates, x_indices, t_indices


# ============================================================
# READ A BATCH OF SIMULATION PROFILES
# ============================================================

def load_profile_batch(
    h5,
    group_ids,
    initial_values,
    profile_indices,
    x,
    t,
    points_per_profile,
    rng,
    initial_mean,
    initial_std
):

    all_initial = []
    all_coordinates = []
    all_targets = []

    for profile_index in profile_indices:

        group_id = group_ids[profile_index]

        # Load one complete trajectory.
        data = np.asarray(
            h5[group_id]["data"][:, :, 0],
            dtype=np.float32
        )

        coordinates, xi, ti = sample_coordinates(
            rng,
            x,
            t,
            points_per_profile
        )

        targets = data[ti, xi]

        c0 = initial_values[profile_index]

        c0_normalized = (
            (c0 - initial_mean) / initial_std
        )

        all_initial.append(
            np.full(
                (points_per_profile, 1),
                c0_normalized,
                dtype=np.float32
            )
        )

        all_coordinates.append(coordinates)

        all_targets.append(
            targets.reshape(-1, 1)
        )

    initial_tensor = torch.from_numpy(
        np.concatenate(all_initial)
    ).to(DEVICE)

    coordinate_tensor = torch.from_numpy(
        np.concatenate(all_coordinates)
    ).to(DEVICE)

    target_tensor = torch.from_numpy(
        np.concatenate(all_targets)
    ).to(DEVICE)

    return (
        initial_tensor,
        coordinate_tensor,
        target_tensor
    )


# ============================================================
# VALIDATION / TEST EVALUATION
# ============================================================

def evaluate(
    model,
    h5,
    group_ids,
    initial_values,
    profile_indices,
    x,
    t,
    points_per_profile,
    initial_mean,
    initial_std,
    seed
):

    rng = np.random.default_rng(seed)

    profile_mse = []
    profile_relative_l2 = []

    model.eval()

    with torch.no_grad():

        for start in range(
            0,
            len(profile_indices),
            PROFILES_PER_BATCH
        ):

            batch_indices = profile_indices[
                start:start + PROFILES_PER_BATCH
            ]

            (
                initial_tensor,
                coordinate_tensor,
                target_tensor
            ) = load_profile_batch(
                h5,
                group_ids,
                initial_values,
                batch_indices,
                x,
                t,
                points_per_profile,
                rng,
                initial_mean,
                initial_std
            )

            predictions = model(
                initial_tensor,
                coordinate_tensor
            )

            batch_size = len(batch_indices)

            predictions = predictions.reshape(
                batch_size,
                points_per_profile
            )

            targets = target_tensor.reshape(
                batch_size,
                points_per_profile
            )

            squared_error = (
                predictions - targets
            ) ** 2

            mse = squared_error.mean(dim=1)

            relative_l2 = (
                torch.linalg.vector_norm(
                    predictions - targets,
                    dim=1
                )
                /
                (
                    torch.linalg.vector_norm(
                        targets,
                        dim=1
                    ) + 1e-12
                )
            )

            profile_mse.extend(
                mse.cpu().numpy().tolist()
            )

            profile_relative_l2.extend(
                relative_l2.cpu().numpy().tolist()
            )

    model.train()

    return (
        float(np.mean(profile_mse)),
        float(np.mean(profile_relative_l2)),
        float(np.std(profile_relative_l2))
    )


# ============================================================
# TRAINING
# ============================================================

def main():

    (
        group_ids,
        initial_values,
        x,
        t,
        train_ids,
        val_ids,
        test_ids,
        initial_mean,
        initial_std
    ) = prepare_dataset()

    model = DeepONet(
        latent_dim=LATENT_DIM
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    loss_function = nn.MSELoss()

    best_validation_loss = float("inf")

    history = []

    rng = np.random.default_rng(SEED + 1)

    start_time = time.time()

    with h5py.File(DATA_PATH, "r") as h5:

        for epoch in range(1, EPOCHS + 1):

            model.train()

            epoch_losses = []

            sampled_profiles = rng.choice(
                train_ids,
                size=min(
                    PROFILES_PER_EPOCH,
                    len(train_ids)
                ),
                replace=False
            )

            batches = [
                sampled_profiles[i:i + PROFILES_PER_BATCH]
                for i in range(
                    0,
                    len(sampled_profiles),
                    PROFILES_PER_BATCH
                )
            ]

            for batch_indices in batches:

                (
                    initial_tensor,
                    coordinate_tensor,
                    target_tensor
                ) = load_profile_batch(
                    h5,
                    group_ids,
                    initial_values,
                    batch_indices,
                    x,
                    t,
                    POINTS_PER_PROFILE,
                    rng,
                    initial_mean,
                    initial_std
                )

                optimizer.zero_grad(set_to_none=True)

                predictions = model(
                    initial_tensor,
                    coordinate_tensor
                )

                loss = loss_function(
                    predictions,
                    target_tensor
                )

                loss.backward()

                optimizer.step()

                epoch_losses.append(
                    loss.item()
                )

            train_loss = float(
                np.mean(epoch_losses)
            )

            validation_mse, validation_relative_l2, _ = (
                evaluate(
                    model,
                    h5,
                    group_ids,
                    initial_values,
                    val_ids,
                    x,
                    t,
                    VALIDATION_POINTS_PER_PROFILE,
                    initial_mean,
                    initial_std,
                    SEED + epoch
                )
            )

            history.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_mse": validation_mse,
                "validation_relative_l2": validation_relative_l2
            })

            if validation_mse < best_validation_loss:

                best_validation_loss = validation_mse

                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "initial_mean": initial_mean,
                        "initial_std": initial_std,
                        "x": x,
                        "t": t,
                        "latent_dim": LATENT_DIM,
                        "seed": SEED
                    },
                    os.path.join(
                        OUTPUT_DIR,
                        "best_model.pt"
                    )
                )

            print(
                f"Epoch {epoch:03d}/{EPOCHS} | "
                f"Train MSE: {train_loss:.7e} | "
                f"Val MSE: {validation_mse:.7e} | "
                f"Val Rel L2: "
                f"{validation_relative_l2 * 100:.4f}%"
            )

    training_time = time.time() - start_time

    # --------------------------------------------------------
    # SAVE TRAINING HISTORY
    # --------------------------------------------------------

    history_path = os.path.join(
        OUTPUT_DIR,
        "training_history.csv"
    )

    with open(
        history_path,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=history[0].keys()
        )

        writer.writeheader()
        writer.writerows(history)

    # --------------------------------------------------------
    # LOAD BEST MODEL
    # --------------------------------------------------------

    checkpoint = torch.load(
        os.path.join(
            OUTPUT_DIR,
            "best_model.pt"
        ),
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # --------------------------------------------------------
    # FINAL TEST EVALUATION
    # --------------------------------------------------------

    test_rng = np.random.default_rng(SEED + 10000)

    selected_test_ids = test_rng.choice(
        test_ids,
        size=min(TEST_PROFILES, len(test_ids)),
        replace=False
    )

    with h5py.File(DATA_PATH, "r") as h5:

        test_mse, test_relative_l2, test_std = evaluate(
            model,
            h5,
            group_ids,
            initial_values,
            selected_test_ids,
            x,
            t,
            TEST_POINTS_PER_PROFILE,
            initial_mean,
            initial_std,
            SEED + 20000
        )

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    summary = {
        "dataset_profiles": len(group_ids),
        "training_profiles": len(train_ids),
        "validation_profiles": len(val_ids),
        "test_profiles_evaluated": len(selected_test_ids),
        "test_mse": test_mse,
        "test_relative_l2": test_relative_l2,
        "test_relative_l2_std": test_std,
        "training_time_seconds": training_time,
        "trainable_parameters": parameter_count,
        "best_validation_mse": best_validation_loss
    }

    summary_path = os.path.join(
        OUTPUT_DIR,
        "summary.csv"
    )

    with open(
        summary_path,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=summary.keys()
        )

        writer.writeheader()
        writer.writerow(summary)

    # --------------------------------------------------------
    # TRAINING CURVE
    # --------------------------------------------------------

    epochs = [row["epoch"] for row in history]

    plt.figure(figsize=(9, 5))

    plt.plot(
        epochs,
        [row["train_loss"] for row in history],
        label="Training MSE"
    )

    plt.plot(
        epochs,
        [row["validation_mse"] for row in history],
        label="Validation MSE"
    )

    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title("PDEBench DeepONet Training")
    plt.yscale("log")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "training_history.png"
        ),
        dpi=200
    )

    plt.close()

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("PDEBENCH DEEPONET RESULTS")
    print("=" * 65)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nResults saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
