
import os
import time
import csv
import random

import h5py
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "data/pdebench/diff_sorp/1D_diff-sorp_NA_NA.h5"

OUTPUT_DIR = "results/pdebench_deeponet_hard_ic_xpu"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED = 42

TRAIN_RATIO = 0.80
VAL_RATIO = 0.10

EPOCHS = 100
LEARNING_RATE = 1e-3

PROFILE_BATCH_SIZE = 8
COORDINATES_PER_PROFILE = 512

VALIDATION_PROFILES = 64
VALIDATION_COORDINATES = 1024

HIDDEN_DIM = 128
LATENT_DIM = 128

DEVICE = torch.device("xpu")

# Fail rather than silently running on CPU.
if not torch.xpu.is_available():
    raise RuntimeError("Intel XPU is unavailable.")

torch.set_num_threads(4)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.xpu.manual_seed_all(SEED)

print("PyTorch:", torch.__version__)
print("Device:", torch.xpu.get_device_name(0))


# ============================================================
# DATASET INSPECTION
# ============================================================

print("\nInspecting PDEBench dataset...")

with h5py.File(DATA_PATH, "r") as h5:
    profile_ids = sorted(h5.keys())

    first_data = h5[profile_ids[0]]["data"]

    num_profiles = len(profile_ids)
    num_times = first_data.shape[0]
    num_space = first_data.shape[1]

    x_grid = np.asarray(
        h5[profile_ids[0]]["grid"]["x"],
        dtype=np.float32
    )

    t_grid = np.asarray(
        h5[profile_ids[0]]["grid"]["t"],
        dtype=np.float32
    )

    initial_values = np.empty(
        num_profiles,
        dtype=np.float32
    )

    for i, profile_id in enumerate(profile_ids):
        initial_profile = np.asarray(
            h5[profile_id]["data"][0, :, 0],
            dtype=np.float32
        )

        initial_values[i] = initial_profile.mean()


print("Profiles:", num_profiles)
print("Spatial points:", num_space)
print("Time points:", num_times)

print("Initial concentration mean:", initial_values.mean())
print("Initial concentration std:", initial_values.std())


# ============================================================
# TRAIN / VALIDATION / TEST SPLIT
# ============================================================

rng = np.random.default_rng(SEED)

indices = rng.permutation(num_profiles)

num_train = int(TRAIN_RATIO * num_profiles)
num_val = int(VAL_RATIO * num_profiles)

train_ids = indices[:num_train]
val_ids = indices[num_train:num_train + num_val]
test_ids = indices[num_train + num_val:]

print("\nDataset split")
print("------------------------------")
print("Training profiles:", len(train_ids))
print("Validation profiles:", len(val_ids))
print("Test profiles:", len(test_ids))


# Normalize branch input using training profiles only.
c0_mean = float(initial_values[train_ids].mean())
c0_std = float(initial_values[train_ids].std())

if c0_std < 1e-12:
    raise RuntimeError("Initial concentration standard deviation is too small.")

print("\nTraining initial-condition statistics")
print("Mean:", c0_mean)
print("Std:", c0_std)


# ============================================================
# DEEPONET MODEL WITH HARD INITIAL CONDITION
# ============================================================

class BranchNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(1, HIDDEN_DIM),
            nn.Tanh(),

            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.Tanh(),

            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.Tanh(),

            nn.Linear(HIDDEN_DIM, LATENT_DIM)
        )

    def forward(self, x):
        return self.network(x)


class TrunkNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(2, HIDDEN_DIM),
            nn.Tanh(),

            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.Tanh(),

            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.Tanh(),

            nn.Linear(HIDDEN_DIM, LATENT_DIM)
        )

    def forward(self, x):
        return self.network(x)


class HardICDeepONet(nn.Module):

    def __init__(self):
        super().__init__()

        self.branch = BranchNetwork()
        self.trunk = TrunkNetwork()

        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, c0_normalized, c0_raw, coordinates):

        # Branch output: [B, latent]
        branch_output = self.branch(c0_normalized)

        # Trunk output: [B, N, latent]
        trunk_output = self.trunk(coordinates)

        # DeepONet dot product: [B, N]
        correction = torch.sum(
            branch_output.unsqueeze(1) * trunk_output,
            dim=-1
        ) + self.bias

        # Normalized time is in [0, 1].
        tau = coordinates[:, :, 1]

        # Hard initial condition:
        # u(x, 0) = c0_raw exactly.
        prediction = c0_raw.unsqueeze(1) + tau * correction

        return prediction


model = HardICDeepONet().to(DEVICE)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

criterion = nn.MSELoss()

num_parameters = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("\nTrainable parameters:", num_parameters)


# ============================================================
# RANDOM COORDINATE SAMPLING
# ============================================================

def sample_coordinates(rng, count):

    time_indices = rng.integers(
        0,
        num_times,
        size=count
    )

    space_indices = rng.integers(
        0,
        num_space,
        size=count
    )

    x_values = x_grid[space_indices]

    # Normalize time to [0, 1].
    t_values = (
        t_grid[time_indices] / t_grid[-1]
    )

    coordinates = np.stack(
        [x_values, t_values],
        axis=-1
    )

    return time_indices, space_indices, coordinates.astype(np.float32)


# ============================================================
# LOAD A BATCH OF PROFILES
# ============================================================

def load_profile_batch(profile_indices, coordinates_per_profile, rng):

    batch_size = len(profile_indices)

    branch_inputs = np.empty(
        (batch_size, 1),
        dtype=np.float32
    )

    raw_initial_values = np.empty(
        batch_size,
        dtype=np.float32
    )

    coordinates_batch = np.empty(
        (batch_size, coordinates_per_profile, 2),
        dtype=np.float32
    )

    targets_batch = np.empty(
        (batch_size, coordinates_per_profile),
        dtype=np.float32
    )

    with h5py.File(DATA_PATH, "r") as h5:

        for batch_index, profile_index in enumerate(profile_indices):

            profile_id = profile_ids[int(profile_index)]

            # Read the complete profile into NumPy.
            # This avoids h5py's sorted-index restriction.
            profile_data = np.asarray(
                h5[profile_id]["data"][:, :, 0],
                dtype=np.float32
            )

            c0 = float(initial_values[int(profile_index)])

            raw_initial_values[batch_index] = c0

            branch_inputs[batch_index, 0] = (
                c0 - c0_mean
            ) / c0_std

            (
                time_indices,
                space_indices,
                coordinates
            ) = sample_coordinates(
                rng,
                coordinates_per_profile
            )

            # Paired random indexing happens in NumPy.
            sampled_values = profile_data[
                time_indices,
                space_indices
            ]

            coordinates_batch[batch_index] = coordinates
            targets_batch[batch_index] = sampled_values

    branch_tensor = torch.tensor(
        branch_inputs,
        dtype=torch.float32,
        device=DEVICE
    )

    c0_tensor = torch.tensor(
        raw_initial_values,
        dtype=torch.float32,
        device=DEVICE
    )

    coordinates_tensor = torch.tensor(
        coordinates_batch,
        dtype=torch.float32,
        device=DEVICE
    )

    targets_tensor = torch.tensor(
        targets_batch,
        dtype=torch.float32,
        device=DEVICE
    )

    return (
        branch_tensor,
        c0_tensor,
        coordinates_tensor,
        targets_tensor
    )


# ============================================================
# VALIDATION
# ============================================================

def evaluate_validation():

    model.eval()

    validation_rng = np.random.default_rng(SEED + 9000)

    selected_ids = validation_rng.choice(
        val_ids,
        size=min(VALIDATION_PROFILES, len(val_ids)),
        replace=False
    )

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

            (
                branch,
                c0,
                coordinates,
                targets
            ) = load_profile_batch(
                batch_ids,
                VALIDATION_COORDINATES,
                validation_rng
            )

            predictions = model(
                branch,
                c0,
                coordinates
            )

            squared_error = (
                (predictions - targets) ** 2
            ).sum().item()

            total_squared_error += squared_error
            total_points += targets.numel()

    model.train()

    return total_squared_error / total_points


# ============================================================
# TRAINING
# ============================================================

print("\nStarting hard-IC DeepONet training...")

training_history = []
validation_history = []

best_validation_loss = float("inf")
best_epoch = 0

start_time = time.time()

for epoch in range(1, EPOCHS + 1):

    model.train()

    epoch_rng = np.random.default_rng(
        SEED + epoch
    )

    shuffled_ids = epoch_rng.choice(
        train_ids,
        size=min(512, len(train_ids)),
        replace=False
    )

    epoch_loss = 0.0
    batch_count = 0

    for start in range(
        0,
        len(shuffled_ids),
        PROFILE_BATCH_SIZE
    ):

        batch_ids = shuffled_ids[
            start:start + PROFILE_BATCH_SIZE
        ]

        (
            branch,
            c0,
            coordinates,
            targets
        ) = load_profile_batch(
            batch_ids,
            COORDINATES_PER_PROFILE,
            epoch_rng
        )

        optimizer.zero_grad(set_to_none=True)

        predictions = model(
            branch,
            c0,
            coordinates
        )

        loss = criterion(
            predictions,
            targets
        )

        loss.backward()

        optimizer.step()

        epoch_loss += loss.item()
        batch_count += 1

    mean_training_loss = epoch_loss / batch_count

    validation_loss = evaluate_validation()

    training_history.append(mean_training_loss)
    validation_history.append(validation_loss)

    if validation_loss < best_validation_loss:

        best_validation_loss = validation_loss
        best_epoch = epoch

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "validation_loss": validation_loss,
                "c0_mean": c0_mean,
                "c0_std": c0_std,
                "x_grid": x_grid,
                "t_grid": t_grid,
                "seed": SEED,
                "hidden_dim": HIDDEN_DIM,
                "latent_dim": LATENT_DIM
            },
            os.path.join(
                OUTPUT_DIR,
                "best_model.pt"
            )
        )

    print(
        f"Epoch {epoch:03d}/{EPOCHS} | "
        f"Train MSE: {mean_training_loss:.7e} | "
        f"Validation MSE: {validation_loss:.7e}"
    )


training_time = time.time() - start_time


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

history_path = os.path.join(
    OUTPUT_DIR,
    "training_history.csv"
)

with open(history_path, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "epoch",
        "training_mse",
        "validation_mse"
    ])

    for epoch in range(EPOCHS):

        writer.writerow([
            epoch + 1,
            training_history[epoch],
            validation_history[epoch]
        ])


# ============================================================
# PLOT TRAINING HISTORY
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    range(1, EPOCHS + 1),
    training_history,
    label="Training MSE"
)

plt.plot(
    range(1, EPOCHS + 1),
    validation_history,
    label="Validation MSE"
)

plt.yscale("log")

plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.title("PDEBench Hard-IC DeepONet Training")

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "training_history.png"
    ),
    dpi=200
)

plt.close()


# ============================================================
# VERIFY HARD INITIAL CONDITION
# ============================================================

model.eval()

verification_c0 = torch.tensor(
    [[0.05], [0.10], [0.15]],
    dtype=torch.float32,
    device=DEVICE
)

verification_normalized = (
    verification_c0 - c0_mean
) / c0_std

verification_coordinates = torch.zeros(
    (3, 5, 2),
    dtype=torch.float32,
    device=DEVICE
)

with torch.no_grad():

    verification_prediction = model(
        verification_normalized,
        verification_c0[:, 0],
        verification_coordinates
    )

    hard_ic_error = torch.max(
        torch.abs(
            verification_prediction -
            verification_c0
        )
    ).item()

print("\nHard initial-condition verification")
print("-----------------------------------")
print("Maximum absolute error at t=0:", hard_ic_error)


# ============================================================
# SAVE SUMMARY
# ============================================================

summary = {
    "profiles": num_profiles,
    "training_profiles": len(train_ids),
    "validation_profiles": len(val_ids),
    "test_profiles": len(test_ids),
    "spatial_points": num_space,
    "time_points": num_times,
    "epochs": EPOCHS,
    "best_epoch": best_epoch,
    "best_validation_mse": best_validation_loss,
    "final_training_mse": training_history[-1],
    "final_validation_mse": validation_history[-1],
    "training_time_seconds": training_time,
    "trainable_parameters": num_parameters,
    "hard_ic_max_absolute_error": hard_ic_error,
    "device": torch.xpu.get_device_name(0)
}

summary_path = os.path.join(
    OUTPUT_DIR,
    "summary.csv"
)

with open(summary_path, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow(["metric", "value"])

    for key, value in summary.items():
        writer.writerow([key, value])


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 65)
print("PDEBENCH HARD-IC DEEPONET TRAINING COMPLETE")
print("=" * 65)

print("Best epoch:", best_epoch)
print("Best validation MSE:", best_validation_loss)
print("Final training MSE:", training_history[-1])
print("Final validation MSE:", validation_history[-1])
print("Training time:", training_time, "seconds")
print("Trainable parameters:", num_parameters)
print("Hard IC maximum error:", hard_ic_error)

print("\nResults saved to:", OUTPUT_DIR)
