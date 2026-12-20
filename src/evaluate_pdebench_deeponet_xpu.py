
import os
import csv
import time
import h5py
import numpy as np
import torch
import torch.nn as nn

# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "data/pdebench/diff_sorp/1D_diff-sorp_NA_NA.h5"

CHECKPOINT_PATH = (
    "results/pdebench_deeponet_xpu/best_model.pt"
)

OUTPUT_DIR = "results/pdebench_deeponet_fullgrid_xpu"

SEED = 42
NUM_PROFILES = 10000

DEVICE = torch.device("xpu")

os.makedirs(OUTPUT_DIR, exist_ok=True)

if not torch.xpu.is_available():
    raise RuntimeError("Intel XPU is unavailable. Aborting.")

torch.manual_seed(SEED)
np.random.seed(SEED)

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
            dim=-1,
            keepdim=True
        )

        return prediction + self.bias


# ============================================================
# LOAD CHECKPOINT
# ============================================================

print("\nLoading checkpoint...")

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=False
)

latent_dim = checkpoint.get("latent_dim", 128)

model = DeepONet(latent_dim=latent_dim)

model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(DEVICE)
model.eval()

initial_mean = float(checkpoint["initial_mean"])
initial_std = float(checkpoint["initial_std"])

print("Checkpoint loaded.")
print("Initial concentration mean:", initial_mean)
print("Initial concentration std:", initial_std)


# ============================================================
# REPRODUCE ORIGINAL TRAIN / VALIDATION / TEST SPLIT
# ============================================================

rng = np.random.default_rng(SEED)

indices = rng.permutation(NUM_PROFILES)

train_ids = indices[:8000]
val_ids = indices[8000:9000]
test_ids = indices[9000:]

print("\nDataset split")
print("------------------------------")
print("Training profiles:", len(train_ids))
print("Validation profiles:", len(val_ids))
print("Test profiles:", len(test_ids))


# ============================================================
# FULL-GRID EVALUATION
# ============================================================

results = []

total_squared_error = 0.0
total_squared_reference = 0.0
total_points = 0

start_time = time.time()

with h5py.File(DATA_PATH, "r") as h5:

    first_group = h5["0000"]

    x = np.asarray(
        first_group["grid"]["x"][:],
        dtype=np.float32
    )

    t = np.asarray(
        first_group["grid"]["t"][:],
        dtype=np.float32
    )

    # Same coordinate normalization as training.
    t_normalized = t / t[-1]

    X, T = np.meshgrid(x, t_normalized)

    coordinates = np.column_stack([
        X.reshape(-1),
        T.reshape(-1)
    ]).astype(np.float32)

    coordinates_tensor = torch.from_numpy(
        coordinates
    ).to(DEVICE)

    print("\nFull-grid dimensions")
    print("------------------------------")
    print("Spatial points:", len(x))
    print("Time points:", len(t))
    print("Points per profile:", len(coordinates))

    for count, profile_id in enumerate(test_ids, start=1):

        group_name = f"{profile_id:04d}"

        reference = np.asarray(
            h5[group_name]["data"][:, :, 0],
            dtype=np.float32
        )

        # Initial concentration is spatially constant.
        c0 = float(reference[0].mean())

        normalized_c0 = (
            c0 - initial_mean
        ) / initial_std

        branch_input = torch.full(
            (len(coordinates), 1),
            normalized_c0,
            dtype=torch.float32,
            device=DEVICE
        )

        reference_tensor = torch.from_numpy(
            reference.reshape(-1, 1)
        ).to(DEVICE)

        with torch.no_grad():

            prediction = model(
                branch_input,
                coordinates_tensor
            )

        prediction = prediction.reshape(
            len(t), len(x)
        )

        reference_tensor = reference_tensor.reshape(
            len(t), len(x)
        )

        squared_error = torch.sum(
            (prediction - reference_tensor) ** 2
        ).item()

        squared_reference = torch.sum(
            reference_tensor ** 2
        ).item()

        mse = squared_error / (len(t) * len(x))

        relative_l2 = (
            np.sqrt(squared_error)
            / (np.sqrt(squared_reference) + 1e-12)
        )

        total_squared_error += squared_error
        total_squared_reference += squared_reference
        total_points += len(t) * len(x)

        results.append({
            "profile_id": group_name,
            "initial_concentration": c0,
            "mse": mse,
            "relative_l2": relative_l2
        })

        if count % 100 == 0:
            print(
                f"Evaluated {count}/{len(test_ids)} profiles"
            )

elapsed_time = time.time() - start_time


# ============================================================
# AGGREGATE METRICS
# ============================================================

relative_errors = np.array([
    item["relative_l2"] for item in results
])

mse_values = np.array([
    item["mse"] for item in results
])

global_mse = total_squared_error / total_points

global_relative_l2 = (
    np.sqrt(total_squared_error)
    / (np.sqrt(total_squared_reference) + 1e-12)
)

summary = {
    "test_profiles": len(test_ids),
    "spatial_points": len(x),
    "time_points": len(t),
    "points_per_profile": len(x) * len(t),
    "global_mse": global_mse,
    "global_relative_l2": global_relative_l2,
    "mean_profile_mse": np.mean(mse_values),
    "mean_profile_relative_l2": np.mean(relative_errors),
    "median_profile_relative_l2": np.median(relative_errors),
    "std_profile_relative_l2": np.std(relative_errors),
    "p90_profile_relative_l2": np.percentile(relative_errors, 90),
    "worst_profile_relative_l2": np.max(relative_errors),
    "best_profile_relative_l2": np.min(relative_errors),
    "evaluation_time_seconds": elapsed_time
}


# ============================================================
# SAVE PER-PROFILE RESULTS
# ============================================================

profile_csv = os.path.join(
    OUTPUT_DIR,
    "per_profile_fullgrid_results.csv"
)

with open(profile_csv, "w", newline="") as f:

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
    writer.writerows(results)


# ============================================================
# SAVE SUMMARY
# ============================================================

summary_csv = os.path.join(
    OUTPUT_DIR,
    "fullgrid_summary.csv"
)

with open(summary_csv, "w", newline="") as f:

    writer = csv.writer(f)
    writer.writerow(["metric", "value"])

    for key, value in summary.items():
        writer.writerow([key, value])


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 65)
print("PDEBENCH DEEPONET FULL-GRID EVALUATION")
print("=" * 65)

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nResults saved to:", OUTPUT_DIR)
print("Evaluation completed successfully.")
