
import os
import csv
import time

import h5py
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "data/pdebench/diff_sorp/1D_diff-sorp_NA_NA.h5"

CHECKPOINT_PATH = (
    "results/pdebench_deeponet_hard_ic_xpu/best_model.pt"
)

OUTPUT_DIR = (
    "results/pdebench_deeponet_hard_ic_test_xpu"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED = 42
HIDDEN_DIM = 128
LATENT_DIM = 128

PROFILE_BATCH_SIZE = 1
COORDINATE_CHUNK_SIZE = 8192

DEVICE = torch.device("xpu")

if not torch.xpu.is_available():
    raise RuntimeError("Intel XPU is unavailable.")

torch.set_num_threads(4)

print("PyTorch:", torch.__version__)
print("Device:", torch.xpu.get_device_name(0))


# ============================================================
# MODEL DEFINITION
# Must match the training architecture exactly.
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

        branch_output = self.branch(c0_normalized)
        trunk_output = self.trunk(coordinates)

        correction = torch.sum(
            branch_output.unsqueeze(1) * trunk_output,
            dim=-1
        ) + self.bias

        tau = coordinates[:, :, 1]

        return c0_raw.unsqueeze(1) + tau * correction


# ============================================================
# LOAD CHECKPOINT
# ============================================================

print("\nLoading best checkpoint...")

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=False
)

model = HardICDeepONet()

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(DEVICE)
model.eval()

c0_mean = float(checkpoint["c0_mean"])
c0_std = float(checkpoint["c0_std"])

print("Checkpoint epoch:", checkpoint["epoch"])
print("Best validation MSE:", checkpoint["validation_loss"])
print("Initial-condition mean:", c0_mean)
print("Initial-condition std:", c0_std)


# ============================================================
# RECREATE ORIGINAL DATASET SPLIT
# ============================================================

print("\nReconstructing test split...")

with h5py.File(DATA_PATH, "r") as h5:

    profile_ids = sorted(h5.keys())

    first_id = profile_ids[0]

    x_grid = np.asarray(
        h5[first_id]["grid"]["x"],
        dtype=np.float32
    )

    t_grid = np.asarray(
        h5[first_id]["grid"]["t"],
        dtype=np.float32
    )

    num_profiles = len(profile_ids)

    indices = np.random.default_rng(SEED).permutation(
        num_profiles
    )

    num_train = int(0.80 * num_profiles)
    num_val = int(0.10 * num_profiles)

    test_indices = indices[
        num_train + num_val:
    ]

    test_profile_ids = [
        profile_ids[int(i)]
        for i in test_indices
    ]

print("Test profiles:", len(test_profile_ids))
print("Spatial points:", len(x_grid))
print("Time points:", len(t_grid))


# ============================================================
# PREPARE FULL SPACE-TIME GRID
# ============================================================

normalized_time = t_grid / t_grid[-1]

time_mesh, space_mesh = np.meshgrid(
    normalized_time,
    x_grid,
    indexing="ij"
)

all_coordinates = np.stack(
    [
        space_mesh.reshape(-1),
        time_mesh.reshape(-1)
    ],
    axis=-1
).astype(np.float32)

num_grid_points = len(all_coordinates)

print("Full-grid points per profile:", num_grid_points)


# ============================================================
# FULL-GRID EVALUATION
# ============================================================

print("\nStarting full-grid test evaluation...")

results = []

temporal_squared_error = np.zeros(
    len(t_grid),
    dtype=np.float64
)

temporal_target_squared = np.zeros(
    len(t_grid),
    dtype=np.float64
)

total_squared_error = 0.0
total_absolute_error = 0.0
total_target_squared = 0.0
total_points = 0

start_time = time.time()

with h5py.File(DATA_PATH, "r") as h5:

    for profile_number, profile_id in enumerate(
        test_profile_ids,
        start=1
    ):

        target = np.asarray(
            h5[profile_id]["data"][:, :, 0],
            dtype=np.float32
        )

        c0 = float(target[0].mean())

        normalized_c0 = (
            c0 - c0_mean
        ) / c0_std

        branch_input = torch.tensor(
            [[normalized_c0]],
            dtype=torch.float32,
            device=DEVICE
        )

        raw_c0 = torch.tensor(
            [c0],
            dtype=torch.float32,
            device=DEVICE
        )

        predictions = np.empty(
            num_grid_points,
            dtype=np.float32
        )

        with torch.no_grad():

            for start in range(
                0,
                num_grid_points,
                COORDINATE_CHUNK_SIZE
            ):

                end = min(
                    start + COORDINATE_CHUNK_SIZE,
                    num_grid_points
                )

                coordinate_chunk = torch.tensor(
                    all_coordinates[start:end],
                    dtype=torch.float32,
                    device=DEVICE
                ).unsqueeze(0)

                prediction_chunk = model(
                    branch_input,
                    raw_c0,
                    coordinate_chunk
                )

                predictions[start:end] = (
                    prediction_chunk
                    .squeeze(0)
                    .cpu()
                    .numpy()
                )

        predictions = predictions.reshape(
            len(t_grid),
            len(x_grid)
        )

        difference = predictions - target

        squared_error = difference ** 2

        profile_mse = float(
            np.mean(squared_error)
        )

        profile_mae = float(
            np.mean(np.abs(difference))
        )

        target_norm = np.linalg.norm(target)

        profile_relative_l2 = float(
            np.linalg.norm(difference) /
            max(target_norm, 1e-12)
        )

        results.append({
            "profile_id": profile_id,
            "initial_concentration": c0,
            "mse": profile_mse,
            "mae": profile_mae,
            "relative_l2": profile_relative_l2
        })

        temporal_squared_error += np.sum(
            squared_error,
            axis=1
        )

        temporal_target_squared += np.sum(
            target ** 2,
            axis=1
        )

        total_squared_error += float(
            np.sum(squared_error)
        )

        total_absolute_error += float(
            np.sum(np.abs(difference))
        )

        total_target_squared += float(
            np.sum(target ** 2)
        )

        total_points += target.size

        if profile_number % 100 == 0:

            print(
                f"Evaluated {profile_number}/"
                f"{len(test_profile_ids)} profiles"
            )


evaluation_time = time.time() - start_time


# ============================================================
# AGGREGATE METRICS
# ============================================================

mse = total_squared_error / total_points

mae = total_absolute_error / total_points

relative_l2 = (
    np.sqrt(total_squared_error) /
    max(np.sqrt(total_target_squared), 1e-12)
)

profile_errors = np.asarray(
    [r["relative_l2"] for r in results]
)

profile_mses = np.asarray(
    [r["mse"] for r in results]
)

profile_maes = np.asarray(
    [r["mae"] for r in results]
)

temporal_mse = (
    temporal_squared_error /
    (len(test_profile_ids) * len(x_grid))
)

temporal_relative_l2 = (
    np.sqrt(temporal_squared_error) /
    np.maximum(
        np.sqrt(temporal_target_squared),
        1e-12
    )
)


# ============================================================
# SAVE PER-PROFILE RESULTS
# ============================================================

per_profile_path = os.path.join(
    OUTPUT_DIR,
    "per_profile_fullgrid_results.csv"
)

with open(per_profile_path, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "profile_id",
            "initial_concentration",
            "mse",
            "mae",
            "relative_l2"
        ]
    )

    writer.writeheader()
    writer.writerows(results)


# ============================================================
# SAVE TEMPORAL ERROR
# ============================================================

temporal_path = os.path.join(
    OUTPUT_DIR,
    "temporal_error.csv"
)

with open(temporal_path, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "time",
        "normalized_time",
        "mse",
        "relative_l2"
    ])

    for i in range(len(t_grid)):

        writer.writerow([
            t_grid[i],
            normalized_time[i],
            temporal_mse[i],
            temporal_relative_l2[i]
        ])


# ============================================================
# SAVE SUMMARY
# ============================================================

summary = {
    "test_profiles": len(test_profile_ids),
    "spatial_points": len(x_grid),
    "time_points": len(t_grid),
    "total_test_points": total_points,
    "global_mse": mse,
    "global_mae": mae,
    "global_relative_l2": relative_l2,
    "mean_profile_relative_l2": float(
        np.mean(profile_errors)
    ),
    "std_profile_relative_l2": float(
        np.std(profile_errors)
    ),
    "median_profile_relative_l2": float(
        np.median(profile_errors)
    ),
    "mean_profile_mse": float(
        np.mean(profile_mses)
    ),
    "mean_profile_mae": float(
        np.mean(profile_maes)
    ),
    "best_profile_relative_l2": float(
        np.min(profile_errors)
    ),
    "worst_profile_relative_l2": float(
        np.max(profile_errors)
    ),
    "evaluation_time_seconds": evaluation_time,
    "checkpoint_epoch": checkpoint["epoch"],
    "device": torch.xpu.get_device_name(0)
}

summary_path = os.path.join(
    OUTPUT_DIR,
    "fullgrid_summary.csv"
)

with open(summary_path, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow(["metric", "value"])

    for key, value in summary.items():
        writer.writerow([key, value])


# ============================================================
# TEMPORAL ERROR PLOT
# ============================================================

plt.figure(figsize=(9, 5))

plt.plot(
    t_grid,
    temporal_relative_l2 * 100
)

plt.xlabel("Time")
plt.ylabel("Relative L2 error (%)")
plt.title("DeepONet Full-Grid Temporal Error")

plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "temporal_relative_error.png"
    ),
    dpi=200
)

plt.close()


# ============================================================
# PROFILE ERROR DISTRIBUTION
# ============================================================

plt.figure(figsize=(9, 5))

plt.hist(
    profile_errors * 100,
    bins=40
)

plt.xlabel("Per-profile relative L2 error (%)")
plt.ylabel("Number of profiles")
plt.title("Test Profile Error Distribution")

plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "profile_error_distribution.png"
    ),
    dpi=200
)

plt.close()


# ============================================================
# BEST / MEDIAN / WORST PROFILE VISUALISATIONS
# ============================================================

sorted_indices = np.argsort(profile_errors)

selected_profiles = {
    "best": sorted_indices[0],
    "median": sorted_indices[len(sorted_indices) // 2],
    "worst": sorted_indices[-1]
}

with h5py.File(DATA_PATH, "r") as h5:

    for label, result_index in selected_profiles.items():

        profile_id = results[int(result_index)]["profile_id"]

        target = np.asarray(
            h5[profile_id]["data"][:, :, 0],
            dtype=np.float32
        )

        c0 = float(target[0].mean())

        normalized_c0 = (
            c0 - c0_mean
        ) / c0_std

        branch_input = torch.tensor(
            [[normalized_c0]],
            dtype=torch.float32,
            device=DEVICE
        )

        raw_c0 = torch.tensor(
            [c0],
            dtype=torch.float32,
            device=DEVICE
        )

        prediction = np.empty(
            num_grid_points,
            dtype=np.float32
        )

        with torch.no_grad():

            for start in range(
                0,
                num_grid_points,
                COORDINATE_CHUNK_SIZE
            ):

                end = min(
                    start + COORDINATE_CHUNK_SIZE,
                    num_grid_points
                )

                coords = torch.tensor(
                    all_coordinates[start:end],
                    dtype=torch.float32,
                    device=DEVICE
                ).unsqueeze(0)

                output = model(
                    branch_input,
                    raw_c0,
                    coords
                )

                prediction[start:end] = (
                    output.squeeze(0).cpu().numpy()
                )

        prediction = prediction.reshape(
            len(t_grid),
            len(x_grid)
        )

        absolute_error = np.abs(
            prediction - target
        )

        fig, axes = plt.subplots(
            1, 3,
            figsize=(16, 4.5)
        )

        images = [
            (target, "Reference"),
            (prediction, "DeepONet prediction"),
            (absolute_error, "Absolute error")
        ]

        for ax, (array, title) in zip(axes, images):

            im = ax.imshow(
                array,
                origin="lower",
                aspect="auto",
                extent=[
                    x_grid[0],
                    x_grid[-1],
                    t_grid[0],
                    t_grid[-1]
                ]
            )

            ax.set_title(title)
            ax.set_xlabel("Space x")
            ax.set_ylabel("Time")

            fig.colorbar(im, ax=ax)

        fig.suptitle(
            f"{label.capitalize()} test profile: {profile_id}"
        )

        fig.tight_layout()

        fig.savefig(
            os.path.join(
                OUTPUT_DIR,
                f"{label}_profile_heatmaps.png"
            ),
            dpi=200
        )

        plt.close(fig)


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 65)
print("PDEBENCH DEEPONET FULL-GRID TEST EVALUATION")
print("=" * 65)

print("Test profiles:", len(test_profile_ids))
print("Global MSE:", mse)
print("Global MAE:", mae)
print("Global relative L2:", relative_l2)

print(
    "Mean profile relative L2:",
    np.mean(profile_errors)
)

print(
    "Std profile relative L2:",
    np.std(profile_errors)
)

print(
    "Median profile relative L2:",
    np.median(profile_errors)
)

print(
    "Best profile relative L2:",
    np.min(profile_errors)
)

print(
    "Worst profile relative L2:",
    np.max(profile_errors)
)

print("Evaluation time:", evaluation_time, "seconds")

print("\nResults saved to:", OUTPUT_DIR)
