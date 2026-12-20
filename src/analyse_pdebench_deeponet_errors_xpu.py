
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

CHECKPOINT_PATH = (
    "results/pdebench_deeponet_xpu/best_model.pt"
)

OUTPUT_DIR = "results/pdebench_deeponet_error_analysis_xpu"

SEED = 42
NUM_PROFILES = 10000

DEVICE = torch.device("xpu")

CHUNK_SIZE = 16384

os.makedirs(OUTPUT_DIR, exist_ok=True)

if not torch.xpu.is_available():
    raise RuntimeError("Intel XPU unavailable. Aborting.")

np.random.seed(SEED)
torch.manual_seed(SEED)

print("PyTorch:", torch.__version__)
print("Device:", torch.xpu.get_device_name(0))


# ============================================================
# MODEL ARCHITECTURE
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

        return (
            torch.sum(
                branch_output * trunk_output,
                dim=-1,
                keepdim=True
            ) + self.bias
        )


# ============================================================
# LOAD CHECKPOINT
# ============================================================

print("\nLoading checkpoint...")

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=False
)

model = DeepONet(
    latent_dim=checkpoint.get("latent_dim", 128)
)

model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(DEVICE)
model.eval()

initial_mean = float(checkpoint["initial_mean"])
initial_std = float(checkpoint["initial_std"])

print("Checkpoint loaded.")


# ============================================================
# REPRODUCE DATASET SPLIT
# ============================================================

rng = np.random.default_rng(SEED)

indices = rng.permutation(NUM_PROFILES)

train_ids = indices[:8000]
val_ids = indices[8000:9000]
test_ids = indices[9000:]

print("\nTest profiles:", len(test_ids))


# ============================================================
# LOAD GRID AND INITIAL CONCENTRATIONS
# ============================================================

with h5py.File(DATA_PATH, "r") as h5:

    x = np.asarray(
        h5["0000"]["grid"]["x"][:],
        dtype=np.float32
    )

    t = np.asarray(
        h5["0000"]["grid"]["t"][:],
        dtype=np.float32
    )

    t_normalized = t / t[-1]

    initial_values = []

    for profile_id in test_ids:

        reference = h5[f"{profile_id:04d}"]["data"][0, :, 0]

        initial_values.append(
            float(np.mean(reference))
        )

    initial_values = np.asarray(initial_values)

print("Spatial points:", len(x))
print("Time points:", len(t))


# ============================================================
# SELECT REPRESENTATIVE PROFILES
# ============================================================

quantiles = [0.10, 0.50, 0.90]

selected_profiles = {}

for q in quantiles:

    target = np.quantile(initial_values, q)

    index = np.argmin(
        np.abs(initial_values - target)
    )

    profile_id = int(test_ids[index])

    selected_profiles[f"Q{int(q * 100)}"] = {
        "profile_id": profile_id,
        "c0": initial_values[index]
    }

print("\nSelected profiles")

for label, info in selected_profiles.items():

    print(
        f"{label}: profile {info['profile_id']:04d}, "
        f"c0={info['c0']:.6f}"
    )


# ============================================================
# PREDICTION FUNCTION
# ============================================================

X, T = np.meshgrid(x, t_normalized)

coordinates = np.column_stack([
    X.reshape(-1),
    T.reshape(-1)
]).astype(np.float32)


def predict_profile(c0):

    normalized_c0 = (
        c0 - initial_mean
    ) / initial_std

    predictions = []

    with torch.no_grad():

        branch_input = torch.full(
            (CHUNK_SIZE, 1),
            normalized_c0,
            dtype=torch.float32,
            device=DEVICE
        )

        for start in range(0, len(coordinates), CHUNK_SIZE):

            coordinate_chunk = torch.from_numpy(
                coordinates[start:start + CHUNK_SIZE]
            ).to(DEVICE)

            current_size = len(coordinate_chunk)

            current_branch = branch_input[:current_size]

            output = model(
                current_branch,
                coordinate_chunk
            )

            predictions.append(
                output.squeeze(-1).cpu().numpy()
            )

    return np.concatenate(predictions).reshape(
        len(t), len(x)
    )


# ============================================================
# REPRESENTATIVE PROFILE ANALYSIS
# ============================================================

selected_results = []

snapshot_indices = [
    0,
    len(t) // 4,
    len(t) // 2,
    3 * len(t) // 4,
    len(t) - 1
]

with h5py.File(DATA_PATH, "r") as h5:

    for label, info in selected_profiles.items():

        profile_id = info["profile_id"]
        group_name = f"{profile_id:04d}"

        reference = np.asarray(
            h5[group_name]["data"][:, :, 0],
            dtype=np.float32
        )

        prediction = predict_profile(info["c0"])

        error = prediction - reference

        relative_l2 = (
            np.linalg.norm(error)
            / (np.linalg.norm(reference) + 1e-12)
        )

        mse = np.mean(error ** 2)

        selected_results.append({
            "label": label,
            "profile_id": group_name,
            "initial_concentration": info["c0"],
            "mse": mse,
            "relative_l2": relative_l2
        })

        # ----------------------------------------------------
        # Reference, prediction and absolute-error heatmaps
        # ----------------------------------------------------

        fig, axes = plt.subplots(
            1, 3,
            figsize=(18, 5),
            constrained_layout=True
        )

        images = [
            (reference, "Reference concentration"),
            (prediction, "DeepONet prediction"),
            (np.abs(error), "Absolute error")
        ]

        for ax, (values, title) in zip(axes, images):

            im = ax.imshow(
                values,
                origin="lower",
                aspect="auto",
                extent=[
                    x[0], x[-1],
                    t[0], t[-1]
                ]
            )

            ax.set_title(title)
            ax.set_xlabel("Position x")
            ax.set_ylabel("Time")

            fig.colorbar(im, ax=ax)

        fig.suptitle(
            f"{label}: profile {group_name}, "
            f"c0={info['c0']:.5f}, "
            f"relative L2={relative_l2 * 100:.3f}%"
        )

        fig.savefig(
            os.path.join(
                OUTPUT_DIR,
                f"{label.lower()}_heatmaps.png"
            ),
            dpi=180
        )

        plt.close(fig)

        # ----------------------------------------------------
        # Spatial concentration snapshots
        # ----------------------------------------------------

        fig, axes = plt.subplots(
            2, 3,
            figsize=(17, 9),
            constrained_layout=True
        )

        axes = axes.flatten()

        for ax, time_index in zip(
            axes,
            snapshot_indices
        ):

            ax.plot(
                x,
                reference[time_index],
                label="Reference",
                linewidth=2
            )

            ax.plot(
                x,
                prediction[time_index],
                "--",
                label="DeepONet",
                linewidth=2
            )

            ax.set_title(
                f"t = {t[time_index]:.2f}"
            )

            ax.set_xlabel("Position x")
            ax.set_ylabel("Concentration")
            ax.legend()

        axes[-1].axis("off")

        fig.suptitle(
            f"{label}: spatial concentration snapshots"
        )

        fig.savefig(
            os.path.join(
                OUTPUT_DIR,
                f"{label.lower()}_snapshots.png"
            ),
            dpi=180
        )

        plt.close(fig)

        print(
            f"{label}: MSE={mse:.7e}, "
            f"Relative L2={relative_l2 * 100:.4f}%"
        )


# ============================================================
# TEMPORAL ERROR ANALYSIS ON ALL TEST PROFILES
# ============================================================

print("\nCalculating temporal error across all test profiles...")

time_squared_error = np.zeros(len(t), dtype=np.float64)
time_squared_reference = np.zeros(len(t), dtype=np.float64)
time_absolute_error = np.zeros(len(t), dtype=np.float64)

profile_results = []

start_time = time.time()

with h5py.File(DATA_PATH, "r") as h5:

    for count, profile_id in enumerate(test_ids, start=1):

        group_name = f"{profile_id:04d}"

        reference = np.asarray(
            h5[group_name]["data"][:, :, 0],
            dtype=np.float32
        )

        c0 = float(reference[0].mean())

        prediction = predict_profile(c0)

        error = prediction - reference

        time_squared_error += np.sum(
            error ** 2,
            axis=1
        )

        time_squared_reference += np.sum(
            reference ** 2,
            axis=1
        )

        time_absolute_error += np.sum(
            np.abs(error),
            axis=1
        )

        profile_relative_l2 = (
            np.linalg.norm(error)
            / (np.linalg.norm(reference) + 1e-12)
        )

        profile_results.append({
            "profile_id": group_name,
            "initial_concentration": c0,
            "relative_l2": profile_relative_l2,
            "mse": np.mean(error ** 2)
        })

        if count % 100 == 0:
            print(
                f"Processed {count}/{len(test_ids)} profiles"
            )

elapsed_time = time.time() - start_time


# ============================================================
# TEMPORAL METRICS
# ============================================================

temporal_relative_l2 = (
    np.sqrt(time_squared_error)
    / (np.sqrt(time_squared_reference) + 1e-12)
)

temporal_mae = (
    time_absolute_error
    / (len(test_ids) * len(x))
)

with open(
    os.path.join(OUTPUT_DIR, "temporal_error.csv"),
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "time",
        "relative_l2",
        "mean_absolute_error"
    ])

    for i in range(len(t)):

        writer.writerow([
            t[i],
            temporal_relative_l2[i],
            temporal_mae[i]
        ])


# ============================================================
# TEMPORAL ERROR PLOT
# ============================================================

fig, axes = plt.subplots(
    2, 1,
    figsize=(11, 9),
    sharex=True,
    constrained_layout=True
)

axes[0].plot(
    t,
    temporal_relative_l2 * 100,
    linewidth=2
)

axes[0].set_ylabel("Relative L2 error (%)")
axes[0].set_title("Relative L2 error over time")
axes[0].grid(True, alpha=0.3)

axes[1].plot(
    t,
    temporal_mae,
    linewidth=2
)

axes[1].set_xlabel("Time")
axes[1].set_ylabel("Mean absolute error")
axes[1].set_title("Mean absolute error over time")
axes[1].grid(True, alpha=0.3)

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "temporal_error_analysis.png"
    ),
    dpi=180
)

plt.close(fig)


# ============================================================
# SAVE PROFILE RESULTS
# ============================================================

profile_results.sort(
    key=lambda item: item["relative_l2"],
    reverse=True
)

with open(
    os.path.join(OUTPUT_DIR, "all_profile_errors.csv"),
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "profile_id",
            "initial_concentration",
            "relative_l2",
            "mse"
        ]
    )

    writer.writeheader()
    writer.writerows(profile_results)


with open(
    os.path.join(OUTPUT_DIR, "selected_profile_results.csv"),
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "label",
            "profile_id",
            "initial_concentration",
            "mse",
            "relative_l2"
        ]
    )

    writer.writeheader()
    writer.writerows(selected_results)


# ============================================================
# FINAL SUMMARY
# ============================================================

all_errors = np.array([
    item["relative_l2"]
    for item in profile_results
])

print("\n" + "=" * 65)
print("DEEPONET ERROR ANALYSIS")
print("=" * 65)

print("Test profiles:", len(test_ids))
print("Mean relative L2:", np.mean(all_errors))
print("Median relative L2:", np.median(all_errors))
print("90th percentile:", np.percentile(all_errors, 90))
print("Worst relative L2:", np.max(all_errors))
print("Analysis time:", elapsed_time)

print("\nSelected profiles:")

for item in selected_results:

    print(
        f"{item['label']}: "
        f"c0={item['initial_concentration']:.6f}, "
        f"relative L2={item['relative_l2'] * 100:.4f}%"
    )

print("\nResults saved to:", OUTPUT_DIR)
print("Error analysis completed successfully.")
