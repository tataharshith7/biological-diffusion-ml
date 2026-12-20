
import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from pathlib import Path


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "data/pdebench/diff_sorp/1D_diff-sorp_NA_NA.h5"
)

CHECKPOINT_DIR = (
    ROOT / "results/pdebench_sampling_intensity_sweep_xpu"
)

OUTPUT_DIR = (
    ROOT / "results/pdebench_time_resolved_analysis_xpu"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [21, 42, 123, 456, 789]
INTENSITIES = [0.00, 0.70]

SPLIT_SEED = 42

HIDDEN_DIM = 128
LATENT_DIM = 128

CHUNK_SIZE = 32768

DEVICE = torch.device("xpu")

if not torch.xpu.is_available():
    raise RuntimeError(
        "Intel XPU unavailable. CPU fallback is disabled."
    )


# ============================================================
# 2. EXACT MODEL FROM THE TRAINING SCRIPT
# ============================================================

class DeepONetHardIC(nn.Module):

    def __init__(self, c0_mean, c0_std):

        super().__init__()

        self.register_buffer(
            "c0_mean",
            torch.tensor(c0_mean, dtype=torch.float32)
        )

        self.register_buffer(
            "c0_std",
            torch.tensor(
                max(c0_std, 1e-8),
                dtype=torch.float32
            )
        )

        self.branch = nn.Sequential(
            nn.Linear(1, HIDDEN_DIM),
            nn.Tanh(),

            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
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

            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.Tanh(),

            nn.Linear(HIDDEN_DIM, LATENT_DIM)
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
            dim=1
        )

        trunk_features = self.trunk(
            coordinates
        )

        raw_output = (
            torch.sum(
                branch_features * trunk_features,
                dim=1,
                keepdim=True
            ) / np.sqrt(LATENT_DIM)
            + self.bias
        )

        return c0 + t * raw_output


# ============================================================
# 3. REPRODUCE ORIGINAL DATASET SPLIT
# ============================================================

def get_profile_splits():

    with h5py.File(DATA_FILE, "r") as f:

        profile_ids = sorted(
            key for key in f.keys()
            if key.isdigit()
        )

    rng = np.random.default_rng(SPLIT_SEED)

    shuffled = np.asarray(profile_ids)
    rng.shuffle(shuffled)

    n_total = len(shuffled)

    n_train = int(n_total * 0.80)
    n_val = int(n_total * 0.10)

    train_ids = shuffled[:n_train].tolist()

    val_ids = shuffled[
        n_train:n_train + n_val
    ].tolist()

    test_ids = shuffled[
        n_train + n_val:
    ].tolist()

    return train_ids, val_ids, test_ids


# ============================================================
# 4. LOAD PROFILE DATA
# ============================================================

def load_profiles(profile_ids):

    profiles = []

    with h5py.File(DATA_FILE, "r") as f:

        for pid in profile_ids:

            group = f[str(pid)]

            trajectory = np.asarray(
                group["data"][:, :, 0],
                dtype=np.float32
            )

            x_grid = np.asarray(
                group["grid"]["x"],
                dtype=np.float32
            )

            t_grid = np.asarray(
                group["grid"]["t"],
                dtype=np.float32
            )

            profiles.append({

                "id": str(pid),

                "c0": float(trajectory[0, 0]),

                "x": x_grid,

                "t": t_grid,

                "u": trajectory

            })

    return profiles


# ============================================================
# 5. LOAD CHECKPOINT USING EXACT ARCHITECTURE
# ============================================================

def load_model(intensity, seed):

    checkpoint_path = (
        CHECKPOINT_DIR
        / f"intensity_{intensity:.2f}_seed_{seed}_best.pt"
    )

    if not checkpoint_path.exists():

        raise FileNotFoundError(
            f"Missing checkpoint: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    state_dict = checkpoint["model_state_dict"]

    if "c0_mean" not in state_dict:
        raise KeyError("Checkpoint has no c0_mean buffer.")

    if "c0_std" not in state_dict:
        raise KeyError("Checkpoint has no c0_std buffer.")

    c0_mean = float(state_dict["c0_mean"].item())
    c0_std = float(state_dict["c0_std"].item())

    model = DeepONetHardIC(
        c0_mean,
        c0_std
    ).to(DEVICE)

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model.eval()

    print(
        f"Loaded intensity={intensity:.2f}, "
        f"seed={seed}, "
        f"c0_mean={c0_mean:.8f}, "
        f"c0_std={c0_std:.8f}"
    )

    return model


# ============================================================
# 6. PREPARE NORMALIZED COORDINATES
# ============================================================

def prepare_coordinates(profile):

    x_grid = profile["x"]
    t_grid = profile["t"]

    x_min = float(x_grid.min())
    x_max = float(x_grid.max())

    t_min = float(t_grid.min())
    t_max = float(t_grid.max())

    x_normalized = (
        2.0 * (x_grid - x_min)
        / (x_max - x_min)
    ) - 1.0

    t_normalized = (
        t_grid - t_min
    ) / (
        t_max - t_min
    )

    xx, tt = np.meshgrid(
        x_normalized,
        t_normalized,
        indexing="xy"
    )

    return (
        xx.reshape(-1).astype(np.float32),
        tt.reshape(-1).astype(np.float32)
    )


# ============================================================
# 7. PREDICT COMPLETE PROFILE
# ============================================================

@torch.no_grad()
def predict_profile(model, profile):

    x_grid = profile["x"]
    t_grid = profile["t"]

    nt = len(t_grid)
    nx = len(x_grid)

    x_flat, t_flat = prepare_coordinates(profile)

    c0 = profile["c0"]

    predictions = []

    for start in range(0, len(x_flat), CHUNK_SIZE):

        end = min(
            start + CHUNK_SIZE,
            len(x_flat)
        )

        x_tensor = torch.as_tensor(
            x_flat[start:end],
            dtype=torch.float32,
            device=DEVICE
        ).reshape(-1, 1)

        t_tensor = torch.as_tensor(
            t_flat[start:end],
            dtype=torch.float32,
            device=DEVICE
        ).reshape(-1, 1)

        c0_tensor = torch.full(
            (len(x_tensor), 1),
            c0,
            dtype=torch.float32,
            device=DEVICE
        )

        output = model(
            c0_tensor,
            x_tensor,
            t_tensor
        )

        predictions.append(
            output.squeeze(-1).cpu().numpy()
        )

    prediction = np.concatenate(predictions)

    return prediction.reshape(nt, nx)


# ============================================================
# 8. TIME-RESOLVED RELATIVE L2 ERROR
# ============================================================

def calculate_time_errors(actual, predicted):

    numerator = np.linalg.norm(
        predicted - actual,
        axis=1
    )

    denominator = np.linalg.norm(
        actual,
        axis=1
    )

    return numerator / np.maximum(
        denominator,
        1e-12
    )


# ============================================================
# 9. TIME-WINDOW ANALYSIS
# ============================================================

def calculate_window_errors(results):

    windows = {

        "Early (0-20%)": (0.0, 0.2),

        "Intermediate (20-60%)": (0.2, 0.6),

        "Late (60-100%)": (0.6, 1.0)

    }

    rows = []

    for intensity in INTENSITIES:

        for seed in SEEDS:

            subset = results[
                (results["intensity"] == intensity)
                & (results["seed"] == seed)
            ]

            for name, (lower, upper) in windows.items():

                selected = subset[
                    (subset["normalized_time"] >= lower)
                    & (subset["normalized_time"] <= upper)
                ]

                per_profile = (
                    selected
                    .groupby("profile_id")["relative_l2"]
                    .mean()
                )

                rows.append({

                    "intensity": intensity,

                    "seed": seed,

                    "time_window": name,

                    "mean_relative_l2": per_profile.mean()

                })

    return pd.DataFrame(rows)


# ============================================================
# 10. PLOT TIME-RESOLVED ERROR
# ============================================================

def plot_time_resolved_error(aggregate):

    plt.figure(figsize=(10, 6))

    labels = {
        0.00: "Uniform sampling",
        0.70: "70% early-time sampling"
    }

    for intensity in INTENSITIES:

        subset = aggregate[
            aggregate["intensity"] == intensity
        ].sort_values("time")

        time = subset["time"].to_numpy()

        mean = subset["mean"].to_numpy()

        std = subset["std"].fillna(0).to_numpy()

        plt.plot(
            time,
            mean * 100,
            linewidth=2,
            label=labels[intensity]
        )

        plt.fill_between(
            time,
            np.maximum(0, mean - std) * 100,
            (mean + std) * 100,
            alpha=0.2
        )

    plt.xlabel("Time")
    plt.ylabel("Mean relative L2 error (%)")

    plt.title("Time-resolved prediction error")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "time_resolved_error.png",
        dpi=300
    )

    plt.close()


# ============================================================
# 11. PLOT TIME-WINDOW COMPARISON
# ============================================================

def plot_time_window_comparison(window_aggregate):

    pivot = window_aggregate.pivot(
        index="time_window",
        columns="intensity",
        values="mean"
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(10, 6),
        rot=0
    )

    ax.set_ylabel("Mean relative L2 error")

    ax.set_title("Prediction error by time window")

    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "time_window_comparison.png",
        dpi=300
    )

    plt.close()


# ============================================================
# 12. ACTUAL VS PREDICTED PROFILE PLOTS
# ============================================================

def plot_profile_comparisons(
    selected_profiles,
    example_predictions
):

    time_fractions = [
        0.0,
        0.1,
        0.3,
        0.6,
        1.0
    ]

    for profile in selected_profiles:

        profile_id = profile["id"]

        actual = profile["u"]

        x = profile["x"]
        t = profile["t"]

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(15, 5)
        )

        # Actual profiles.
        for fraction in time_fractions:

            ti = int(
                fraction * (len(t) - 1)
            )

            axes[0].plot(
                x,
                actual[ti],
                linewidth=2,
                label=f"Actual t={t[ti]:.1f}"
            )

        # Predicted profiles.
        for intensity, label in [
            (0.00, "Uniform"),
            (0.70, "70% early")
        ]:

            predicted = example_predictions[
                (intensity, profile_id)
            ]

            for fraction in time_fractions:

                ti = int(
                    fraction * (len(t) - 1)
                )

                axes[0].plot(
                    x,
                    predicted[ti],
                    linestyle="--",
                    alpha=0.8,
                    label=f"{label} t={t[ti]:.1f}"
                )

        axes[0].set_xlabel("Position x")
        axes[0].set_ylabel("Concentration")

        axes[0].set_title(
            f"Actual vs predicted (c0={profile['c0']:.4f})"
        )

        axes[0].legend(
            fontsize=7,
            ncol=2
        )

        axes[0].grid(alpha=0.3)

        # Error map for the 70% model.
        predicted = example_predictions[
            (0.70, profile_id)
        ]

        absolute_error = np.abs(
            predicted - actual
        )

        image = axes[1].imshow(
            absolute_error,
            aspect="auto",
            origin="lower",
            extent=[
                x.min(),
                x.max(),
                t.min(),
                t.max()
            ]
        )

        axes[1].set_xlabel("Position x")
        axes[1].set_ylabel("Time")

        axes[1].set_title(
            "Absolute error: 70% early-time sampling"
        )

        fig.colorbar(
            image,
            ax=axes[1],
            label="Absolute error"
        )

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / f"profile_comparison_{profile_id}.png",
            dpi=300
        )

        plt.close()


# ============================================================
# 13. MAIN ANALYSIS
# ============================================================

def main():

    print("=" * 70)
    print("PDEBENCH TIME-RESOLVED ANALYSIS")
    print("=" * 70)

    print("PyTorch:", torch.__version__)
    print("Device:", torch.xpu.get_device_name(0))

    train_ids, val_ids, test_ids = get_profile_splits()

    print("\nDataset split:")
    print("Training:", len(train_ids))
    print("Validation:", len(val_ids))
    print("Testing:", len(test_ids))

    # Load test profiles once.
    print("\nLoading test profiles...")

    test_profiles = load_profiles(test_ids)

    # Select representative profiles near the 10th,
    # 50th and 90th percentiles of c0.
    sorted_profiles = sorted(
        test_profiles,
        key=lambda p: p["c0"]
    )

    selected_indices = [
        int(0.10 * (len(sorted_profiles) - 1)),
        int(0.50 * (len(sorted_profiles) - 1)),
        int(0.90 * (len(sorted_profiles) - 1))
    ]

    selected_profiles = [
        sorted_profiles[i]
        for i in selected_indices
    ]

    selected_ids = {
        p["id"] for p in selected_profiles
    }

    all_results = []

    example_predictions = {}

    # --------------------------------------------------------
    # Evaluate every intensity and seed
    # --------------------------------------------------------

    for intensity in INTENSITIES:

        for seed in SEEDS:

            model = load_model(
                intensity,
                seed
            )

            print(
                f"\nEvaluating intensity={intensity:.2f}, "
                f"seed={seed}"
            )

            for i, profile in enumerate(test_profiles):

                actual = profile["u"]

                predicted = predict_profile(
                    model,
                    profile
                )

                errors = calculate_time_errors(
                    actual,
                    predicted
                )

                normalized_times = (
                    profile["t"] - profile["t"][0]
                ) / (
                    profile["t"][-1] - profile["t"][0]
                )

                for ti, error in enumerate(errors):

                    all_results.append({

                        "intensity": intensity,

                        "seed": seed,

                        "profile_id": profile["id"],

                        "c0": profile["c0"],

                        "time_index": ti,

                        "time": float(profile["t"][ti]),

                        "normalized_time": float(
                            normalized_times[ti]
                        ),

                        "relative_l2": float(error)

                    })

                # Retain only three profiles per intensity
                # and seed 21 to keep RAM usage low.
                if seed == SEEDS[0] and profile["id"] in selected_ids:

                    example_predictions[
                        (intensity, profile["id"])
                    ] = predicted.copy()

                if (i + 1) % 100 == 0:

                    print(
                        f"  Processed {i + 1}/"
                        f"{len(test_profiles)} profiles"
                    )

            del model
            torch.xpu.empty_cache()

    # --------------------------------------------------------
    # Save raw time-resolved results
    # --------------------------------------------------------

    results = pd.DataFrame(all_results)

    results.to_csv(
        OUTPUT_DIR / "time_resolved_profile_errors.csv",
        index=False
    )

    print("\nSaved time_resolved_profile_errors.csv")

    # --------------------------------------------------------
    # Aggregate across profiles for each seed and time
    # --------------------------------------------------------

    seed_summary = (
        results
        .groupby(
            ["intensity", "seed", "time_index", "time"]
        )["relative_l2"]
        .mean()
        .reset_index()
    )

    seed_summary.to_csv(
        OUTPUT_DIR / "time_resolved_seed_summary.csv",
        index=False
    )

    # --------------------------------------------------------
    # Aggregate across five seeds
    # --------------------------------------------------------

    aggregate = (
        seed_summary
        .groupby(
            ["intensity", "time_index", "time"]
        )["relative_l2"]
        .agg(["mean", "std"])
        .reset_index()
    )

    aggregate.to_csv(
        OUTPUT_DIR / "time_resolved_aggregate.csv",
        index=False
    )

    # --------------------------------------------------------
    # Time-window comparison
    # --------------------------------------------------------

    window_results = calculate_window_errors(
        results
    )

    window_results.to_csv(
        OUTPUT_DIR / "time_window_errors.csv",
        index=False
    )

    window_aggregate = (
        window_results
        .groupby(
            ["intensity", "time_window"]
        )["mean_relative_l2"]
        .agg(["mean", "std"])
        .reset_index()
    )

    window_aggregate.to_csv(
        OUTPUT_DIR / "time_window_aggregate.csv",
        index=False
    )

    # --------------------------------------------------------
    # Save seed-level overall metrics
    # --------------------------------------------------------

    overall = (
        results
        .groupby(["intensity", "seed", "profile_id"])
        ["relative_l2"]
        .mean()
        .reset_index()
    )

    overall_summary = (
        overall
        .groupby(["intensity", "seed"])
        ["relative_l2"]
        .mean()
        .reset_index()
    )

    overall_summary.to_csv(
        OUTPUT_DIR / "overall_seed_summary.csv",
        index=False
    )

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("TIME-WINDOW RESULTS")
    print("=" * 70)

    print(
        window_aggregate.to_string(
            index=False,
            float_format=lambda v: f"{v:.6f}"
        )
    )

    print("\n" + "=" * 70)
    print("OVERALL ERROR BY SEED")
    print("=" * 70)

    print(
        overall_summary.to_string(
            index=False,
            float_format=lambda v: f"{v:.6f}"
        )
    )

    # --------------------------------------------------------
    # Generate plots
    # --------------------------------------------------------

    print("\nGenerating plots...")

    plot_time_resolved_error(
        aggregate
    )

    plot_time_window_comparison(
        window_aggregate
    )

    plot_profile_comparisons(
        selected_profiles,
        example_predictions
    )

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETED")
    print("=" * 70)

    print("Output directory:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
