
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_pdebench_sampling_intensity_sweep_xpu as base


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_DIR = ROOT / "results/pdebench_hybrid_sampling_xpu"
OUTPUT_DIR = ROOT / "results/pdebench_spatial_error_analysis_xpu"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

STRATEGIES = ["uniform", "hybrid_A"]
SEEDS = [21, 42, 123, 456, 789]

DEVICE = torch.device("xpu")
CHUNK_SIZE = 32768

TIME_WINDOWS = {
    "early": (0.0, 0.20),
    "intermediate": (0.20, 0.60),
    "late": (0.60, 1.00),
}

SNAPSHOT_TIMES = [0, 50, 150, 300, 500]

if not torch.xpu.is_available():
    raise RuntimeError("Intel XPU unavailable. CPU fallback is disabled.")


# ============================================================
# MODEL LOADING
# ============================================================

def load_model(strategy, seed, data):

    checkpoint_path = (
        CHECKPOINT_DIR /
        f"{strategy}_seed_{seed}_best.pt"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    model = base.DeepONetHardIC(
        data["c0_mean"],
        data["c0_std"],
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()
    return model


# ============================================================
# PREDICTION
# ============================================================

@torch.no_grad()
def predict_profile(model, c0, x_grid, t_grid):

    nx = len(x_grid)
    nt = len(t_grid)

    x_min = float(x_grid.min())
    x_max = float(x_grid.max())
    t_min = float(t_grid.min())
    t_max = float(t_grid.max())

    xx, tt = np.meshgrid(
        x_grid,
        t_grid,
        indexing="xy",
    )

    x_normalized = (
        2.0 * (xx.reshape(-1) - x_min)
        / (x_max - x_min)
    ) - 1.0

    t_normalized = (
        tt.reshape(-1) - t_min
    ) / (t_max - t_min)

    x_tensor = torch.from_numpy(
        x_normalized.astype(np.float32)
    ).reshape(-1, 1)

    t_tensor = torch.from_numpy(
        t_normalized.astype(np.float32)
    ).reshape(-1, 1)

    predictions = []

    for start in range(0, len(x_tensor), CHUNK_SIZE):

        end = min(start + CHUNK_SIZE, len(x_tensor))

        x_batch = x_tensor[start:end].to(DEVICE)
        t_batch = t_tensor[start:end].to(DEVICE)

        c0_batch = torch.full(
            (end - start, 1),
            float(c0),
            dtype=torch.float32,
            device=DEVICE,
        )

        output = model(
            c0_batch,
            x_batch,
            t_batch,
        )

        predictions.append(
            output.squeeze(-1).cpu().numpy()
        )

    return np.concatenate(predictions).reshape(nt, nx)


# ============================================================
# SPATIAL ERROR ACCUMULATION
# ============================================================

def analyse_model(model, data, strategy, seed):

    x_grid = data["x_grid"]
    t_grid = data["t_grid"]

    nt = len(t_grid)
    nx = len(x_grid)

    normalized_time = (
        (t_grid - t_grid.min())
        / (t_grid.max() - t_grid.min())
    )

    window_masks = {
        name: (
            (normalized_time >= lower)
            & (normalized_time <= upper)
        )
        for name, (lower, upper) in TIME_WINDOWS.items()
    }

    squared_error_by_window = {
        name: np.zeros(nx, dtype=np.float64)
        for name in TIME_WINDOWS
    }

    count_by_window = {
        name: 0
        for name in TIME_WINDOWS
    }

    snapshot_indices = {
        target: int(np.argmin(np.abs(t_grid - target)))
        for target in SNAPSHOT_TIMES
    }

    squared_error_by_snapshot = {
        target: np.zeros(nx, dtype=np.float64)
        for target in SNAPSHOT_TIMES
    }

    snapshot_profile_count = {
        target: 0
        for target in SNAPSHOT_TIMES
    }

    total_squared_error = 0.0
    total_squared_target = 0.0
    total_points = 0

    with h5py.File(base.DATA_FILE, "r") as f:

        for profile_number, pid in enumerate(
            data["test_ids"], start=1
        ):

            pid = str(pid)

            actual = np.asarray(
                f[pid]["data"][:, :, 0],
                dtype=np.float32,
            )

            c0 = float(actual[0, 0])

            predicted = predict_profile(
                model,
                c0,
                x_grid,
                t_grid,
            )

            error_squared = (predicted - actual) ** 2

            total_squared_error += float(error_squared.sum())
            total_squared_target += float((actual ** 2).sum())
            total_points += actual.size

            # Accumulate spatial error separately for each time window.
            for name, mask in window_masks.items():

                squared_error_by_window[name] += (
                    error_squared[mask].sum(axis=0)
                )

                count_by_window[name] += int(mask.sum())

            # Accumulate error at selected physical times.
            for target, time_index in snapshot_indices.items():

                squared_error_by_snapshot[target] += (
                    error_squared[time_index]
                )

                snapshot_profile_count[target] += 1

            if profile_number % 100 == 0:
                print(
                    f"  {strategy}, seed {seed}: "
                    f"{profile_number}/{len(data['test_ids'])}"
                )

    rows = []

    for name in TIME_WINDOWS:

        denominator = (
            count_by_window[name] * len(data["test_ids"])
        )

        spatial_rmse = np.sqrt(
            squared_error_by_window[name] / denominator
        )

        for xi, x_value in enumerate(x_grid):

            rows.append({
                "strategy": strategy,
                "seed": seed,
                "time_window": name,
                "x": float(x_value),
                "spatial_rmse": float(spatial_rmse[xi]),
            })

    snapshot_rows = []

    for target, time_index in snapshot_indices.items():

        spatial_rmse = np.sqrt(
            squared_error_by_snapshot[target]
            / snapshot_profile_count[target]
        )

        for xi, x_value in enumerate(x_grid):

            snapshot_rows.append({
                "strategy": strategy,
                "seed": seed,
                "requested_time": target,
                "actual_time": float(t_grid[time_index]),
                "x": float(x_value),
                "spatial_rmse": float(spatial_rmse[xi]),
            })

    global_relative_l2 = (
        np.sqrt(total_squared_error)
        / max(np.sqrt(total_squared_target), 1e-12)
    )

    summary = {
        "strategy": strategy,
        "seed": seed,
        "global_relative_l2": float(global_relative_l2),
        "global_rmse": float(
            np.sqrt(total_squared_error / total_points)
        ),
    }

    return (
        pd.DataFrame(rows),
        pd.DataFrame(snapshot_rows),
        summary,
    )


# ============================================================
# BOUNDARY AND INTERIOR ANALYSIS
# ============================================================

def calculate_region_metrics(spatial_results):

    rows = []

    for (strategy, seed, window), group in (
        spatial_results.groupby(
            ["strategy", "seed", "time_window"]
        )
    ):

        x = group["x"].to_numpy()
        rmse = group["spatial_rmse"].to_numpy()

        regions = {
            "left_boundary": x <= 0.10,
            "interior": (x > 0.10) & (x < 0.90),
            "right_boundary": x >= 0.90,
        }

        for region, mask in regions.items():

            rows.append({
                "strategy": strategy,
                "seed": seed,
                "time_window": window,
                "region": region,
                "mean_spatial_rmse": float(
                    rmse[mask].mean()
                ),
            })

    return pd.DataFrame(rows)


# ============================================================
# PLOTS
# ============================================================

def create_plots(spatial_results, snapshot_results):

    # Average spatial RMSE across seeds.
    aggregate = (
        spatial_results
        .groupby(["strategy", "time_window", "x"])
        ["spatial_rmse"]
        .agg(["mean", "std"])
        .reset_index()
    )

    for window in TIME_WINDOWS:

        fig, ax = plt.subplots(figsize=(10, 5))

        for strategy in STRATEGIES:

            subset = aggregate[
                (aggregate["strategy"] == strategy)
                & (aggregate["time_window"] == window)
            ].sort_values("x")

            x = subset["x"].to_numpy()
            mean = subset["mean"].to_numpy()
            std = subset["std"].fillna(0).to_numpy()

            ax.plot(
                x,
                mean,
                linewidth=2,
                label=strategy,
            )

            ax.fill_between(
                x,
                np.maximum(0, mean - std),
                mean + std,
                alpha=0.15,
            )

        ax.set_xlabel("Position x")
        ax.set_ylabel("Spatial RMSE")
        ax.set_title(
            f"Spatial prediction error: {window.capitalize()} time"
        )
        ax.grid(alpha=0.3)
        ax.legend()

        fig.tight_layout()
        fig.savefig(
            OUTPUT_DIR / f"spatial_rmse_{window}.png",
            dpi=300,
        )
        plt.close(fig)

    # Error at selected physical times.
    snapshot_aggregate = (
        snapshot_results
        .groupby(["strategy", "requested_time", "x"])
        ["spatial_rmse"]
        .agg(["mean", "std"])
        .reset_index()
    )

    fig, axes = plt.subplots(
        len(SNAPSHOT_TIMES),
        1,
        figsize=(10, 16),
        sharex=True,
    )

    for ax, target in zip(axes, SNAPSHOT_TIMES):

        for strategy in STRATEGIES:

            subset = snapshot_aggregate[
                (snapshot_aggregate["strategy"] == strategy)
                & (snapshot_aggregate["requested_time"] == target)
            ].sort_values("x")

            ax.plot(
                subset["x"],
                subset["mean"],
                linewidth=1.8,
                label=strategy,
            )

        ax.set_ylabel("RMSE")
        ax.set_title(f"Time = {target}")
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Position x")
    axes[0].legend()

    fig.suptitle(
        "Spatial error at selected time points",
        y=1.01,
    )
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "spatial_rmse_snapshots.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 72)
    print("PDEBENCH SPATIAL ERROR ANALYSIS")
    print("=" * 72)

    print("PyTorch:", torch.__version__)
    print("Device:", torch.xpu.get_device_name(0))

    data = base.prepare_dataset()

    all_spatial = []
    all_snapshots = []
    all_summaries = []

    for strategy in STRATEGIES:

        for seed in SEEDS:

            print("\n" + "=" * 72)
            print(f"Strategy: {strategy} | Seed: {seed}")
            print("=" * 72)

            model = load_model(strategy, seed, data)

            spatial, snapshots, summary = analyse_model(
                model,
                data,
                strategy,
                seed,
            )

            all_spatial.append(spatial)
            all_snapshots.append(snapshots)
            all_summaries.append(summary)

            del model
            torch.xpu.empty_cache()

    spatial_results = pd.concat(
        all_spatial,
        ignore_index=True,
    )

    snapshot_results = pd.concat(
        all_snapshots,
        ignore_index=True,
    )

    summary_df = pd.DataFrame(all_summaries)

    spatial_results.to_csv(
        OUTPUT_DIR / "spatial_rmse_by_position.csv",
        index=False,
    )

    snapshot_results.to_csv(
        OUTPUT_DIR / "snapshot_spatial_rmse.csv",
        index=False,
    )

    summary_df.to_csv(
        OUTPUT_DIR / "global_metrics_by_seed.csv",
        index=False,
    )

    region_results = calculate_region_metrics(
        spatial_results
    )

    region_results.to_csv(
        OUTPUT_DIR / "boundary_interior_metrics.csv",
        index=False,
    )

    region_aggregate = (
        region_results
        .groupby(["strategy", "time_window", "region"])
        ["mean_spatial_rmse"]
        .agg(["mean", "std"])
        .reset_index()
    )

    region_aggregate.to_csv(
        OUTPUT_DIR / "boundary_interior_aggregate.csv",
        index=False,
    )

    create_plots(
        spatial_results,
        snapshot_results,
    )

    print("\n" + "=" * 72)
    print("GLOBAL RESULTS")
    print("=" * 72)

    print(
        summary_df.groupby("strategy")[
            ["global_relative_l2", "global_rmse"]
        ].agg(["mean", "std"]).to_string()
    )

    print("\n" + "=" * 72)
    print("BOUNDARY / INTERIOR RESULTS")
    print("=" * 72)

    print(region_aggregate.to_string(index=False))

    print("\nResults saved to:")
    print(OUTPUT_DIR)

    print("\nANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
