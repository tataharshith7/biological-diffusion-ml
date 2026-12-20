
import os
import csv
import time
import copy
import random

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATASET_PATH = (
    "results/mlp_surrogate_generalization_xpu/"
    "generalization_dataset.npz"
)

OUTPUT_DIR = "results/deeponet_baseline_xpu"
FIGURE_DIR = f"{OUTPUT_DIR}/figures"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)

DEVICE = torch.device("xpu")

SEEDS = [21, 42, 123, 456, 789]

NUM_X = 101
NUM_T = 51
FINAL_TIME = 1.0

# DeepONet architecture
LATENT_DIM = 128
HIDDEN_LAYERS = 3

# Training
EPOCHS = 300
PROFILE_BATCH_SIZE = 5
LEARNING_RATE = 0.001

# Normalisation
D_MEAN = 0.1
D_SCALE = 0.05

# Evaluation groups
REGIMES = [
    "interpolation",
    "mean_extrapolation",
    "variation_extrapolation",
    "combined_extrapolation"
]


# ============================================================
# 2. DEVICE VERIFICATION
# ============================================================

if not torch.xpu.is_available():
    raise RuntimeError("Intel XPU is unavailable.")

print("=" * 75)
print("DEEPONET BASELINE")
print("=" * 75)

print("PyTorch:", torch.__version__)
print("Device:", DEVICE)
print("GPU:", torch.xpu.get_device_name(0))


# ============================================================
# 3. LOAD THE EXACT GENERALISATION PARAMETERS
# ============================================================

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}\n"
        "Ensure the previous generalisation experiment "
        "has completed."
    )

saved_data = np.load(DATASET_PATH)

x_grid = saved_data["x"].astype(np.float32)

parameter_groups = {
    "train": saved_data["train_parameters"],
    "validation": saved_data["validation_parameters"],
    "interpolation": saved_data["interpolation_parameters"],
    "mean_extrapolation": saved_data["mean_extrapolation_parameters"],
    "variation_extrapolation": saved_data["variation_extrapolation_parameters"],
    "combined_extrapolation": saved_data["combined_extrapolation_parameters"]
}

print("\nLoaded existing profile parameters.")

for name, parameters in parameter_groups.items():
    print(f"{name:25s}: {parameters.shape}")


# ============================================================
# 4. DIFFUSION PROFILE
# ============================================================

def diffusion_profile(x, a, b, c):

    return (
        a
        + b * np.sin(2.0 * np.pi * x)
        + c * np.cos(2.0 * np.pi * x)
    )


# ============================================================
# 5. NUMERICAL REFERENCE SOLVER
# ============================================================

def solve_diffusion(a, b, c):

    x = np.linspace(
        0.0, 1.0, NUM_X,
        dtype=np.float64
    )

    dx = x[1] - x[0]

    D = diffusion_profile(x, a, b, c)

    if np.min(D) <= 0:
        raise ValueError("Non-positive diffusion coefficient.")

    D_faces = 0.5 * (D[:-1] + D[1:])

    dt_limit = 0.4 * dx**2 / np.max(D)

    num_steps = int(
        np.ceil(FINAL_TIME / dt_limit)
    )

    dt = FINAL_TIME / num_steps

    output_steps = np.linspace(
        0,
        num_steps,
        NUM_T,
        dtype=int
    )

    concentration = np.sin(np.pi * x)

    concentration[0] = 0.0
    concentration[-1] = 0.0

    snapshots = []

    next_output = 0

    for step in range(num_steps + 1):

        if step == output_steps[next_output]:

            snapshots.append(
                concentration.copy()
            )

            next_output += 1

            if next_output == NUM_T:
                break

        flux = (
            D_faces
            * (concentration[1:] - concentration[:-1])
            / dx
        )

        dC_dt = (
            flux[1:] - flux[:-1]
        ) / dx

        new_concentration = concentration.copy()

        new_concentration[1:-1] = (
            concentration[1:-1] + dt * dC_dt
        )

        new_concentration[0] = 0.0
        new_concentration[-1] = 0.0

        concentration = new_concentration

    snapshots = np.asarray(
        snapshots,
        dtype=np.float32
    )

    if snapshots.shape != (NUM_T, NUM_X):
        raise RuntimeError(
            f"Unexpected solution shape: {snapshots.shape}"
        )

    return (
        snapshots,
        D.astype(np.float32)
    )


# ============================================================
# 6. GENERATE REFERENCE DATA
# ============================================================

def generate_group(parameters, group_name):

    print(f"\nGenerating {group_name} reference solutions...")

    concentrations = []
    diffusion_profiles = []

    for index, (a, b, c) in enumerate(
        parameters, start=1
    ):

        C, D = solve_diffusion(a, b, c)

        concentrations.append(C)
        diffusion_profiles.append(D)

        if index % 10 == 0 or index == len(parameters):
            print(
                f"{group_name}: {index}/{len(parameters)}"
            )

    return {
        "parameters": parameters.astype(np.float32),
        "concentrations": np.asarray(
            concentrations,
            dtype=np.float32
        ),
        "diffusion_profiles": np.asarray(
            diffusion_profiles,
            dtype=np.float32
        )
    }


def generate_all_data():

    data = {}

    for name, parameters in parameter_groups.items():

        data[name] = generate_group(
            parameters,
            name
        )

    return data


# ============================================================
# 7. CONSTRUCT TRUNK COORDINATES
# ============================================================

t_grid = np.linspace(
    0.0, FINAL_TIME, NUM_T,
    dtype=np.float32
)

X, T = np.meshgrid(
    x_grid,
    t_grid,
    indexing="xy"
)

trunk_coordinates = np.column_stack([
    X.reshape(-1),
    T.reshape(-1)
]).astype(np.float32)

NUM_COORDINATES = NUM_X * NUM_T

assert trunk_coordinates.shape == (
    NUM_COORDINATES, 2
)

print("\nTrunk coordinate shape:", trunk_coordinates.shape)


# ============================================================
# 8. DATASET
# ============================================================

class ProfileDataset(Dataset):

    """
    Each item represents one complete diffusion profile.

    Branch input:
        D(x) sampled at 101 sensor locations.

    Target:
        Concentration at all 101 x-points and 51 time-points.
    """

    def __init__(self, group_data):

        D = group_data["diffusion_profiles"]

        C = group_data["concentrations"]

        # Normalise diffusion coefficient.
        D_normalised = (
            D - D_MEAN
        ) / D_SCALE

        self.branch = torch.tensor(
            D_normalised,
            dtype=torch.float32
        )

        self.targets = torch.tensor(
            C.reshape(len(C), -1),
            dtype=torch.float32
        )

    def __len__(self):

        return len(self.branch)

    def __getitem__(self, index):

        return (
            self.branch[index],
            self.targets[index]
        )


# ============================================================
# 9. DEEPONET NETWORK
# ============================================================

class MLPEncoder(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden_dim,
        latent_dim,
        hidden_layers
    ):

        super().__init__()

        layers = []

        current_dim = input_dim

        for _ in range(hidden_layers):

            layers.append(
                nn.Linear(
                    current_dim,
                    hidden_dim
                )
            )

            layers.append(nn.Tanh())

            current_dim = hidden_dim

        layers.append(
            nn.Linear(
                current_dim,
                latent_dim
            )
        )

        self.network = nn.Sequential(*layers)

    def forward(self, x):

        return self.network(x)


class DeepONet(nn.Module):

    def __init__(self):

        super().__init__()

        self.branch = MLPEncoder(
            input_dim=NUM_X,
            hidden_dim=LATENT_DIM,
            latent_dim=LATENT_DIM,
            hidden_layers=HIDDEN_LAYERS
        )

        self.trunk = MLPEncoder(
            input_dim=2,
            hidden_dim=LATENT_DIM,
            latent_dim=LATENT_DIM,
            hidden_layers=HIDDEN_LAYERS
        )

        self.bias = nn.Parameter(
            torch.zeros(1)
        )

    def forward(self, branch_input, trunk_input):

        branch_output = self.branch(
            branch_input
        )

        trunk_output = self.trunk(
            trunk_input
        )

        # [profile_batch, latent_dim]
        # multiplied by
        # [number_of_coordinates, latent_dim]

        prediction = torch.einsum(
            "bp,np->bn",
            branch_output,
            trunk_output
        )

        return prediction + self.bias


# ============================================================
# 10. EVALUATION
# ============================================================

def evaluate(model, loader, trunk_tensor):

    model.eval()

    squared_error = 0.0
    absolute_error = 0.0
    total = 0

    predictions_all = []
    targets_all = []

    with torch.no_grad():

        trunk = trunk_tensor.to(DEVICE)

        for branch, targets in loader:

            branch = branch.to(DEVICE)
            targets = targets.to(DEVICE)

            predictions = model(
                branch,
                trunk
            )

            squared_error += torch.sum(
                (predictions - targets) ** 2
            ).item()

            absolute_error += torch.sum(
                torch.abs(predictions - targets)
            ).item()

            total += targets.numel()

            predictions_all.append(
                predictions.cpu().numpy()
            )

            targets_all.append(
                targets.cpu().numpy()
            )

    predictions_all = np.concatenate(
        predictions_all,
        axis=0
    )

    targets_all = np.concatenate(
        targets_all,
        axis=0
    )

    mse = squared_error / total
    mae = absolute_error / total

    relative_l2 = (
        np.linalg.norm(
            predictions_all - targets_all
        )
        / np.linalg.norm(targets_all)
    )

    return {
        "mse": float(mse),
        "mae": float(mae),
        "relative_l2": float(relative_l2),
        "predictions": predictions_all,
        "targets": targets_all
    }


# ============================================================
# 11. TRAINING
# ============================================================

def train_one_seed(seed, data, trunk_tensor):

    print("\n" + "=" * 75)
    print(f"TRAINING DEEPONET | SEED {seed}")
    print("=" * 75)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.xpu.manual_seed(seed)

    train_dataset = ProfileDataset(
        data["train"]
    )

    validation_dataset = ProfileDataset(
        data["validation"]
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=PROFILE_BATCH_SIZE,
        shuffle=True,
        generator=generator
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=PROFILE_BATCH_SIZE,
        shuffle=False
    )

    model = DeepONet().to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    loss_function = nn.MSELoss()

    best_validation_loss = float("inf")
    best_state = None

    history = []

    torch.xpu.synchronize()

    start_time = time.perf_counter()

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0
        samples_seen = 0

        trunk = trunk_tensor.to(DEVICE)

        for branch, targets in train_loader:

            branch = branch.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad()

            predictions = model(
                branch,
                trunk
            )

            loss = loss_function(
                predictions,
                targets
            )

            loss.backward()

            optimizer.step()

            batch_profiles = branch.size(0)

            running_loss += (
                loss.item() * batch_profiles
            )

            samples_seen += batch_profiles

        train_loss = running_loss / samples_seen

        validation_result = evaluate(
            model,
            validation_loader,
            trunk_tensor
        )

        validation_loss = validation_result["mse"]

        history.append({
            "seed": seed,
            "epoch": epoch + 1,
            "training_mse": train_loss,
            "validation_mse": validation_loss
        })

        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss

            best_state = copy.deepcopy(
                model.state_dict()
            )

        if (epoch + 1) % 25 == 0:

            print(
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Train MSE: {train_loss:.7e} | "
                f"Validation MSE: {validation_loss:.7e}"
            )

    torch.xpu.synchronize()

    training_time = time.perf_counter() - start_time

    if best_state is None:
        raise RuntimeError("No checkpoint was selected.")

    model.load_state_dict(best_state)

    torch.save(
        {
            "seed": seed,
            "model_state_dict": model.state_dict(),
            "latent_dim": LATENT_DIM,
            "hidden_layers": HIDDEN_LAYERS
        },
        f"{OUTPUT_DIR}/best_model_seed_{seed}.pt"
    )

    print(
        f"\nBest validation MSE: {best_validation_loss:.8e}"
    )

    print(
        f"Training time: {training_time:.2f} seconds"
    )

    return (
        model,
        history,
        training_time,
        best_validation_loss
    )


# ============================================================
# 12. SAVE VISUALISATIONS
# ============================================================

def save_prediction_figure(
    regime,
    result,
    seed
):

    actual = result["targets"][0].reshape(
        NUM_T, NUM_X
    )

    predicted = result["predictions"][0].reshape(
        NUM_T, NUM_X
    )

    error = np.abs(
        predicted - actual
    )

    fig, axes = plt.subplots(
        1, 3,
        figsize=(17, 5)
    )

    plots = [
        (actual, "Reference"),
        (predicted, "DeepONet prediction"),
        (error, "Absolute error")
    ]

    for ax, (values, title) in zip(
        axes, plots
    ):

        contour = ax.contourf(
            x_grid,
            t_grid,
            values,
            levels=30
        )

        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("t")

        fig.colorbar(
            contour,
            ax=ax
        )

    fig.suptitle(
        f"DeepONet: {regime} | Seed {seed}"
    )

    fig.tight_layout()

    fig.savefig(
        f"{FIGURE_DIR}/{regime}.png",
        dpi=300
    )

    plt.close(fig)


def plot_training_history(histories):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5)
    )

    for seed in SEEDS:

        rows = [
            row for row in histories
            if row["seed"] == seed
        ]

        epochs = [
            row["epoch"] for row in rows
        ]

        train = [
            row["training_mse"] for row in rows
        ]

        validation = [
            row["validation_mse"] for row in rows
        ]

        axes[0].plot(
            epochs,
            train,
            label=f"Seed {seed}"
        )

        axes[1].plot(
            epochs,
            validation,
            label=f"Seed {seed}"
        )

    axes[0].set_title("Training MSE")
    axes[1].set_title("Validation MSE")

    for ax in axes:

        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE")
        ax.set_yscale("log")
        ax.legend()
        ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        f"{FIGURE_DIR}/training_history.png",
        dpi=300
    )

    plt.close(fig)


# ============================================================
# 13. CSV UTILITIES
# ============================================================

def save_csv(path, rows):

    if not rows:
        return

    with open(
        path,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def create_summary(results):

    summary = []

    metrics = [
        "test_mse",
        "test_mae",
        "relative_l2_error",
        "training_time_seconds"
    ]

    for regime in REGIMES:

        rows = [
            row for row in results
            if row["regime"] == regime
        ]

        for metric in metrics:

            values = np.asarray([
                row[metric] for row in rows
            ])

            summary.append({
                "regime": regime,
                "metric": metric,
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1))
            })

    return summary


def plot_generalisation(summary):

    means = []
    deviations = []

    for regime in REGIMES:

        row = next(
            item for item in summary
            if item["regime"] == regime
            and item["metric"] == "relative_l2_error"
        )

        means.append(row["mean"])
        deviations.append(row["std"])

    plt.figure(figsize=(10, 6))

    plt.bar(
        REGIMES,
        means,
        yerr=deviations,
        capsize=5
    )

    plt.ylabel("Relative L2 error")
    plt.xlabel("Evaluation regime")
    plt.title("DeepONet Generalisation Performance")

    plt.xticks(
        rotation=15,
        ha="right"
    )

    plt.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        f"{FIGURE_DIR}/generalisation_comparison.png",
        dpi=300
    )

    plt.close()


# ============================================================
# 14. MAIN EXPERIMENT
# ============================================================

def main():

    print("\nGenerating reference solutions...")

    data = generate_all_data()

    # Save generated reference data.
    np.savez_compressed(
        f"{OUTPUT_DIR}/deeponet_dataset.npz",
        x=x_grid,
        trunk_coordinates=trunk_coordinates,
        **{
            f"{name}_concentrations": group["concentrations"]
            for name, group in data.items()
        },
        **{
            f"{name}_diffusion_profiles": group["diffusion_profiles"]
            for name, group in data.items()
        }
    )

    trunk_tensor = torch.tensor(
        trunk_coordinates,
        dtype=torch.float32
    )

    all_results = []
    all_histories = []
    all_profile_results = []

    for seed in SEEDS:

        model, history, training_time, best_val = (
            train_one_seed(
                seed,
                data,
                trunk_tensor
            )
        )

        all_histories.extend(history)

        for regime in REGIMES:

            print(
                f"\nEvaluating {regime} | Seed {seed}"
            )

            dataset = ProfileDataset(
                data[regime]
            )

            loader = DataLoader(
                dataset,
                batch_size=PROFILE_BATCH_SIZE,
                shuffle=False
            )

            result = evaluate(
                model,
                loader,
                trunk_tensor
            )

            all_results.append({
                "seed": seed,
                "regime": regime,
                "test_mse": result["mse"],
                "test_mae": result["mae"],
                "relative_l2_error": result["relative_l2"],
                "training_time_seconds": training_time,
                "best_validation_mse": best_val
            })

            for index, error in enumerate(
                np.linalg.norm(
                    result["predictions"] - result["targets"],
                    axis=1
                ) / np.linalg.norm(
                    result["targets"],
                    axis=1
                )
            ):

                a, b, c = data[regime]["parameters"][index]

                all_profile_results.append({
                    "seed": seed,
                    "regime": regime,
                    "profile_index": index,
                    "a": float(a),
                    "b": float(b),
                    "c": float(c),
                    "relative_l2_error": float(error)
                })

            print(
                f"Test MSE: {result['mse']:.8e} | "
                f"MAE: {result['mae']:.8e} | "
                f"Relative L2: {result['relative_l2']:.6f}"
            )

            if seed == SEEDS[0]:

                save_prediction_figure(
                    regime,
                    result,
                    seed
                )

    summary = create_summary(all_results)

    save_csv(
        f"{OUTPUT_DIR}/individual_results.csv",
        all_results
    )

    save_csv(
        f"{OUTPUT_DIR}/summary.csv",
        summary
    )

    save_csv(
        f"{OUTPUT_DIR}/training_history.csv",
        all_histories
    )

    save_csv(
        f"{OUTPUT_DIR}/per_profile_results.csv",
        all_profile_results
    )

    plot_training_history(all_histories)
    plot_generalisation(summary)

    print("\n" + "=" * 75)
    print("FINAL DEEPONET RESULTS")
    print("=" * 75)

    for row in summary:

        if row["metric"] == "relative_l2_error":

            print(
                f"{row['regime']:28s} | "
                f"{row['mean']:.6f} +/- {row['std']:.6f}"
            )

    print("\nEXPERIMENT COMPLETED")
    print("Training seeds:", SEEDS)
    print("Evaluation regimes:", len(REGIMES))
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
