
import os
import csv
import copy
import time
import random

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


# ============================================================
# 1. CONFIGURATION
# ============================================================

OUTPUT_DIR = "results/mlp_surrogate_generalization_xpu"
FIGURE_DIR = f"{OUTPUT_DIR}/figures"

os.makedirs(FIGURE_DIR, exist_ok=True)

DEVICE = torch.device("xpu")

SEEDS = [21, 42, 123, 456, 789]

NUM_TRAIN_PROFILES = 60
NUM_VALIDATION_PROFILES = 10
NUM_TEST_PROFILES = 10

NUM_X = 101
NUM_T = 51

FINAL_TIME = 1.0

EPOCHS = 300
BATCH_SIZE = 4096
LEARNING_RATE = 0.001

HIDDEN_SIZE = 128
NUM_HIDDEN_LAYERS = 4

# Training parameter ranges.
TRAIN_A = (0.085, 0.115)
TRAIN_B = (-0.025, 0.025)
TRAIN_C = (-0.025, 0.025)

# Input normalisation scales.
A_SCALE = 0.1
B_SCALE = 0.05
C_SCALE = 0.05

# Number of profiles in each evaluation regime.
NUM_PROFILES_PER_TEST = 10

# Reproducible profile generation.
DATASET_SEED = 2026


# ============================================================
# 2. DEVICE CHECK
# ============================================================

if not torch.xpu.is_available():
    raise RuntimeError("Intel XPU is unavailable.")

print("=" * 75)
print("MLP SURROGATE GENERALISATION EXPERIMENT")
print("=" * 75)

print("PyTorch:", torch.__version__)
print("Device:", DEVICE)
print("GPU:", torch.xpu.get_device_name(0))

print("\nTraining parameter ranges:")
print("a:", TRAIN_A)
print("b:", TRAIN_B)
print("c:", TRAIN_C)


# ============================================================
# 3. DIFFUSION PROFILE
# ============================================================

def diffusion_profile(x, a, b, c):

    return (
        a
        + b * np.sin(2.0 * np.pi * x)
        + c * np.cos(2.0 * np.pi * x)
    )


# ============================================================
# 4. NUMERICAL REFERENCE SOLVER
# ============================================================

def solve_diffusion(a, b, c):

    x = np.linspace(
        0.0, 1.0, NUM_X,
        dtype=np.float64
    )

    dx = x[1] - x[0]

    D = diffusion_profile(x, a, b, c)

    if np.min(D) <= 0:
        raise ValueError(
            f"Non-positive diffusion coefficient: {np.min(D)}"
        )

    # Face-centred diffusion coefficient.
    D_faces = 0.5 * (D[:-1] + D[1:])

    # Explicit finite-volume stability condition.
    dt_limit = 0.4 * dx**2 / np.max(D)

    num_steps = int(np.ceil(FINAL_TIME / dt_limit))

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

            snapshots.append(concentration.copy())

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
            f"Unexpected reference shape: {snapshots.shape}"
        )

    return (
        x.astype(np.float32),
        snapshots,
        D.astype(np.float32)
    )


# ============================================================
# 5. GENERATE PROFILE PARAMETERS
# ============================================================

def generate_parameters(
    rng,
    count,
    a_range,
    b_range,
    c_range
):

    parameters = []

    for _ in range(count):

        a = rng.uniform(*a_range)
        b = rng.uniform(*b_range)
        c = rng.uniform(*c_range)

        # Verify the complete profile remains positive.
        x_check = np.linspace(0.0, 1.0, 1001)

        D_check = diffusion_profile(
            x_check, a, b, c
        )

        if np.min(D_check) <= 0:
            raise ValueError(
                "Generated an invalid diffusion profile."
            )

        parameters.append([a, b, c])

    return np.asarray(parameters, dtype=np.float32)


# ============================================================
# 6. GENERATE REFERENCE DATA
# ============================================================

def generate_profile_bank(
    name,
    parameters,
    x_grid
):

    print(f"\nGenerating {name} profiles...")

    concentrations = []
    diffusion_profiles = []

    for index, (a, b, c) in enumerate(
        parameters, start=1
    ):

        x, C, D = solve_diffusion(a, b, c)

        concentrations.append(C)
        diffusion_profiles.append(D)

        if index % 10 == 0 or index == len(parameters):

            print(
                f"{name}: {index}/{len(parameters)}"
            )

    return {
        "parameters": parameters,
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

    rng = np.random.default_rng(DATASET_SEED)

    # Training and validation use the original distribution.
    train_parameters = generate_parameters(
        rng,
        NUM_TRAIN_PROFILES,
        TRAIN_A,
        TRAIN_B,
        TRAIN_C
    )

    validation_parameters = generate_parameters(
        rng,
        NUM_VALIDATION_PROFILES,
        TRAIN_A,
        TRAIN_B,
        TRAIN_C
    )

    # Regime 1: unseen profiles within training ranges.
    interpolation_parameters = generate_parameters(
        rng,
        NUM_PROFILES_PER_TEST,
        TRAIN_A,
        TRAIN_B,
        TRAIN_C
    )

    # Regime 2: extrapolation in mean diffusion coefficient.
    mean_extrapolation_parameters = generate_parameters(
        rng,
        NUM_PROFILES_PER_TEST,
        (0.125, 0.140),
        TRAIN_B,
        TRAIN_C
    )

    # Regime 3: stronger spatial variation.
    variation_extrapolation_parameters = generate_parameters(
        rng,
        NUM_PROFILES_PER_TEST,
        TRAIN_A,
        (-0.040, 0.040),
        (-0.040, 0.040)
    )

    # Regime 4: mean and spatial variation both extrapolate.
    combined_extrapolation_parameters = generate_parameters(
        rng,
        NUM_PROFILES_PER_TEST,
        (0.125, 0.140),
        (-0.040, 0.040),
        (-0.040, 0.040)
    )

    x_grid = np.linspace(
        0.0, 1.0, NUM_X,
        dtype=np.float32
    )

    print("\nGenerating numerical reference solutions.")
    print("This stage may take a few minutes.")

    data = {}

    data["train"] = generate_profile_bank(
        "Training",
        train_parameters,
        x_grid
    )

    data["validation"] = generate_profile_bank(
        "Validation",
        validation_parameters,
        x_grid
    )

    data["interpolation"] = generate_profile_bank(
        "Interpolation",
        interpolation_parameters,
        x_grid
    )

    data["mean_extrapolation"] = generate_profile_bank(
        "Mean extrapolation",
        mean_extrapolation_parameters,
        x_grid
    )

    data["variation_extrapolation"] = generate_profile_bank(
        "Variation extrapolation",
        variation_extrapolation_parameters,
        x_grid
    )

    data["combined_extrapolation"] = generate_profile_bank(
        "Combined extrapolation",
        combined_extrapolation_parameters,
        x_grid
    )

    np.savez_compressed(
        f"{OUTPUT_DIR}/generalization_dataset.npz",
        x=x_grid,
        train_parameters=data["train"]["parameters"],
        validation_parameters=data["validation"]["parameters"],
        interpolation_parameters=data["interpolation"]["parameters"],
        mean_extrapolation_parameters=data["mean_extrapolation"]["parameters"],
        variation_extrapolation_parameters=data["variation_extrapolation"]["parameters"],
        combined_extrapolation_parameters=data["combined_extrapolation"]["parameters"]
    )

    return x_grid, data


# ============================================================
# 7. BUILD SUPERVISED SAMPLES
# ============================================================

def build_samples(profile_data, x_grid):

    parameters = profile_data["parameters"]
    concentrations = profile_data["concentrations"]

    X_list = []
    Y_list = []

    t_grid = np.linspace(
        0.0, FINAL_TIME, NUM_T,
        dtype=np.float32
    )

    X, T = np.meshgrid(
        x_grid,
        t_grid,
        indexing="xy"
    )

    for index, (a, b, c) in enumerate(parameters):

        features = np.column_stack([
            X.reshape(-1),
            T.reshape(-1),
            np.full(X.size, a / A_SCALE),
            np.full(X.size, b / B_SCALE),
            np.full(X.size, c / C_SCALE)
        ])

        targets = concentrations[index].reshape(-1, 1)

        X_list.append(features)
        Y_list.append(targets)

    return (
        np.concatenate(X_list).astype(np.float32),
        np.concatenate(Y_list).astype(np.float32)
    )


# ============================================================
# 8. MLP ARCHITECTURE
# ============================================================

class DiffusionSurrogateMLP(nn.Module):

    def __init__(self):

        super().__init__()

        layers = []

        input_size = 5

        for _ in range(NUM_HIDDEN_LAYERS):

            layers.append(
                nn.Linear(input_size, HIDDEN_SIZE)
            )

            layers.append(nn.Tanh())

            input_size = HIDDEN_SIZE

        layers.append(
            nn.Linear(input_size, 1)
        )

        self.network = nn.Sequential(*layers)

    def forward(self, x):

        return self.network(x)


# ============================================================
# 9. EVALUATION
# ============================================================

def evaluate(model, loader):

    model.eval()

    squared_error = 0.0
    absolute_error = 0.0
    total = 0

    with torch.no_grad():

        for inputs, targets in loader:

            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            predictions = model(inputs)

            squared_error += torch.sum(
                (predictions - targets) ** 2
            ).item()

            absolute_error += torch.sum(
                torch.abs(predictions - targets)
            ).item()

            total += targets.numel()

    return (
        squared_error / total,
        absolute_error / total
    )


def evaluate_regime(model, profile_data, x_grid):

    X, Y = build_samples(profile_data, x_grid)

    dataset = TensorDataset(
        torch.from_numpy(X),
        torch.from_numpy(Y)
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    mse, mae = evaluate(model, loader)

    predictions = []

    model.eval()

    with torch.no_grad():

        for inputs, _ in loader:

            output = model(inputs.to(DEVICE))

            predictions.append(
                output.cpu().numpy()
            )

    predictions = np.concatenate(
        predictions,
        axis=0
    )

    relative_l2 = (
        np.linalg.norm(predictions - Y)
        / np.linalg.norm(Y)
    )

    per_profile = []

    samples_per_profile = NUM_X * NUM_T

    for index in range(len(profile_data["parameters"])):

        start = index * samples_per_profile
        end = start + samples_per_profile

        predicted = predictions[start:end]
        actual = Y[start:end]

        profile_relative_l2 = (
            np.linalg.norm(predicted - actual)
            / np.linalg.norm(actual)
        )

        per_profile.append(float(profile_relative_l2))

    return {
        "mse": float(mse),
        "mae": float(mae),
        "relative_l2": float(relative_l2),
        "per_profile_relative_l2": per_profile,
        "predictions": predictions,
        "targets": Y
    }


# ============================================================
# 10. TRAIN ONE MODEL
# ============================================================

def train_one_seed(
    seed,
    X_train,
    Y_train,
    X_validation,
    Y_validation
):

    print("\n" + "=" * 75)
    print(f"TRAINING SEED {seed}")
    print("=" * 75)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.xpu.manual_seed(seed)

    train_dataset = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(Y_train)
    )

    validation_dataset = TensorDataset(
        torch.from_numpy(X_validation),
        torch.from_numpy(Y_validation)
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=False,
        generator=generator
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model = DiffusionSurrogateMLP().to(DEVICE)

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

        for inputs, targets in train_loader:

            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad()

            predictions = model(inputs)

            loss = loss_function(
                predictions,
                targets
            )

            loss.backward()

            optimizer.step()

            batch_size = targets.size(0)

            running_loss += loss.item() * batch_size
            samples_seen += batch_size

        train_mse = running_loss / samples_seen

        validation_mse, validation_mae = evaluate(
            model,
            validation_loader
        )

        history.append({
            "seed": seed,
            "epoch": epoch + 1,
            "training_mse": train_mse,
            "validation_mse": validation_mse
        })

        if validation_mse < best_validation_loss:

            best_validation_loss = validation_mse

            best_state = copy.deepcopy(
                model.state_dict()
            )

        if (epoch + 1) % 25 == 0:

            print(
                f"Seed {seed} | "
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Train MSE: {train_mse:.7e} | "
                f"Validation MSE: {validation_mse:.7e}"
            )

    torch.xpu.synchronize()

    training_time = time.perf_counter() - start_time

    if best_state is None:
        raise RuntimeError("No best checkpoint was produced.")

    model.load_state_dict(best_state)

    torch.save(
        {
            "seed": seed,
            "model_state_dict": model.state_dict(),
            "input_size": 5,
            "hidden_size": HIDDEN_SIZE,
            "hidden_layers": NUM_HIDDEN_LAYERS
        },
        f"{OUTPUT_DIR}/best_model_seed_{seed}.pt"
    )

    return model, history, training_time, best_validation_loss


# ============================================================
# 11. RUN ALL EVALUATION REGIMES
# ============================================================

def run_experiment():

    x_grid, data = generate_all_data()

    print("\nBuilding training and validation samples...")

    X_train, Y_train = build_samples(
        data["train"], x_grid
    )

    X_validation, Y_validation = build_samples(
        data["validation"], x_grid
    )

    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_validation))

    regimes = [
        "interpolation",
        "mean_extrapolation",
        "variation_extrapolation",
        "combined_extrapolation"
    ]

    all_results = []
    all_histories = []
    all_profile_results = []

    for seed in SEEDS:

        model, history, training_time, best_val = train_one_seed(
            seed,
            X_train,
            Y_train,
            X_validation,
            Y_validation
        )

        all_histories.extend(history)

        for regime in regimes:

            print(f"\nEvaluating {regime} | Seed {seed}")

            result = evaluate_regime(
                model,
                data[regime],
                x_grid
            )

            row = {
                "seed": seed,
                "regime": regime,
                "test_mse": result["mse"],
                "test_mae": result["mae"],
                "relative_l2_error": result["relative_l2"],
                "training_time_seconds": training_time,
                "best_validation_mse": best_val
            }

            all_results.append(row)

            for profile_index, error in enumerate(
                result["per_profile_relative_l2"]
            ):

                a, b, c = data[regime]["parameters"][profile_index]

                all_profile_results.append({
                    "seed": seed,
                    "regime": regime,
                    "profile_index": profile_index,
                    "a": float(a),
                    "b": float(b),
                    "c": float(c),
                    "relative_l2_error": error
                })

            print(
                f"Test MSE: {result['mse']:.8e} | "
                f"MAE: {result['mae']:.8e} | "
                f"Relative L2: {result['relative_l2']:.6f}"
            )

            # Save the first seed's visual comparison.
            if seed == SEEDS[0]:

                save_regime_figure(
                    regime,
                    result,
                    x_grid
                )

    return all_results, all_histories, all_profile_results


# ============================================================
# 12. SAVE FIGURES
# ============================================================

def save_regime_figure(regime, result, x_grid):

    predicted = result["predictions"][0:NUM_X * NUM_T].reshape(
        NUM_T, NUM_X
    )

    actual = result["targets"][0:NUM_X * NUM_T].reshape(
        NUM_T, NUM_X
    )

    error = np.abs(predicted - actual)

    t_grid = np.linspace(
        0.0, FINAL_TIME, NUM_T
    )

    X, T = np.meshgrid(
        x_grid,
        t_grid,
        indexing="xy"
    )

    fig, axes = plt.subplots(
        1, 3,
        figsize=(17, 5)
    )

    first = axes[0].contourf(
        X, T, actual,
        levels=30
    )

    axes[0].set_title("Reference")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("t")

    fig.colorbar(first, ax=axes[0])

    second = axes[1].contourf(
        X, T, predicted,
        levels=30
    )

    axes[1].set_title("MLP prediction")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("t")

    fig.colorbar(second, ax=axes[1])

    third = axes[2].contourf(
        X, T, error,
        levels=30
    )

    axes[2].set_title("Absolute error")
    axes[2].set_xlabel("x")
    axes[2].set_ylabel("t")

    fig.colorbar(third, ax=axes[2])

    fig.suptitle(
        f"MLP Generalisation: {regime}"
    )

    fig.tight_layout()

    fig.savefig(
        f"{FIGURE_DIR}/{regime}.png",
        dpi=300
    )

    plt.close(fig)


# ============================================================
# 13. SAVE CSV FILES
# ============================================================

def save_csv(path, rows):

    if not rows:
        return

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def create_summary(results):

    summary = []

    regimes = sorted(
        set(row["regime"] for row in results)
    )

    metrics = [
        "test_mse",
        "test_mae",
        "relative_l2_error",
        "training_time_seconds"
    ]

    for regime in regimes:

        regime_rows = [
            row for row in results
            if row["regime"] == regime
        ]

        for metric in metrics:

            values = np.asarray(
                [row[metric] for row in regime_rows]
            )

            summary.append({
                "regime": regime,
                "metric": metric,
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1))
            })

    return summary


# ============================================================
# 14. PLOT GENERALISATION COMPARISON
# ============================================================

def plot_generalisation(summary):

    regimes = [
        "interpolation",
        "mean_extrapolation",
        "variation_extrapolation",
        "combined_extrapolation"
    ]

    means = []
    deviations = []

    for regime in regimes:

        row = next(
            item for item in summary
            if item["regime"] == regime
            and item["metric"] == "relative_l2_error"
        )

        means.append(row["mean"])
        deviations.append(row["std"])

    plt.figure(figsize=(10, 6))

    plt.bar(
        regimes,
        means,
        yerr=deviations,
        capsize=5
    )

    plt.ylabel("Relative L2 error")
    plt.xlabel("Evaluation regime")
    plt.title("MLP Generalisation Performance")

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
# 15. MAIN
# ============================================================

def main():

    results, histories, profile_results = run_experiment()

    summary = create_summary(results)

    save_csv(
        f"{OUTPUT_DIR}/individual_results.csv",
        results
    )

    save_csv(
        f"{OUTPUT_DIR}/summary.csv",
        summary
    )

    save_csv(
        f"{OUTPUT_DIR}/training_history.csv",
        histories
    )

    save_csv(
        f"{OUTPUT_DIR}/per_profile_results.csv",
        profile_results
    )

    plot_generalisation(summary)

    print("\n" + "=" * 75)
    print("FINAL GENERALISATION SUMMARY")
    print("=" * 75)

    for row in summary:

        if row["metric"] == "relative_l2_error":

            print(
                f"{row['regime']:28s} | "
                f"{row['mean']:.6f} +/- {row['std']:.6f}"
            )

    print("\nEXPERIMENT COMPLETED")
    print("Total model runs:", len(SEEDS))
    print("Evaluation regimes: 4")
    print("Results:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
