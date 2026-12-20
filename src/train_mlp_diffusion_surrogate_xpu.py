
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

OUTPUT_DIR = "results/mlp_diffusion_surrogate_xpu"
FIGURE_DIR = f"{OUTPUT_DIR}/figures"

os.makedirs(FIGURE_DIR, exist_ok=True)

DEVICE = torch.device("xpu")

SEED = 42

NUM_PROFILES = 80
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

# Diffusion parameter ranges.
A_MIN = 0.085
A_MAX = 0.115

B_MIN = -0.025
B_MAX = 0.025

C_MIN = -0.025
C_MAX = 0.025

# Normalisation scales for input features.
A_SCALE = 0.1
B_SCALE = 0.05
C_SCALE = 0.05


# ============================================================
# 2. DEVICE CHECK AND REPRODUCIBILITY
# ============================================================

if not torch.xpu.is_available():
    raise RuntimeError("Intel XPU is unavailable.")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.xpu.manual_seed(SEED)

print("=" * 70)
print("MLP DIFFUSION SCIENTIFIC SURROGATE")
print("=" * 70)

print("PyTorch:", torch.__version__)
print("Device:", DEVICE)
print("GPU:", torch.xpu.get_device_name(0))


# ============================================================
# 3. DIFFUSION COEFFICIENT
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
        0.0,
        1.0,
        NUM_X,
        dtype=np.float64
    )

    dx = x[1] - x[0]

    D = diffusion_profile(x, a, b, c)

    if np.min(D) <= 0:
        raise ValueError("Diffusion coefficient must be positive.")

    # Face-centred diffusion coefficient.
    D_faces = 0.5 * (D[:-1] + D[1:])

    # Explicit finite-volume stability limit.
    D_max = np.max(D)

    dt_limit = 0.4 * dx**2 / D_max

    num_steps = int(np.ceil(FINAL_TIME / dt_limit))

    dt = FINAL_TIME / num_steps

    # Uniformly distributed output times.
    output_steps = np.linspace(
        0,
        num_steps,
        NUM_T,
        dtype=int
    )

    # Initial concentration.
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

        # Conservative flux.
        flux = (
            D_faces
            * (concentration[1:] - concentration[:-1])
            / dx
        )

        # Divergence of flux.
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

    t = np.linspace(
        0.0,
        FINAL_TIME,
        NUM_T,
        dtype=np.float32
    )

    snapshots = np.asarray(
        snapshots,
        dtype=np.float32
    )

    if snapshots.shape != (NUM_T, NUM_X):
        raise RuntimeError(
            f"Unexpected solver output shape: {snapshots.shape}"
        )

    return (
        x.astype(np.float32),
        t,
        snapshots,
        D.astype(np.float32)
    )


# ============================================================
# 5. GENERATE PROFILE DATASET
# ============================================================

def generate_dataset():

    print("\nGenerating diffusion profiles...")

    rng = np.random.default_rng(SEED)

    profiles = []

    for index in range(NUM_PROFILES):

        a = rng.uniform(A_MIN, A_MAX)
        b = rng.uniform(B_MIN, B_MAX)
        c = rng.uniform(C_MIN, C_MAX)

        profiles.append((a, b, c))

    x_grid = None
    t_grid = None

    # Store complete concentration fields per profile.
    all_concentrations = []
    all_diffusion_profiles = []

    for index, (a, b, c) in enumerate(profiles, start=1):

        x, t, C, D = solve_diffusion(a, b, c)

        x_grid = x
        t_grid = t

        all_concentrations.append(C)
        all_diffusion_profiles.append(D)

        if index % 10 == 0:

            print(
                f"Generated {index}/{NUM_PROFILES} profiles"
            )

    all_concentrations = np.asarray(
        all_concentrations,
        dtype=np.float32
    )

    all_diffusion_profiles = np.asarray(
        all_diffusion_profiles,
        dtype=np.float32
    )

    parameters = np.asarray(
        profiles,
        dtype=np.float32
    )

    np.savez_compressed(
        f"{OUTPUT_DIR}/diffusion_surrogate_dataset.npz",
        x=x_grid,
        t=t_grid,
        parameters=parameters,
        concentrations=all_concentrations,
        diffusion_profiles=all_diffusion_profiles
    )

    print("\nDataset generated.")

    print("Profiles:", len(profiles))
    print("Concentration shape:", all_concentrations.shape)
    print("Diffusion shape:", all_diffusion_profiles.shape)

    return (
        x_grid,
        t_grid,
        parameters,
        all_concentrations,
        all_diffusion_profiles
    )


# ============================================================
# 6. SPLIT BY PROFILE
# ============================================================

def split_profiles(parameters, concentrations):

    rng = np.random.default_rng(SEED + 1)

    indices = rng.permutation(NUM_PROFILES)

    train_indices = indices[
        :NUM_TRAIN_PROFILES
    ]

    validation_indices = indices[
        NUM_TRAIN_PROFILES:
        NUM_TRAIN_PROFILES + NUM_VALIDATION_PROFILES
    ]

    test_indices = indices[
        NUM_TRAIN_PROFILES + NUM_VALIDATION_PROFILES:
    ]

    assert len(train_indices) == NUM_TRAIN_PROFILES
    assert len(validation_indices) == NUM_VALIDATION_PROFILES
    assert len(test_indices) == NUM_TEST_PROFILES

    print("\nProfile split:")
    print("Training:", len(train_indices))
    print("Validation:", len(validation_indices))
    print("Testing:", len(test_indices))

    return train_indices, validation_indices, test_indices


# ============================================================
# 7. BUILD SUPERVISED INPUTS
# ============================================================

def build_samples(
    indices,
    x_grid,
    t_grid,
    parameters,
    concentrations
):

    X_list = []
    Y_list = []

    for profile_index in indices:

        a, b, c = parameters[profile_index]

        C = concentrations[profile_index]

        # Shape: (NUM_T, NUM_X)
        X, T = np.meshgrid(
            x_grid,
            t_grid,
            indexing="xy"
        )

        # Each row contains:
        # x, t, normalised a, normalised b, normalised c.

        features = np.column_stack([
            X.reshape(-1),
            T.reshape(-1),

            np.full(X.size, a / A_SCALE),
            np.full(X.size, b / B_SCALE),
            np.full(X.size, c / C_SCALE)
        ])

        targets = C.reshape(-1, 1)

        X_list.append(features)
        Y_list.append(targets)

    X_all = np.concatenate(X_list).astype(np.float32)

    Y_all = np.concatenate(Y_list).astype(np.float32)

    return X_all, Y_all


# ============================================================
# 8. MLP MODEL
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
            nn.Linear(HIDDEN_SIZE, 1)
        )

        self.network = nn.Sequential(*layers)

    def forward(self, x):

        return self.network(x)


# ============================================================
# 9. EVALUATION
# ============================================================

def evaluate(model, loader, loss_function):

    model.eval()

    total_squared_error = 0.0
    total_absolute_error = 0.0
    total_samples = 0

    with torch.no_grad():

        for inputs, targets in loader:

            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            predictions = model(inputs)

            squared_error = torch.sum(
                (predictions - targets) ** 2
            ).item()

            absolute_error = torch.sum(
                torch.abs(predictions - targets)
            ).item()

            total_squared_error += squared_error
            total_absolute_error += absolute_error

            total_samples += targets.numel()

    mse = total_squared_error / total_samples

    mae = total_absolute_error / total_samples

    return mse, mae


# ============================================================
# 10. TRAINING
# ============================================================

def train_model(
    X_train,
    Y_train,
    X_validation,
    Y_validation
):

    train_dataset = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(Y_train)
    )

    validation_dataset = TensorDataset(
        torch.from_numpy(X_validation),
        torch.from_numpy(Y_validation)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=False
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

    print("\nStarting MLP training...")

    torch.xpu.synchronize()

    start_time = time.perf_counter()

    for epoch in range(EPOCHS):

        model.train()

        epoch_loss = 0.0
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

            epoch_loss += loss.item() * batch_size
            samples_seen += batch_size

        train_loss = epoch_loss / samples_seen

        validation_mse, validation_mae = evaluate(
            model,
            validation_loader,
            loss_function
        )

        history.append({
            "epoch": epoch + 1,
            "training_mse": train_loss,
            "validation_mse": validation_mse,
            "validation_mae": validation_mae
        })

        if validation_mse < best_validation_loss:

            best_validation_loss = validation_mse

            best_state = copy.deepcopy(
                model.state_dict()
            )

        if (epoch + 1) % 25 == 0:

            print(
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Train MSE: {train_loss:.8e} | "
                f"Validation MSE: {validation_mse:.8e}"
            )

    torch.xpu.synchronize()

    training_time = time.perf_counter() - start_time

    if best_state is None:
        raise RuntimeError("No valid model checkpoint was produced.")

    model.load_state_dict(best_state)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_size": 5,
            "hidden_size": HIDDEN_SIZE,
            "hidden_layers": NUM_HIDDEN_LAYERS,
            "seed": SEED
        },
        f"{OUTPUT_DIR}/best_model.pt"
    )

    return (
        model,
        history,
        training_time,
        best_validation_loss
    )


# ============================================================
# 11. TEST ON UNSEEN PROFILES
# ============================================================

def test_model(
    model,
    X_test,
    Y_test,
    test_indices,
    parameters,
    x_grid,
    t_grid,
    concentrations
):

    model.eval()

    test_dataset = TensorDataset(
        torch.from_numpy(X_test),
        torch.from_numpy(Y_test)
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    test_mse, test_mae = evaluate(
        model,
        test_loader,
        nn.MSELoss()
    )

    # Global relative L2 error.
    predictions = []

    with torch.no_grad():

        for inputs, _ in test_loader:

            inputs = inputs.to(DEVICE)

            output = model(inputs)

            predictions.append(
                output.cpu().numpy()
            )

    predictions = np.concatenate(
        predictions,
        axis=0
    )

    relative_l2 = (
        np.linalg.norm(predictions - Y_test)
        / np.linalg.norm(Y_test)
    )

    print("\nTEST RESULTS")
    print("=" * 60)
    print(f"Test MSE: {test_mse:.8e}")
    print(f"Test MAE: {test_mae:.8e}")
    print(f"Relative L2 error: {relative_l2:.8f}")

    # Evaluate each unseen profile separately.
    per_profile_results = []

    samples_per_profile = NUM_X * NUM_T

    for position, profile_index in enumerate(test_indices):

        start = position * samples_per_profile
        end = start + samples_per_profile

        predicted_field = predictions[start:end].reshape(
            NUM_T, NUM_X
        )

        true_field = Y_test[start:end].reshape(
            NUM_T, NUM_X
        )

        profile_mse = np.mean(
            (predicted_field - true_field) ** 2
        )

        profile_relative_l2 = (
            np.linalg.norm(predicted_field - true_field)
            / np.linalg.norm(true_field)
        )

        a, b, c = parameters[profile_index]

        per_profile_results.append({
            "profile_id": int(profile_index),
            "a": float(a),
            "b": float(b),
            "c": float(c),
            "test_mse": float(profile_mse),
            "relative_l2_error": float(profile_relative_l2)
        })

    return (
        test_mse,
        test_mae,
        float(relative_l2),
        predictions,
        per_profile_results
    )


# ============================================================
# 12. VISUALISE HELD-OUT PROFILE
# ============================================================

def save_prediction_figure(
    predictions,
    Y_test,
    test_indices,
    parameters,
    concentrations,
    x_grid,
    t_grid
):

    # First unseen test profile.
    profile_position = 0

    start = profile_position * NUM_X * NUM_T
    end = start + NUM_X * NUM_T

    predicted = predictions[start:end].reshape(
        NUM_T, NUM_X
    )

    actual = Y_test[start:end].reshape(
        NUM_T, NUM_X
    )

    error = np.abs(predicted - actual)

    X, T = np.meshgrid(
        x_grid,
        t_grid,
        indexing="xy"
    )

    fig, axes = plt.subplots(
        1, 3,
        figsize=(18, 5)
    )

    first = axes[0].contourf(
        X, T, actual,
        levels=30
    )

    axes[0].set_title("Numerical reference")
    axes[0].set_xlabel("Position x")
    axes[0].set_ylabel("Time t")

    fig.colorbar(first, ax=axes[0])

    second = axes[1].contourf(
        X, T, predicted,
        levels=30
    )

    axes[1].set_title("MLP prediction")
    axes[1].set_xlabel("Position x")
    axes[1].set_ylabel("Time t")

    fig.colorbar(second, ax=axes[1])

    third = axes[2].contourf(
        X, T, error,
        levels=30
    )

    axes[2].set_title("Absolute error")
    axes[2].set_xlabel("Position x")
    axes[2].set_ylabel("Time t")

    fig.colorbar(third, ax=axes[2])

    fig.suptitle(
        "MLP Diffusion Surrogate on an Unseen Profile"
    )

    fig.tight_layout()

    fig.savefig(
        f"{FIGURE_DIR}/heldout_prediction.png",
        dpi=300
    )

    plt.close(fig)

    # Concentration curves at selected times.
    selected_times = [0, NUM_T // 4, NUM_T // 2, NUM_T - 1]

    plt.figure(figsize=(9, 6))

    for time_index in selected_times:

        plt.plot(
            x_grid,
            actual[time_index],
            label=f"Reference t={t_grid[time_index]:.2f}"
        )

        plt.plot(
            x_grid,
            predicted[time_index],
            "--",
            label=f"MLP t={t_grid[time_index]:.2f}"
        )

    plt.xlabel("Position x")
    plt.ylabel("Concentration")
    plt.title("Reference vs MLP at Selected Times")

    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        f"{FIGURE_DIR}/concentration_slices.png",
        dpi=300
    )

    plt.close()


# ============================================================
# 13. SAVE TRAINING HISTORY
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


# ============================================================
# 14. MAIN
# ============================================================

def main():

    (
        x_grid,
        t_grid,
        parameters,
        concentrations,
        diffusion_profiles
    ) = generate_dataset()

    (
        train_indices,
        validation_indices,
        test_indices
    ) = split_profiles(
        parameters,
        concentrations
    )

    X_train, Y_train = build_samples(
        train_indices,
        x_grid,
        t_grid,
        parameters,
        concentrations
    )

    X_validation, Y_validation = build_samples(
        validation_indices,
        x_grid,
        t_grid,
        parameters,
        concentrations
    )

    X_test, Y_test = build_samples(
        test_indices,
        x_grid,
        t_grid,
        parameters,
        concentrations
    )

    print("\nSample counts:")
    print("Training:", len(X_train))
    print("Validation:", len(X_validation))
    print("Testing:", len(X_test))

    (
        model,
        history,
        training_time,
        best_validation_loss
    ) = train_model(
        X_train,
        Y_train,
        X_validation,
        Y_validation
    )

    (
        test_mse,
        test_mae,
        relative_l2,
        predictions,
        profile_results
    ) = test_model(
        model,
        X_test,
        Y_test,
        test_indices,
        parameters,
        x_grid,
        t_grid,
        concentrations
    )

    # Save results.
    save_csv(
        f"{OUTPUT_DIR}/training_history.csv",
        history
    )

    save_csv(
        f"{OUTPUT_DIR}/per_profile_results.csv",
        profile_results
    )

    summary = [
        {
            "metric": "test_mse",
            "value": test_mse
        },
        {
            "metric": "test_mae",
            "value": test_mae
        },
        {
            "metric": "relative_l2_error",
            "value": relative_l2
        },
        {
            "metric": "best_validation_mse",
            "value": best_validation_loss
        },
        {
            "metric": "training_time_seconds",
            "value": training_time
        },
        {
            "metric": "parameter_count",
            "value": sum(
                p.numel() for p in model.parameters()
            )
        }
    ]

    save_csv(
        f"{OUTPUT_DIR}/summary.csv",
        summary
    )

    # Training history plot.
    epochs = [row["epoch"] for row in history]

    train_losses = [
        row["training_mse"] for row in history
    ]

    validation_losses = [
        row["validation_mse"] for row in history
    ]

    plt.figure(figsize=(9, 5))

    plt.plot(
        epochs,
        train_losses,
        label="Training MSE"
    )

    plt.plot(
        epochs,
        validation_losses,
        label="Validation MSE"
    )

    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title("MLP Surrogate Training History")

    plt.yscale("log")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        f"{FIGURE_DIR}/training_history.png",
        dpi=300
    )

    plt.close()

    save_prediction_figure(
        predictions,
        Y_test,
        test_indices,
        parameters,
        concentrations,
        x_grid,
        t_grid
    )

    print("\n" + "=" * 70)
    print("MLP SURROGATE EXPERIMENT COMPLETED")
    print("=" * 70)

    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Training time: {training_time:.2f} seconds")
    print(f"Test relative L2: {relative_l2:.6f}")

    print("Results:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
