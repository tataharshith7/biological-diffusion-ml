
import os
import time
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn


# ============================================================
# CONFIGURATION
# ============================================================

TRUE_D = 0.1

INITIAL_D_VALUES = [0.05, 0.10, 0.20, 0.50]

SEEDS = [21, 42, 123, 456, 789]

NUM_TRAIN = 100
NUM_TEST = 200

NOISE_STD = 0.05

EPOCHS = 3000
LEARNING_RATE = 0.001

COLLOCATION_POINTS = 1000
INITIAL_POINTS = 200
BOUNDARY_POINTS = 200

LAMBDA_DATA = 1.0
LAMBDA_PDE = 1.0
LAMBDA_INITIAL = 10.0
LAMBDA_BOUNDARY = 10.0

HIDDEN_WIDTH = 64

OUTPUT_DIR = Path("results/inverse_initialization_sensitivity_xpu")

DEVICE = torch.device("xpu")

# Use float32 consistently with the existing experiments.
DTYPE = torch.float32


# ============================================================
# DEVICE CHECK
# ============================================================

if not torch.xpu.is_available():
    raise RuntimeError(
        "Intel XPU is unavailable. This experiment requires XPU."
    )

print("=" * 65)
print("INVERSE PINN INITIALIZATION SENSITIVITY EXPERIMENT")
print("=" * 65)

print("PyTorch:", torch.__version__)
print("Device:", DEVICE)
print("GPU:", torch.xpu.get_device_name(0))
print("True D:", TRUE_D)
print("Initial D values:", INITIAL_D_VALUES)
print("Training observations:", NUM_TRAIN)
print("Test observations:", NUM_TEST)
print("Noise std:", NOISE_STD)
print("Seeds:", SEEDS)
print("Epochs:", EPOCHS)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.xpu.manual_seed_all(seed)


# ============================================================
# ANALYTICAL SOLUTION
# C(x,t) = exp(-D*pi^2*t) * sin(pi*x)
# ============================================================

def analytical_solution(x, t):
    return (
        torch.exp(-TRUE_D * torch.pi**2 * t)
        * torch.sin(torch.pi * x)
    )


def analytical_solution_numpy(x, t):
    return (
        np.exp(-TRUE_D * np.pi**2 * t)
        * np.sin(np.pi * x)
    )


# ============================================================
# NEURAL NETWORK
# ============================================================

class DiffusionPINN(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(2, HIDDEN_WIDTH),
            nn.Tanh(),

            nn.Linear(HIDDEN_WIDTH, HIDDEN_WIDTH),
            nn.Tanh(),

            nn.Linear(HIDDEN_WIDTH, HIDDEN_WIDTH),
            nn.Tanh(),

            nn.Linear(HIDDEN_WIDTH, 1)
        )

    def forward(self, x, t):
        inputs = torch.cat([x, t], dim=1)
        return self.network(inputs)


# ============================================================
# INVERSE PINN
# Learn D while preserving positivity through log(D).
# ============================================================

class InverseDiffusionPINN(nn.Module):

    def __init__(self, initial_d):
        super().__init__()

        self.model = DiffusionPINN()

        self.log_d = nn.Parameter(
            torch.tensor(
                np.log(initial_d),
                dtype=DTYPE,
                device=DEVICE
            )
        )

    @property
    def diffusion_coefficient(self):
        return torch.exp(self.log_d)

    def forward(self, x, t):
        return self.model(x, t)


# ============================================================
# PDE RESIDUAL
# C_t - D*C_xx = 0
# ============================================================

def calculate_pde_residual(model, x, t):

    x = x.clone().detach().requires_grad_(True)
    t = t.clone().detach().requires_grad_(True)

    prediction = model(x, t)

    c_t = torch.autograd.grad(
        prediction,
        t,
        grad_outputs=torch.ones_like(prediction),
        create_graph=True
    )[0]

    c_x = torch.autograd.grad(
        prediction,
        x,
        grad_outputs=torch.ones_like(prediction),
        create_graph=True
    )[0]

    c_xx = torch.autograd.grad(
        c_x,
        x,
        grad_outputs=torch.ones_like(c_x),
        create_graph=True
    )[0]

    residual = (
        c_t
        - model.diffusion_coefficient * c_xx
    )

    return residual


# ============================================================
# DATA AND PHYSICS POINT GENERATION
# ============================================================

def generate_experiment_data(seed):

    rng = np.random.default_rng(seed)

    # Training coordinates
    x_train_np = rng.uniform(
        0.0, 1.0, (NUM_TRAIN, 1)
    )

    t_train_np = rng.uniform(
        0.0, 1.0, (NUM_TRAIN, 1)
    )

    y_train_clean_np = analytical_solution_numpy(
        x_train_np,
        t_train_np
    )

    # One noise realisation shared across all initial D values.
    noise = rng.normal(
        0.0,
        NOISE_STD,
        size=(NUM_TRAIN, 1)
    )

    y_train_noisy_np = y_train_clean_np + noise

    # Fixed clean test dataset
    x_test_np = rng.uniform(
        0.0, 1.0, (NUM_TEST, 1)
    )

    t_test_np = rng.uniform(
        0.0, 1.0, (NUM_TEST, 1)
    )

    y_test_np = analytical_solution_numpy(
        x_test_np,
        t_test_np
    )

    # Physics collocation points
    x_col_np = rng.uniform(
        0.0, 1.0, (COLLOCATION_POINTS, 1)
    )

    t_col_np = rng.uniform(
        0.0, 1.0, (COLLOCATION_POINTS, 1)
    )

    # Initial condition points
    x_initial_np = rng.uniform(
        0.0, 1.0, (INITIAL_POINTS, 1)
    )

    t_initial_np = np.zeros(
        (INITIAL_POINTS, 1)
    )

    y_initial_np = np.sin(
        np.pi * x_initial_np
    )

    # Boundary condition points
    t_boundary_np = rng.uniform(
        0.0, 1.0, (BOUNDARY_POINTS, 1)
    )

    x_boundary_np = rng.choice(
        [0.0, 1.0],
        size=(BOUNDARY_POINTS, 1)
    )

    y_boundary_np = np.zeros(
        (BOUNDARY_POINTS, 1)
    )

    def tensor(array, requires_grad=False):
        return torch.tensor(
            array,
            dtype=DTYPE,
            device=DEVICE,
            requires_grad=requires_grad
        )

    return {
        "x_train": tensor(x_train_np),
        "t_train": tensor(t_train_np),
        "y_train": tensor(y_train_noisy_np),

        "x_test": tensor(x_test_np),
        "t_test": tensor(t_test_np),
        "y_test": tensor(y_test_np),

        "x_col": tensor(x_col_np),
        "t_col": tensor(t_col_np),

        "x_initial": tensor(x_initial_np),
        "t_initial": tensor(t_initial_np),
        "y_initial": tensor(y_initial_np),

        "x_boundary": tensor(x_boundary_np),
        "t_boundary": tensor(t_boundary_np),
        "y_boundary": tensor(y_boundary_np)
    }


# ============================================================
# TRAINING
# ============================================================

def train_model(initial_d, data, seed):

    set_seed(seed)

    model = InverseDiffusionPINN(initial_d).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    start_time = time.perf_counter()

    for epoch in range(EPOCHS):

        optimizer.zero_grad()

        # Data loss
        prediction = model(
            data["x_train"],
            data["t_train"]
        )

        data_loss = torch.mean(
            (prediction - data["y_train"]) ** 2
        )

        # PDE loss
        residual = calculate_pde_residual(
            model,
            data["x_col"],
            data["t_col"]
        )

        pde_loss = torch.mean(residual**2)

        # Initial condition loss
        initial_prediction = model(
            data["x_initial"],
            data["t_initial"]
        )

        initial_loss = torch.mean(
            (initial_prediction - data["y_initial"]) ** 2
        )

        # Boundary condition loss
        boundary_prediction = model(
            data["x_boundary"],
            data["t_boundary"]
        )

        boundary_loss = torch.mean(
            (boundary_prediction - data["y_boundary"]) ** 2
        )

        # Total PINN objective
        total_loss = (
            LAMBDA_DATA * data_loss
            + LAMBDA_PDE * pde_loss
            + LAMBDA_INITIAL * initial_loss
            + LAMBDA_BOUNDARY * boundary_loss
        )

        total_loss.backward()
        optimizer.step()

        if (epoch + 1) % 1000 == 0:
            print(
                f"    Epoch {epoch + 1}/{EPOCHS} | "
                f"Loss: {total_loss.item():.6e} | "
                f"D: {model.diffusion_coefficient.item():.6f}"
            )

    torch.xpu.synchronize()

    training_time = time.perf_counter() - start_time

    return model, training_time


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(model, data):

    model.eval()

    with torch.no_grad():

        prediction = model(
            data["x_test"],
            data["t_test"]
        )

        test_mse = torch.mean(
            (prediction - data["y_test"]) ** 2
        ).item()

        relative_l2 = (
            torch.linalg.vector_norm(
                prediction - data["y_test"]
            )
            /
            torch.linalg.vector_norm(
                data["y_test"]
            )
        ).item()

        estimated_d = model.diffusion_coefficient.item()

    # PDE residual needs gradients, so evaluate separately.
    residual = calculate_pde_residual(
        model,
        data["x_col"],
        data["t_col"]
    )

    pde_residual = torch.mean(
        residual.detach() ** 2
    ).item()

    d_relative_error = (
        abs(estimated_d - TRUE_D) / TRUE_D
    ) * 100.0

    return {
        "estimated_d": estimated_d,
        "d_relative_error_percent": d_relative_error,
        "test_mse": test_mse,
        "relative_l2_error": relative_l2,
        "mean_squared_pde_residual": pde_residual
    }


# ============================================================
# MAIN EXPERIMENT
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

individual_results = []

total_runs = len(SEEDS) * len(INITIAL_D_VALUES)
run_number = 0

print("\nStarting initialization sensitivity experiments...\n")

for seed in SEEDS:

    print("\n" + "=" * 65)
    print(f"SEED: {seed}")
    print("=" * 65)

    # Generate data once per seed.
    # All initial D configurations use exactly the same data.
    data = generate_experiment_data(seed)

    # Reproduce identical model initialisation across configurations.
    # The trainable D parameter is initialised separately.
    for initial_d in INITIAL_D_VALUES:

        run_number += 1

        print(
            f"\n[{run_number}/{total_runs}] "
            f"Initial D = {initial_d}"
        )

        model, training_time = train_model(
            initial_d,
            data,
            seed
        )

        metrics = evaluate_model(model, data)

        result = {
            "seed": seed,
            "initial_d": initial_d,
            "training_time_seconds": training_time,
            **metrics
        }

        individual_results.append(result)

        print(f"Estimated D: {metrics['estimated_d']:.6f}")
        print(
            "D relative error: "
            f"{metrics['d_relative_error_percent']:.3f}%"
        )
        print(f"Test MSE: {metrics['test_mse']:.8e}")
        print(f"Relative L2: {metrics['relative_l2_error']:.6f}")
        print(
            "PDE residual: "
            f"{metrics['mean_squared_pde_residual']:.8e}"
        )
        print(f"Training time: {training_time:.2f} s")

        # Save results after every run.
        pd.DataFrame(individual_results).to_csv(
            OUTPUT_DIR / "individual_results.csv",
            index=False
        )

        del model
        torch.xpu.empty_cache()


# ============================================================
# SUMMARY
# ============================================================

individual_df = pd.DataFrame(individual_results)

summary_df = (
    individual_df
    .groupby("initial_d")
    .agg({
        "estimated_d": ["mean", "std"],
        "d_relative_error_percent": ["mean", "std"],
        "test_mse": ["mean", "std"],
        "relative_l2_error": ["mean", "std"],
        "mean_squared_pde_residual": ["mean", "std"],
        "training_time_seconds": ["mean", "std"]
    })
)

summary_df.to_csv(
    OUTPUT_DIR / "summary.csv"
)

print("\n" + "=" * 65)
print("FINAL INITIALIZATION SENSITIVITY SUMMARY")
print("=" * 65)

for initial_d in INITIAL_D_VALUES:

    subset = individual_df[
        individual_df["initial_d"] == initial_d
    ]

    print(f"\nInitial D: {initial_d:.3f}")

    print(
        "Estimated D: "
        f"{subset['estimated_d'].mean():.6f} "
        f"+/- {subset['estimated_d'].std():.6f}"
    )

    print(
        "D relative error: "
        f"{subset['d_relative_error_percent'].mean():.4f}% "
        f"+/- {subset['d_relative_error_percent'].std():.4f}%"
    )

    print(
        "Relative L2: "
        f"{subset['relative_l2_error'].mean():.6f} "
        f"+/- {subset['relative_l2_error'].std():.6f}"
    )


# ============================================================
# FIGURES
# ============================================================

FIGURE_DIR = OUTPUT_DIR / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

summary = (
    individual_df
    .groupby("initial_d")
    .agg({
        "estimated_d": ["mean", "std"],
        "d_relative_error_percent": ["mean", "std"],
        "relative_l2_error": ["mean", "std"],
        "mean_squared_pde_residual": ["mean", "std"]
    })
)

x_values = INITIAL_D_VALUES

# ------------------------------------------------------------
# 1. Estimated D versus initial D
# ------------------------------------------------------------

means = summary["estimated_d"]["mean"].values
stds = summary["estimated_d"]["std"].values

plt.figure(figsize=(9, 6))

plt.errorbar(
    x_values,
    means,
    yerr=stds,
    marker="o",
    capsize=6,
    linewidth=2,
    label="Estimated D"
)

plt.axhline(
    TRUE_D,
    linestyle="--",
    linewidth=2,
    label=f"True D = {TRUE_D}"
)

plt.xlabel("Initial diffusion coefficient")
plt.ylabel("Recovered diffusion coefficient")
plt.title("Diffusion Coefficient Recovery vs Initialisation")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "D_recovery_vs_initialization.png",
    dpi=300
)

plt.close()


# ------------------------------------------------------------
# 2. Parameter estimation error
# ------------------------------------------------------------

means = summary["d_relative_error_percent"]["mean"].values
stds = summary["d_relative_error_percent"]["std"].values

plt.figure(figsize=(9, 6))

plt.errorbar(
    x_values,
    means,
    yerr=stds,
    marker="o",
    capsize=6,
    linewidth=2
)

plt.xlabel("Initial diffusion coefficient")
plt.ylabel("Relative error in D (%)")
plt.title("Parameter Estimation Error vs Initialisation")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "D_error_vs_initialization.png",
    dpi=300
)

plt.close()


# ------------------------------------------------------------
# 3. Reconstruction error
# ------------------------------------------------------------

means = summary["relative_l2_error"]["mean"].values
stds = summary["relative_l2_error"]["std"].values

plt.figure(figsize=(9, 6))

plt.errorbar(
    x_values,
    means,
    yerr=stds,
    marker="o",
    capsize=6,
    linewidth=2
)

plt.xlabel("Initial diffusion coefficient")
plt.ylabel("Test relative L2 error")
plt.title("Reconstruction Error vs Initialisation")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "reconstruction_error_vs_initialization.png",
    dpi=300
)

plt.close()


# ------------------------------------------------------------
# 4. PDE residual
# ------------------------------------------------------------

means = summary["mean_squared_pde_residual"]["mean"].values
stds = summary["mean_squared_pde_residual"]["std"].values

plt.figure(figsize=(9, 6))

plt.errorbar(
    x_values,
    means,
    yerr=stds,
    marker="o",
    capsize=6,
    linewidth=2
)

plt.xlabel("Initial diffusion coefficient")
plt.ylabel("Mean squared PDE residual")
plt.title("PDE Residual vs Initialisation")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "pde_residual_vs_initialization.png",
    dpi=300
)

plt.close()


print("\n" + "=" * 65)
print("EXPERIMENT COMPLETED")
print("=" * 65)

print("Total runs:", len(individual_df))
print("Individual results:", OUTPUT_DIR / "individual_results.csv")
print("Summary:", OUTPUT_DIR / "summary.csv")
print("Figures:", FIGURE_DIR)
