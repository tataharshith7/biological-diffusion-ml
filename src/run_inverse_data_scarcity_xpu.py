
import os
import time
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn


# ============================================================
# CONFIGURATION
# ============================================================

TRUE_D = 0.1
INITIAL_D = 0.2

SEEDS = [21, 42, 123, 456, 789]
TRAIN_SIZES = [25, 50, 100, 200, 400]

NOISE_STD = 0.05
EPOCHS = 3000
LEARNING_RATE = 0.001

HIDDEN_WIDTH = 64
NUM_HIDDEN_LAYERS = 3

NUM_TEST = 200
NUM_COLLOCATION = 1000
NUM_INITIAL = 200
NUM_BOUNDARY = 200

LAMBDA_DATA = 1.0
LAMBDA_PDE = 1.0
LAMBDA_INITIAL = 10.0
LAMBDA_BOUNDARY = 10.0

OUTPUT_DIR = "results/inverse_data_scarcity_xpu"


# ============================================================
# DEVICE
# ============================================================

if not torch.xpu.is_available():
    raise RuntimeError("Intel XPU is unavailable. No CPU fallback is enabled.")

DEVICE = torch.device("xpu")

print("=" * 65)
print("INVERSE PINN DATA-SCARCITY EXPERIMENT")
print("=" * 65)
print("PyTorch:", torch.__version__)
print("Device:", DEVICE)
print("GPU:", torch.xpu.get_device_name(0))
print("True D:", TRUE_D)
print("Initial D:", INITIAL_D)
print("Training sizes:", TRAIN_SIZES)
print("Noise std:", NOISE_STD)
print("Seeds:", SEEDS)
print("Epochs:", EPOCHS)


# ============================================================
# ANALYTICAL SOLUTION
# ============================================================

def analytical_solution(x, t):
    return torch.exp(-TRUE_D * torch.pi**2 * t) * torch.sin(torch.pi * x)


def analytical_numpy(x, t):
    return np.exp(-TRUE_D * np.pi**2 * t) * np.sin(np.pi * x)


# ============================================================
# MODEL
# ============================================================

class PINN(nn.Module):

    def __init__(self):
        super().__init__()

        layers = []
        input_size = 2

        for _ in range(NUM_HIDDEN_LAYERS):
            layers.append(nn.Linear(input_size, HIDDEN_WIDTH))
            layers.append(nn.Tanh())
            input_size = HIDDEN_WIDTH

        layers.append(nn.Linear(input_size, 1))

        self.network = nn.Sequential(*layers)

    def forward(self, x, t):
        inputs = torch.cat([x, t], dim=1)
        return self.network(inputs)


# ============================================================
# INVERSE PINN
# ============================================================

class InversePINN(nn.Module):

    def __init__(self, initial_d):
        super().__init__()

        self.model = PINN()

        # Log parameterization ensures D remains positive.
        self.log_D = nn.Parameter(
            torch.tensor(
                np.log(initial_d),
                dtype=torch.float32,
                device=DEVICE
            )
        )

    def forward(self, x, t):
        return self.model(x, t)

    def get_D(self):
        return torch.exp(self.log_D)


# ============================================================
# PDE RESIDUAL
# ============================================================

def calculate_pde_residual(model, x, t):

    x = x.clone().detach().requires_grad_(True)
    t = t.clone().detach().requires_grad_(True)

    prediction = model(x, t)

    grad_outputs = torch.ones_like(prediction)

    gradients = torch.autograd.grad(
        prediction,
        [x, t],
        grad_outputs=grad_outputs,
        create_graph=True
    )

    C_x = gradients[0]
    C_t = gradients[1]

    C_xx = torch.autograd.grad(
        C_x,
        x,
        grad_outputs=torch.ones_like(C_x),
        create_graph=True
    )[0]

    residual = C_t - model.get_D() * C_xx

    return residual


# ============================================================
# TRAINING
# ============================================================

def train_model(
    seed,
    num_train,
    X_train_np,
    Y_train_np,
    X_test,
    Y_test,
    physics_points
):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = InversePINN(INITIAL_D).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    X_train = torch.tensor(
        X_train_np,
        dtype=torch.float32,
        device=DEVICE
    )

    Y_train = torch.tensor(
        Y_train_np,
        dtype=torch.float32,
        device=DEVICE
    )

    x_train = X_train[:, 0:1]
    t_train = X_train[:, 1:2]

    x_col, t_col, x_ic, t_ic, x_bc, t_bc = physics_points

    start_time = time.time()

    for epoch in range(EPOCHS):

        optimizer.zero_grad()

        # Observation loss
        prediction = model(x_train, t_train)
        data_loss = torch.mean((prediction - Y_train) ** 2)

        # PDE loss
        residual = calculate_pde_residual(
            model,
            x_col,
            t_col
        )
        pde_loss = torch.mean(residual**2)

        # Initial condition: C(x, 0) = sin(pi*x)
        initial_prediction = model(x_ic, t_ic)
        initial_target = torch.sin(torch.pi * x_ic)

        initial_loss = torch.mean(
            (initial_prediction - initial_target) ** 2
        )

        # Boundary conditions: C(0,t) = C(1,t) = 0
        boundary_prediction = model(x_bc, t_bc)

        boundary_loss = torch.mean(
            boundary_prediction**2
        )

        total_loss = (
            LAMBDA_DATA * data_loss
            + LAMBDA_PDE * pde_loss
            + LAMBDA_INITIAL * initial_loss
            + LAMBDA_BOUNDARY * boundary_loss
        )

        total_loss.backward()
        optimizer.step()

    torch.xpu.synchronize()
    training_time = time.time() - start_time

    # ========================================================
    # EVALUATION
    # ========================================================

    model.eval()

    with torch.no_grad():
        test_prediction = model(
            X_test[:, 0:1],
            X_test[:, 1:2]
        )

        test_mse = torch.mean(
            (test_prediction - Y_test) ** 2
        ).item()

        relative_l2 = (
            torch.linalg.norm(test_prediction - Y_test)
            / torch.linalg.norm(Y_test)
        ).item()

        estimated_D = model.get_D().item()

    # Evaluate PDE residual separately with gradients enabled.
    model.train()

    with torch.enable_grad():
        test_residual = calculate_pde_residual(
            model,
            x_col,
            t_col
        )

        mean_pde_residual = torch.mean(
            test_residual**2
        ).item()

    d_absolute_error = abs(estimated_D - TRUE_D)
    d_relative_error = (d_absolute_error / TRUE_D) * 100

    return {
        "seed": seed,
        "num_train": num_train,
        "noise_std": NOISE_STD,
        "initial_D": INITIAL_D,
        "true_D": TRUE_D,
        "estimated_D": estimated_D,
        "D_absolute_error": d_absolute_error,
        "D_relative_error_percent": d_relative_error,
        "test_mse": test_mse,
        "relative_l2_error": relative_l2,
        "mean_squared_pde_residual": mean_pde_residual,
        "training_time_seconds": training_time
    }


# ============================================================
# FIXED TEST DATA AND PAIRED NOISE
# ============================================================

def create_test_data(seed):

    rng = np.random.default_rng(seed + 50000)

    x = rng.uniform(0.0, 1.0, (NUM_TEST, 1))
    t = rng.uniform(0.0, 1.0, (NUM_TEST, 1))

    X = np.concatenate([x, t], axis=1)
    Y = analytical_numpy(x, t)

    X_tensor = torch.tensor(
        X,
        dtype=torch.float32,
        device=DEVICE
    )

    Y_tensor = torch.tensor(
        Y,
        dtype=torch.float32,
        device=DEVICE
    )

    return X_tensor, Y_tensor


def create_physics_points(seed):

    rng = np.random.default_rng(seed + 10000)

    x_col = rng.uniform(
        0.0, 1.0, (NUM_COLLOCATION, 1)
    )
    t_col = rng.uniform(
        0.0, 1.0, (NUM_COLLOCATION, 1)
    )

    x_ic = rng.uniform(
        0.0, 1.0, (NUM_INITIAL, 1)
    )
    t_ic = np.zeros((NUM_INITIAL, 1))

    t_bc = rng.uniform(
        0.0, 1.0, (NUM_BOUNDARY, 1)
    )

    x_left = np.zeros((NUM_BOUNDARY // 2, 1))
    x_right = np.ones((NUM_BOUNDARY - NUM_BOUNDARY // 2, 1))

    x_bc = np.concatenate([x_left, x_right], axis=0)

    # Shuffle boundary points
    indices = rng.permutation(NUM_BOUNDARY)
    x_bc = x_bc[indices]
    t_bc = t_bc[indices]

    def to_tensor(array):
        return torch.tensor(
            array,
            dtype=torch.float32,
            device=DEVICE
        )

    return (
        to_tensor(x_col),
        to_tensor(t_col),
        to_tensor(x_ic),
        to_tensor(t_ic),
        to_tensor(x_bc),
        to_tensor(t_bc)
    )


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    os.makedirs(
        os.path.join(OUTPUT_DIR, "figures"),
        exist_ok=True
    )

    all_results = []

    # Each seed gets an independent observation pool and noise bank.
    observation_banks = {}

    for seed in SEEDS:

        rng = np.random.default_rng(seed)

        x = rng.uniform(
            0.0, 1.0, (max(TRAIN_SIZES), 1)
        )
        t = rng.uniform(
            0.0, 1.0, (max(TRAIN_SIZES), 1)
        )

        X_clean = np.concatenate([x, t], axis=1)
        Y_clean = analytical_numpy(x, t)

        standard_noise = rng.normal(
            loc=0.0,
            scale=1.0,
            size=(max(TRAIN_SIZES), 1)
        )

        observation_banks[seed] = (
            X_clean,
            Y_clean,
            standard_noise
        )

    total_runs = len(SEEDS) * len(TRAIN_SIZES)
    run_number = 0

    print("\nStarting inverse data-scarcity experiments...")

    for seed in SEEDS:

        print("\n" + "=" * 65)
        print("SEED:", seed)
        print("=" * 65)

        X_clean, Y_clean, noise_bank = observation_banks[seed]

        X_test, Y_test = create_test_data(seed)
        physics_points = create_physics_points(seed)

        for num_train in TRAIN_SIZES:

            run_number += 1

            print(
                f"\n[{run_number}/{total_runs}] "
                f"Training observations = {num_train}"
            )

            # Nested observation subsets and paired noise.
            X_train = X_clean[:num_train]
            Y_train = (
                Y_clean[:num_train]
                + NOISE_STD * noise_bank[:num_train]
            )

            result = train_model(
                seed=seed,
                num_train=num_train,
                X_train_np=X_train,
                Y_train_np=Y_train,
                X_test=X_test,
                Y_test=Y_test,
                physics_points=physics_points
            )

            all_results.append(result)

            print(
                f"Estimated D: {result['estimated_D']:.6f}"
            )
            print(
                f"D relative error: "
                f"{result['D_relative_error_percent']:.3f}%"
            )
            print(
                f"Test MSE: {result['test_mse']:.8e}"
            )
            print(
                f"Relative L2: {result['relative_l2_error']:.6f}"
            )
            print(
                f"PDE residual: "
                f"{result['mean_squared_pde_residual']:.8e}"
            )
            print(
                f"Training time: "
                f"{result['training_time_seconds']:.2f} s"
            )

            # Save after every run in case execution is interrupted.
            individual_df = pd.DataFrame(all_results)

            individual_df.to_csv(
                os.path.join(
                    OUTPUT_DIR,
                    "individual_results.csv"
                ),
                index=False
            )

    # ========================================================
    # SUMMARY
    # ========================================================

    individual_df = pd.DataFrame(all_results)

    metrics = [
        "estimated_D",
        "D_absolute_error",
        "D_relative_error_percent",
        "test_mse",
        "relative_l2_error",
        "mean_squared_pde_residual",
        "training_time_seconds"
    ]

    summary_rows = []

    for num_train in TRAIN_SIZES:

        subset = individual_df[
            individual_df["num_train"] == num_train
        ]

        for metric in metrics:

            summary_rows.append({
                "num_train": num_train,
                "metric": metric,
                "mean": subset[metric].mean(),
                "std": subset[metric].std(ddof=1)
            })

    summary_df = pd.DataFrame(summary_rows)

    summary_df.to_csv(
        os.path.join(OUTPUT_DIR, "summary.csv"),
        index=False
    )

    print("\n" + "=" * 65)
    print("FINAL INVERSE DATA-SCARCITY SUMMARY")
    print("=" * 65)

    for num_train in TRAIN_SIZES:

        subset = individual_df[
            individual_df["num_train"] == num_train
        ]

        print(f"\nTraining observations: {num_train}")

        print(
            "Estimated D: "
            f"{subset['estimated_D'].mean():.6f} "
            f"+/- {subset['estimated_D'].std(ddof=1):.6f}"
        )

        print(
            "D relative error: "
            f"{subset['D_relative_error_percent'].mean():.4f}% "
            f"+/- "
            f"{subset['D_relative_error_percent'].std(ddof=1):.4f}%"
        )

        print(
            "Relative L2: "
            f"{subset['relative_l2_error'].mean():.6f} "
            f"+/- {subset['relative_l2_error'].std(ddof=1):.6f}"
        )

    # ========================================================
    # FIGURES
    # ========================================================

    figures_dir = os.path.join(OUTPUT_DIR, "figures")

    def plot_metric(metric, title, ylabel, filename):

        means = []
        stds = []

        for num_train in TRAIN_SIZES:

            subset = individual_df[
                individual_df["num_train"] == num_train
            ]

            means.append(subset[metric].mean())
            stds.append(subset[metric].std(ddof=1))

        plt.figure(figsize=(9, 6))

        plt.errorbar(
            TRAIN_SIZES,
            means,
            yerr=stds,
            marker="o",
            capsize=5
        )

        plt.xlabel("Number of training observations")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            os.path.join(figures_dir, filename),
            dpi=300
        )

        plt.close()

    plot_metric(
        "D_relative_error_percent",
        "Diffusion Coefficient Estimation Error vs Data Availability",
        "Relative error in D (%)",
        "D_error_vs_observations.png"
    )

    plot_metric(
        "estimated_D",
        "Diffusion Coefficient Recovery vs Data Availability",
        "Estimated diffusion coefficient",
        "D_recovery_vs_observations.png"
    )

    plot_metric(
        "relative_l2_error",
        "Reconstruction Error vs Data Availability",
        "Test relative L2 error",
        "reconstruction_error_vs_observations.png"
    )

    plot_metric(
        "mean_squared_pde_residual",
        "PDE Residual vs Data Availability",
        "Mean squared PDE residual",
        "pde_residual_vs_observations.png"
    )

    plot_metric(
        "training_time_seconds",
        "Training Time vs Data Availability",
        "Training time (seconds)",
        "training_time_vs_observations.png"
    )

    # Estimated D against true D
    d_means = [
        individual_df[
            individual_df["num_train"] == n
        ]["estimated_D"].mean()
        for n in TRAIN_SIZES
    ]

    plt.figure(figsize=(9, 6))

    plt.errorbar(
        TRAIN_SIZES,
        d_means,
        yerr=[
            individual_df[
                individual_df["num_train"] == n
            ]["estimated_D"].std(ddof=1)
            for n in TRAIN_SIZES
        ],
        marker="o",
        capsize=5,
        label="Estimated D"
    )

    plt.axhline(
        TRUE_D,
        linestyle="--",
        label=f"True D = {TRUE_D}"
    )

    plt.xlabel("Number of training observations")
    plt.ylabel("Diffusion coefficient")
    plt.title("Diffusion Coefficient Recovery")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        os.path.join(figures_dir, "D_recovery_comparison.png"),
        dpi=300
    )

    plt.close()

    print("\n" + "=" * 65)
    print("EXPERIMENT COMPLETED")
    print("=" * 65)
    print("Total runs:", len(individual_df))
    print("Individual results:", os.path.join(
        OUTPUT_DIR, "individual_results.csv"
    ))
    print("Summary:", os.path.join(
        OUTPUT_DIR, "summary.csv"
    ))
    print("Figures:", figures_dir)


if __name__ == "__main__":
    main()
