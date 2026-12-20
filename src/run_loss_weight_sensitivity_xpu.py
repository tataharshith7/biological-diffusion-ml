
import os
import time
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn


# ============================================================
# 1. EXPERIMENT CONFIGURATION
# ============================================================

SEEDS = [21, 42, 123, 456, 789]

D = 0.1
NOISE_STD = 0.05
NUM_TRAIN = 100
NUM_TEST = 200

EPOCHS = 3000
LEARNING_RATE = 0.001

NUM_COLLOCATION = 1000
NUM_INITIAL = 200
NUM_BOUNDARY = 200

OUTPUT_DIR = "results/loss_weight_sensitivity_xpu"

DEVICE = torch.device("xpu")

CONFIGURATIONS = {
    "A_WEAK_PDE": {
        "data": 1.0,
        "pde": 0.1,
        "ic": 10.0,
        "bc": 10.0,
    },
    "B_BASELINE": {
        "data": 1.0,
        "pde": 1.0,
        "ic": 10.0,
        "bc": 10.0,
    },
    "C_STRONG_PDE": {
        "data": 1.0,
        "pde": 10.0,
        "ic": 10.0,
        "bc": 10.0,
    },
    "D_EQUAL_WEIGHTS": {
        "data": 1.0,
        "pde": 1.0,
        "ic": 1.0,
        "bc": 1.0,
    },
    "E_STRONG_IC_BC": {
        "data": 1.0,
        "pde": 1.0,
        "ic": 100.0,
        "bc": 100.0,
    },
}


# ============================================================
# 2. REPRODUCIBILITY AND DEVICE CHECK
# ============================================================

if not torch.xpu.is_available():
    raise RuntimeError("Intel XPU is unavailable. Aborting experiment.")

print("=" * 65)
print("LOSS-WEIGHT SENSITIVITY EXPERIMENT")
print("=" * 65)

print("PyTorch:", torch.__version__)
print("Device:", DEVICE)
print("GPU:", torch.xpu.get_device_name(0))
print("Seeds:", SEEDS)
print("Training observations:", NUM_TRAIN)
print("Noise standard deviation:", NOISE_STD)
print("Epochs:", EPOCHS)
print("Configurations:", len(CONFIGURATIONS))

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "figures"), exist_ok=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.xpu.manual_seed_all(seed)


def synchronize():
    torch.xpu.synchronize()


# ============================================================
# 3. ANALYTICAL SOLUTION
# ============================================================

def analytical_solution(x, t):
    return np.exp(-D * np.pi**2 * t) * np.sin(np.pi * x)


# Fixed training and test locations for all configurations.
# Noise is independently generated for each seed.

data_rng = np.random.default_rng(42)

X_train_np = data_rng.uniform(
    0.0, 1.0, size=(NUM_TRAIN, 1)
)

T_train_np = data_rng.uniform(
    0.0, 1.0, size=(NUM_TRAIN, 1)
)

X_test_np = data_rng.uniform(
    0.0, 1.0, size=(NUM_TEST, 1)
)

T_test_np = data_rng.uniform(
    0.0, 1.0, size=(NUM_TEST, 1)
)

Y_train_clean_np = analytical_solution(
    X_train_np, T_train_np
)

Y_test_np = analytical_solution(
    X_test_np, T_test_np
)

# Generate one noise realisation per seed.
# The same noise is used across all configurations for that seed.

noise_bank = {
    seed: np.random.default_rng(seed).normal(
        loc=0.0,
        scale=1.0,
        size=(NUM_TRAIN, 1)
    )
    for seed in SEEDS
}


# ============================================================
# 4. NEURAL NETWORK
# ============================================================

class PINN(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(2, 64),
            nn.Tanh(),

            nn.Linear(64, 64),
            nn.Tanh(),

            nn.Linear(64, 64),
            nn.Tanh(),

            nn.Linear(64, 1)
        )

    def forward(self, x, t):
        inputs = torch.cat([x, t], dim=1)
        return self.network(inputs)


# ============================================================
# 5. TENSOR CONVERSION
# ============================================================

def to_tensor(array, requires_grad=False):
    tensor = torch.tensor(
        array,
        dtype=torch.float32,
        device=DEVICE
    )

    if requires_grad:
        tensor.requires_grad_(True)

    return tensor


# ============================================================
# 6. PDE RESIDUAL
# ============================================================

def calculate_pde_residual(model, x, t):

    inputs = torch.cat([x, t], dim=1)
    inputs.requires_grad_(True)

    prediction = model(
        inputs[:, 0:1],
        inputs[:, 1:2]
    )

    gradients = torch.autograd.grad(
        outputs=prediction,
        inputs=inputs,
        grad_outputs=torch.ones_like(prediction),
        create_graph=True
    )[0]

    C_x = gradients[:, 0:1]
    C_t = gradients[:, 1:2]

    second_gradients = torch.autograd.grad(
        outputs=C_x,
        inputs=inputs,
        grad_outputs=torch.ones_like(C_x),
        create_graph=True
    )[0]

    C_xx = second_gradients[:, 0:1]

    residual = C_t - D * C_xx

    return residual


# ============================================================
# 7. TRAIN ONE PINN
# ============================================================

def train_model(seed, config_name, weights, physics_points):

    set_seed(seed)

    model = PINN().to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # Noisy training observations
    noise = noise_bank[seed]

    Y_train_noisy_np = (
        Y_train_clean_np + NOISE_STD * noise
    )

    x_train = to_tensor(X_train_np)
    t_train = to_tensor(T_train_np)
    y_train = to_tensor(Y_train_noisy_np)

    # Clean test observations
    x_test = to_tensor(X_test_np)
    t_test = to_tensor(T_test_np)
    y_test = to_tensor(Y_test_np)

    # Shared physics points for this seed
    x_f, t_f, x_ic, t_ic, y_ic, x_bc, t_bc = physics_points

    synchronize()
    start_time = time.perf_counter()

    for epoch in range(EPOCHS):

        optimizer.zero_grad()

        # ----------------------------------------------------
        # DATA LOSS
        # ----------------------------------------------------

        prediction = model(x_train, t_train)

        data_loss = torch.mean(
            (prediction - y_train) ** 2
        )

        # ----------------------------------------------------
        # PDE LOSS
        # ----------------------------------------------------

        residual = calculate_pde_residual(
            model, x_f, t_f
        )

        pde_loss = torch.mean(residual ** 2)

        # ----------------------------------------------------
        # INITIAL CONDITION LOSS
        # ----------------------------------------------------

        initial_prediction = model(x_ic, t_ic)

        ic_loss = torch.mean(
            (initial_prediction - y_ic) ** 2
        )

        # ----------------------------------------------------
        # BOUNDARY CONDITION LOSS
        # ----------------------------------------------------

        left_prediction = model(
            torch.zeros_like(t_bc), t_bc
        )

        right_prediction = model(
            torch.ones_like(t_bc), t_bc
        )

        bc_loss = (
            torch.mean(left_prediction ** 2)
            + torch.mean(right_prediction ** 2)
        )

        # ----------------------------------------------------
        # WEIGHTED TOTAL LOSS
        # ----------------------------------------------------

        total_loss = (
            weights["data"] * data_loss
            + weights["pde"] * pde_loss
            + weights["ic"] * ic_loss
            + weights["bc"] * bc_loss
        )

        total_loss.backward()
        optimizer.step()

    synchronize()
    training_time = time.perf_counter() - start_time

    # ========================================================
    # 8. EVALUATION
    # ========================================================

    model.eval()

    with torch.no_grad():
        test_prediction = model(x_test, t_test)

        test_mse = torch.mean(
            (test_prediction - y_test) ** 2
        ).item()

        relative_l2 = (
            torch.linalg.vector_norm(test_prediction - y_test)
            /
            torch.linalg.vector_norm(y_test)
        ).item()

    # Evaluate PDE residual separately.
    # This is a diagnostic for every configuration.

    model.eval()

    with torch.enable_grad():

        evaluation_residual = calculate_pde_residual(
            model, x_f, t_f
        )

        mean_squared_pde_residual = torch.mean(
            evaluation_residual ** 2
        ).item()

    return {
        "seed": seed,
        "configuration": config_name,

        "data_weight": weights["data"],
        "pde_weight": weights["pde"],
        "ic_weight": weights["ic"],
        "bc_weight": weights["bc"],

        "training_time_seconds": training_time,
        "test_mse": test_mse,
        "relative_l2_error": relative_l2,
        "mean_squared_pde_residual":
            mean_squared_pde_residual,
    }


# ============================================================
# 9. GENERATE SHARED PHYSICS POINTS PER SEED
# ============================================================

def generate_physics_points(seed):

    rng = np.random.default_rng(seed + 10000)

    x_f_np = rng.uniform(
        0.0, 1.0, size=(NUM_COLLOCATION, 1)
    )

    t_f_np = rng.uniform(
        0.0, 1.0, size=(NUM_COLLOCATION, 1)
    )

    x_ic_np = rng.uniform(
        0.0, 1.0, size=(NUM_INITIAL, 1)
    )

    t_ic_np = np.zeros((NUM_INITIAL, 1))

    y_ic_np = np.sin(np.pi * x_ic_np)

    t_bc_np = rng.uniform(
        0.0, 1.0, size=(NUM_BOUNDARY, 1)
    )

    x_f = to_tensor(x_f_np)
    t_f = to_tensor(t_f_np)

    x_ic = to_tensor(x_ic_np)
    t_ic = to_tensor(t_ic_np)
    y_ic = to_tensor(y_ic_np)

    t_bc = to_tensor(t_bc_np)

    return (
        x_f,
        t_f,
        x_ic,
        t_ic,
        y_ic,
        None,
        t_bc
    )


# ============================================================
# 10. RUN ALL CONFIGURATIONS
# ============================================================

all_results = []

total_runs = len(SEEDS) * len(CONFIGURATIONS)
completed_runs = 0

print("\nStarting experiments...\n")

for seed in SEEDS:

    print("=" * 65)
    print(f"SEED: {seed}")
    print("=" * 65)

    physics_points = generate_physics_points(seed)

    for config_name, weights in CONFIGURATIONS.items():

        completed_runs += 1

        print(
            f"\n[{completed_runs}/{total_runs}] "
            f"Running {config_name}..."
        )

        result = train_model(
            seed=seed,
            config_name=config_name,
            weights=weights,
            physics_points=physics_points
        )

        all_results.append(result)

        print(
            f"Test MSE: {result['test_mse']:.8e}\n"
            f"Relative L2: {result['relative_l2_error']:.6f}\n"
            f"PDE residual: "
            f"{result['mean_squared_pde_residual']:.8e}\n"
            f"Training time: "
            f"{result['training_time_seconds']:.2f} s"
        )

        # Save progress after every run
        individual_df = pd.DataFrame(all_results)

        individual_df.to_csv(
            os.path.join(
                OUTPUT_DIR,
                "individual_results.csv"
            ),
            index=False
        )


# ============================================================
# 11. SUMMARY STATISTICS
# ============================================================

individual_df = pd.DataFrame(all_results)

metrics = [
    "test_mse",
    "relative_l2_error",
    "mean_squared_pde_residual",
    "training_time_seconds"
]

summary_rows = []

for config_name in CONFIGURATIONS:

    config_df = individual_df[
        individual_df["configuration"] == config_name
    ]

    for metric in metrics:

        summary_rows.append({
            "configuration": config_name,
            "metric": metric,
            "mean": config_df[metric].mean(),
            "std": config_df[metric].std()
        })

summary_df = pd.DataFrame(summary_rows)

summary_df.to_csv(
    os.path.join(OUTPUT_DIR, "summary.csv"),
    index=False
)

print("\n" + "=" * 65)
print("FINAL SUMMARY")
print("=" * 65)

for config_name in CONFIGURATIONS:

    print(f"\n{config_name}")

    config_df = individual_df[
        individual_df["configuration"] == config_name
    ]

    for metric in metrics:

        mean = config_df[metric].mean()
        std = config_df[metric].std()

        print(
            f"{metric:30s} "
            f"Mean: {mean:.8e} | Std: {std:.8e}"
        )


# ============================================================
# 12. PLOT RESULTS
# ============================================================

figures_dir = os.path.join(
    OUTPUT_DIR, "figures"
)

config_names = list(CONFIGURATIONS.keys())

plot_metrics = [
    ("relative_l2_error", "Relative L2 Error",
     "relative_l2_comparison.png"),

    ("test_mse", "Test MSE",
     "test_mse_comparison.png"),

    ("mean_squared_pde_residual", "Mean Squared PDE Residual",
     "pde_residual_comparison.png"),

    ("training_time_seconds", "Training Time (seconds)",
     "training_time_comparison.png")
]

for metric, ylabel, filename in plot_metrics:

    means = []
    stds = []

    for config_name in config_names:

        values = individual_df[
            individual_df["configuration"] == config_name
        ][metric]

        means.append(values.mean())
        stds.append(values.std())

    plt.figure(figsize=(11, 6))

    plt.bar(
        config_names,
        means,
        yerr=stds,
        capsize=5
    )

    plt.ylabel(ylabel)
    plt.xlabel("Loss-weight configuration")
    plt.title(f"{ylabel} Across Loss-weight Configurations")
    plt.xticks(rotation=20, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        os.path.join(figures_dir, filename),
        dpi=300
    )

    plt.close()


# ============================================================
# 13. COMPLETION
# ============================================================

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

print("\nAll experiments completed successfully.")
