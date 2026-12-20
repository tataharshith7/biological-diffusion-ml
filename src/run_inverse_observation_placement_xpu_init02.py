
import os
import csv
import time
import random
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn


# ============================================================
# CONFIGURATION
# ============================================================

TRUE_D = 0.1
INITIAL_D = 0.2

SEEDS = [21, 42, 123, 456, 789]

NUM_TRAIN = 100
NUM_TEST = 200

NOISE_STD = 0.05

EPOCHS = 3000
LEARNING_RATE = 0.001

NUM_COLLOCATION = 1000
NUM_INITIAL = 200
NUM_BOUNDARY = 200

LAMBDA_DATA = 1.0
LAMBDA_PDE = 1.0
LAMBDA_INITIAL = 10.0
LAMBDA_BOUNDARY = 10.0

STRATEGIES = [
    "UNIFORM",
    "EARLY_TIME",
    "LATE_TIME",
    "BOUNDARY_FOCUSED",
    "CENTRE_FOCUSED"
]

OUTPUT_DIR = "results/inverse_observation_placement_xpu_init02"

os.makedirs(f"{OUTPUT_DIR}/figures", exist_ok=True)

DEVICE = torch.device("xpu")


# ============================================================
# DEVICE CHECK
# ============================================================

if not torch.xpu.is_available():
    raise RuntimeError("Intel XPU unavailable. Aborting.")

print("=" * 65)
print("INVERSE PINN OBSERVATION-PLACEMENT SENSITIVITY")
print("INITIAL DIFFUSION COEFFICIENT: 0.2")
print("=" * 65)

print(f"PyTorch: {torch.__version__}")
print(f"Device: {DEVICE}")
print(f"GPU: {torch.xpu.get_device_name(0)}")
print(f"True D: {TRUE_D}")
print(f"Initial D: {INITIAL_D}")
print(f"Training observations: {NUM_TRAIN}")
print(f"Noise standard deviation: {NOISE_STD}")
print(f"Seeds: {SEEDS}")
print(f"Epochs: {EPOCHS}")


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.xpu.manual_seed(seed)


# ============================================================
# ANALYTICAL SOLUTION
# ============================================================

def analytical_solution(x, t, D):
    return (
        torch.exp(-D * torch.pi**2 * t)
        * torch.sin(torch.pi * x)
    )


def analytical_numpy(x, t):
    return (
        np.exp(-TRUE_D * np.pi**2 * t)
        * np.sin(np.pi * x)
    )


# ============================================================
# NETWORK
# ============================================================

class InversePINN(nn.Module):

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

        self.log_D = nn.Parameter(
            torch.tensor(
                np.log(INITIAL_D),
                dtype=torch.float32,
                device=DEVICE
            )
        )

    def forward(self, x, t):
        inputs = torch.cat([x, t], dim=1)
        return self.network(inputs)

    def get_D(self):
        return torch.exp(self.log_D)


# ============================================================
# PDE RESIDUAL
# ============================================================

def calculate_pde_residual(model, x, t):

    x = x.detach().clone().requires_grad_(True)
    t = t.detach().clone().requires_grad_(True)

    prediction = model(x, t)

    gradients = torch.autograd.grad(
        prediction,
        (x, t),
        grad_outputs=torch.ones_like(prediction),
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

    D = model.get_D()

    return C_t - D * C_xx


# ============================================================
# OBSERVATION DISTRIBUTIONS
# ============================================================

def generate_observation_locations(strategy, rng):

    if strategy == "UNIFORM":

        x = rng.uniform(0.0, 1.0, (NUM_TRAIN, 1))
        t = rng.uniform(0.0, 1.0, (NUM_TRAIN, 1))

    elif strategy == "EARLY_TIME":

        x = rng.uniform(0.0, 1.0, (NUM_TRAIN, 1))
        t = rng.beta(1.0, 5.0, (NUM_TRAIN, 1))

    elif strategy == "LATE_TIME":

        x = rng.uniform(0.0, 1.0, (NUM_TRAIN, 1))
        t = rng.beta(5.0, 1.0, (NUM_TRAIN, 1))

    elif strategy == "BOUNDARY_FOCUSED":

        side = rng.integers(0, 2, (NUM_TRAIN, 1))

        distance = rng.beta(
            1.0, 8.0, (NUM_TRAIN, 1)
        )

        x = np.where(
            side == 0,
            distance,
            1.0 - distance
        )

        t = rng.uniform(0.0, 1.0, (NUM_TRAIN, 1))

    elif strategy == "CENTRE_FOCUSED":

        x = rng.normal(
            loc=0.5,
            scale=0.10,
            size=(NUM_TRAIN, 1)
        )

        x = np.clip(x, 0.0, 1.0)

        t = rng.uniform(0.0, 1.0, (NUM_TRAIN, 1))

    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    return (
        x.astype(np.float32),
        t.astype(np.float32)
    )


# ============================================================
# FIXED TEST DATA
# ============================================================

def generate_test_data(seed):

    rng = np.random.default_rng(seed + 50000)

    x_test = rng.uniform(
        0.0, 1.0, (NUM_TEST, 1)
    )

    t_test = rng.uniform(
        0.0, 1.0, (NUM_TEST, 1)
    )

    y_test = analytical_numpy(x_test, t_test)

    return (
        x_test.astype(np.float32),
        t_test.astype(np.float32),
        y_test.astype(np.float32)
    )


# ============================================================
# TRAINING
# ============================================================

def train_model(
    seed,
    strategy,
    x_train_np,
    t_train_np,
    y_train_np,
    x_test_np,
    t_test_np,
    y_test_np
):

    set_seed(seed)

    x_train = torch.tensor(
        x_train_np,
        dtype=torch.float32,
        device=DEVICE
    )

    t_train = torch.tensor(
        t_train_np,
        dtype=torch.float32,
        device=DEVICE
    )

    y_train = torch.tensor(
        y_train_np,
        dtype=torch.float32,
        device=DEVICE
    )

    x_test = torch.tensor(
        x_test_np,
        dtype=torch.float32,
        device=DEVICE
    )

    t_test = torch.tensor(
        t_test_np,
        dtype=torch.float32,
        device=DEVICE
    )

    y_test = torch.tensor(
        y_test_np,
        dtype=torch.float32,
        device=DEVICE
    )

    # Reproducible physics points for each seed.
    physics_generator = torch.Generator(device=DEVICE)
    physics_generator.manual_seed(seed + 10000)

    x_col = torch.rand(
        NUM_COLLOCATION,
        1,
        generator=physics_generator,
        device=DEVICE
    )

    t_col = torch.rand(
        NUM_COLLOCATION,
        1,
        generator=physics_generator,
        device=DEVICE
    )

    # Initial condition.
    x_initial = torch.rand(
        NUM_INITIAL,
        1,
        generator=physics_generator,
        device=DEVICE
    )

    t_initial = torch.zeros(
        NUM_INITIAL,
        1,
        device=DEVICE
    )

    y_initial = torch.sin(torch.pi * x_initial)

    # Boundary conditions.
    t_boundary = torch.rand(
        NUM_BOUNDARY,
        1,
        generator=physics_generator,
        device=DEVICE
    )

    x_left = torch.zeros(
        NUM_BOUNDARY,
        1,
        device=DEVICE
    )

    x_right = torch.ones(
        NUM_BOUNDARY,
        1,
        device=DEVICE
    )

    model = InversePINN().to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # Training.
    torch.xpu.synchronize()
    start_time = time.perf_counter()

    for epoch in range(EPOCHS):

        optimizer.zero_grad()

        # Observation loss.
        prediction = model(x_train, t_train)

        data_loss = torch.mean(
            (prediction - y_train) ** 2
        )

        # PDE loss.
        residual = calculate_pde_residual(
            model,
            x_col,
            t_col
        )

        pde_loss = torch.mean(residual ** 2)

        # Initial condition loss.
        initial_prediction = model(
            x_initial,
            t_initial
        )

        initial_loss = torch.mean(
            (initial_prediction - y_initial) ** 2
        )

        # Boundary condition loss.
        left_prediction = model(
            x_left,
            t_boundary
        )

        right_prediction = model(
            x_right,
            t_boundary
        )

        boundary_loss = (
            torch.mean(left_prediction ** 2)
            + torch.mean(right_prediction ** 2)
        )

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
                f"    Epoch {epoch + 1}/{EPOCHS}"
                f" | Loss: {total_loss.item():.6e}"
                f" | D: {model.get_D().item():.6f}"
            )

    torch.xpu.synchronize()

    training_time = (
        time.perf_counter() - start_time
    )

    # Evaluation.
    model.eval()

    with torch.no_grad():

        predictions = model(x_test, t_test)

        test_mse = torch.mean(
            (predictions - y_test) ** 2
        ).item()

        relative_l2 = (
            torch.linalg.norm(predictions - y_test)
            / torch.linalg.norm(y_test)
        ).item()

        estimated_D = model.get_D().item()

    # PDE residual diagnostic.
    with torch.enable_grad():

        test_residual = calculate_pde_residual(
            model,
            x_col,
            t_col
        )

        pde_residual = torch.mean(
            test_residual ** 2
        ).item()

    D_error = (
        abs(estimated_D - TRUE_D) / TRUE_D
    ) * 100.0

    return {
        "seed": seed,
        "strategy": strategy,
        "estimated_D": estimated_D,
        "D_relative_error_percent": D_error,
        "test_mse": test_mse,
        "relative_l2_error": relative_l2,
        "mean_squared_pde_residual": pde_residual,
        "training_time_seconds": training_time
    }


# ============================================================
# EXPERIMENT RUNNER
# ============================================================

all_results = []

total_runs = len(SEEDS) * len(STRATEGIES)
run_number = 0

for seed in SEEDS:

    print("\n" + "=" * 65)
    print(f"SEED: {seed}")
    print("=" * 65)

    # Same test data for every strategy within a seed.
    x_test, t_test, y_test = generate_test_data(seed)

    # Shared standard-normal noise for paired comparisons.
    noise_rng = np.random.default_rng(seed + 20000)

    noise_bank = noise_rng.normal(
        0.0,
        1.0,
        size=(NUM_TRAIN, 1)
    ).astype(np.float32)

    for strategy in STRATEGIES:

        run_number += 1

        print(
            f"\n[{run_number}/{total_runs}] "
            f"Strategy: {strategy}"
        )

        strategy_index = STRATEGIES.index(strategy)

        location_rng = np.random.default_rng(
            seed + 30000 + strategy_index
        )

        x_train, t_train = generate_observation_locations(
            strategy,
            location_rng
        )

        y_clean = analytical_numpy(
            x_train,
            t_train
        )

        y_noisy = (
            y_clean + NOISE_STD * noise_bank
        ).astype(np.float32)

        actual_noise_std = float(
            np.std(y_noisy - y_clean)
        )

        result = train_model(
            seed,
            strategy,
            x_train,
            t_train,
            y_noisy,
            x_test,
            t_test,
            y_test
        )

        result["noise_std"] = NOISE_STD
        result["actual_noise_std"] = actual_noise_std
        result["initial_D"] = INITIAL_D

        all_results.append(result)

        print(f"Estimated D: {result['estimated_D']:.6f}")

        print(
            f"D relative error: "
            f"{result['D_relative_error_percent']:.3f}%"
        )

        print(f"Test MSE: {result['test_mse']:.8e}")

        print(
            f"Relative L2: "
            f"{result['relative_l2_error']:.6f}"
        )

        print(
            f"PDE residual: "
            f"{result['mean_squared_pde_residual']:.8e}"
        )

        print(
            f"Training time: "
            f"{result['training_time_seconds']:.2f} s"
        )

        # Save progress after every run.
        with open(
            f"{OUTPUT_DIR}/individual_results.csv",
            "w",
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(all_results[0].keys())
            )

            writer.writeheader()
            writer.writerows(all_results)


# ============================================================
# SUMMARY
# ============================================================

metrics = [
    "estimated_D",
    "D_relative_error_percent",
    "test_mse",
    "relative_l2_error",
    "mean_squared_pde_residual",
    "training_time_seconds"
]

summary_rows = []

print("\n" + "=" * 65)
print("FINAL OBSERVATION-PLACEMENT SUMMARY")
print(f"INITIAL D = {INITIAL_D}")
print("=" * 65)

for strategy in STRATEGIES:

    subset = [
        row for row in all_results
        if row["strategy"] == strategy
    ]

    summary = {
        "strategy": strategy,
        "initial_D": INITIAL_D
    }

    print(f"\n{strategy}")

    for metric in metrics:

        values = np.array(
            [row[metric] for row in subset],
            dtype=np.float64
        )

        mean_value = float(np.mean(values))
        std_value = float(np.std(values, ddof=1))

        summary[f"{metric}_mean"] = mean_value
        summary[f"{metric}_std"] = std_value

        print(
            f"{metric}: "
            f"{mean_value:.8e} +/- {std_value:.8e}"
        )

    summary_rows.append(summary)


with open(
    f"{OUTPUT_DIR}/summary.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(summary_rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(summary_rows)


# ============================================================
# PLOTS
# ============================================================

def plot_metric(metric, title, ylabel, filename):

    means = [
        row[f"{metric}_mean"]
        for row in summary_rows
    ]

    stds = [
        row[f"{metric}_std"]
        for row in summary_rows
    ]

    plt.figure(figsize=(11, 6))

    plt.bar(
        STRATEGIES,
        means,
        yerr=stds,
        capsize=5
    )

    plt.title(title)
    plt.xlabel("Observation placement strategy")
    plt.ylabel(ylabel)

    plt.xticks(
        rotation=20,
        ha="right"
    )

    plt.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/figures/{filename}",
        dpi=300
    )

    plt.close()


plot_metric(
    "D_relative_error_percent",
    "Diffusion Coefficient Estimation Error",
    "Relative error (%)",
    "D_error_comparison.png"
)

plot_metric(
    "estimated_D",
    "Estimated Diffusion Coefficient",
    "Estimated D",
    "estimated_D_comparison.png"
)

plot_metric(
    "relative_l2_error",
    "Reconstruction Accuracy",
    "Relative L2 error",
    "relative_l2_comparison.png"
)

plot_metric(
    "test_mse",
    "Test Mean Squared Error",
    "Test MSE",
    "test_mse_comparison.png"
)

plot_metric(
    "mean_squared_pde_residual",
    "PDE Residual Comparison",
    "Mean squared PDE residual",
    "pde_residual_comparison.png"
)


# ============================================================
# FINAL STATUS
# ============================================================

print("\n" + "=" * 65)
print("EXPERIMENT COMPLETED")
print("=" * 65)

print(f"Initial D: {INITIAL_D}")
print(f"True D: {TRUE_D}")
print(f"Total runs: {len(all_results)}")

print(
    f"Individual results: "
    f"{OUTPUT_DIR}/individual_results.csv"
)

print(f"Summary: {OUTPUT_DIR}/summary.csv")
print(f"Figures: {OUTPUT_DIR}/figures")
