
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

D_TRUE = 0.1
INITIAL_GUESS = 0.2

SEEDS = [21, 42, 123, 456, 789]

NOISE_LEVELS = [0.0, 0.01, 0.025, 0.05, 0.10]

NUM_TRAIN = 100
NUM_TEST = 200

EPOCHS = 3000

MODEL_LR = 0.001
D_LR = 0.005

NUM_COLLOCATION = 1000
NUM_INITIAL = 200
NUM_BOUNDARY = 200

LAMBDA_DATA = 1.0
LAMBDA_PDE = 1.0
LAMBDA_IC = 10.0
LAMBDA_BC = 10.0

OUTPUT_DIR = "results/inverse_noise_sensitivity_xpu"

DEVICE = torch.device("xpu")


# ============================================================
# 2. DEVICE CHECK
# ============================================================

if not torch.xpu.is_available():
    raise RuntimeError(
        "Intel XPU is unavailable. Aborting experiment."
    )

print("=" * 65)
print("INVERSE PINN: NOISE SENSITIVITY EXPERIMENT")
print("=" * 65)

print("PyTorch:", torch.__version__)
print("Device:", DEVICE)
print("GPU:", torch.xpu.get_device_name(0))
print("True D:", D_TRUE)
print("Initial D:", INITIAL_GUESS)
print("Noise levels:", NOISE_LEVELS)
print("Seeds:", SEEDS)
print("Epochs:", EPOCHS)

os.makedirs(OUTPUT_DIR, exist_ok=True)

FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)


# ============================================================
# 3. REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.xpu.manual_seed_all(seed)


def synchronize():
    torch.xpu.synchronize()


# ============================================================
# 4. ANALYTICAL SOLUTION
# ============================================================

def analytical_solution(x, t):

    return (
        np.exp(-D_TRUE * np.pi**2 * t)
        * np.sin(np.pi * x)
    )


# ============================================================
# 5. FIXED TRAINING AND TEST LOCATIONS
# ============================================================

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


# ============================================================
# 6. PAIRED NOISE BANK
# ============================================================

# Each seed receives an independent standard-normal noise
# realisation. The same realisation is scaled across all
# noise levels, making comparisons paired.

noise_bank = {
    seed: np.random.default_rng(seed).normal(
        loc=0.0,
        scale=1.0,
        size=(NUM_TRAIN, 1)
    )
    for seed in SEEDS
}


# ============================================================
# 7. TENSOR CONVERSION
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
# 8. NEURAL NETWORK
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
# 9. PDE RESIDUAL
# ============================================================

def calculate_pde_residual(model, x, t, diffusion):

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

    residual = C_t - diffusion * C_xx

    return residual


# ============================================================
# 10. GENERATE SHARED PHYSICS POINTS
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

    return (
        to_tensor(x_f_np),
        to_tensor(t_f_np),
        to_tensor(x_ic_np),
        to_tensor(t_ic_np),
        to_tensor(y_ic_np),
        to_tensor(t_bc_np)
    )


# ============================================================
# 11. TRAIN ONE INVERSE PINN
# ============================================================

def train_model(seed, noise_std, physics_points):

    set_seed(seed)

    model = PINN().to(DEVICE)

    # Optimise log(D) to ensure that D stays positive.

    log_D = nn.Parameter(
        torch.tensor(
            np.log(INITIAL_GUESS),
            dtype=torch.float32,
            device=DEVICE
        )
    )

    optimizer = torch.optim.Adam(
        [
            {
                "params": model.parameters(),
                "lr": MODEL_LR
            },
            {
                "params": [log_D],
                "lr": D_LR
            }
        ]
    )

    # --------------------------------------------------------
    # NOISY TRAINING OBSERVATIONS
    # --------------------------------------------------------

    noise = noise_bank[seed]

    Y_train_noisy_np = (
        Y_train_clean_np + noise_std * noise
    )

    actual_noise_std = float(
        np.std(Y_train_noisy_np - Y_train_clean_np)
    )

    x_train = to_tensor(X_train_np)
    t_train = to_tensor(T_train_np)
    y_train = to_tensor(Y_train_noisy_np)

    # --------------------------------------------------------
    # CLEAN TEST OBSERVATIONS
    # --------------------------------------------------------

    x_test = to_tensor(X_test_np)
    t_test = to_tensor(T_test_np)
    y_test = to_tensor(Y_test_np)

    # --------------------------------------------------------
    # PHYSICS POINTS
    # --------------------------------------------------------

    (
        x_f,
        t_f,
        x_ic,
        t_ic,
        y_ic,
        t_bc
    ) = physics_points

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------

    d_history = []

    synchronize()
    start_time = time.perf_counter()

    for epoch in range(EPOCHS):

        optimizer.zero_grad()

        diffusion = torch.exp(log_D)

        # DATA LOSS
        prediction = model(x_train, t_train)

        data_loss = torch.mean(
            (prediction - y_train) ** 2
        )

        # PDE LOSS
        residual = calculate_pde_residual(
            model,
            x_f,
            t_f,
            diffusion
        )

        pde_loss = torch.mean(residual ** 2)

        # INITIAL CONDITION LOSS
        initial_prediction = model(x_ic, t_ic)

        ic_loss = torch.mean(
            (initial_prediction - y_ic) ** 2
        )

        # BOUNDARY CONDITION LOSS
        left_prediction = model(
            torch.zeros_like(t_bc),
            t_bc
        )

        right_prediction = model(
            torch.ones_like(t_bc),
            t_bc
        )

        bc_loss = (
            torch.mean(left_prediction ** 2)
            + torch.mean(right_prediction ** 2)
        )

        # TOTAL LOSS
        total_loss = (
            LAMBDA_DATA * data_loss
            + LAMBDA_PDE * pde_loss
            + LAMBDA_IC * ic_loss
            + LAMBDA_BC * bc_loss
        )

        total_loss.backward()

        optimizer.step()

        if (epoch + 1) % 100 == 0:

            d_history.append({
                "seed": seed,
                "noise_std": noise_std,
                "epoch": epoch + 1,
                "estimated_D": torch.exp(
                    log_D
                ).detach().item()
            })

    synchronize()

    training_time = time.perf_counter() - start_time

    # --------------------------------------------------------
    # ESTIMATED DIFFUSION COEFFICIENT
    # --------------------------------------------------------

    estimated_D = torch.exp(log_D).detach().item()

    d_absolute_error = abs(estimated_D - D_TRUE)

    d_relative_error = (
        d_absolute_error / D_TRUE
    ) * 100.0

    # --------------------------------------------------------
    # TEST EVALUATION
    # --------------------------------------------------------

    model.eval()

    with torch.no_grad():

        test_prediction = model(x_test, t_test)

        test_mse = torch.mean(
            (test_prediction - y_test) ** 2
        ).item()

        relative_l2 = (
            torch.linalg.vector_norm(
                test_prediction - y_test
            )
            /
            torch.linalg.vector_norm(y_test)
        ).item()

    # --------------------------------------------------------
    # PDE RESIDUAL EVALUATION
    # --------------------------------------------------------

    with torch.enable_grad():

        final_residual = calculate_pde_residual(
            model,
            x_f,
            t_f,
            torch.tensor(
                estimated_D,
                dtype=torch.float32,
                device=DEVICE
            )
        )

        mean_squared_pde_residual = torch.mean(
            final_residual ** 2
        ).item()

    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    result = {
        "seed": seed,
        "noise_std": noise_std,
        "actual_noise_std": actual_noise_std,
        "initial_guess": INITIAL_GUESS,
        "true_D": D_TRUE,
        "estimated_D": estimated_D,
        "D_absolute_error": d_absolute_error,
        "D_relative_error_percent": d_relative_error,
        "test_mse": test_mse,
        "relative_l2_error": relative_l2,
        "mean_squared_pde_residual":
            mean_squared_pde_residual,
        "training_time_seconds": training_time
    }

    return result, d_history


# ============================================================
# 12. RUN ALL EXPERIMENTS
# ============================================================

all_results = []
all_histories = []

total_runs = len(SEEDS) * len(NOISE_LEVELS)
completed_runs = 0

print("\nStarting noise sensitivity experiments...\n")

for seed in SEEDS:

    print("=" * 65)
    print(f"SEED: {seed}")
    print("=" * 65)

    # Same physics points across noise levels for this seed.

    physics_points = generate_physics_points(seed)

    for noise_std in NOISE_LEVELS:

        completed_runs += 1

        print(
            f"\n[{completed_runs}/{total_runs}] "
            f"Noise standard deviation = {noise_std}"
        )

        result, history = train_model(
            seed=seed,
            noise_std=noise_std,
            physics_points=physics_points
        )

        all_results.append(result)
        all_histories.extend(history)

        print(
            f"Estimated D: {result['estimated_D']:.6f}\n"
            f"True D: {D_TRUE:.6f}\n"
            f"D relative error: "
            f"{result['D_relative_error_percent']:.3f}%\n"
            f"Actual noise std: "
            f"{result['actual_noise_std']:.6f}\n"
            f"Test MSE: {result['test_mse']:.8e}\n"
            f"Relative L2: {result['relative_l2_error']:.6f}\n"
            f"PDE residual: "
            f"{result['mean_squared_pde_residual']:.8e}\n"
            f"Training time: "
            f"{result['training_time_seconds']:.2f} s"
        )

        # Save progress after every run.

        pd.DataFrame(all_results).to_csv(
            os.path.join(
                OUTPUT_DIR,
                "individual_results.csv"
            ),
            index=False
        )

        pd.DataFrame(all_histories).to_csv(
            os.path.join(
                OUTPUT_DIR,
                "D_trajectory.csv"
            ),
            index=False
        )


# ============================================================
# 13. SUMMARY STATISTICS
# ============================================================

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

for noise_std in NOISE_LEVELS:

    subset = individual_df[
        individual_df["noise_std"] == noise_std
    ]

    for metric in metrics:

        summary_rows.append({
            "noise_std": noise_std,
            "metric": metric,
            "mean": subset[metric].mean(),
            "std": subset[metric].std()
        })

summary_df = pd.DataFrame(summary_rows)

summary_df.to_csv(
    os.path.join(OUTPUT_DIR, "summary.csv"),
    index=False
)


# ============================================================
# 14. PRINT FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("FINAL NOISE SENSITIVITY SUMMARY")
print("=" * 65)

for noise_std in NOISE_LEVELS:

    subset = individual_df[
        individual_df["noise_std"] == noise_std
    ]

    print(f"\nNoise standard deviation: {noise_std}")

    print(
        f"Estimated D: "
        f"{subset['estimated_D'].mean():.6f} "
        f"+/- {subset['estimated_D'].std():.6f}"
    )

    print(
        f"D relative error: "
        f"{subset['D_relative_error_percent'].mean():.4f}% "
        f"+/- "
        f"{subset['D_relative_error_percent'].std():.4f}%"
    )

    print(
        f"Test MSE: "
        f"{subset['test_mse'].mean():.8e} "
        f"+/- {subset['test_mse'].std():.8e}"
    )

    print(
        f"Relative L2: "
        f"{subset['relative_l2_error'].mean():.6f} "
        f"+/- "
        f"{subset['relative_l2_error'].std():.6f}"
    )


# ============================================================
# 15. PLOT ESTIMATED DIFFUSION COEFFICIENT
# ============================================================

means = []
stds = []

for noise_std in NOISE_LEVELS:

    subset = individual_df[
        individual_df["noise_std"] == noise_std
    ]

    means.append(subset["estimated_D"].mean())
    stds.append(subset["estimated_D"].std())

plt.figure(figsize=(9, 6))

plt.errorbar(
    NOISE_LEVELS,
    means,
    yerr=stds,
    fmt="o-",
    capsize=5,
    markersize=7,
    label="Estimated D"
)

plt.axhline(
    D_TRUE,
    linestyle="--",
    label="True D = 0.1"
)

plt.xlabel("Observation noise standard deviation")
plt.ylabel("Estimated diffusion coefficient")
plt.title("Diffusion Coefficient Recovery vs Observation Noise")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURES_DIR,
        "D_recovery_vs_noise.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 16. PLOT RELATIVE ERROR IN D
# ============================================================

means = []
stds = []

for noise_std in NOISE_LEVELS:

    subset = individual_df[
        individual_df["noise_std"] == noise_std
    ]

    means.append(
        subset["D_relative_error_percent"].mean()
    )

    stds.append(
        subset["D_relative_error_percent"].std()
    )

plt.figure(figsize=(9, 6))

plt.errorbar(
    NOISE_LEVELS,
    means,
    yerr=stds,
    fmt="o-",
    capsize=5,
    markersize=7
)

plt.xlabel("Observation noise standard deviation")
plt.ylabel("Relative error in D (%)")
plt.title("Parameter Estimation Error vs Observation Noise")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURES_DIR,
        "D_relative_error_vs_noise.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 17. PLOT TEST RELATIVE L2 ERROR
# ============================================================

means = []
stds = []

for noise_std in NOISE_LEVELS:

    subset = individual_df[
        individual_df["noise_std"] == noise_std
    ]

    means.append(
        subset["relative_l2_error"].mean()
    )

    stds.append(
        subset["relative_l2_error"].std()
    )

plt.figure(figsize=(9, 6))

plt.errorbar(
    NOISE_LEVELS,
    means,
    yerr=stds,
    fmt="o-",
    capsize=5,
    markersize=7
)

plt.xlabel("Observation noise standard deviation")
plt.ylabel("Test relative L2 error")
plt.title("Reconstruction Error vs Observation Noise")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURES_DIR,
        "reconstruction_error_vs_noise.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 18. PLOT PDE RESIDUAL
# ============================================================

means = []
stds = []

for noise_std in NOISE_LEVELS:

    subset = individual_df[
        individual_df["noise_std"] == noise_std
    ]

    means.append(
        subset["mean_squared_pde_residual"].mean()
    )

    stds.append(
        subset["mean_squared_pde_residual"].std()
    )

plt.figure(figsize=(9, 6))

plt.errorbar(
    NOISE_LEVELS,
    means,
    yerr=stds,
    fmt="o-",
    capsize=5,
    markersize=7
)

plt.xlabel("Observation noise standard deviation")
plt.ylabel("Mean squared PDE residual")
plt.title("PDE Residual vs Observation Noise")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURES_DIR,
        "pde_residual_vs_noise.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 19. PLOT DIFFUSION COEFFICIENT LEARNING TRAJECTORIES
# ============================================================

history_df = pd.DataFrame(all_histories)

plt.figure(figsize=(10, 6))

for noise_std in NOISE_LEVELS:

    subset = history_df[
        history_df["noise_std"] == noise_std
    ]

    grouped = subset.groupby("epoch")["estimated_D"]

    epochs = grouped.mean().index
    means = grouped.mean()
    stds = grouped.std().fillna(0)

    plt.plot(
        epochs,
        means,
        label=f"Noise = {noise_std}"
    )

    plt.fill_between(
        epochs,
        means - stds,
        means + stds,
        alpha=0.12
    )

plt.axhline(
    D_TRUE,
    linestyle="--",
    label="True D = 0.1"
)

plt.xlabel("Training epoch")
plt.ylabel("Estimated diffusion coefficient")
plt.title("D Learning Trajectories at Different Noise Levels")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURES_DIR,
        "D_learning_trajectories.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 20. COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("EXPERIMENT COMPLETED")
print("=" * 65)

print("Total runs:", len(individual_df))

print(
    "Individual results:",
    os.path.join(OUTPUT_DIR, "individual_results.csv")
)

print(
    "Summary:",
    os.path.join(OUTPUT_DIR, "summary.csv")
)

print(
    "D trajectory:",
    os.path.join(OUTPUT_DIR, "D_trajectory.csv")
)

print("Figures:", FIGURES_DIR)

print("\nAll inverse noise sensitivity experiments completed.")
