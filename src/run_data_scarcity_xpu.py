
import os
import csv
import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# ============================================================
# 1. Experiment configuration
# ============================================================

SEEDS = [21, 42, 123, 456, 789]
TRAIN_SIZES = [25, 50, 100, 200, 400]

D = 0.1
NOISE_STD = 0.05

MLP_EPOCHS = 2000
PINN_EPOCHS = 3000

LEARNING_RATE = 0.001

NUM_COLLOCATION = 1000
NUM_INITIAL = 200
NUM_BOUNDARY = 200

LAMBDA_DATA = 1.0
LAMBDA_PDE = 1.0
LAMBDA_INITIAL = 10.0
LAMBDA_BOUNDARY = 10.0

OUTPUT_DIR = "results/data_scarcity_xpu"
FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)


# ============================================================
# 2. Require Intel XPU
# ============================================================

if not torch.xpu.is_available():
    raise RuntimeError(
        "Intel XPU is unavailable. Refusing CPU fallback."
    )

DEVICE = torch.device("xpu")


def synchronize():
    if DEVICE.type == "xpu":
        torch.xpu.synchronize()


# ============================================================
# 3. Display configuration
# ============================================================

print("=" * 65)
print("DATA SCARCITY EXPERIMENT - INTEL XPU")
print("=" * 65)

print("PyTorch:", torch.__version__)
print("Device:", DEVICE)
print("GPU:", torch.xpu.get_device_name(0))
print("Seeds:", SEEDS)
print("Training sizes:", TRAIN_SIZES)
print("Noise standard deviation:", NOISE_STD)
print("MLP epochs:", MLP_EPOCHS)
print("PINN epochs:", PINN_EPOCHS)
print("Total model runs:", len(SEEDS) * len(TRAIN_SIZES) * 2)


# ============================================================
# 4. Load fixed dataset
# ============================================================

dataset = np.load("data/diffusion_dataset.npz")

all_inputs = dataset["inputs"]
all_targets = dataset["targets"]

train_indices = dataset["train_indices"]
test_indices = dataset["test_indices"]

if len(train_indices) < max(TRAIN_SIZES):
    raise ValueError(
        f"Dataset contains only {len(train_indices)} training "
        f"observations, but {max(TRAIN_SIZES)} are required."
    )

# Nested training subsets.
# The first 25 observations are shared by all larger subsets.
X_train_all = all_inputs[
    train_indices[:max(TRAIN_SIZES)]
]

Y_train_all = all_targets[
    train_indices[:max(TRAIN_SIZES)]
]

# Fixed clean test set.
X_test = torch.tensor(
    all_inputs[test_indices],
    dtype=torch.float32,
    device=DEVICE
)

Y_test = torch.tensor(
    all_targets[test_indices],
    dtype=torch.float32,
    device=DEVICE
)

print("\nFixed test observations:", len(X_test))


# ============================================================
# 5. Generate reproducible noise banks
# ============================================================

# Each seed gets an independent noise realization.
# The same realization is reused across nested training sizes.
# This ensures paired comparisons across training sizes.

noise_bank = {
    seed: np.random.default_rng(seed).normal(
        loc=0.0,
        scale=1.0,
        size=(max(TRAIN_SIZES), 1)
    )
    for seed in SEEDS
}


# ============================================================
# 6. Analytical evaluation grid
# ============================================================

x_grid = np.linspace(0, 1, 100)
t_grid = np.linspace(0, 1, 100)

X_grid, T_grid = np.meshgrid(x_grid, t_grid)

grid_inputs = torch.tensor(
    np.column_stack((X_grid.ravel(), T_grid.ravel())),
    dtype=torch.float32,
    device=DEVICE
)

actual_C = (
    np.exp(-D * np.pi**2 * T_grid)
    * np.sin(np.pi * X_grid)
)


# ============================================================
# 7. Neural network architecture
# ============================================================

class DiffusionNet(nn.Module):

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

    def forward(self, x):
        return self.network(x)


# ============================================================
# 8. Calculate PDE residual
# ============================================================

def calculate_pde_residual(model, xt):

    xt = xt.clone().detach().requires_grad_(True)

    concentration = model(xt)

    gradients = torch.autograd.grad(
        outputs=concentration,
        inputs=xt,
        grad_outputs=torch.ones_like(concentration),
        create_graph=True
    )[0]

    C_x = gradients[:, 0:1]
    C_t = gradients[:, 1:2]

    second_gradients = torch.autograd.grad(
        outputs=C_x,
        inputs=xt,
        grad_outputs=torch.ones_like(C_x),
        create_graph=True
    )[0]

    C_xx = second_gradients[:, 0:1]

    return C_t - D * C_xx


# ============================================================
# 9. Evaluate model
# ============================================================

def evaluate_model(model):

    model.eval()

    # Test MSE on fixed clean observations.
    with torch.no_grad():

        predictions = model(X_test)

        test_mse = nn.functional.mse_loss(
            predictions,
            Y_test
        ).item()

        # Prediction across the complete domain.
        predicted_C = (
            model(grid_inputs)
            .cpu()
            .numpy()
            .reshape(100, 100)
        )

    # Relative L2 error against analytical solution.
    relative_l2 = (
        np.linalg.norm(predicted_C - actual_C)
        / np.linalg.norm(actual_C)
    )

    # PDE residual evaluated over the complete grid.
    with torch.enable_grad():

        residual = calculate_pde_residual(
            model,
            grid_inputs
        )

        pde_residual = torch.mean(
            residual ** 2
        ).item()

    return {
        "test_mse": test_mse,
        "relative_l2_error": relative_l2,
        "mean_squared_pde_residual": pde_residual
    }


# ============================================================
# 10. Train conventional MLP
# ============================================================

def train_mlp(X_train, Y_train, seed):

    torch.manual_seed(seed)
    np.random.seed(seed)

    model = DiffusionNet().to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    synchronize()
    start_time = time.perf_counter()

    for epoch in range(MLP_EPOCHS):

        model.train()

        predictions = model(X_train)

        loss = nn.functional.mse_loss(
            predictions,
            Y_train
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    synchronize()
    training_time = time.perf_counter() - start_time

    return model, training_time


# ============================================================
# 11. Train PINN
# ============================================================

def train_pinn(X_train, Y_train, seed):

    torch.manual_seed(seed)
    np.random.seed(seed)

    model = DiffusionNet().to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # Collocation points for PDE.
    X_f = torch.rand(
        NUM_COLLOCATION,
        2,
        device=DEVICE
    )

    # Initial condition: C(x, 0) = sin(pi*x).
    x_initial = torch.rand(
        NUM_INITIAL,
        1,
        device=DEVICE
    )

    t_initial = torch.zeros(
        NUM_INITIAL,
        1,
        device=DEVICE
    )

    X_initial = torch.cat(
        [x_initial, t_initial],
        dim=1
    )

    Y_initial = torch.sin(
        torch.pi * x_initial
    )

    # Boundary condition: C(0,t) = C(1,t) = 0.
    t_boundary = torch.rand(
        NUM_BOUNDARY,
        1,
        device=DEVICE
    )

    x_boundary_left = torch.zeros(
        NUM_BOUNDARY // 2,
        1,
        device=DEVICE
    )

    x_boundary_right = torch.ones(
        NUM_BOUNDARY - NUM_BOUNDARY // 2,
        1,
        device=DEVICE
    )

    X_boundary_left = torch.cat(
        [
            x_boundary_left,
            t_boundary[:NUM_BOUNDARY // 2]
        ],
        dim=1
    )

    X_boundary_right = torch.cat(
        [
            x_boundary_right,
            t_boundary[NUM_BOUNDARY // 2:]
        ],
        dim=1
    )

    X_boundary = torch.cat(
        [X_boundary_left, X_boundary_right],
        dim=0
    )

    Y_boundary = torch.zeros(
        NUM_BOUNDARY,
        1,
        device=DEVICE
    )

    synchronize()
    start_time = time.perf_counter()

    for epoch in range(PINN_EPOCHS):

        model.train()

        # Data loss.
        predictions = model(X_train)

        loss_data = nn.functional.mse_loss(
            predictions,
            Y_train
        )

        # PDE loss.
        residual = calculate_pde_residual(
            model,
            X_f
        )

        loss_pde = torch.mean(
            residual ** 2
        )

        # Initial condition loss.
        initial_predictions = model(X_initial)

        loss_initial = nn.functional.mse_loss(
            initial_predictions,
            Y_initial
        )

        # Boundary condition loss.
        boundary_predictions = model(X_boundary)

        loss_boundary = nn.functional.mse_loss(
            boundary_predictions,
            Y_boundary
        )

        # Combined PINN objective.
        total_loss = (
            LAMBDA_DATA * loss_data
            + LAMBDA_PDE * loss_pde
            + LAMBDA_INITIAL * loss_initial
            + LAMBDA_BOUNDARY * loss_boundary
        )

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        if (epoch + 1) % 300 == 0:

            print(
                f"Epoch [{epoch + 1}/{PINN_EPOCHS}] "
                f"Total: {total_loss.item():.8f} "
                f"Data: {loss_data.item():.8f} "
                f"PDE: {loss_pde.item():.8f}"
            )

    synchronize()
    training_time = time.perf_counter() - start_time

    return model, training_time


# ============================================================
# 12. Result storage
# ============================================================

RESULTS_FILE = os.path.join(
    OUTPUT_DIR,
    "individual_results.csv"
)

FIELDNAMES = [
    "seed",
    "training_observations",
    "noise_std",
    "actual_noise_std",
    "model",
    "test_mse",
    "relative_l2_error",
    "mean_squared_pde_residual",
    "training_time_seconds"
]

results = []


def save_individual_results():

    with open(
        RESULTS_FILE,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDNAMES
        )

        writer.writeheader()
        writer.writerows(results)


# ============================================================
# 13. Run data scarcity experiment
# ============================================================

for num_train in TRAIN_SIZES:

    print("\n" + "=" * 65)
    print(f"TRAINING OBSERVATIONS: {num_train}")
    print("=" * 65)

    # Nested subset from fixed training index order.
    X_train_np = X_train_all[:num_train]
    Y_train_clean_np = Y_train_all[:num_train]

    X_train = torch.tensor(
        X_train_np,
        dtype=torch.float32,
        device=DEVICE
    )

    for seed_index, seed in enumerate(SEEDS):

        print(
            f"\nSeed {seed} "
            f"({seed_index + 1}/{len(SEEDS)})"
        )

        # Retrieve the correct noise realization for this seed.
        noise_all = noise_bank[seed]

        Y_train_noisy_np = (
            Y_train_clean_np
            + NOISE_STD * noise_all[:num_train]
        )

        actual_noise_std = np.std(
            Y_train_noisy_np - Y_train_clean_np
        )

        Y_train = torch.tensor(
            Y_train_noisy_np,
            dtype=torch.float32,
            device=DEVICE
        )

        print("Actual noise std:", actual_noise_std)

        # ----------------------------------------------------
        # Train MLP
        # ----------------------------------------------------

        print("\nTraining MLP on Intel XPU...")

        mlp_model, mlp_time = train_mlp(
            X_train,
            Y_train,
            seed
        )

        mlp_metrics = evaluate_model(mlp_model)

        print("MLP test MSE:", mlp_metrics["test_mse"])
        print("MLP relative L2:", mlp_metrics["relative_l2_error"])
        print(
            "MLP PDE residual:",
            mlp_metrics["mean_squared_pde_residual"]
        )

        mlp_result = {
            "seed": seed,
            "training_observations": num_train,
            "noise_std": NOISE_STD,
            "actual_noise_std": actual_noise_std,
            "model": "MLP",
            **mlp_metrics,
            "training_time_seconds": mlp_time
        }

        results.append(mlp_result)

        # ----------------------------------------------------
        # Train PINN
        # ----------------------------------------------------

        print("\nTraining PINN on Intel XPU...")

        pinn_model, pinn_time = train_pinn(
            X_train,
            Y_train,
            seed
        )

        pinn_metrics = evaluate_model(pinn_model)

        print("PINN test MSE:", pinn_metrics["test_mse"])
        print("PINN relative L2:", pinn_metrics["relative_l2_error"])
        print(
            "PINN PDE residual:",
            pinn_metrics["mean_squared_pde_residual"]
        )

        pinn_result = {
            "seed": seed,
            "training_observations": num_train,
            "noise_std": NOISE_STD,
            "actual_noise_std": actual_noise_std,
            "model": "PINN",
            **pinn_metrics,
            "training_time_seconds": pinn_time
        }

        results.append(pinn_result)

        # Save after every completed model pair.
        save_individual_results()

        print(
            f"\nCompleted size={num_train}, seed={seed}"
        )


# ============================================================
# 14. Calculate summary statistics
# ============================================================

summary = []

METRICS = [
    "test_mse",
    "relative_l2_error",
    "mean_squared_pde_residual",
    "training_time_seconds"
]

for num_train in TRAIN_SIZES:

    for model_type in ["MLP", "PINN"]:

        subset = [
            row for row in results
            if row["training_observations"] == num_train
            and row["model"] == model_type
        ]

        summary_row = {
            "training_observations": num_train,
            "model": model_type
        }

        for metric in METRICS:

            values = np.array(
                [row[metric] for row in subset],
                dtype=float
            )

            summary_row[f"{metric}_mean"] = np.mean(values)

            summary_row[f"{metric}_std"] = np.std(
                values,
                ddof=1
            )

        summary.append(summary_row)


SUMMARY_FILE = os.path.join(
    OUTPUT_DIR,
    "summary.csv"
)

with open(
    SUMMARY_FILE,
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(summary[0].keys())
    )

    writer.writeheader()
    writer.writerows(summary)


# ============================================================
# 15. Generate comparison plots
# ============================================================

def plot_metric(
    metric,
    ylabel,
    filename,
    use_log=True
):

    plt.figure(figsize=(9, 6))

    for model_type in ["MLP", "PINN"]:

        rows = [
            row for row in summary
            if row["model"] == model_type
        ]

        means = [
            row[f"{metric}_mean"]
            for row in rows
        ]

        stds = [
            row[f"{metric}_std"]
            for row in rows
        ]

        plt.errorbar(
            TRAIN_SIZES,
            means,
            yerr=stds,
            marker="o",
            capsize=4,
            linewidth=2,
            label=model_type
        )

    plt.xlabel("Number of training observations")
    plt.ylabel(ylabel)

    plt.title(
        f"{ylabel} vs Training Data Availability"
    )

    if use_log:
        plt.yscale("log")

    plt.xticks(TRAIN_SIZES)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(FIGURE_DIR, filename),
        dpi=300
    )

    plt.close()


plot_metric(
    "relative_l2_error",
    "Relative L2 Error",
    "relative_l2_vs_training_size.png"
)

plot_metric(
    "test_mse",
    "Test MSE",
    "test_mse_vs_training_size.png"
)

plot_metric(
    "mean_squared_pde_residual",
    "Mean Squared PDE Residual",
    "pde_residual_vs_training_size.png"
)

plot_metric(
    "training_time_seconds",
    "Training Time (seconds)",
    "training_time_vs_training_size.png",
    use_log=False
)


# ============================================================
# 16. Print final summary
# ============================================================

print("\n" + "=" * 75)
print("DATA SCARCITY EXPERIMENT COMPLETED")
print("=" * 75)

print("\nRELATIVE L2 ERROR")

for row in summary:

    print(
        f"{row['model']:5s} | "
        f"Observations: {row['training_observations']:3d} | "
        f"Mean: {row['relative_l2_error_mean']:.8f} | "
        f"Std: {row['relative_l2_error_std']:.8f}"
    )

print("\nTEST MSE")

for row in summary:

    print(
        f"{row['model']:5s} | "
        f"Observations: {row['training_observations']:3d} | "
        f"Mean: {row['test_mse_mean']:.8e} | "
        f"Std: {row['test_mse_std']:.8e}"
    )

print("\nResults saved to:", OUTPUT_DIR)
print("Individual results:", RESULTS_FILE)
print("Summary:", SUMMARY_FILE)
print("Figures:", FIGURE_DIR)

print("\nAll experiments used Intel XPU.")
