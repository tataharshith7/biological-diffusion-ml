
import os
import csv
import time
import gc
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# ============================================================
# 1. Configuration
# ============================================================

SEEDS = [21, 42, 123, 456, 789]
NOISE_LEVELS = [0.0, 0.01, 0.025, 0.05, 0.10]

D = 0.1
NUM_TRAIN = 100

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

OUTPUT_DIR = "results/noise_sensitivity_xpu"
FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)

# Strict Intel XPU enforcement. No CPU fallback.
if not torch.xpu.is_available():
    raise RuntimeError(
        "Intel XPU unavailable. Refusing CPU fallback."
    )

DEVICE = torch.device("xpu")


def synchronize():
    torch.xpu.synchronize()


print("=" * 65)
print("NOISE SENSITIVITY EXPERIMENT - INTEL XPU")
print("=" * 65)
print("PyTorch:", torch.__version__)
print("Device:", DEVICE)
print("GPU:", torch.xpu.get_device_name(0))
print("Seeds:", SEEDS)
print("Noise levels:", NOISE_LEVELS)


# ============================================================
# 2. Load fixed dataset
# ============================================================

dataset = np.load("data/diffusion_dataset.npz")

all_inputs = dataset["inputs"]
all_targets = dataset["targets"]

train_indices = dataset["train_indices"]
test_indices = dataset["test_indices"]

selected_train_indices = train_indices[:NUM_TRAIN]

X_train_np = all_inputs[selected_train_indices]
Y_train_clean_np = all_targets[selected_train_indices]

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


# ============================================================
# 3. Evaluation grid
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
# 4. Neural network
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
# 5. PDE residual
# ============================================================

def calculate_pde_residual(model, xt):

    xt = xt.clone().detach().requires_grad_(True)

    concentration = model(xt)

    gradients = torch.autograd.grad(
        concentration,
        xt,
        grad_outputs=torch.ones_like(concentration),
        create_graph=True
    )[0]

    C_x = gradients[:, 0:1]
    C_t = gradients[:, 1:2]

    second_gradients = torch.autograd.grad(
        C_x,
        xt,
        grad_outputs=torch.ones_like(C_x),
        create_graph=True
    )[0]

    C_xx = second_gradients[:, 0:1]

    return C_t - D * C_xx


# ============================================================
# 6. Evaluation
# ============================================================

def evaluate_model(model):

    model.eval()

    with torch.no_grad():

        predictions = model(X_test)

        test_mse = nn.functional.mse_loss(
            predictions, Y_test
        ).item()

        predicted_C = (
            model(grid_inputs)
            .cpu()
            .numpy()
            .reshape(100, 100)
        )

    relative_l2 = (
        np.linalg.norm(predicted_C - actual_C)
        / np.linalg.norm(actual_C)
    )

    with torch.enable_grad():

        residual = calculate_pde_residual(
            model, grid_inputs
        )

        pde_residual = torch.mean(
            residual**2
        ).item()

    return {
        "test_mse": test_mse,
        "relative_l2_error": float(relative_l2),
        "mean_squared_pde_residual": pde_residual
    }


# ============================================================
# 7. Train MLP
# ============================================================

def train_mlp(X_train, Y_train, seed):

    torch.manual_seed(seed)

    model = DiffusionNet().to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    assert next(model.parameters()).device.type == "xpu"

    synchronize()
    start = time.perf_counter()

    for epoch in range(MLP_EPOCHS):

        model.train()

        predictions = model(X_train)

        loss = nn.functional.mse_loss(
            predictions, Y_train
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    synchronize()
    elapsed = time.perf_counter() - start

    return model, elapsed


# ============================================================
# 8. Train PINN
# ============================================================

def train_pinn(X_train, Y_train, seed):

    torch.manual_seed(seed)

    model = DiffusionNet().to(DEVICE)

    X_f = torch.rand(
        NUM_COLLOCATION, 2, device=DEVICE
    )

    x_initial = torch.rand(
        NUM_INITIAL, 1, device=DEVICE
    )

    X_initial = torch.cat(
        (x_initial, torch.zeros_like(x_initial)),
        dim=1
    )

    Y_initial = torch.sin(np.pi * x_initial)

    t_boundary = torch.rand(
        NUM_BOUNDARY, 1, device=DEVICE
    )

    X_left = torch.cat(
        (torch.zeros_like(t_boundary), t_boundary),
        dim=1
    )

    X_right = torch.cat(
        (torch.ones_like(t_boundary), t_boundary),
        dim=1
    )

    Y_boundary = torch.zeros(
        NUM_BOUNDARY, 1, device=DEVICE
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    assert next(model.parameters()).device.type == "xpu"

    synchronize()
    start = time.perf_counter()

    for epoch in range(PINN_EPOCHS):

        model.train()

        predictions = model(X_train)

        loss_data = nn.functional.mse_loss(
            predictions, Y_train
        )

        residual = calculate_pde_residual(
            model, X_f
        )

        loss_pde = torch.mean(residual**2)

        initial_predictions = model(X_initial)

        loss_initial = nn.functional.mse_loss(
            initial_predictions, Y_initial
        )

        left_predictions = model(X_left)
        right_predictions = model(X_right)

        loss_boundary = (
            nn.functional.mse_loss(
                left_predictions, Y_boundary
            )
            +
            nn.functional.mse_loss(
                right_predictions, Y_boundary
            )
        )

        loss = (
            LAMBDA_DATA * loss_data
            + LAMBDA_PDE * loss_pde
            + LAMBDA_INITIAL * loss_initial
            + LAMBDA_BOUNDARY * loss_boundary
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 300 == 0:

            print(
                f"PINN Epoch [{epoch+1}/{PINN_EPOCHS}] "
                f"Total: {loss.item():.8f} "
                f"Data: {loss_data.item():.8f} "
                f"PDE: {loss_pde.item():.8f}"
            )

    synchronize()
    elapsed = time.perf_counter() - start

    return model, elapsed


# ============================================================
# 9. Save results after each model
# ============================================================

FIELDNAMES = [
    "seed",
    "noise_std",
    "actual_noise_std",
    "model",
    "training_time_seconds",
    "test_mse",
    "relative_l2_error",
    "mean_squared_pde_residual"
]

results = []


def save_results():

    path = os.path.join(
        OUTPUT_DIR, "individual_results.csv"
    )

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file, fieldnames=FIELDNAMES
        )

        writer.writeheader()
        writer.writerows(results)


# ============================================================
# 10. Reproducible noise generation
# ============================================================

noise_by_seed = {}

for seed in SEEDS:

    rng = np.random.default_rng(seed)

    noise_by_seed[seed] = rng.normal(
        loc=0.0,
        scale=1.0,
        size=Y_train_clean_np.shape
    ).astype(np.float32)


# ============================================================
# 11. Run experiments
# ============================================================

for noise_std in NOISE_LEVELS:

    print("\n" + "=" * 65)
    print("NOISE STANDARD DEVIATION:", noise_std)
    print("=" * 65)

    for run_number, seed in enumerate(SEEDS, start=1):

        print(f"\nSeed {seed} ({run_number}/{len(SEEDS)})")

        noise = noise_by_seed[seed] * noise_std

        Y_train_noisy_np = (
            Y_train_clean_np + noise
        )

        X_train = torch.tensor(
            X_train_np,
            dtype=torch.float32,
            device=DEVICE
        )

        Y_train = torch.tensor(
            Y_train_noisy_np,
            dtype=torch.float32,
            device=DEVICE
        )

        actual_noise_std = float(np.std(noise))

        print("Actual noise std:", actual_noise_std)

        # ---------------- MLP ----------------

        print("\nTraining MLP on Intel XPU...")

        mlp, mlp_time = train_mlp(
            X_train, Y_train, seed
        )

        mlp_metrics = evaluate_model(mlp)

        print("MLP test MSE:", mlp_metrics["test_mse"])
        print(
            "MLP relative L2:",
            mlp_metrics["relative_l2_error"]
        )

        results.append({
            "seed": seed,
            "noise_std": noise_std,
            "actual_noise_std": actual_noise_std,
            "model": "MLP",
            "training_time_seconds": mlp_time,
            **mlp_metrics
        })

        save_results()

        del mlp
        gc.collect()
        torch.xpu.empty_cache()

        # ---------------- PINN ----------------

        print("\nTraining PINN on Intel XPU...")

        pinn, pinn_time = train_pinn(
            X_train, Y_train, seed
        )

        pinn_metrics = evaluate_model(pinn)

        print("PINN test MSE:", pinn_metrics["test_mse"])
        print(
            "PINN relative L2:",
            pinn_metrics["relative_l2_error"]
        )
        print(
            "PINN PDE residual:",
            pinn_metrics["mean_squared_pde_residual"]
        )

        results.append({
            "seed": seed,
            "noise_std": noise_std,
            "actual_noise_std": actual_noise_std,
            "model": "PINN",
            "training_time_seconds": pinn_time,
            **pinn_metrics
        })

        save_results()

        del pinn, X_train, Y_train
        gc.collect()
        torch.xpu.empty_cache()

        print(f"Completed noise={noise_std}, seed={seed}")


# ============================================================
# 12. Summary statistics
# ============================================================

summary = []

metrics = [
    "test_mse",
    "relative_l2_error",
    "mean_squared_pde_residual",
    "training_time_seconds"
]

for noise_std in NOISE_LEVELS:

    for model_name in ["MLP", "PINN"]:

        subset = [
            row for row in results
            if row["noise_std"] == noise_std
            and row["model"] == model_name
        ]

        for metric in metrics:

            values = np.array([
                row[metric] for row in subset
            ])

            summary.append({
                "noise_std": noise_std,
                "model": model_name,
                "metric": metric,
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1))
            })

with open(
    os.path.join(OUTPUT_DIR, "summary.csv"),
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "noise_std",
            "model",
            "metric",
            "mean",
            "std"
        ]
    )

    writer.writeheader()
    writer.writerows(summary)


# ============================================================
# 13. Generate plots
# ============================================================

plot_metrics = [
    (
        "relative_l2_error",
        "Relative L2 Error",
        "relative_l2_vs_noise.png"
    ),
    (
        "test_mse",
        "Test MSE",
        "test_mse_vs_noise.png"
    ),
    (
        "mean_squared_pde_residual",
        "Mean Squared PDE Residual",
        "pde_residual_vs_noise.png"
    ),
    (
        "training_time_seconds",
        "Training Time (seconds)",
        "training_time_vs_noise.png"
    )
]

for metric, ylabel, filename in plot_metrics:

    plt.figure(figsize=(9, 6))

    for model_name in ["MLP", "PINN"]:

        means = []
        stds = []

        for noise_std in NOISE_LEVELS:

            matching = [
                row for row in summary
                if row["noise_std"] == noise_std
                and row["model"] == model_name
                and row["metric"] == metric
            ]

            means.append(matching[0]["mean"])
            stds.append(matching[0]["std"])

        plt.errorbar(
            NOISE_LEVELS,
            means,
            yerr=stds,
            marker="o",
            capsize=4,
            label=model_name
        )

    plt.xlabel("Noise Standard Deviation")
    plt.ylabel(ylabel)
    plt.title(f"{ylabel} vs Noise Level")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        os.path.join(FIGURE_DIR, filename),
        dpi=300
    )

    plt.close()


# ============================================================
# 14. Completion
# ============================================================

print("\n" + "=" * 65)
print("NOISE SENSITIVITY EXPERIMENT COMPLETED")
print("=" * 65)

print("Device:", DEVICE)
print("GPU:", torch.xpu.get_device_name(0))
print("Total model runs:", len(results))
print("Individual results:", os.path.join(
    OUTPUT_DIR, "individual_results.csv"
))
print("Summary:", os.path.join(
    OUTPUT_DIR, "summary.csv"
))
print("Figures:", FIGURE_DIR)
