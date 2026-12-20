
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

SEEDS = [21]

D = 0.1
NOISE_STD = 0.05
NUM_TRAIN = 100

# Reduced epochs for the initial XPU test
MLP_EPOCHS = 100
PINN_EPOCHS = 150

LEARNING_RATE = 0.001

NUM_COLLOCATION = 1000
NUM_INITIAL = 200
NUM_BOUNDARY = 200

LAMBDA_DATA = 1.0
LAMBDA_PDE = 1.0
LAMBDA_INITIAL = 10.0
LAMBDA_BOUNDARY = 10.0

OUTPUT_DIR = "results/multiseed_xpu_test"
FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)

# Require Intel XPU. Never silently fall back to CPU.
if not torch.xpu.is_available():
    raise RuntimeError(
        "Intel XPU is unavailable. "
        "This test must run on the Intel GPU."
    )

DEVICE = torch.device("xpu")

def synchronize():
    if DEVICE.type == "xpu":
        torch.xpu.synchronize()

print("=" * 60)
print("MULTI-SEED DIFFUSION PINN - INTEL XPU TEST")
print("=" * 60)

print("PyTorch:", torch.__version__)
print("Device:", DEVICE)
print("GPU:", torch.xpu.get_device_name(0))
print("Seeds:", SEEDS)
print("Noise standard deviation:", NOISE_STD)
print("Training observations:", NUM_TRAIN)
print("MLP epochs:", MLP_EPOCHS)
print("PINN epochs:", PINN_EPOCHS)


# ============================================================
# 2. Load fixed dataset
# ============================================================

dataset = np.load("data/diffusion_dataset.npz")

all_inputs = dataset["inputs"]
all_targets = dataset["targets"]

train_indices = dataset["train_indices"]
test_indices = dataset["test_indices"]

# Same 100 training locations for every seed
selected_train_indices = train_indices[:NUM_TRAIN]

X_train_np = all_inputs[selected_train_indices]
Y_train_clean_np = all_targets[selected_train_indices]

# Same clean test set for every seed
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
# 3. Evaluation grid and analytical solution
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
# 4. Neural network architecture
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
# 5. PDE residual calculation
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
# 6. Evaluation function
# ============================================================

def evaluate_model(model, model_type):

    model.eval()

    # Test MSE on clean observations
    with torch.no_grad():

        predictions = model(X_test)

        test_mse = nn.functional.mse_loss(
            predictions,
            Y_test
        ).item()

        # Prediction over complete domain
        predicted_C = (
            model(grid_inputs)
            .cpu()
            .numpy()
            .reshape(100, 100)
        )

    # Relative L2 error
    relative_l2 = (
        np.linalg.norm(predicted_C - actual_C)
        / np.linalg.norm(actual_C)
    )

    # PDE residual requires autograd
    with torch.enable_grad():

        residual = calculate_pde_residual(
            model,
            grid_inputs
        )

        pde_residual = torch.mean(
            residual**2
        ).item()

    return {
        "test_mse": test_mse,
        "relative_l2_error": relative_l2,
        "mean_squared_pde_residual": pde_residual
    }


# ============================================================
# 7. Train MLP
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
    elapsed_time = time.perf_counter() - start_time

    print(f"MLP training time: {elapsed_time:.3f} seconds")

    return model, elapsed_time


# ============================================================
# 8. Train PINN
# ============================================================

def train_pinn(X_train, Y_train, seed):

    torch.manual_seed(seed)
    np.random.seed(seed)

    model = DiffusionNet().to(DEVICE)

    # Generate physics points after setting the seed
    X_f = torch.rand(
        NUM_COLLOCATION, 2,
        device=DEVICE
    )

    # Initial condition
    x_initial = torch.rand(
        NUM_INITIAL, 1,
        device=DEVICE
    )

    X_initial = torch.cat(
        (x_initial, torch.zeros_like(x_initial)),
        dim=1
    )

    Y_initial = torch.sin(np.pi * x_initial)

    # Boundary conditions
    t_boundary = torch.rand(
        NUM_BOUNDARY, 1,
        device=DEVICE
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
        NUM_BOUNDARY, 1,
        device=DEVICE
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    synchronize()
    start_time = time.perf_counter()

    for epoch in range(PINN_EPOCHS):

        model.train()

        # Data loss
        predictions = model(X_train)

        loss_data = nn.functional.mse_loss(
            predictions,
            Y_train
        )

        # PDE loss
        residual = calculate_pde_residual(
            model,
            X_f
        )

        loss_pde = torch.mean(residual**2)

        # Initial condition loss
        initial_predictions = model(X_initial)

        loss_initial = nn.functional.mse_loss(
            initial_predictions,
            Y_initial
        )

        # Boundary condition loss
        left_predictions = model(X_left)
        right_predictions = model(X_right)

        loss_boundary = (
            nn.functional.mse_loss(
                left_predictions,
                Y_boundary
            )
            +
            nn.functional.mse_loss(
                right_predictions,
                Y_boundary
            )
        )

        # Total loss
        loss = (
            LAMBDA_DATA * loss_data
            + LAMBDA_PDE * loss_pde
            + LAMBDA_INITIAL * loss_initial
            + LAMBDA_BOUNDARY * loss_boundary
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 50 == 0:
            print(
                f"PINN Epoch [{epoch+1}/{PINN_EPOCHS}] "
                f"Total: {loss.item():.8f} "
                f"Data: {loss_data.item():.8f} "
                f"PDE: {loss_pde.item():.8f}"
            )

    synchronize()
    elapsed_time = time.perf_counter() - start_time

    print(f"PINN training time: {elapsed_time:.3f} seconds")

    return model, elapsed_time


# ============================================================
# 9. Run experiments
# ============================================================

results = []

for run_number, seed in enumerate(SEEDS, start=1):

    print("\n" + "=" * 60)
    print(f"SEED {seed} ({run_number}/{len(SEEDS)})")
    print("=" * 60)

    # Generate reproducible Gaussian noise
    rng = np.random.default_rng(seed)

    noise = rng.normal(
        loc=0.0,
        scale=NOISE_STD,
        size=Y_train_clean_np.shape
    ).astype(np.float32)

    Y_train_noisy_np = Y_train_clean_np + noise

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

    print("Actual noise standard deviation:", np.std(noise))

    # --------------------------------------------------------
    # MLP
    # --------------------------------------------------------

    print(f"\nTraining MLP | Seed {seed}")

    mlp, mlp_time = train_mlp(
        X_train,
        Y_train,
        seed
    )

    mlp_metrics = evaluate_model(
        mlp,
        "MLP"
    )

    print("MLP Test MSE:", mlp_metrics["test_mse"])
    print("MLP Relative L2:", mlp_metrics["relative_l2_error"])

    results.append({
        "seed": seed,
        "model": "MLP",
        "noise_std": NOISE_STD,
        "training_time_seconds": mlp_time,
        **mlp_metrics
    })

    del mlp

    # --------------------------------------------------------
    # PINN
    # --------------------------------------------------------

    print(f"\nTraining PINN | Seed {seed}")

    pinn, pinn_time = train_pinn(
        X_train,
        Y_train,
        seed
    )

    pinn_metrics = evaluate_model(
        pinn,
        "PINN"
    )

    print("PINN Test MSE:", pinn_metrics["test_mse"])
    print("PINN Relative L2:", pinn_metrics["relative_l2_error"])
    print(
        "PINN PDE Residual:",
        pinn_metrics["mean_squared_pde_residual"]
    )

    results.append({
        "seed": seed,
        "model": "PINN",
        "noise_std": NOISE_STD,
        "training_time_seconds": pinn_time,
        **pinn_metrics
    })

    del pinn

    # Save intermediate results after every seed
    fieldnames = [
        "seed",
        "model",
        "noise_std",
        "training_time_seconds",
        "test_mse",
        "relative_l2_error",
        "mean_squared_pde_residual"
    ]

    with open(
        os.path.join(OUTPUT_DIR, "individual_results.csv"),
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nSeed {seed} completed.")


# ============================================================
# 10. Calculate summary statistics
# ============================================================

summary = []

for model_name in ["MLP", "PINN"]:

    model_results = [
        row for row in results
        if row["model"] == model_name
    ]

    for metric in [
        "test_mse",
        "relative_l2_error",
        "mean_squared_pde_residual",
        "training_time_seconds"
    ]:

        values = np.array([
            row[metric] for row in model_results
        ])

        summary.append({
            "model": model_name,
            "metric": metric,
            "mean": np.mean(values),
            "std": np.std(values, ddof=1) if len(values) > 1 else 0.0
        })


# Save summary CSV
with open(
    os.path.join(OUTPUT_DIR, "summary.csv"),
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=["model", "metric", "mean", "std"]
    )

    writer.writeheader()
    writer.writerows(summary)


# ============================================================
# 11. Print summary
# ============================================================

print("\n" + "=" * 60)
print("XPU TEST SUMMARY")
print("=" * 60)

for item in summary:

    print(
        f"{item['model']:5s} | "
        f"{item['metric']:30s} | "
        f"Mean: {item['mean']:.8e} | "
        f"Std: {item['std']:.8e}"
    )


# ============================================================
# 12. Generate comparison plots
# ============================================================

metrics_to_plot = [
    ("relative_l2_error", "Relative L2 Error", "relative_l2_comparison.png"),
    ("test_mse", "Test MSE", "test_mse_comparison.png")
]

for metric, ylabel, filename in metrics_to_plot:

    mlp_values = [
        row[metric] for row in results
        if row["model"] == "MLP"
    ]

    pinn_values = [
        row[metric] for row in results
        if row["model"] == "PINN"
    ]

    plt.figure(figsize=(9, 5))

    positions = np.arange(len(SEEDS))

    plt.plot(
        positions,
        mlp_values,
        marker="o",
        label="MLP"
    )

    plt.plot(
        positions,
        pinn_values,
        marker="s",
        label="PINN"
    )

    plt.xticks(positions, SEEDS)
    plt.xlabel("Random Seed")
    plt.ylabel(ylabel)
    plt.title(f"{ylabel}: MLP vs PINN (XPU Test)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        os.path.join(FIGURE_DIR, filename),
        dpi=300
    )

    plt.close()


# ============================================================
# 13. Final message
# ============================================================

print("\n" + "=" * 60)
print("XPU TEST COMPLETED SUCCESSFULLY")
print("=" * 60)

print("Device:", DEVICE)
print("Individual results:")
print(os.path.join(OUTPUT_DIR, "individual_results.csv"))

print("Summary:")
print(os.path.join(OUTPUT_DIR, "summary.csv"))

print("Figures:")
print(FIGURE_DIR)
