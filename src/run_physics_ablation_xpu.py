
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

NUM_TRAIN = 100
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

D = 0.1

OUTPUT_DIR = "results/physics_ablation_xpu"
FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)


# ============================================================
# 2. Model variants
# ============================================================

VARIANTS = {
    "MLP": {
        "pde": False,
        "initial": False,
        "boundary": False,
        "epochs": MLP_EPOCHS
    },

    "DATA_IC_BC": {
        "pde": False,
        "initial": True,
        "boundary": True,
        "epochs": PINN_EPOCHS
    },

    "DATA_PDE": {
        "pde": True,
        "initial": False,
        "boundary": False,
        "epochs": PINN_EPOCHS
    },

    "FULL_PINN": {
        "pde": True,
        "initial": True,
        "boundary": True,
        "epochs": PINN_EPOCHS
    }
}


# ============================================================
# 3. Require Intel XPU
# ============================================================

if not torch.xpu.is_available():
    raise RuntimeError(
        "Intel XPU is unavailable. CPU fallback is disabled."
    )

DEVICE = torch.device("xpu")


def synchronize():
    if DEVICE.type == "xpu":
        torch.xpu.synchronize()


print("=" * 70)
print("PHYSICS ABLATION EXPERIMENT - INTEL XPU")
print("=" * 70)

print("PyTorch:", torch.__version__)
print("Device:", DEVICE)
print("GPU:", torch.xpu.get_device_name(0))
print("Seeds:", SEEDS)
print("Training observations:", NUM_TRAIN)
print("Noise standard deviation:", NOISE_STD)
print("Variants:", list(VARIANTS.keys()))


# ============================================================
# 4. Load fixed dataset
# ============================================================

dataset = np.load("data/diffusion_dataset.npz")

all_inputs = dataset["inputs"]
all_targets = dataset["targets"]

train_indices = dataset["train_indices"]
test_indices = dataset["test_indices"]

if len(train_indices) < NUM_TRAIN:
    raise ValueError("Not enough training observations.")

X_train_all = all_inputs[train_indices[:NUM_TRAIN]]
Y_train_clean_all = all_targets[train_indices[:NUM_TRAIN]]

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

print("\nTraining observations:", len(X_train_all))
print("Test observations:", len(X_test))


# ============================================================
# 5. Generate independent noise for each seed
# ============================================================

noise_bank = {
    seed: np.random.default_rng(seed).normal(
        loc=0.0,
        scale=1.0,
        size=(NUM_TRAIN, 1)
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
    np.column_stack(
        (X_grid.ravel(), T_grid.ravel())
    ),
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
# 8. PDE residual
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
# 9. Generate physics points for each seed
# ============================================================

def generate_physics_points(seed):

    # Keep the physics sampling identical across variants
    # for a given seed.

    torch.manual_seed(seed + 10000)

    X_f = torch.rand(
        NUM_COLLOCATION,
        2,
        device=DEVICE
    )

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

    t_boundary = torch.rand(
        NUM_BOUNDARY,
        1,
        device=DEVICE
    )

    half = NUM_BOUNDARY // 2

    x_left = torch.zeros(
        half,
        1,
        device=DEVICE
    )

    x_right = torch.ones(
        NUM_BOUNDARY - half,
        1,
        device=DEVICE
    )

    X_boundary_left = torch.cat(
        [x_left, t_boundary[:half]],
        dim=1
    )

    X_boundary_right = torch.cat(
        [x_right, t_boundary[half:]],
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

    return {
        "X_f": X_f,
        "X_initial": X_initial,
        "Y_initial": Y_initial,
        "X_boundary": X_boundary,
        "Y_boundary": Y_boundary
    }


# ============================================================
# 10. Evaluate model
# ============================================================

def evaluate_model(model):

    model.eval()

    with torch.no_grad():

        predictions = model(X_test)

        test_mse = nn.functional.mse_loss(
            predictions,
            Y_test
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

    # Evaluate PDE residual for every variant.
    # For MLP and models without PDE loss, this is
    # a diagnostic only, not a training objective.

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
# 11. Train one model variant
# ============================================================

def train_variant(
    variant_name,
    config,
    X_train,
    Y_train,
    physics
):

    # Same initialization seed for every variant
    # within a particular experimental seed.

    seed = CURRENT_SEED
    torch.manual_seed(seed)

    model = DiffusionNet().to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    epochs = config["epochs"]

    synchronize()
    start_time = time.perf_counter()

    for epoch in range(epochs):

        model.train()

        # --------------------------------------------
        # Data loss
        # --------------------------------------------

        predictions = model(X_train)

        loss_data = nn.functional.mse_loss(
            predictions,
            Y_train
        )

        total_loss = LAMBDA_DATA * loss_data

        # --------------------------------------------
        # PDE loss
        # --------------------------------------------

        if config["pde"]:

            residual = calculate_pde_residual(
                model,
                physics["X_f"]
            )

            loss_pde = torch.mean(
                residual ** 2
            )

            total_loss = (
                total_loss
                + LAMBDA_PDE * loss_pde
            )

        # --------------------------------------------
        # Initial condition loss
        # --------------------------------------------

        if config["initial"]:

            initial_predictions = model(
                physics["X_initial"]
            )

            loss_initial = nn.functional.mse_loss(
                initial_predictions,
                physics["Y_initial"]
            )

            total_loss = (
                total_loss
                + LAMBDA_INITIAL * loss_initial
            )

        # --------------------------------------------
        # Boundary condition loss
        # --------------------------------------------

        if config["boundary"]:

            boundary_predictions = model(
                physics["X_boundary"]
            )

            loss_boundary = nn.functional.mse_loss(
                boundary_predictions,
                physics["Y_boundary"]
            )

            total_loss = (
                total_loss
                + LAMBDA_BOUNDARY * loss_boundary
            )

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        if (epoch + 1) % 500 == 0:

            print(
                f"{variant_name} | "
                f"Epoch {epoch + 1}/{epochs} | "
                f"Loss: {total_loss.item():.8f}"
            )

    synchronize()

    training_time = (
        time.perf_counter() - start_time
    )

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
# 13. Run ablation experiment
# ============================================================

CURRENT_SEED = None

for seed_index, seed in enumerate(SEEDS):

    CURRENT_SEED = seed

    print("\n" + "=" * 70)
    print(
        f"SEED {seed} "
        f"({seed_index + 1}/{len(SEEDS)})"
    )
    print("=" * 70)

    # Same noisy observations for all four variants.
    noise = noise_bank[seed]

    Y_train_noisy_np = (
        Y_train_clean_all
        + NOISE_STD * noise
    )

    actual_noise_std = np.std(
        Y_train_noisy_np - Y_train_clean_all
    )

    print("Actual noise std:", actual_noise_std)

    X_train = torch.tensor(
        X_train_all,
        dtype=torch.float32,
        device=DEVICE
    )

    Y_train = torch.tensor(
        Y_train_noisy_np,
        dtype=torch.float32,
        device=DEVICE
    )

    # Generate physics points once per seed.
    # Reuse them across all physics-enabled variants.
    physics = generate_physics_points(seed)

    for variant_name, config in VARIANTS.items():

        print("\n" + "-" * 55)
        print("Training variant:", variant_name)
        print("-" * 55)

        model, training_time = train_variant(
            variant_name,
            config,
            X_train,
            Y_train,
            physics
        )

        metrics = evaluate_model(model)

        print("Test MSE:", metrics["test_mse"])
        print(
            "Relative L2 error:",
            metrics["relative_l2_error"]
        )
        print(
            "Mean squared PDE residual:",
            metrics["mean_squared_pde_residual"]
        )
        print("Training time:", training_time)

        result = {
            "seed": seed,
            "training_observations": NUM_TRAIN,
            "noise_std": NOISE_STD,
            "actual_noise_std": actual_noise_std,
            "model": variant_name,
            **metrics,
            "training_time_seconds": training_time
        }

        results.append(result)

        save_individual_results()

        del model
        synchronize()

        print(
            f"Completed seed={seed}, "
            f"variant={variant_name}"
        )


# ============================================================
# 14. Calculate summary statistics
# ============================================================

METRICS = [
    "test_mse",
    "relative_l2_error",
    "mean_squared_pde_residual",
    "training_time_seconds"
]

summary = []

for variant_name in VARIANTS:

    subset = [
        row for row in results
        if row["model"] == variant_name
    ]

    summary_row = {
        "model": variant_name,
        "training_observations": NUM_TRAIN
    }

    for metric in METRICS:

        values = np.array(
            [row[metric] for row in subset],
            dtype=float
        )

        summary_row[f"{metric}_mean"] = np.mean(
            values
        )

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

    names = [
        row["model"]
        for row in summary
    ]

    means = [
        row[f"{metric}_mean"]
        for row in summary
    ]

    stds = [
        row[f"{metric}_std"]
        for row in summary
    ]

    plt.figure(figsize=(10, 6))

    plt.bar(
        names,
        means,
        yerr=stds,
        capsize=5
    )

    plt.ylabel(ylabel)
    plt.title(f"Physics Ablation: {ylabel}")

    if use_log:
        plt.yscale("log")

    plt.xticks(rotation=15)
    plt.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(FIGURE_DIR, filename),
        dpi=300
    )

    plt.close()


plot_metric(
    "relative_l2_error",
    "Relative L2 Error",
    "relative_l2_comparison.png"
)

plot_metric(
    "test_mse",
    "Test MSE",
    "test_mse_comparison.png"
)

plot_metric(
    "mean_squared_pde_residual",
    "Mean Squared PDE Residual",
    "pde_residual_comparison.png"
)

plot_metric(
    "training_time_seconds",
    "Training Time (seconds)",
    "training_time_comparison.png",
    use_log=False
)


# ============================================================
# 16. Print final results
# ============================================================

print("\n" + "=" * 75)
print("PHYSICS ABLATION EXPERIMENT COMPLETED")
print("=" * 75)

for row in summary:

    print(
        f"\n{row['model']}"
    )

    for metric in METRICS:

        print(
            f"{metric}: "
            f"{row[f'{metric}_mean']:.8e} "
            f"+/- "
            f"{row[f'{metric}_std']:.8e}"
        )

print("\nResults directory:", OUTPUT_DIR)
print("Individual results:", RESULTS_FILE)
print("Summary:", SUMMARY_FILE)
print("Figures:", FIGURE_DIR)

print("\nAll experiments used Intel XPU.")
