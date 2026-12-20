
import os
import csv
import time
import random

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "results/spatially_varying_diffusion_xpu/reference_dataset.npz"
OUTPUT_DIR = "results/fourier_inverse_pinn_xpu"
FIGURE_DIR = f"{OUTPUT_DIR}/figures"

os.makedirs(FIGURE_DIR, exist_ok=True)

DEVICE = torch.device("xpu")

SEEDS = [21, 42, 123, 456, 789]

NUM_TRAIN = 800
NUM_TEST = 4000
NOISE_STD = 0.01

EPOCHS = 3000
LEARNING_RATE = 0.001

NUM_COLLOCATION = 1000
NUM_INITIAL = 256
NUM_BOUNDARY = 256
NUM_POSITIVITY = 256

LAMBDA_DATA = 1.0
LAMBDA_PDE = 1.0
LAMBDA_INITIAL = 10.0
LAMBDA_BOUNDARY = 10.0
LAMBDA_POSITIVITY = 10.0

TRUE_A = 0.1
TRUE_B = 0.05
TRUE_C = 0.0


# ============================================================
# DEVICE CHECK
# ============================================================

if not torch.xpu.is_available():
    raise RuntimeError("Intel XPU is unavailable.")

print("=" * 70)
print("FOURIER-PARAMETERISED INVERSE PINN")
print("=" * 70)

print("PyTorch:", torch.__version__)
print("Device:", DEVICE)
print("GPU:", torch.xpu.get_device_name(0))


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.xpu.manual_seed(seed)


# ============================================================
# CONCENTRATION NETWORK
# ============================================================

class ConcentrationNetwork(nn.Module):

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
        return self.network(torch.cat([x, t], dim=1))


# ============================================================
# FOURIER DIFFUSION COEFFICIENT
# ============================================================

class FourierDiffusion(nn.Module):

    def __init__(self):
        super().__init__()

        self.a = nn.Parameter(torch.tensor(0.1))
        self.b = nn.Parameter(torch.tensor(0.0))
        self.c = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):

        return (
            self.a
            + self.b * torch.sin(2.0 * torch.pi * x)
            + self.c * torch.cos(2.0 * torch.pi * x)
        )


# ============================================================
# COMBINED MODEL
# ============================================================

class FourierInversePINN(nn.Module):

    def __init__(self):
        super().__init__()

        self.concentration = ConcentrationNetwork()
        self.diffusion = FourierDiffusion()

    def forward(self, x, t):
        return self.concentration(x, t)


# ============================================================
# PDE RESIDUAL
# ============================================================

def calculate_pde_residual(model, x, t):

    x = x.detach().clone().requires_grad_(True)
    t = t.detach().clone().requires_grad_(True)

    C = model(x, t)

    C_x, C_t = torch.autograd.grad(
        C,
        (x, t),
        grad_outputs=torch.ones_like(C),
        create_graph=True
    )

    C_xx = torch.autograd.grad(
        C_x,
        x,
        grad_outputs=torch.ones_like(C_x),
        create_graph=True
    )[0]

    D = model.diffusion(x)

    D_x = torch.autograd.grad(
        D,
        x,
        grad_outputs=torch.ones_like(D),
        create_graph=True
    )[0]

    # Conservative variable-coefficient diffusion equation:
    # C_t = d/dx(D(x) * C_x)

    residual = C_t - D * C_xx - D_x * C_x

    return residual


# ============================================================
# LOAD AND ALIGN REFERENCE DATA
# ============================================================

def load_reference_data():

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Reference dataset not found: {DATA_PATH}"
        )

    data = np.load(DATA_PATH)

    x_grid = data["x"].astype(np.float32)
    t_grid = data["t"].astype(np.float32)
    C_grid = data["C"].astype(np.float32)
    D_true = data["D"].astype(np.float32)

    # IMPORTANT:
    # C_grid has shape (number_of_times, number_of_positions).
    # Use meshgrid indexing='xy' so X, T and C have matching order.

    X, T = np.meshgrid(
        x_grid,
        t_grid,
        indexing="xy"
    )

    all_x = X.reshape(-1, 1).astype(np.float32)
    all_t = T.reshape(-1, 1).astype(np.float32)

    # No transpose: this is the matching flattening order.
    all_C = C_grid.reshape(-1, 1).astype(np.float32)

    assert len(all_x) == len(all_t) == len(all_C)

    print("\nReference data loaded.")
    print("Concentration shape:", C_grid.shape)
    print("Flattened observations:", len(all_C))

    # Verify the initial condition alignment.
    initial_mask = np.isclose(all_t[:, 0], 0.0)

    initial_error = np.mean(
        (
            all_C[initial_mask, 0]
            - np.sin(np.pi * all_x[initial_mask, 0])
        ) ** 2
    )

    print(f"Initial condition alignment MSE: {initial_error:.8e}")

    return x_grid, t_grid, D_true, all_x, all_t, all_C


# ============================================================
# FIXED TRAIN/TEST SPLIT
# ============================================================

def prepare_split(all_x, all_t, all_C):

    rng = np.random.default_rng(98765)

    indices = rng.permutation(len(all_x))

    test_indices = indices[:NUM_TEST]
    training_pool = indices[NUM_TEST:]

    if NUM_TRAIN > len(training_pool):
        raise ValueError("Insufficient training observations.")

    return (
        training_pool,
        all_x[test_indices],
        all_t[test_indices],
        all_C[test_indices]
    )


# ============================================================
# CSV WRITER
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
# TRAIN ONE SEED
# ============================================================

def train_one_seed(
    seed,
    all_x,
    all_t,
    all_C,
    training_pool,
    x_test_np,
    t_test_np,
    y_test_np,
    x_grid,
    D_true
):

    set_seed(seed)

    rng = np.random.default_rng(seed + 20000)

    selected = rng.choice(
        training_pool,
        size=NUM_TRAIN,
        replace=False
    )

    x_train_np = all_x[selected]
    t_train_np = all_t[selected]
    y_clean_np = all_C[selected]

    noise = rng.normal(
        0.0,
        NOISE_STD,
        size=y_clean_np.shape
    ).astype(np.float32)

    y_train_np = y_clean_np + noise

    def tensor(array):
        return torch.tensor(
            array,
            dtype=torch.float32,
            device=DEVICE
        )

    x_train = tensor(x_train_np)
    t_train = tensor(t_train_np)
    y_train = tensor(y_train_np)

    x_test = tensor(x_test_np)
    t_test = tensor(t_test_np)
    y_test = tensor(y_test_np)

    # Reproducible physics sampling.
    generator = torch.Generator(device=DEVICE)
    generator.manual_seed(seed + 10000)

    x_col = torch.rand(
        NUM_COLLOCATION, 1,
        generator=generator,
        device=DEVICE
    )

    t_col = torch.rand(
        NUM_COLLOCATION, 1,
        generator=generator,
        device=DEVICE
    )

    x_initial = torch.rand(
        NUM_INITIAL, 1,
        generator=generator,
        device=DEVICE
    )

    t_initial = torch.zeros(
        NUM_INITIAL, 1,
        device=DEVICE
    )

    y_initial = torch.sin(torch.pi * x_initial)

    t_boundary = torch.rand(
        NUM_BOUNDARY, 1,
        generator=generator,
        device=DEVICE
    )

    x_left = torch.zeros(
        NUM_BOUNDARY, 1,
        device=DEVICE
    )

    x_right = torch.ones(
        NUM_BOUNDARY, 1,
        device=DEVICE
    )

    x_positive = torch.linspace(
        0.0, 1.0, NUM_POSITIVITY,
        device=DEVICE
    ).reshape(-1, 1)

    model = FourierInversePINN().to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    print(f"\nStarting seed {seed}")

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
            model, x_col, t_col
        )

        pde_loss = torch.mean(residual ** 2)

        # Initial condition loss.
        initial_prediction = model(
            x_initial, t_initial
        )

        initial_loss = torch.mean(
            (initial_prediction - y_initial) ** 2
        )

        # Boundary condition loss.
        left_prediction = model(
            x_left, t_boundary
        )

        right_prediction = model(
            x_right, t_boundary
        )

        boundary_loss = (
            torch.mean(left_prediction ** 2)
            + torch.mean(right_prediction ** 2)
        )

        # Positivity penalty for D(x).
        D_positive = model.diffusion(x_positive)

        positivity_loss = torch.mean(
            F.relu(1e-4 - D_positive) ** 2
        )

        total_loss = (
            LAMBDA_DATA * data_loss
            + LAMBDA_PDE * pde_loss
            + LAMBDA_INITIAL * initial_loss
            + LAMBDA_BOUNDARY * boundary_loss
            + LAMBDA_POSITIVITY * positivity_loss
        )

        total_loss.backward()
        optimizer.step()

        if (epoch + 1) % 500 == 0:

            print(
                f"Seed {seed} | "
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Total: {total_loss.item():.6e} | "
                f"PDE: {pde_loss.item():.6e} | "
                f"D parameters: "
                f"a={model.diffusion.a.item():.6f}, "
                f"b={model.diffusion.b.item():.6f}, "
                f"c={model.diffusion.c.item():.6f}"
            )

    torch.xpu.synchronize()

    training_time = time.perf_counter() - start_time

    # Evaluation.
    model.eval()

    with torch.no_grad():

        predictions = model(x_test, t_test)

        test_mse = torch.mean(
            (predictions - y_test) ** 2
        ).item()

        concentration_relative_l2 = (
            torch.linalg.norm(predictions - y_test)
            / torch.linalg.norm(y_test)
        ).item()

        x_profile = tensor(
            x_grid.reshape(-1, 1)
        )

        D_reference = tensor(
            D_true.reshape(-1, 1)
        )

        D_estimated = model.diffusion(x_profile)

        diffusion_mse = torch.mean(
            (D_estimated - D_reference) ** 2
        ).item()

        diffusion_relative_l2 = (
            torch.linalg.norm(D_estimated - D_reference)
            / torch.linalg.norm(D_reference)
        ).item()

        estimated_profile = (
            D_estimated.cpu().numpy().flatten()
        )

        a = model.diffusion.a.item()
        b = model.diffusion.b.item()
        c = model.diffusion.c.item()

    # PDE residual diagnostic.
    with torch.enable_grad():

        residual = calculate_pde_residual(
            model, x_col, t_col
        )

        pde_residual = torch.mean(
            residual ** 2
        ).item()

    result = {
        "seed": seed,
        "a_estimated": a,
        "b_estimated": b,
        "c_estimated": c,
        "test_mse": test_mse,
        "concentration_relative_l2": concentration_relative_l2,
        "diffusion_mse": diffusion_mse,
        "diffusion_relative_l2": diffusion_relative_l2,
        "mean_squared_pde_residual": pde_residual,
        "training_time_seconds": training_time
    }

    print("\nSeed completed:", seed)
    for key, value in result.items():
        if key != "seed":
            print(f"{key}: {value:.8e}")

    return result, estimated_profile


# ============================================================
# SUMMARY
# ============================================================

def calculate_summary(results):

    metrics = [
        "a_estimated",
        "b_estimated",
        "c_estimated",
        "test_mse",
        "concentration_relative_l2",
        "diffusion_mse",
        "diffusion_relative_l2",
        "mean_squared_pde_residual",
        "training_time_seconds"
    ]

    rows = []

    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)

    for metric in metrics:

        values = np.array(
            [row[metric] for row in results],
            dtype=np.float64
        )

        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1))

        print(f"{metric}: {mean:.8e} +/- {std:.8e}")

        rows.append({
            "metric": metric,
            "mean": mean,
            "std": std
        })

    return rows


# ============================================================
# PROFILE PLOT
# ============================================================

def plot_profiles(x, true_D, profiles):

    profiles = np.asarray(profiles)

    mean_profile = np.mean(profiles, axis=0)

    std_profile = np.std(
        profiles,
        axis=0,
        ddof=1
    )

    plt.figure(figsize=(10, 6))

    plt.plot(
        x,
        true_D,
        linewidth=2.5,
        label="True D(x)"
    )

    plt.plot(
        x,
        mean_profile,
        "--",
        linewidth=2,
        label="Estimated D(x)"
    )

    plt.fill_between(
        x,
        mean_profile - std_profile,
        mean_profile + std_profile,
        alpha=0.2,
        label="Across-seed standard deviation"
    )

    plt.xlabel("Position x")
    plt.ylabel("Diffusion coefficient D(x)")
    plt.title("Fourier Inverse PINN: Diffusion Recovery")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        f"{FIGURE_DIR}/diffusion_recovery.png",
        dpi=300
    )

    plt.close()


# ============================================================
# MAIN
# ============================================================

def main():

    (
        x_grid,
        t_grid,
        D_true,
        all_x,
        all_t,
        all_C
    ) = load_reference_data()

    (
        training_pool,
        x_test,
        t_test,
        y_test
    ) = prepare_split(
        all_x, all_t, all_C
    )

    results = []
    profiles = []

    for index, seed in enumerate(SEEDS, start=1):

        print("\n" + "=" * 70)
        print(f"RUN {index}/{len(SEEDS)} | SEED {seed}")
        print("=" * 70)

        result, profile = train_one_seed(
            seed,
            all_x,
            all_t,
            all_C,
            training_pool,
            x_test,
            t_test,
            y_test,
            x_grid,
            D_true
        )

        results.append(result)
        profiles.append(profile)

        save_csv(
            f"{OUTPUT_DIR}/individual_results.csv",
            results
        )

        np.save(
            f"{OUTPUT_DIR}/estimated_profiles.npy",
            np.asarray(profiles)
        )

    summary = calculate_summary(results)

    save_csv(
        f"{OUTPUT_DIR}/summary.csv",
        summary
    )

    save_csv(
        f"{OUTPUT_DIR}/coefficients.csv",
        results
    )

    plot_profiles(
        x_grid,
        D_true,
        profiles
    )

    mean_profile = np.mean(
        np.asarray(profiles),
        axis=0
    )

    std_profile = np.std(
        np.asarray(profiles),
        axis=0,
        ddof=1
    )

    profile_rows = []

    for i, x in enumerate(x_grid):

        profile_rows.append({
            "x": float(x),
            "true_D": float(D_true[i]),
            "estimated_D_mean": float(mean_profile[i]),
            "estimated_D_std": float(std_profile[i])
        })

    save_csv(
        f"{OUTPUT_DIR}/diffusion_profile.csv",
        profile_rows
    )

    print("\nEXPERIMENT COMPLETED.")
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
