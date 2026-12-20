
import os
import csv
import time
import math
import random

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn


# ============================================================
# 1. CONFIGURATION
# ============================================================

TRUE_D_MEAN = 0.1
INITIAL_D = 0.1

DOMAIN_LENGTH = 1.0
FINAL_TIME = 1.0

NUM_GRID_POINTS = 201
SAVE_EVERY = 100

NUM_TRAIN = 800
NUM_TEST = 4000

NOISE_STD = 0.01

SEEDS = [21, 42, 123, 456, 789]

EPOCHS = 3000
LEARNING_RATE = 0.001

NUM_COLLOCATION = 1000
NUM_INITIAL = 256
NUM_BOUNDARY = 256
NUM_SMOOTHNESS = 256

LAMBDA_DATA = 1.0
LAMBDA_PDE = 1.0
LAMBDA_INITIAL = 10.0
LAMBDA_BOUNDARY = 10.0
LAMBDA_SMOOTHNESS = 0.0001

OUTPUT_DIR = "results/spatially_varying_diffusion_xpu"

FIGURE_DIR = f"{OUTPUT_DIR}/figures"

os.makedirs(FIGURE_DIR, exist_ok=True)

DEVICE = torch.device("xpu")


# ============================================================
# 2. DEVICE CHECK
# ============================================================

if not torch.xpu.is_available():
    raise RuntimeError("Intel XPU is unavailable. Aborting.")

print("=" * 70)
print("SPATIALLY VARYING DIFFUSION - INVERSE PINN")
print("=" * 70)

print(f"PyTorch: {torch.__version__}")
print(f"Device: {DEVICE}")
print(f"GPU: {torch.xpu.get_device_name(0)}")
print(f"True mean D: {TRUE_D_MEAN}")
print(f"Initial D: {INITIAL_D}")
print(f"Training observations: {NUM_TRAIN}")
print(f"Noise standard deviation: {NOISE_STD}")
print(f"Seeds: {SEEDS}")
print(f"Epochs: {EPOCHS}")


# ============================================================
# 3. REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.xpu.manual_seed(seed)


# ============================================================
# 4. TRUE SPATIAL DIFFUSION PROFILE
# ============================================================

def true_diffusion_numpy(x):

    return (
        TRUE_D_MEAN
        * (1.0 + 0.5 * np.sin(2.0 * np.pi * x))
    )


def true_diffusion_torch(x):

    return (
        TRUE_D_MEAN
        * (1.0 + 0.5 * torch.sin(2.0 * torch.pi * x))
    )


def analytical_initial_condition(x):

    return np.sin(np.pi * x)


# ============================================================
# 5. NUMERICAL REFERENCE DATA GENERATION
# ============================================================

def generate_reference_data():

    print("\nGenerating numerical reference solution...")

    x = np.linspace(
        0.0,
        DOMAIN_LENGTH,
        NUM_GRID_POINTS
    )

    dx = x[1] - x[0]

    D_values = true_diffusion_numpy(x)

    D_max = float(np.max(D_values))

    # Explicit finite-volume stability condition.
    dt_limit = 0.4 * dx**2 / D_max

    num_steps = int(np.ceil(FINAL_TIME / dt_limit))

    dt = FINAL_TIME / num_steps

    print(f"Spatial grid points: {NUM_GRID_POINTS}")
    print(f"Time steps: {num_steps}")
    print(f"Time step: {dt:.8e}")

    # Initial concentration.
    C = analytical_initial_condition(x)

    # Enforce zero boundary conditions.
    C[0] = 0.0
    C[-1] = 0.0

    saved_times = [0.0]
    saved_solutions = [C.copy()]

    # Diffusion coefficient at spatial cell faces.
    D_faces = 0.5 * (
        D_values[:-1] + D_values[1:]
    )

    for step in range(1, num_steps + 1):

        # Flux across every interior face.
        flux = (
            D_faces
            * (C[1:] - C[:-1])
            / dx
        )

        # Finite-volume divergence of flux.
        dC_dt = (
            flux[1:] - flux[:-1]
        ) / dx

        C_new = C.copy()

        C_new[1:-1] = (
            C[1:-1] + dt * dC_dt
        )

        # Dirichlet boundary conditions.
        C_new[0] = 0.0
        C_new[-1] = 0.0

        C = C_new

        if step % SAVE_EVERY == 0 or step == num_steps:

            saved_times.append(step * dt)
            saved_solutions.append(C.copy())

    x_grid = np.asarray(x, dtype=np.float32)

    t_grid = np.asarray(
        saved_times,
        dtype=np.float32
    )

    concentration = np.asarray(
        saved_solutions,
        dtype=np.float32
    )

    D_values = np.asarray(
        D_values,
        dtype=np.float32
    )

    np.savez_compressed(
        f"{OUTPUT_DIR}/reference_dataset.npz",
        x=x_grid,
        t=t_grid,
        C=concentration,
        D=D_values
    )

    print("Reference solution generated.")
    print(f"Concentration array shape: {concentration.shape}")

    return x_grid, t_grid, concentration, D_values


# ============================================================
# 6. VISUALIZE REFERENCE SOLUTION
# ============================================================

def save_reference_figures(x, t, C, D):

    X, T = np.meshgrid(x, t)

    plt.figure(figsize=(10, 6))

    plt.contourf(
        X,
        T,
        C,
        levels=40
    )

    plt.colorbar(label="Concentration")
    plt.xlabel("Position x")
    plt.ylabel("Time t")
    plt.title("Numerical Reference Concentration")

    plt.tight_layout()

    plt.savefig(
        f"{FIGURE_DIR}/reference_concentration.png",
        dpi=300
    )

    plt.close()

    plt.figure(figsize=(9, 5))

    plt.plot(
        x,
        D,
        linewidth=2,
        label="True D(x)"
    )

    plt.axhline(
        INITIAL_D,
        linestyle="--",
        label="Initial constant D"
    )

    plt.xlabel("Position x")
    plt.ylabel("Diffusion coefficient")
    plt.title("True Spatial Diffusion Profile")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        f"{FIGURE_DIR}/true_diffusion_profile.png",
        dpi=300
    )

    plt.close()


# ============================================================
# 7. PREPARE TRAINING AND TEST DATA
# ============================================================

def prepare_dataset(x_grid, t_grid, C_grid):

    X, T = np.meshgrid(
        x_grid,
        t_grid,
        indexing="ij"
    )

    # Arrays are flattened into observation pairs.
    all_x = X.reshape(-1, 1)
    all_t = T.reshape(-1, 1)

    all_C = C_grid.T.reshape(-1, 1)

    total_points = len(all_x)

    rng = np.random.default_rng(98765)

    indices = rng.permutation(total_points)

    test_indices = indices[:NUM_TEST]
    training_pool = indices[NUM_TEST:]

    if NUM_TRAIN > len(training_pool):
        raise ValueError("Not enough reference observations.")

    print(f"\nTotal reference observations: {total_points}")
    print(f"Training pool: {len(training_pool)}")
    print(f"Fixed test observations: {len(test_indices)}")

    x_test = all_x[test_indices].astype(np.float32)
    t_test = all_t[test_indices].astype(np.float32)
    y_test = all_C[test_indices].astype(np.float32)

    return (
        all_x,
        all_t,
        all_C,
        training_pool,
        x_test,
        t_test,
        y_test
    )


# ============================================================
# 8. CONCENTRATION NETWORK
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

        inputs = torch.cat([x, t], dim=1)

        return self.network(inputs)


# ============================================================
# 9. DIFFUSION NETWORK
# ============================================================

class DiffusionNetwork(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(1, 32),
            nn.Tanh(),

            nn.Linear(32, 32),
            nn.Tanh(),

            nn.Linear(32, 1)
        )

        # Initialise the network to output approximately 0.1.
        final_layer = self.network[-1]

        nn.init.zeros_(final_layer.weight)

        inverse_softplus = math.log(
            math.expm1(INITIAL_D)
        )

        nn.init.constant_(
            final_layer.bias,
            inverse_softplus
        )

    def forward(self, x):

        raw_output = self.network(x)

        # Positive diffusion coefficient.
        return torch.nn.functional.softplus(raw_output) + 1e-6


# ============================================================
# 10. COMBINED INVERSE PINN
# ============================================================

class SpatialInversePINN(nn.Module):

    def __init__(self):

        super().__init__()

        self.concentration_model = ConcentrationNetwork()

        self.diffusion_model = DiffusionNetwork()

    def forward(self, x, t):

        return self.concentration_model(x, t)

    def diffusion(self, x):

        return self.diffusion_model(x)


# ============================================================
# 11. VARIABLE-COEFFICIENT PDE RESIDUAL
# ============================================================

def calculate_pde_residual(model, x, t):

    x = (
        x.detach()
        .clone()
        .requires_grad_(True)
    )

    t = (
        t.detach()
        .clone()
        .requires_grad_(True)
    )

    C = model(x, t)

    gradients = torch.autograd.grad(
        C,
        (x, t),
        grad_outputs=torch.ones_like(C),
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

    D = model.diffusion(x)

    D_x = torch.autograd.grad(
        D,
        x,
        grad_outputs=torch.ones_like(D),
        create_graph=True
    )[0]

    # C_t = D(x) C_xx + D_x(x) C_x
    residual = (
        C_t
        - D * C_xx
        - D_x * C_x
    )

    return residual


# ============================================================
# 12. TRAIN ONE EXPERIMENT
# ============================================================

def train_one_seed(
    seed,
    x_train_np,
    t_train_np,
    y_train_np,
    x_test_np,
    t_test_np,
    y_test_np,
    x_reference_np,
    D_reference_np
):

    set_seed(seed)

    # --------------------------------------------------------
    # Convert observations to XPU tensors.
    # --------------------------------------------------------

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

    x_reference = torch.tensor(
        x_reference_np.reshape(-1, 1),
        dtype=torch.float32,
        device=DEVICE
    )

    D_reference = torch.tensor(
        D_reference_np.reshape(-1, 1),
        dtype=torch.float32,
        device=DEVICE
    )

    # --------------------------------------------------------
    # Reproducible physics points.
    # --------------------------------------------------------

    generator = torch.Generator(device=DEVICE)

    generator.manual_seed(seed + 10000)

    x_col = torch.rand(
        NUM_COLLOCATION,
        1,
        generator=generator,
        device=DEVICE
    )

    t_col = torch.rand(
        NUM_COLLOCATION,
        1,
        generator=generator,
        device=DEVICE
    )

    # Initial condition points.
    x_initial = torch.rand(
        NUM_INITIAL,
        1,
        generator=generator,
        device=DEVICE
    )

    t_initial = torch.zeros(
        NUM_INITIAL,
        1,
        device=DEVICE
    )

    y_initial = torch.sin(
        torch.pi * x_initial
    )

    # Boundary condition points.
    t_boundary = torch.rand(
        NUM_BOUNDARY,
        1,
        generator=generator,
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

    # Smoothness regularisation points.
    x_smooth = torch.rand(
        NUM_SMOOTHNESS,
        1,
        generator=generator,
        device=DEVICE
    )

    x_smooth.requires_grad_(True)

    # --------------------------------------------------------
    # Initialise model and optimiser.
    # --------------------------------------------------------

    model = SpatialInversePINN().to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    print(f"\nStarting seed {seed}")

    torch.xpu.synchronize()

    start_time = time.perf_counter()

    # --------------------------------------------------------
    # Training loop.
    # --------------------------------------------------------

    for epoch in range(EPOCHS):

        optimizer.zero_grad()

        # Observation loss.
        prediction = model(
            x_train,
            t_train
        )

        data_loss = torch.mean(
            (prediction - y_train) ** 2
        )

        # Variable-coefficient PDE loss.
        residual = calculate_pde_residual(
            model,
            x_col,
            t_col
        )

        pde_loss = torch.mean(
            residual ** 2
        )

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

        # Smoothness regularisation for D(x).
        D_smooth = model.diffusion(x_smooth)

        D_smooth_gradient = torch.autograd.grad(
            D_smooth,
            x_smooth,
            grad_outputs=torch.ones_like(D_smooth),
            create_graph=True
        )[0]

        smoothness_loss = torch.mean(
            D_smooth_gradient ** 2
        )

        # Combined objective.
        total_loss = (
            LAMBDA_DATA * data_loss
            + LAMBDA_PDE * pde_loss
            + LAMBDA_INITIAL * initial_loss
            + LAMBDA_BOUNDARY * boundary_loss
            + LAMBDA_SMOOTHNESS * smoothness_loss
        )

        total_loss.backward()

        optimizer.step()

        if (epoch + 1) % 500 == 0:

            print(
                f"Seed {seed} | "
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Loss: {total_loss.item():.6e} | "
                f"PDE: {pde_loss.item():.6e}"
            )

    torch.xpu.synchronize()

    training_time = (
        time.perf_counter() - start_time
    )

    # --------------------------------------------------------
    # Evaluate concentration reconstruction.
    # --------------------------------------------------------

    model.eval()

    with torch.no_grad():

        predictions = model(
            x_test,
            t_test
        )

        test_mse = torch.mean(
            (predictions - y_test) ** 2
        ).item()

        relative_l2 = (
            torch.linalg.norm(predictions - y_test)
            / torch.linalg.norm(y_test)
        ).item()

        # Recover diffusion profile.
        estimated_D = model.diffusion(
            x_reference
        )

        D_mse = torch.mean(
            (estimated_D - D_reference) ** 2
        ).item()

        D_relative_l2 = (
            torch.linalg.norm(estimated_D - D_reference)
            / torch.linalg.norm(D_reference)
        ).item()

        estimated_D_np = (
            estimated_D.cpu().numpy().flatten()
        )

    # --------------------------------------------------------
    # Evaluate PDE residual.
    # --------------------------------------------------------

    with torch.enable_grad():

        residual = calculate_pde_residual(
            model,
            x_col,
            t_col
        )

        pde_residual = torch.mean(
            residual ** 2
        ).item()

    print(f"\nSeed {seed} completed.")

    print(f"Test MSE: {test_mse:.8e}")
    print(f"Concentration relative L2: {relative_l2:.6f}")
    print(f"Diffusion MSE: {D_mse:.8e}")
    print(f"Diffusion relative L2: {D_relative_l2:.6f}")
    print(f"PDE residual: {pde_residual:.8e}")
    print(f"Training time: {training_time:.2f} seconds")

    result = {
        "seed": seed,
        "test_mse": test_mse,
        "concentration_relative_l2": relative_l2,
        "diffusion_mse": D_mse,
        "diffusion_relative_l2": D_relative_l2,
        "mean_squared_pde_residual": pde_residual,
        "training_time_seconds": training_time
    }

    return result, estimated_D_np


# ============================================================
# 13. SUMMARY AND CSV UTILITIES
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


def calculate_summary(results):

    metrics = [
        "test_mse",
        "concentration_relative_l2",
        "diffusion_mse",
        "diffusion_relative_l2",
        "mean_squared_pde_residual",
        "training_time_seconds"
    ]

    summary = []

    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)

    for metric in metrics:

        values = np.array(
            [row[metric] for row in results],
            dtype=np.float64
        )

        mean_value = float(np.mean(values))

        std_value = float(
            np.std(values, ddof=1)
        )

        print(
            f"{metric}: "
            f"{mean_value:.8e} +/- {std_value:.8e}"
        )

        summary.append({
            "metric": metric,
            "mean": mean_value,
            "std": std_value
        })

    return summary


# ============================================================
# 14. DIFFUSION PROFILE PLOT
# ============================================================

def plot_diffusion_recovery(
    x,
    true_D,
    estimated_profiles
):

    profiles = np.asarray(
        estimated_profiles,
        dtype=np.float64
    )

    mean_profile = np.mean(
        profiles,
        axis=0
    )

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
        linestyle="--",
        linewidth=2,
        label="Mean estimated D(x)"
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

    plt.title(
        "Recovery of Spatially Varying Diffusion Coefficient"
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        f"{FIGURE_DIR}/diffusion_recovery.png",
        dpi=300
    )

    plt.close()


# ============================================================
# 15. RUN EXPERIMENT
# ============================================================

def main():

    # Generate reference numerical solution.
    x_grid, t_grid, C_grid, D_true = (
        generate_reference_data()
    )

    save_reference_figures(
        x_grid,
        t_grid,
        C_grid,
        D_true
    )

    # Prepare fixed train/test pools.
    (
        all_x,
        all_t,
        all_C,
        training_pool,
        x_test,
        t_test,
        y_test
    ) = prepare_dataset(
        x_grid,
        t_grid,
        C_grid
    )

    all_results = []
    estimated_profiles = []

    # --------------------------------------------------------
    # Run each seed.
    # --------------------------------------------------------

    for run_index, seed in enumerate(SEEDS, start=1):

        print("\n" + "=" * 70)
        print(f"RUN {run_index}/{len(SEEDS)} | SEED {seed}")
        print("=" * 70)

        # Select training observations.
        data_rng = np.random.default_rng(
            seed + 20000
        )

        selected_indices = data_rng.choice(
            training_pool,
            size=NUM_TRAIN,
            replace=False
        )

        x_train = all_x[selected_indices].astype(
            np.float32
        )

        t_train = all_t[selected_indices].astype(
            np.float32
        )

        y_clean = all_C[selected_indices].astype(
            np.float32
        )

        # Add Gaussian measurement noise.
        noise = data_rng.normal(
            loc=0.0,
            scale=NOISE_STD,
            size=y_clean.shape
        ).astype(np.float32)

        y_train = y_clean + noise

        actual_noise_std = float(
            np.std(noise)
        )

        print(f"Actual noise std: {actual_noise_std:.6f}")

        # Train inverse PINN.
        result, estimated_D = train_one_seed(
            seed,
            x_train,
            t_train,
            y_train,
            x_test,
            t_test,
            y_test,
            x_grid,
            D_true
        )

        result["noise_std"] = NOISE_STD
        result["actual_noise_std"] = actual_noise_std

        all_results.append(result)
        estimated_profiles.append(estimated_D)

        # Save progress after every seed.
        save_csv(
            f"{OUTPUT_DIR}/individual_results.csv",
            all_results
        )

        np.save(
            f"{OUTPUT_DIR}/estimated_D_profiles.npy",
            np.asarray(estimated_profiles)
        )

    # --------------------------------------------------------
    # Final summary.
    # --------------------------------------------------------

    summary = calculate_summary(
        all_results
    )

    save_csv(
        f"{OUTPUT_DIR}/summary.csv",
        summary
    )

    # --------------------------------------------------------
    # Save mean diffusion profile.
    # --------------------------------------------------------

    mean_profile = np.mean(
        np.asarray(estimated_profiles),
        axis=0
    )

    std_profile = np.std(
        np.asarray(estimated_profiles),
        axis=0,
        ddof=1
    )

    profile_rows = []

    for index, position in enumerate(x_grid):

        profile_rows.append({
            "x": float(position),
            "true_D": float(D_true[index]),
            "estimated_D_mean": float(mean_profile[index]),
            "estimated_D_std": float(std_profile[index])
        })

    save_csv(
        f"{OUTPUT_DIR}/diffusion_profile.csv",
        profile_rows
    )

    # --------------------------------------------------------
    # Final figures.
    # --------------------------------------------------------

    plot_diffusion_recovery(
        x_grid,
        D_true,
        estimated_profiles
    )

    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETED")
    print("=" * 70)

    print(f"Total runs: {len(all_results)}")

    print(
        f"Individual results: "
        f"{OUTPUT_DIR}/individual_results.csv"
    )

    print(
        f"Summary: "
        f"{OUTPUT_DIR}/summary.csv"
    )

    print(
        f"Diffusion profile: "
        f"{OUTPUT_DIR}/diffusion_profile.csv"
    )

    print(
        f"Figures: "
        f"{FIGURE_DIR}"
    )


if __name__ == "__main__":
    main()
