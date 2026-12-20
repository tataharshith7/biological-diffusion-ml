
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

torch.manual_seed(42)
np.random.seed(42)

D = 0.1
NUM_SAMPLES = 1000
EPOCHS = 3000
LEARNING_RATE = 0.001

NUM_COLLOCATION = 1000
NUM_INITIAL = 200
NUM_BOUNDARY = 200

# Loss weights
LAMBDA_DATA = 1.0
LAMBDA_PDE = 1.0
LAMBDA_INITIAL = 10.0
LAMBDA_BOUNDARY = 10.0


# --------------------------------------------------
# 2. Generate the same observations as the MLP
# --------------------------------------------------

x = np.random.uniform(0, 1, NUM_SAMPLES)
t = np.random.uniform(0, 1, NUM_SAMPLES)

C = np.exp(-D * np.pi**2 * t) * np.sin(np.pi * x)

inputs = torch.tensor(
    np.column_stack((x, t)),
    dtype=torch.float32
)

targets = torch.tensor(
    C.reshape(-1, 1),
    dtype=torch.float32
)

# Same train/test split procedure as the MLP
indices = torch.randperm(NUM_SAMPLES)

train_indices = indices[:800]
test_indices = indices[800:]

X_train = inputs[train_indices]
Y_train = targets[train_indices]

X_test = inputs[test_indices]
Y_test = targets[test_indices]


# --------------------------------------------------
# 3. Define the neural network
# --------------------------------------------------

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

    def forward(self, x):
        return self.network(x)


model = PINN()


# --------------------------------------------------
# 4. Calculate the PDE residual
# --------------------------------------------------

def calculate_pde_residual(model, xt):

    # Enable automatic differentiation
    xt = xt.clone().detach().requires_grad_(True)

    # Network prediction
    concentration = model(xt)

    # First derivatives: dC/dx and dC/dt
    gradients = torch.autograd.grad(
        outputs=concentration,
        inputs=xt,
        grad_outputs=torch.ones_like(concentration),
        create_graph=True
    )[0]

    C_x = gradients[:, 0:1]
    C_t = gradients[:, 1:2]

    # Second spatial derivative: d²C/dx²
    second_gradients = torch.autograd.grad(
        outputs=C_x,
        inputs=xt,
        grad_outputs=torch.ones_like(C_x),
        create_graph=True
    )[0]

    C_xx = second_gradients[:, 0:1]

    # Diffusion equation residual
    residual = C_t - D * C_xx

    return residual


# --------------------------------------------------
# 5. Generate collocation points
# --------------------------------------------------

# Interior points where the PDE must hold
X_f = torch.rand(NUM_COLLOCATION, 2)

# Initial condition: C(x, 0) = sin(pi*x)
x_initial = torch.rand(NUM_INITIAL, 1)

X_initial = torch.cat(
    (x_initial, torch.zeros_like(x_initial)),
    dim=1
)

Y_initial = torch.sin(np.pi * x_initial)

# Boundary conditions: C(0,t) = C(1,t) = 0
t_boundary = torch.rand(NUM_BOUNDARY, 1)

X_left = torch.cat(
    (torch.zeros_like(t_boundary), t_boundary),
    dim=1
)

X_right = torch.cat(
    (torch.ones_like(t_boundary), t_boundary),
    dim=1
)

Y_boundary = torch.zeros(NUM_BOUNDARY, 1)


# --------------------------------------------------
# 6. Optimisation
# --------------------------------------------------

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

loss_history = []
data_history = []
pde_history = []

for epoch in range(EPOCHS):

    model.train()

    # Data loss
    predictions = model(X_train)
    loss_data = nn.functional.mse_loss(
        predictions, Y_train
    )

    # Physics loss
    residual = calculate_pde_residual(model, X_f)

    loss_pde = torch.mean(residual**2)

    # Initial condition loss
    initial_predictions = model(X_initial)

    loss_initial = nn.functional.mse_loss(
        initial_predictions, Y_initial
    )

    # Boundary condition loss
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

    # Total PINN loss
    loss = (
        LAMBDA_DATA * loss_data
        + LAMBDA_PDE * loss_pde
        + LAMBDA_INITIAL * loss_initial
        + LAMBDA_BOUNDARY * loss_boundary
    )

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    loss_history.append(loss.item())
    data_history.append(loss_data.item())
    pde_history.append(loss_pde.item())

    if (epoch + 1) % 300 == 0:

        print(
            f"Epoch [{epoch+1}/{EPOCHS}] "
            f"Total: {loss.item():.8f} "
            f"Data: {loss_data.item():.8f} "
            f"PDE: {loss_pde.item():.8f}"
        )


# --------------------------------------------------
# 7. Evaluate on unseen observations
# --------------------------------------------------

model.eval()

with torch.no_grad():

    test_predictions = model(X_test)

    test_loss = nn.functional.mse_loss(
        test_predictions, Y_test
    )

print("\nTest MSE:", test_loss.item())


# --------------------------------------------------
# 8. Evaluate on the complete domain
# --------------------------------------------------

x_grid = np.linspace(0, 1, 100)
t_grid = np.linspace(0, 1, 100)

X, T = np.meshgrid(x_grid, t_grid)

grid_inputs = torch.tensor(
    np.column_stack((X.ravel(), T.ravel())),
    dtype=torch.float32
)

with torch.no_grad():

    predicted_C = model(
        grid_inputs
    ).numpy().reshape(100, 100)

actual_C = (
    np.exp(-D * np.pi**2 * T)
    * np.sin(np.pi * X)
)

relative_l2_error = (
    np.linalg.norm(predicted_C - actual_C)
    / np.linalg.norm(actual_C)
)

print("Relative L2 Error:", relative_l2_error)


# --------------------------------------------------
# 9. Evaluate PDE residual on a separate grid
# --------------------------------------------------

residual_grid = calculate_pde_residual(
    model,
    grid_inputs
)

mean_pde_residual = torch.mean(
    residual_grid**2
).item()

print("Mean Squared PDE Residual:", mean_pde_residual)


# --------------------------------------------------
# 10. Plot predicted concentration
# --------------------------------------------------

plt.figure(figsize=(9, 6))

plt.contourf(
    X, T, predicted_C,
    levels=50,
    cmap="viridis"
)

plt.colorbar(label="Predicted Concentration")
plt.xlabel("Position (x)")
plt.ylabel("Time (t)")
plt.title("PINN Prediction: Diffusion")

plt.tight_layout()
plt.savefig("figures/pinn_prediction.png", dpi=300)
plt.show()


# --------------------------------------------------
# 11. Plot training losses
# --------------------------------------------------

plt.figure(figsize=(9, 5))

plt.plot(loss_history, label="Total Loss")
plt.plot(data_history, label="Data Loss")
plt.plot(pde_history, label="PDE Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.yscale("log")
plt.title("PINN Training Losses")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("figures/pinn_training_loss.png", dpi=300)
plt.show()
