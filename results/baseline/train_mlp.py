
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# Reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Configuration
D = 0.1
NUM_SAMPLES = 1000
EPOCHS = 2000
LEARNING_RATE = 0.001

# Generate training observations
x = np.random.uniform(0, 1, NUM_SAMPLES)
t = np.random.uniform(0, 1, NUM_SAMPLES)

C = np.exp(-D * np.pi**2 * t) * np.sin(np.pi * x)

# Convert data into PyTorch tensors
inputs = torch.tensor(
    np.column_stack((x, t)),
    dtype=torch.float32
)

targets = torch.tensor(
    C.reshape(-1, 1),
    dtype=torch.float32
)

# Train/test split
indices = torch.randperm(NUM_SAMPLES)
train_indices = indices[:800]
test_indices = indices[800:]

X_train = inputs[train_indices]
Y_train = targets[train_indices]

X_test = inputs[test_indices]
Y_test = targets[test_indices]


# Define the neural network
class MLP(nn.Module):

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


model = MLP()

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# Training
loss_history = []

for epoch in range(EPOCHS):

    model.train()

    predictions = model(X_train)
    loss = criterion(predictions, Y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    loss_history.append(loss.item())

    if (epoch + 1) % 200 == 0:
        print(
            f"Epoch [{epoch+1}/{EPOCHS}], "
            f"Loss: {loss.item():.8f}"
        )


# Evaluate on unseen observations
model.eval()

with torch.no_grad():
    test_predictions = model(X_test)
    test_loss = criterion(test_predictions, Y_test)

print("\nTest MSE:", test_loss.item())


# Evaluate over the complete spatial-temporal domain
x_grid = np.linspace(0, 1, 100)
t_grid = np.linspace(0, 1, 100)

X, T = np.meshgrid(x_grid, t_grid)

grid_inputs = torch.tensor(
    np.column_stack((X.ravel(), T.ravel())),
    dtype=torch.float32
)

with torch.no_grad():
    predicted_C = model(grid_inputs).numpy().reshape(100, 100)

actual_C = (
    np.exp(-D * np.pi**2 * T) *
    np.sin(np.pi * X)
)

relative_l2_error = (
    np.linalg.norm(predicted_C - actual_C) /
    np.linalg.norm(actual_C)
)

print("Relative L2 Error:", relative_l2_error)


# Plot predictions
plt.figure(figsize=(9, 6))
plt.contourf(X, T, predicted_C, levels=50, cmap="viridis")
plt.colorbar(label="Predicted Concentration")
plt.xlabel("Position (x)")
plt.ylabel("Time (t)")
plt.title("MLP Prediction: Diffusion")
plt.tight_layout()
plt.savefig("figures/mlp_prediction.png", dpi=300)
plt.show()


# Plot training loss
plt.figure(figsize=(9, 5))
plt.plot(loss_history)
plt.xlabel("Epoch")
plt.ylabel("Training MSE")
plt.title("MLP Training Loss")
plt.yscale("log")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figures/mlp_training_loss.png", dpi=300)
plt.show()
