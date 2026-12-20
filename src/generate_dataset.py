
import numpy as np
import torch

D = 0.1
NUM_SAMPLES = 1000

SEED = 42

np.random.seed(SEED)
torch.manual_seed(SEED)

# Generate observations
x = np.random.uniform(0, 1, NUM_SAMPLES)
t = np.random.uniform(0, 1, NUM_SAMPLES)

C = np.exp(-D * np.pi**2 * t) * np.sin(np.pi * x)

# Store all observations
inputs = np.column_stack((x, t)).astype(np.float32)
targets = C.reshape(-1, 1).astype(np.float32)

# Fixed train/test split
indices = np.random.permutation(NUM_SAMPLES)

train_indices = indices[:800]
test_indices = indices[800:]

# Save dataset and split indices
np.savez(
    "data/diffusion_dataset.npz",
    inputs=inputs,
    targets=targets,
    train_indices=train_indices,
    test_indices=test_indices
)

print("Dataset generated successfully.")
print("Total observations:", NUM_SAMPLES)
print("Training observations:", len(train_indices))
print("Testing observations:", len(test_indices))
