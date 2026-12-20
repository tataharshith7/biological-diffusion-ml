import numpy as np

SEED = 42
NOISE_STD = 0.05
NUM_TRAIN = 100

rng = np.random.default_rng(SEED)

dataset = np.load("data/diffusion_dataset.npz")

inputs = dataset["inputs"]
targets = dataset["targets"]

train_indices = dataset["train_indices"]
test_indices = dataset["test_indices"]

selected_train_indices = train_indices[:NUM_TRAIN]

X_train = inputs[selected_train_indices]
Y_train_clean = targets[selected_train_indices]

# Add Gaussian measurement noise
noise = rng.normal(
    loc=0.0,
    scale=NOISE_STD,
    size=Y_train_clean.shape
).astype(np.float32)

Y_train_noisy = Y_train_clean + noise

# Keep test observations noise-free
X_test = inputs[test_indices]
Y_test = targets[test_indices]

np.savez(
    "data/noisy/noisy_dataset.npz",
    X_train=X_train,
    Y_train_clean=Y_train_clean,
    Y_train_noisy=Y_train_noisy,
    X_test=X_test,
    Y_test=Y_test,
    noise=noise,
    noise_std=NOISE_STD,
    seed=SEED
)

print("Noisy dataset generated successfully.")
print("Training observations:", len(X_train))
print("Testing observations:", len(X_test))
print("Noise standard deviation:", NOISE_STD)
print("Actual noise standard deviation:", np.std(noise))