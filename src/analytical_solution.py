
import numpy as np
import matplotlib.pyplot as plt

# Physical parameters (normalised units)
D = 0.1

# Spatial and temporal domains
x = np.linspace(0, 1, 100)
t = np.linspace(0, 1, 100)

X, T = np.meshgrid(x, t)

# Analytical solution to the diffusion equation
C = np.exp(-D * np.pi**2 * T) * np.sin(np.pi * X)

# Plot concentration over space and time
plt.figure(figsize=(9, 6))

plt.contourf(X, T, C, levels=50, cmap="viridis")
plt.colorbar(label="Concentration")
plt.xlabel("Position (x)")
plt.ylabel("Time (t)")
plt.title("Analytical Solution: One-Dimensional Diffusion")

plt.tight_layout()
plt.savefig("figures/analytical_diffusion.png", dpi=300)
plt.show()

# Plot concentration profiles at selected times
plt.figure(figsize=(9, 5))

for time in [0, 0.2, 0.4, 0.6, 0.8, 1.0]:
    concentration = (
        np.exp(-D * np.pi**2 * time) * np.sin(np.pi * x)
    )
    plt.plot(x, concentration, label=f"t = {time}")

plt.xlabel("Position (x)")
plt.ylabel("Concentration")
plt.title("Diffusion Profiles Over Time")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figures/diffusion_profiles.png", dpi=300)
plt.show()
