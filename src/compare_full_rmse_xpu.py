"""Compare full training cases by rmse. Shared paired scores live in train_siren_xpu."""
from train_siren_xpu import main

if __name__ == "__main__":
    main("full", "rmse")
