
import h5py
import numpy as np

DATA_PATH = (
    "data/pdebench/diff_sorp/"
    "1D_diff-sorp_NA_NA.h5"
)


def main():

    initial_values = []
    parameter_configs = []

    with h5py.File(DATA_PATH, "r") as f:

        group_ids = sorted(f.keys())

        for group_id in group_ids:

            group = f[group_id]

            initial = np.asarray(
                group["data"][0, :, 0]
            )

            # Check that the initial condition is spatially
            # constant, allowing for floating-point tolerance.
            if not np.allclose(
                initial,
                initial[0],
                rtol=1e-5,
                atol=1e-7
            ):
                raise ValueError(
                    f"Nonconstant initial condition: {group_id}"
                )

            initial_values.append(float(initial.mean()))

            config = group.attrs["config"]

            if isinstance(config, bytes):
                config = config.decode("utf-8")

            parameter_configs.append(config)

    initial_values = np.asarray(initial_values)

    print("=" * 65)
    print("PDEBENCH DATASET-WIDE ANALYSIS")
    print("=" * 65)

    print("Number of simulations:", len(initial_values))
    print("Unique initial values:", len(np.unique(initial_values)))

    print("\nInitial concentration statistics")

    for name, value in [
        ("Minimum", np.min(initial_values)),
        ("Maximum", np.max(initial_values)),
        ("Mean", np.mean(initial_values)),
        ("Standard deviation", np.std(initial_values)),
        ("25th percentile", np.percentile(initial_values, 25)),
        ("50th percentile", np.percentile(initial_values, 50)),
        ("75th percentile", np.percentile(initial_values, 75)),
    ]:
        print(f"{name}: {value:.8f}")

    print("\nInitial concentration distribution")

    print(
        "Within [0, 0.2]:",
        np.mean(
            (initial_values >= 0)
            & (initial_values <= 0.2)
        ) * 100,
        "%"
    )

    print("\nConfiguration consistency")

    print(
        "Unique configuration strings:",
        len(set(parameter_configs))
    )

    print("\nFirst configuration:")
    print(parameter_configs[0])

    # Save the compact initial-condition index for later use.
    np.save(
        "data/pdebench/diff_sorp/initial_conditions.npy",
        initial_values
    )

    print("\nSaved initial-condition index.")


if __name__ == "__main__":
    main()
