
import h5py
import numpy as np

DATA_PATH = (
    "data/pdebench/diff_sorp/"
    "1D_diff-sorp_NA_NA.h5"
)

SAMPLE_IDS = [
    "0000", "0001", "0010", "0100",
    "0500", "1000", "5000", "9999"
]


def main():

    initial_profiles = []
    final_profiles = []

    print("PDEBench initial-condition verification")
    print("=" * 65)

    with h5py.File(DATA_PATH, "r") as f:

        print("Total simulation groups:", len(f.keys()))

        for group_id in SAMPLE_IDS:

            group = f[group_id]

            data = group["data"]

            # data shape: (time, space, variable)
            initial = np.asarray(data[0, :, 0])
            final = np.asarray(data[-1, :, 0])

            initial_profiles.append(initial)
            final_profiles.append(final)

            print(f"\nSimulation: {group_id}")
            print("Data shape:", data.shape)
            print(
                "Initial condition range:",
                float(initial.min()),
                float(initial.max())
            )
            print(
                "Initial condition mean:",
                float(initial.mean())
            )
            print(
                "Final condition mean:",
                float(final.mean())
            )

            config = group.attrs.get("config", "")

            if isinstance(config, bytes):
                config = config.decode(
                    "utf-8",
                    errors="replace"
                )

            print("Configuration:")
            print(config)

    initial_profiles = np.asarray(initial_profiles)
    final_profiles = np.asarray(final_profiles)

    print("\n" + "=" * 65)
    print("INITIAL CONDITION COMPARISON")
    print("=" * 65)

    for i in range(len(SAMPLE_IDS)):

        for j in range(i + 1, len(SAMPLE_IDS)):

            difference = (
                initial_profiles[i] - initial_profiles[j]
            )

            relative_difference = (
                np.linalg.norm(difference)
                / (
                    np.linalg.norm(initial_profiles[j])
                    + 1e-12
                )
            )

            correlation = np.corrcoef(
                initial_profiles[i],
                initial_profiles[j]
            )[0, 1]

            print(
                f"{SAMPLE_IDS[i]} vs {SAMPLE_IDS[j]}: "
                f"relative L2 difference="
                f"{relative_difference:.6e}, "
                f"correlation={correlation:.6f}"
            )

    print("\n" + "=" * 65)
    print("VERIFICATION COMPLETE")


if __name__ == "__main__":
    main()
