
import os
import h5py
import numpy as np

# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = (
    "data/pdebench/diff_sorp/"
    "1D_diff-sorp_NA_NA.h5"
)

OUTPUT_DIR = "results/pdebench_inspection"
REPORT_PATH = os.path.join(
    OUTPUT_DIR,
    "dataset_inspection.txt"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

MAX_SAMPLE_VALUES = 10000


# ============================================================
# REPORT UTILITIES
# ============================================================

report_lines = []


def log(message=""):

    message = str(message)

    print(message)

    report_lines.append(message)


def format_value(value):

    if isinstance(value, bytes):
        return value.decode(
            "utf-8",
            errors="replace"
        )

    if isinstance(value, np.ndarray):

        if value.size > 20:
            return (
                f"array(shape={value.shape}, "
                f"dtype={value.dtype})"
            )

        return np.array2string(value)

    return str(value)


# ============================================================
# DATASET INSPECTION
# ============================================================

def inspect_attributes(obj, indent=""):

    if len(obj.attrs) == 0:
        return

    log(indent + "Attributes:")

    for key, value in obj.attrs.items():

        log(
            indent
            + f"  {key}: {format_value(value)}"
        )


def inspect_dataset(name, dataset):

    log("\n" + "-" * 75)
    log(f"DATASET: {name}")
    log("-" * 75)

    log(f"Shape: {dataset.shape}")
    log(f"Data type: {dataset.dtype}")
    log(f"Dimensions: {dataset.ndim}")

    inspect_attributes(dataset, "  ")

    if dataset.size == 0:
        log("Dataset is empty.")
        return

    if dataset.dtype.kind not in "iuf":
        log("Non-numeric dataset; skipping numerical analysis.")
        return

    # Read only a bounded sample.
    if dataset.ndim == 0:

        sample = np.asarray(dataset[()]).reshape(-1)

    else:

        if dataset.ndim == 1:

            sample = dataset[
                :min(dataset.shape[0], MAX_SAMPLE_VALUES)
            ]

        else:

            # Take a small leading slice along the first
            # dimension, preserving all remaining dimensions
            # only when the resulting read remains bounded.

            first_dim = dataset.shape[0]

            remaining = int(
                np.prod(dataset.shape[1:])
            )

            sample_count = max(
                1,
                min(
                    first_dim,
                    MAX_SAMPLE_VALUES // max(remaining, 1)
                )
            )

            sample = dataset[
                :sample_count
            ]

            sample = np.asarray(sample).reshape(-1)

            if sample.size > MAX_SAMPLE_VALUES:

                sample = sample[:MAX_SAMPLE_VALUES]

    sample = np.asarray(sample)

    finite_mask = np.isfinite(sample)

    finite_values = sample[finite_mask]

    log(f"Sampled values: {sample.size}")
    log(f"Finite values: {finite_mask.sum()}")
    log(f"NaN values: {np.isnan(sample).sum()}")
    log(f"Inf values: {np.isinf(sample).sum()}")

    if finite_values.size > 0:

        log(
            f"Minimum: {finite_values.min():.8e}"
        )

        log(
            f"Maximum: {finite_values.max():.8e}"
        )

        log(
            f"Mean: {finite_values.mean():.8e}"
        )

        log(
            f"Standard deviation: "
            f"{finite_values.std():.8e}"
        )

        log(
            "First values: "
            + np.array2string(
                finite_values[:10],
                precision=6
            )
        )


def visit_object(name, obj):

    if isinstance(obj, h5py.Group):

        log("\n" + "=" * 75)
        log(f"GROUP: {name}")
        log("=" * 75)

        inspect_attributes(obj, "  ")

    elif isinstance(obj, h5py.Dataset):

        inspect_dataset(name, obj)


# ============================================================
# MAIN
# ============================================================

def main():

    if not os.path.isfile(DATA_PATH):

        raise FileNotFoundError(
            f"\nDataset not found:\n{DATA_PATH}\n\n"
            "Download the official PDEBench file and "
            "place it in the specified directory."
        )

    file_size_gb = (
        os.path.getsize(DATA_PATH)
        / (1024 ** 3)
    )

    log("=" * 75)
    log("PDEBENCH 1D DIFFUSION-SORPTION INSPECTION")
    log("=" * 75)

    log(f"File: {DATA_PATH}")
    log(f"File size: {file_size_gb:.4f} GB")

    with h5py.File(DATA_PATH, "r") as h5file:

        log("\nROOT ATTRIBUTES")
        inspect_attributes(h5file)

        log("\nROOT CONTENTS")

        for key in h5file.keys():

            obj = h5file[key]

            if isinstance(obj, h5py.Dataset):

                log(
                    f"Dataset: {key} "
                    f"| Shape: {obj.shape} "
                    f"| Dtype: {obj.dtype}"
                )

            elif isinstance(obj, h5py.Group):

                log(f"Group: {key}")

        log("\nRECURSIVE INSPECTION")

        h5file.visititems(visit_object)

        log("\n" + "=" * 75)
        log("INSPECTION COMPLETE")
        log("=" * 75)

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(report_lines))

    log(f"\nReport saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
