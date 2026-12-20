
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "pdebench_temporal_sampling_xpu"
    / "all_profile_results.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "pdebench_temporal_sampling_paired_stats_xpu"
)

STRATEGIES = [
    "baseline",
    "early_time_sampling",
    "early_time_weighted_loss",
]

COMPARISONS = [
    ("early_time_sampling", "baseline"),
    ("early_time_weighted_loss", "baseline"),
]

BOOTSTRAP_ITERATIONS = 10000
RANDOM_SEED = 20261219


# ============================================================
# VALIDATION
# ============================================================

def load_and_validate():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Could not find input file:\n{INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required = {
        "strategy",
        "seed",
        "profile_id",
        "relative_l2",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    df = df[list(required)].copy()

    df["relative_l2"] = pd.to_numeric(
        df["relative_l2"], errors="coerce"
    )

    df["seed"] = pd.to_numeric(
        df["seed"], errors="coerce"
    )

    df["profile_id"] = pd.to_numeric(
        df["profile_id"], errors="coerce"
    )

    if df.isna().any().any():
        raise ValueError("Input contains missing or invalid values.")

    df = df[df["strategy"].isin(STRATEGIES)]

    if set(df["strategy"].unique()) != set(STRATEGIES):
        raise ValueError("One or more expected strategies are missing.")

    if df.duplicated(
        subset=["strategy", "seed", "profile_id"]
    ).any():
        raise ValueError(
            "Duplicate strategy/seed/profile combinations found."
        )

    # Confirm every strategy has exactly the same profiles
    # for each seed.
    for seed in sorted(df["seed"].unique()):
        seed_data = df[df["seed"] == seed]

        profile_sets = {
            strategy: set(
                seed_data.loc[
                    seed_data["strategy"] == strategy,
                    "profile_id",
                ]
            )
            for strategy in STRATEGIES
        }

        reference = profile_sets["baseline"]

        for strategy in STRATEGIES:
            if profile_sets[strategy] != reference:
                raise ValueError(
                    f"Profile mismatch for seed {seed}: "
                    f"{strategy} does not use the same test profiles."
                )

    return df


# ============================================================
# BOOTSTRAP CONFIDENCE INTERVAL
# ============================================================

def bootstrap_mean_ci(
    differences,
    iterations=BOOTSTRAP_ITERATIONS,
    seed=RANDOM_SEED,
):
    """
    Resample test profiles with replacement.

    Each observation is one profile's mean difference
    across the five training seeds.
    """

    values = np.asarray(differences, dtype=np.float64)

    rng = np.random.default_rng(seed)

    n = len(values)

    bootstrap_means = np.empty(iterations)

    for i in range(iterations):
        sample = rng.choice(
            values,
            size=n,
            replace=True,
        )

        bootstrap_means[i] = sample.mean()

    lower, upper = np.percentile(
        bootstrap_means,
        [2.5, 97.5],
    )

    return float(lower), float(upper)


# ============================================================
# PAIRED PROFILE-LEVEL ANALYSIS
# ============================================================

def analyse_profiles(df):
    # Average each profile's error across the five seeds.
    profile_means = (
        df.groupby(["profile_id", "strategy"])["relative_l2"]
        .mean()
        .unstack("strategy")
    )

    if profile_means.isna().any().any():
        raise ValueError(
            "Missing profile-strategy combinations after aggregation."
        )

    profile_means = profile_means.sort_index()

    profile_means.to_csv(
        OUTPUT_DIR / "profile_mean_errors_across_seeds.csv"
    )

    summary_rows = []
    difference_frames = []

    for comparison_index, (candidate, reference) in enumerate(
        COMPARISONS
    ):
        # Negative difference means the candidate is better.
        differences = (
            profile_means[candidate]
            - profile_means[reference]
        )

        ci_low, ci_high = bootstrap_mean_ci(
            differences.to_numpy(),
            seed=RANDOM_SEED + comparison_index,
        )

        # Paired Wilcoxon signed-rank test.
        if np.allclose(differences.to_numpy(), 0):
            statistic = 0.0
            p_value = 1.0
        else:
            result = wilcoxon(
                differences.to_numpy(),
                alternative="two-sided",
                zero_method="wilcox",
            )

            statistic = float(result.statistic)
            p_value = float(result.pvalue)

        reference_mean = float(
            profile_means[reference].mean()
        )

        candidate_mean = float(
            profile_means[candidate].mean()
        )

        mean_difference = float(differences.mean())

        relative_improvement = (
            -mean_difference / reference_mean * 100
            if reference_mean != 0
            else np.nan
        )

        candidate_wins = int((differences < 0).sum())
        reference_wins = int((differences > 0).sum())
        ties = int((differences == 0).sum())

        ci_excludes_zero = (
            ci_high < 0 or ci_low > 0
        )

        summary_rows.append({
            "candidate": candidate,
            "reference": reference,
            "profiles": len(differences),
            "reference_mean_relative_l2": reference_mean,
            "candidate_mean_relative_l2": candidate_mean,
            "mean_difference_candidate_minus_reference":
                mean_difference,
            "bootstrap_95_ci_lower": ci_low,
            "bootstrap_95_ci_upper": ci_high,
            "relative_improvement_percent":
                relative_improvement,
            "candidate_wins": candidate_wins,
            "reference_wins": reference_wins,
            "ties": ties,
            "candidate_win_rate_percent":
                candidate_wins / len(differences) * 100,
            "wilcoxon_statistic": statistic,
            "wilcoxon_p_value": p_value,
            "bootstrap_ci_excludes_zero": ci_excludes_zero,
        })

        difference_frames.append(
            pd.DataFrame({
                "profile_id": differences.index,
                "candidate": candidate,
                "reference": reference,
                "candidate_error": profile_means[candidate].values,
                "reference_error": profile_means[reference].values,
                "difference": differences.values,
            })
        )

    summary = pd.DataFrame(summary_rows)

    differences_df = pd.concat(
        difference_frames,
        ignore_index=True,
    )

    summary.to_csv(
        OUTPUT_DIR / "paired_comparison_summary.csv",
        index=False,
    )

    differences_df.to_csv(
        OUTPUT_DIR / "paired_profile_differences.csv",
        index=False,
    )

    return summary, profile_means, differences_df


# ============================================================
# SEED-LEVEL ANALYSIS
# ============================================================

def analyse_seeds(df):
    seed_means = (
        df.groupby(["strategy", "seed"])["relative_l2"]
        .mean()
        .unstack("strategy")
    )

    rows = []

    for candidate, reference in COMPARISONS:
        for seed, row in seed_means.iterrows():
            rows.append({
                "seed": int(seed),
                "candidate": candidate,
                "reference": reference,
                "candidate_mean_relative_l2": row[candidate],
                "reference_mean_relative_l2": row[reference],
                "difference": row[candidate] - row[reference],
            })

    result = pd.DataFrame(rows)

    result.to_csv(
        OUTPUT_DIR / "paired_seed_comparison.csv",
        index=False,
    )

    seed_means.to_csv(
        OUTPUT_DIR / "seed_level_strategy_means.csv"
    )

    return result, seed_means


# ============================================================
# PLOTS
# ============================================================

def create_plots(summary, differences_df, seed_means):

    # --------------------------------------------------------
    # Plot 1: Mean relative L2 error across seeds
    # --------------------------------------------------------

    means = seed_means.mean(axis=0)
    stds = seed_means.std(axis=0, ddof=1)

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        means.index,
        means.values * 100,
        yerr=stds.values * 100,
        capsize=5,
    )

    ax.set_ylabel("Mean relative L2 error (%)")
    ax.set_title("Temporal Sampling: Mean Test Error Across Seeds")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "strategy_mean_error.png",
        dpi=200,
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Plot 2: Distribution of paired profile differences
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 5))

    labels = []
    distributions = []

    for candidate, reference in COMPARISONS:
        subset = differences_df[
            differences_df["candidate"] == candidate
        ]

        labels.append(
            candidate.replace("_", " ")
        )

        distributions.append(
            subset["difference"].to_numpy() * 100
        )

    ax.boxplot(
        distributions,
        tick_labels=labels,
        showfliers=False,
    )

    ax.axhline(
        0,
        linestyle="--",
        linewidth=1,
    )

    ax.set_ylabel(
        "Candidate minus baseline relative L2 (percentage points)"
    )

    ax.set_title("Paired Profile-Level Error Differences")
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "paired_error_differences.png",
        dpi=200,
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Plot 3: Bootstrap confidence intervals
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 4.5))

    labels = summary["candidate"].str.replace(
        "_", " ", regex=False
    )

    means = (
        summary["mean_difference_candidate_minus_reference"]
        .to_numpy() * 100
    )

    lower = (
        summary["bootstrap_95_ci_lower"].to_numpy() * 100
    )

    upper = (
        summary["bootstrap_95_ci_upper"].to_numpy() * 100
    )

    errors = np.vstack([
        means - lower,
        upper - means,
    ])

    ax.errorbar(
        means,
        np.arange(len(means)),
        xerr=errors,
        fmt="o",
        capsize=5,
    )

    ax.axvline(
        0,
        linestyle="--",
        linewidth=1,
    )

    ax.set_yticks(
        np.arange(len(labels)),
        labels,
    )

    ax.set_xlabel(
        "Mean paired difference in relative L2 (percentage points)"
    )

    ax.set_title("Bootstrap 95% Confidence Intervals")
    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "bootstrap_confidence_intervals.png",
        dpi=200,
    )

    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 72)
    print("PDEBENCH PAIRED TEMPORAL-SAMPLING STATISTICAL ANALYSIS")
    print("=" * 72)

    print(f"\nInput: {INPUT_FILE}")
    print(f"Output: {OUTPUT_DIR}")

    df = load_and_validate()

    print("\nDataset validation successful.")
    print(f"Total records: {len(df)}")
    print(f"Strategies: {sorted(df['strategy'].unique())}")
    print(f"Seeds: {sorted(df['seed'].unique())}")
    print(
        "Profiles per strategy/seed:",
        df.groupby(["strategy", "seed"]).size().iloc[0],
    )

    summary, profile_means, differences_df = (
        analyse_profiles(df)
    )

    seed_results, seed_means = analyse_seeds(df)

    create_plots(
        summary,
        differences_df,
        seed_means,
    )

    # Save analysis metadata.
    metadata = {
        "input_file": str(INPUT_FILE),
        "profile_count": int(profile_means.shape[0]),
        "seed_count": int(df["seed"].nunique()),
        "strategies": STRATEGIES,
        "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
        "bootstrap_unit": "test profile",
        "profile_errors_averaged_across_seeds": True,
        "paired_test": "Wilcoxon signed-rank",
        "confidence_interval": "Bootstrap percentile 95%",
        "interpretation": (
            "Negative candidate-minus-reference differences "
            "indicate lower error for the candidate."
        ),
    }

    with open(
        OUTPUT_DIR / "analysis_metadata.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(metadata, f, indent=4)

    # --------------------------------------------------------
    # Print final report
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("PAIRED PROFILE-LEVEL RESULTS")
    print("=" * 72)

    for _, row in summary.iterrows():
        print(f"\n{row['candidate']} vs {row['reference']}")

        print(
            f"  Mean difference: "
            f"{row['mean_difference_candidate_minus_reference'] * 100:.4f} "
            f"percentage points"
        )

        print(
            f"  Bootstrap 95% CI: "
            f"[{row['bootstrap_95_ci_lower'] * 100:.4f}, "
            f"{row['bootstrap_95_ci_upper'] * 100:.4f}]"
        )

        print(
            f"  Relative improvement: "
            f"{row['relative_improvement_percent']:.2f}%"
        )

        print(
            f"  Candidate wins: "
            f"{row['candidate_wins']}/"
            f"{row['profiles']} "
            f"({row['candidate_win_rate_percent']:.2f}%)"
        )

        print(
            f"  Wilcoxon p-value: "
            f"{row['wilcoxon_p_value']:.6g}"
        )

        print(
            f"  Bootstrap CI excludes zero: "
            f"{row['bootstrap_ci_excludes_zero']}"
        )

    print("\n" + "=" * 72)
    print("SEED-LEVEL DIFFERENCES")
    print("=" * 72)

    print(
        seed_results.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n" + "=" * 72)
    print("ANALYSIS COMPLETE")
    print("=" * 72)

    print(f"\nAll results saved in:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
