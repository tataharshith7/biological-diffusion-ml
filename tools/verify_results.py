"""Check published tables against frozen PDEBench runs using only the standard library."""
import csv
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/final_pdebench_xpu/full_0ffc5ee3fdd3/comparisons"
REPORT = ROOT / "report"
SEEDS = (21, 42, 123, 456, 789)
SIZES = (32, 64, 128, 256, 512, 1024, 2048, 4096, 8000)
BASELINES = ("Linear", "PCHIP", "POD-PCHIP")
NEURAL = ("POD-MLP", "POD-Fourier", "POD-ResNet", "SIREN", "DeepONet")
METHODS = BASELINES + NEURAL
METRICS = ("l2_pct", "rmse")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def same(actual, expected, detail):
    require(math.isclose(float(actual), expected, rel_tol=1e-9, abs_tol=1e-13), detail)


def main():
    runs = {}
    for scope in ("full", "reduced"):
        for row in rows(RUN / f"{scope}_runs.csv"):
            n, method = int(row["n"]), row["method"]
            seed = int(row["seed"])
            pair = seed if scope == "full" else int(row["subset_seed"])
            key = (n, method, row["mode"], pair)
            require(n in SIZES and (n == 8000) == (scope == "full"), key)
            require(method in METHODS and row["mode"] in ("raw", "projected"), key)
            require(seed == (-1 if method in BASELINES else pair), key)
            allowed = (-1,) if n == 8000 and method in BASELINES else SEEDS
            require(pair in allowed and key not in runs and int(row["profiles"]) == 936, key)
            runs[key] = {k: float(row[k]) for k in METRICS}
            require(all(math.isfinite(v) and v >= 0 for v in runs[key].values()), key)
    require(len(runs) == 696, "Expected raw and projected scores for 348 evaluations")

    seen = set()
    for scope in ("full", "reduced"):
        for metric, suffix in zip(METRICS, ("l2", "rmse")):
            for row in rows(RUN / f"{scope}_{suffix}.csv"):
                n, method, mode = int(row["n"]), row["method"], row["mode"]
                key = (n, method, mode, metric)
                require(key not in seen and (scope == "full") == (n == 8000), key)
                seen.add(key)
                scores = [v[metric] for k, v in runs.items() if k[:3] == key[:3]]
                require(int(row["repeats"]) == len(scores) and int(row["profiles"]) == 936, key)
                same(row[metric], mean(scores), key)
    require(len(seen) == 288, "Missing summary entries")

    paired = {}
    for row in rows(REPORT / "PDEBench_all_seed_scores.csv"):
        n, method, seed = int(row["n"]), row["method"], int(row["comparison_seed"])
        key = (n, seed, method)
        shared = n == 8000 and method in BASELINES
        require(key not in paired and seed in SEEDS and row["mode"] == "projected", key)
        require(row["shared_full_baseline"] == str(shared) and int(row["profiles"]) == 936, key)
        require(int(row["seed"]) == (-1 if method in BASELINES else seed), key)
        if n != 8000:
            require(float(row["subset_seed"]) == seed, key)
        paired[key] = runs[n, method, "projected", -1 if shared else seed]
        for metric in METRICS:
            same(row[metric], paired[key][metric], (key, metric))
    require(len(paired) == 360, "Missing paired scores")

    winners = set()
    for row in rows(REPORT / "PDEBench_winners.csv"):
        n, seed = int(row["n"]), int(row["seed"])
        require((n, seed) not in winners, (n, seed))
        winners.add((n, seed))
        for group, methods in (("all", METHODS), ("neural", NEURAL)):
            for metric in METRICS:
                k = group + "_" + metric
                scores = {m: paired[n, seed, m][metric] for m in methods}
                best = min(scores.values())
                require(scores[row[k]] == best, (n, seed, k))
                same(row[k + "_value"], best, (n, seed, k))
    require(len(winners) == 45, "Missing winner rows")
    print("Verified 348 evaluations, 288 summary means, 360 paired results and 45 winner rows.")
    print("Full training set, projected outputs")
    for method in METHODS:
        values = [v for k, v in runs.items() if k[:3] == (8000, method, "projected")]
        l2, rmse = (mean(v[metric] for v in values) for metric in METRICS)
        print(f"{method:14} L2 {l2:.6f}%   RMSE {rmse:.9f}")


if __name__ == "__main__":
    main()
