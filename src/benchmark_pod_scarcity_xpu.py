"""PDEBench sample efficiency experiment. Place beside benchmark_pod_coefficients_xpu.py.
One nested permutation per seed, conditioned on both training endpoints.
Script 5 provides the XPU POD, ResNet, and coefficient PCHIP routines.
"""
import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator


def split():
    ids = np.array([f"{i:04d}" for i in range(10000)])
    np.random.default_rng(42).shuffle(ids)
    tune = np.random.default_rng(2026).choice(ids[8000:9000], 64, replace=False).tolist()
    used = set(tune)
    valid = [p for p in ids[8000:9000] if p not in used]
    return ids[:8000].tolist(), tune, list(map(str, valid))


def nested(pool, concentrations, seed):
    ordered = sorted(pool, key=concentrations.get)
    inside = np.random.default_rng(seed).permutation(ordered[1:-1]).tolist()
    return [ordered[0], ordered[-1]] + inside


def direct_predictor(f, ids, c0):
    names = sorted(ids, key=c0.get)
    grid = np.array([c0[k] for k in names], dtype=np.float64)
    if np.any(np.diff(grid) <= 0):
        raise ValueError("Duplicate training concentrations. Review the integrity audit.")

    @lru_cache(maxsize=12)
    def field(i):
        return np.asarray(f[names[i]]["data"][:, :, 0], dtype=np.float64).ravel()

    @lru_cache(maxsize=2)
    def cubic(start):
        # Both endpoint derivatives of the queried interval use these four knots.
        block = np.stack([field(i) for i in range(start, start+4)])
        return PchipInterpolator(grid[start:start+4], block, axis=0, extrapolate=False)

    def predict(q):
        if not grid[0] <= q <= grid[-1]:
            raise ValueError("Extrapolation is disabled")
        j = min(max(int(np.searchsorted(grid, q)), 1), len(grid)-1)
        w = (q-grid[j-1])/(grid[j]-grid[j-1])
        linear = field(j-1) + w*(field(j)-field(j-1))
        first = min(max(j-2, 0), len(grid)-4)
        return linear, cubic(first)(q)
    return predict


def write_csv(df, path):
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def summarize(runs, out):
    keys = ["n", "method", "rank", "mode"]
    runs = pd.concat(runs, ignore_index=True)
    write_csv(runs, out/"runs.csv")
    summary = runs.groupby(keys, as_index=False).agg(
        repeats=("full_l2", "size"), full_l2_mean=("full_l2", "mean"),
        full_l2_std=("full_l2", "std"), first_three_l2_mean=("first_three_l2", "mean"),
        negative_fraction_mean=("negative_fraction", "mean"),
        worst_l2=("worst_l2", "max"), ic_max_abs=("ic_max_abs", "max"))
    write_csv(summary, out/"summary.csv")
    table = summary[summary["mode"] == "projected"].pivot(
        index="n", columns="method", values="full_l2_mean")
    print("Mean projected relative L2 (%)")
    print((100*table).round(6).to_string())


def evaluate(f, valid, c0, ids, mean, modes, estimates, r, out):
    direct = direct_predictor(f, ids, c0)
    rows = []
    with torch.no_grad():
        for i, truth, c in pod.blocks(f, valid, False, 16):
            batch = valid[i:i+len(c)]
            linear, cubic = zip(*(direct(c0[k]) for k in batch))
            preds = {("linear", 0, -1): pod.tensor(np.stack(linear)),
                     ("pchip", 0, -1): pod.tensor(np.stack(cubic))}
            ref = pod.project(truth-c-mean, modes.T)
            for rank in sorted({r, len(modes)}):
                preds["oracle" if rank == len(modes) else "oracle_matched", rank, -1] = (ref[:, :rank] @ modes[:rank]+mean)+c
            for key, coeff in estimates.items():
                preds[key] = (coeff[i:i+len(c)] @ modes[:key[1]]+mean)+c
            denom = truth.norm(dim=1).clamp_min(1e-12)
            early = truth.view(-1, 101, 1024)[:, 1:4].norm(dim=2).clamp_min(1e-12)
            stats, keys = [], []
            for (method, rank, seed), raw in preds.items():
                for mode, y in (("raw", raw), ("projected", raw.clamp_min(0))):
                    err = y-truth
                    e = err.view(-1, 101, 1024)
                    stats.append(torch.stack([err.norm(dim=1)/denom,
                        (e[:, 1:4].norm(dim=2)/early).mean(1),
                        (y < 0).float().mean(1), e[:, 0].abs().amax(1)], 1))
                    keys.append((method, rank, seed, mode))
            data = torch.stack(stats).cpu().numpy()
            if not np.isfinite(data).all():
                raise ArithmeticError("Nonfinite score")
            for (method, rank, seed, mode), values in zip(keys, data):
                rows.extend((k, c0[k], method, rank, seed, mode, *v)
                            for k, v in zip(batch, values))
    df = pd.DataFrame(rows, columns=["profile", "c0", "method", "rank", "model_seed",
                     "mode", "full_l2", "first_three_l2", "negative_fraction", "ic_max_abs"])
    write_csv(df, out/"profiles.csv")
    return df.groupby(["method", "rank", "model_seed", "mode"], as_index=False).agg(
        profiles=("profile", "size"), full_l2=("full_l2", "mean"),
        first_three_l2=("first_three_l2", "mean"), worst_l2=("full_l2", "max"),
        negative_fraction=("negative_fraction", "mean"), ic_max_abs=("ic_max_abs", "max"))


def experiment(f, ids, tune, valid, c0, seeds, epochs, out, keep):
    r = min(128, len(ids)-1)
    high = min(256, len(ids)-1)
    ranks = sorted({r, high})
    mean, modes, _, _, logs, _ = pod.fit(f, ids, True, ranks, 32, 1)
    write_csv(pd.DataFrame(logs), out/"energy.csv")
    training = pod.encode(f, ids, mean, modes)
    tuning = pod.encode(f, tune, mean, modes)
    q = pod.tensor(np.array([c0[k] for k in valid])[:, None])
    a = pod.interpolate(*training, q)
    estimates = {("pod_pchip", high, -1): a}
    if high != r:
        estimates["pod_pchip_matched", r, -1] = a[:, :r]
    fits = []
    # A fresh staging directory prevents reuse of weights for a different basis.
    with TemporaryDirectory(dir=out) as temp:
        for seed in seeds:
            print(f"  ResNet rank {r}, seed {seed}", flush=True)
            net, ck = pod.train("resnet", r, seed, epochs, training, tuning, Path(temp))
            with torch.no_grad():
                xm, xs, am, scale = [w.to(pod.DEVICE) for w in ck["norm"]]
                estimates["pod_resnet", r, seed] = net((q-xm)/xs)*scale+am
            fits.append({k: ck[k] for k in ("seed", "rank", "epoch", "seconds", "parameters")})
        if keep:
            pod.save(dict(mean=mean.cpu(), modes=modes.cpu(), x=training[0].cpu(),
                          coefficients=training[1].cpu()), out/"basis.pt")
            for path in Path(temp).glob("*.pt"):
                path.replace(out/path.name)
    write_csv(pd.DataFrame(fits), out/"fits.csv")
    return evaluate(f, valid, c0, ids, mean, modes, estimates, r, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--keep-models", action="store_true",
                        help="Also save bases, training coefficients and weights (several GB).")
    args = parser.parse_args()
    global torch, pod
    import torch
    import h5py
    import benchmark_pod_coefficients_xpu as pod
    if not torch.xpu.is_available():
        raise RuntimeError("Intel XPU required. No CPU training fallback.")
    pool, tune, valid = split()
    sizes = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8000]
    seeds, epochs = [21, 42, 123, 456, 789], 500
    if args.quick:
        sizes, seeds, epochs = [32, 64], [21], 3
        tune, valid = tune[:8], valid[:16]
    path = pod.ROOT/"data/pdebench/diff_sorp/1D_diff-sorp_NA_NA.h5"
    with h5py.File(path, "r") as f:
        if len(set(pool+tune+valid)) != len(pool+tune+valid):
            raise ValueError("Split overlap")
        if sorted(k for k in f if k.isdigit()) != [f"{i:04d}" for i in range(10000)]:
            raise ValueError("Unexpected PDEBench IDs")
        print("Indexing PDEBench training and validation concentrations", flush=True)
        c0 = {k: float(f[k]["data"][0, 0, 0]) for k in pool+tune+valid}
        if not np.isfinite(list(c0.values())).all():
            raise ValueError("Invalid input concentration")
        valid.sort(key=c0.get)
        lo, hi = min(map(c0.get, pool)), max(map(c0.get, pool))
        if c0[valid[0]] < lo or c0[valid[-1]] > hi:
            raise ValueError("Secondary validation outside full training range")
        config = dict(pool=pool, tune=tune, secondary=valid, sizes=sizes, seeds=seeds,
            epochs=epochs, keep_models=args.keep_models, device=torch.xpu.get_device_name(0),
            torch=str(torch.__version__), data_bytes=path.stat().st_size,
            mtime_ns=path.stat().st_mtime_ns, endpoint_conditioned=True,
            hashes={Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                    for p in (__file__, pod.__file__)})
        tag = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
        out = pod.ROOT/"results/pod_scarcity_xpu"/(("quick_" if args.quick else "full_")+tag)
        out.mkdir(parents=True, exist_ok=True)
        (out/"config.json").write_text(json.dumps(config, indent=2))
        print(config["device"], out, flush=True)
        orders = {seed: nested(pool, c0, seed) for seed in seeds}
        runs = []
        for n in sizes:
            # At 8000, membership is identical. Fit the original ordered basis once.
            for seed in ([-1] if n == len(pool) else seeds):
                ids = pool if seed == -1 else orders[seed][:n]
                case = out/f"n{n:04d}_subset{seed}"
                case.mkdir(exist_ok=True)
                done = case/"scores.csv"
                if not done.exists():
                    print(f"Training profiles {n}, subset seed {seed}", flush=True)
                    (case/"train_ids.json").write_text(json.dumps(ids))
                    scores = experiment(f, ids, tune, valid, c0,
                                        seeds if seed == -1 else [seed], epochs, case,
                                        args.keep_models)
                    write_csv(scores.assign(n=n, subset_seed=seed), done)
                runs.append(pd.read_csv(done))
            summarize(runs, out)
        print("Completed", out)


if __name__ == "__main__":
    main()
