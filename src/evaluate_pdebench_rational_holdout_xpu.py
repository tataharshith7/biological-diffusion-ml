"""Score the 936 held-out validation profiles. No training or test-set scoring."""
import argparse
import hashlib
import json
from pathlib import Path
from itertools import combinations

import h5py
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/pdebench/diff_sorp/1D_diff-sorp_NA_NA.h5"
HIDDEN_DIM = LATENT_DIM = 128
SEEDS = [21, 42, 123, 456, 789]
FINE = "pdebench_rational_alpha_fine_xpu/full_cb7adf5f98bd"
SOURCES = {
    "rational_0005": FINE,
    "rational_005": "pdebench_rational_alpha_xpu/full_ac10e887f5ab",
    "rational_0075": FINE,
    "rational": "pdebench_hard_ic_transform_xpu/full_b5604deef4dc",
}
ALPHAS = {"rational_0005": 0.0005, "rational_005": 0.005,
          "rational_0075": 0.0075, "rational": 0.05}


class DeepONetHardIC(nn.Module):

    def __init__(self, c0_mean, c0_std, transform="rational_005"):

        super().__init__()
        self.transform = transform

        self.register_buffer(
            "c0_mean",
            torch.tensor(c0_mean, dtype=torch.float32),
        )

        self.register_buffer(
            "c0_std",
            torch.tensor(
                max(c0_std, 1e-8),
                dtype=torch.float32,
            ),
        )

        self.branch = nn.Sequential(
            nn.Linear(1, HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(HIDDEN_DIM, LATENT_DIM),
        )

        self.trunk = nn.Sequential(
            nn.Linear(2, HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(HIDDEN_DIM, LATENT_DIM),
        )

        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, c0, x, t):

        c0_normalized = (
            (c0 - self.c0_mean) / self.c0_std
        )

        branch_features = self.branch(
            c0_normalized
        )

        coordinates = torch.cat(
            [x, t],
            dim=1,
        )

        trunk_features = self.trunk(
            coordinates
        )

        raw_output = (
            torch.sum(
                branch_features * trunk_features,
                dim=1,
                keepdim=True,
            ) / np.sqrt(LATENT_DIM)
            + self.bias
        )

        # Enforces u(x, 0; c0) = c0 exactly.
        gate = t / (t + ALPHAS[self.transform])
        return c0 + gate * raw_output


METRICS = ["full_l2", "time_l2", "first_three_l2", "early_l2", "middle_l2",
           "late_l2", "early_left_rmse", "negative_fraction"]


def save_csv(df, path):
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


@torch.inference_mode()
def evaluate(model, f, ids, x, t, device):
    # All profiles share the same coordinates. Compute the trunk only once.
    xx, tt = np.meshgrid(2*(x-x.min())/(x.max()-x.min())-1,
                         (t-t.min())/(t.max()-t.min()))
    coords = torch.as_tensor(np.column_stack((xx.ravel(), tt.ravel())),
                             dtype=torch.float32, device=device)
    trunk = torch.cat([model.trunk(c) for c in coords.split(16384)])
    tau = coords[:, 1]
    gate = tau / (tau + ALPHAS[model.transform])
    rows = []
    for start in range(0, len(ids), 16):
        batch = ids[start:start+16]
        y = np.stack([f[p]['data'][:, :, 0] for p in batch]).astype(np.float32)
        if not np.allclose(y[:, 0], y[:, 0, :1], atol=1e-7):
            raise ValueError('Expected spatially constant initial conditions')
        c = torch.as_tensor(y[:, 0, :1].copy(), device=device)
        branch = model.branch((c-model.c0_mean)/model.c0_std)
        raw = (branch @ trunk.T) / np.sqrt(LATENT_DIM) + model.bias
        pred = (c + gate*raw).cpu().numpy().reshape(y.shape)
        if not np.isfinite(pred).all() or not np.isfinite(y).all():
            raise ValueError('Nonfinite targets or predictions')
        if start == 0:
            # Check the cached-trunk implementation against the training forward pass.
            points = coords[::max(1, len(coords)//256)]
            u, v = points.split(1, dim=1)
            direct = model(c[:1].expand_as(u), u, v).flatten().cpu().numpy()
            np.testing.assert_allclose(pred[0].ravel()[::max(1, len(coords)//256)],
                                       direct, atol=1e-5, rtol=1e-4)
        err = pred-y
        def relative(e, target, axis):
            return np.linalg.norm(e, axis=axis)/np.maximum(np.linalg.norm(target, axis=axis), 1e-12)
        rel = relative(err,y,2)
        early = (t>0)&(t<=100)
        left = err[:,early][:,:,x<=.1]
        rows.append(pd.DataFrame(dict(profile=batch, c0=y[:,0,0],
            full_l2=relative(err,y,(1,2)), time_l2=rel.mean(1),
            first_three_l2=rel[:,1:4].mean(1), early_l2=rel[:,early].mean(1),
            middle_l2=rel[:,(t>100)&(t<=300)].mean(1), late_l2=rel[:,t>300].mean(1),
            early_left_rmse=np.sqrt((left**2).mean((1,2))),
            negative_fraction=(pred<0).mean((1,2)))))
        done = start+len(batch)
        if done % 160 == 0 or done == len(ids):
            print(f'  {done}/{len(ids)} profiles', flush=True)
    return pd.concat(rows, ignore_index=True)


def plan(results, profile_ids):
    shuffled = np.asarray(sorted(profile_ids))
    if len(shuffled) != 10000 or len(set(shuffled)) != 10000:
        raise ValueError("Expected 10,000 unique PDEBench IDs")
    np.random.default_rng(42).shuffle(shuffled)
    train, val, test = shuffled[:8000].tolist(), shuffled[8000:9000].tolist(), shuffled[9000:].tolist()
    selected = np.random.default_rng(2026).choice(val, 64, replace=False).tolist()
    excluded = set(train + selected + test)
    ids = [p for p in val if p not in excluded]
    if len(ids) != 936:
        raise ValueError("Unexpected validation split")
    jobs, norm = [], None
    for name, folder in SOURCES.items():
        source = results / folder
        cfg = json.loads((source / "config.json").read_text())
        if (cfg["quick"] or cfg["split_seed"] != 42 or cfg["seeds"] != SEEDS
                or cfg["train_ids"] != train or cfg["validation_ids"] != selected
                or (cfg["spatial"], cfg["temporal"]) != ("S3", "T1")
                or name not in cfg["transforms"]):
            raise ValueError(f"Run or split mismatch in {source}")
        if name != "rational" and cfg["alphas"][name] != ALPHAS[name]:
            raise ValueError(f"Alpha mismatch in {source}")
        current = (cfg["c0_mean"], cfg["c0_std"])
        if norm is not None and not np.allclose(current, norm):
            raise ValueError("Inconsistent checkpoint normalization")
        norm = current
        for seed in SEEDS:
            path = source / f"{name}_{seed}_best.pt"
            if not path.is_file():
                raise FileNotFoundError(path)
            jobs.append((name, seed, path))
    return ids, jobs, norm


def summarize(rows, out):
    runs = pd.DataFrame(rows)
    ranked = runs.groupby("alpha")[METRICS].agg(["mean", "std"])
    ranked.columns = ["_".join(col) for col in ranked.columns]
    ranked = ranked.reset_index().sort_values("full_l2_mean")
    save_csv(ranked, out / "aggregate_summary.csv")
    indexed = runs.set_index(["alpha", "seed"])[METRICS]
    pairs, stats = [], []
    for a, b in combinations(sorted(ALPHAS.values()), 2):
        diff = indexed.loc[a] - indexed.loc[b]
        pairs.append(diff.reset_index().assign(alpha_a=a, alpha_b=b))
        for metric in METRICS:
            d = diff[metric]
            stats.append(dict(alpha_a=a, alpha_b=b, metric=metric,
                              mean_a_minus_b=d.mean(), sd_delta=d.std(),
                              wins_a=int((d < 0).sum()), wins_b=int((d > 0).sum())))
    save_csv(pd.concat(pairs, ignore_index=True), out / "paired_seed_differences.csv")
    save_csv(pd.DataFrame(stats), out / "paired_summary.csv")
    print(ranked[["alpha", "full_l2_mean", "full_l2_std", "first_three_l2_mean",
                  "late_l2_mean", "negative_fraction_mean"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--quick", action="store_true", help="16 profiles, seed 21, all four alphas")
    args = parser.parse_args()
    if not torch.xpu.is_available():
        raise RuntimeError("Intel XPU unavailable")
    device = torch.device("xpu")
    with h5py.File(args.data, "r") as f:
        ids, jobs, norm = plan(args.results, [p for p in f if p.isdigit()])
        if args.quick:
            ids = ids[:16]
            jobs = [j for j in jobs if j[1] == 21]
        grid = f[ids[0]]["grid"]
        x, t = [np.asarray(grid[k], dtype=np.float32) for k in ("x", "t")]
        if x.shape != (1024,) or t.shape != (101,) or t[0] != 0 or t[-1] != 500:
            raise ValueError("Unexpected PDEBench grid")
        manifest = dict(ids=ids, quick=args.quick, normalization=norm,
                        data=str(args.data.resolve()), mtime=args.data.stat().st_mtime_ns,
                        script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        checkpoints={str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
                                     for _, _, p in jobs})
        encoded = json.dumps(manifest, sort_keys=True, indent=2)
        key = hashlib.sha256(encoded.encode()).hexdigest()[:12]
        out = args.results / "pdebench_rational_holdout_xpu" / (("quick_" if args.quick else "full_") + key)
        out.mkdir(parents=True, exist_ok=True)
        (out / "manifest.json").write_text(encoded)
        print(f"{len(ids)} validation profiles, {len(jobs)} checkpoints. Output: {out}", flush=True)
        rows = []
        for i, (name, seed, path) in enumerate(jobs, 1):
            alpha = ALPHAS[name]
            print(f"[{i}/{len(jobs)}] alpha={alpha:.4f} seed={seed}", flush=True)
            csv = out / f"{name}_{seed}_profiles.csv"
            if csv.exists():
                scores = pd.read_csv(csv, dtype={"profile": str})
                print("  Loaded completed scores")
            else:
                ck = torch.load(path, map_location="cpu", weights_only=True)
                if (ck["transform"], ck["seed"], ck["spatial"], ck["temporal"]) != (name, seed, "S3", "T1"):
                    raise ValueError(f"Wrong checkpoint: {path}")
                if ck.get("alpha", 0.05) != alpha:
                    raise ValueError(f"Wrong alpha: {path}")
                model = DeepONetHardIC(*norm, name)
                model.load_state_dict(ck["model_state_dict"], strict=True)
                if not np.allclose([model.c0_mean.item(), model.c0_std.item()], norm):
                    raise ValueError(f"Normalization mismatch: {path}")
                model.to(device).eval()
                scores = evaluate(model, f, ids, x, t, device)
                del model
            if scores.profile.tolist() != ids or not np.isfinite(scores[METRICS].to_numpy()).all():
                raise ValueError(f"Invalid scores: {csv}")
            if not csv.exists():
                save_csv(scores, csv)
            row = dict(alpha=alpha, seed=seed, checkpoint=str(path), **scores[METRICS].mean().to_dict())
            rows.append(row)
            save_csv(pd.DataFrame(rows), out / "run_summary.csv")
            print(f"  Full L2: {row['full_l2']:.4%}", flush=True)
    if args.quick:
        print("Quick check only. Run without --quick for all profiles and seeds.")
    else:
        summarize(rows, out)
    print("Saved to", out)


if __name__ == "__main__":
    main()
