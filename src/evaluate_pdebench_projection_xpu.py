"""Compare raw and zero-projected concentrations on the remaining validation profiles. No training or test-set scoring."""
import argparse
import hashlib
import json
from pathlib import Path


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
PENALTY = "pdebench_nonnegativity_xpu/full_fab754d55ede"
WEIGHTS = {"N0": 0.0, "N1": 0.1, "N2": 1.0, "N3": 10.0}
TRANSFORM = "rational_0005"
ALPHAS = {TRANSFORM: 0.0005}


class DeepONetHardIC(nn.Module):

    def __init__(self, c0_mean, c0_std, transform=TRANSFORM):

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


METRICS += ["min_prediction", "mean_negative_magnitude"]


def score_batch(batch, pred, y, x, t, mode):
    axes = (1, 2)
    err = pred - y

    def relative(axis):
        return np.linalg.norm(err, axis=axis) / np.maximum(np.linalg.norm(y, axis=axis), 1e-12)

    rel = relative(2)
    early = (t > 0) & (t <= 100)
    left = err[:, early][:, :, x <= .1]
    count = (pred < 0).sum(axis=axes)
    magnitude = np.maximum(-pred, 0).sum(axis=axes, dtype=np.float64)
    return pd.DataFrame(dict(
        profile=batch, mode_name=mode, c0=y[:, 0, 0],
        target_min=y.min(axis=axes), target_negative_count=(y < 0).sum(axis=axes),
        full_l2=relative(axes), time_l2=rel.mean(1), first_three_l2=rel[:, 1:4].mean(1),
        early_l2=rel[:, early].mean(1), middle_l2=rel[:, (t > 100) & (t <= 300)].mean(1),
        late_l2=rel[:, t > 300].mean(1), early_left_rmse=np.sqrt((left**2).mean(axis=axes)),
        negative_fraction=count / pred[0].size, min_prediction=pred.min(axis=axes),
        negative_count=count, negative_sum=magnitude,
        mean_negative_magnitude=magnitude / np.maximum(count, 1)))


def compare(batch, pred, y, x, t):
    projected = np.maximum(pred, 0)
    if not np.array_equal(projected[:, 0], pred[:, 0]):
        raise ValueError("Projection would change the initial condition")
    # Never alter targets. Check the error bound only where it applies.
    if np.any((y >= 0) & (np.abs(projected - y) > np.abs(pred - y))):
        raise ArithmeticError("Projection increased error at a non-negative target")
    return [score_batch(batch, values, y, x, t, mode)
            for mode, values in (("raw", pred), ("projected", projected))]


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
        rows.extend(compare(batch, pred, y, x, t))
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
    penalty = results / PENALTY
    baseline = results / FINE
    cfg = json.loads((penalty / "config.json").read_text())
    original = json.loads((baseline / "config.json").read_text())
    for run in (cfg, original):
        if (run["quick"] or run["split_seed"] != 42 or run["seeds"] != SEEDS
                or run["train_ids"] != train or run["validation_ids"] != selected
                or (run["spatial"], run["temporal"]) != ("S3", "T1")):
            raise ValueError("Training configuration or split mismatch")
        current = (run["c0_mean"], run["c0_std"])
        if norm is not None and not np.allclose(current, norm):
            raise ValueError("Normalization mismatch")
        norm = current
    if (cfg["transform"] != TRANSFORM or cfg["alpha"] != ALPHAS[TRANSFORM]
            or original["alphas"][TRANSFORM] != cfg["alpha"]):
        raise ValueError("Unexpected rational transform")
    for name, weight in WEIGHTS.items():
        if cfg["weights"][name] != weight:
            raise ValueError(f"Incorrect penalty for {name}")
        for seed in SEEDS:
            path = (baseline / f"{TRANSFORM}_{seed}_best.pt" if weight == 0
                    else penalty / f"{name}_{seed}_best.pt")
            if not path.is_file():
                raise FileNotFoundError(path)
            if weight == 0 and hashlib.sha256(path.read_bytes()).hexdigest() != cfg["baseline_sha256"][path.name]:
                raise ValueError(f"Baseline differs from the training run: {path}")
            jobs.append((name, seed, path))
    return ids, jobs, norm


def run_metrics(part):
    result = part[METRICS].mean().to_dict()
    result["min_prediction"] = float(part.min_prediction.min())
    result["mean_negative_magnitude"] = float(part.negative_sum.sum()) / max(1, int(part.negative_count.sum()))
    return result


def summarize(rows, out):
    runs = pd.DataFrame(rows)
    groups = runs.groupby(["lambda_neg", "mode_name"])
    summary = groups[METRICS].agg(["mean", "std"])
    summary.columns = ["_".join(col) for col in summary.columns]
    summary["worst_min_prediction"] = groups.min_prediction.min()
    summary = summary.reset_index()
    save_csv(summary, out / "aggregate_summary.csv")
    raw = runs[runs.mode_name == "raw"].set_index(["lambda_neg", "seed"])[METRICS]
    projected = runs[runs.mode_name == "projected"].set_index(["lambda_neg", "seed"])[METRICS]
    delta = projected - raw
    save_csv(delta.reset_index(), out / "projected_minus_raw.csv")
    save_csv(delta.groupby(level=0).mean().reset_index(), out / "mean_projection_change.csv")
    pairs = []
    for mode, frame in (("raw", raw), ("projected", projected)):
        for weight in sorted(WEIGHTS.values())[1:]:
            diff = frame.loc[weight] - frame.loc[0.0]
            pairs.append(diff.reset_index().assign(lambda_neg=weight, mode_name=mode))
    save_csv(pd.concat(pairs, ignore_index=True), out / "penalty_minus_baseline.csv")
    print(summary[["lambda_neg", "mode_name", "full_l2_mean", "full_l2_std",
                   "first_three_l2_mean", "negative_fraction_mean",
                   "worst_min_prediction", "mean_negative_magnitude_mean"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--quick", action="store_true", help="16 profiles, seed 21, all four penalty weights")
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
        out = args.results / "pdebench_projection_xpu" / (("quick_" if args.quick else "full_") + key)
        out.mkdir(parents=True, exist_ok=True)
        (out / "manifest.json").write_text(encoded)
        print(f"{len(ids)} validation profiles, {len(jobs)} checkpoints. Output: {out}", flush=True)
        rows = []
        for i, (name, seed, path) in enumerate(jobs, 1):
            weight = WEIGHTS[name]
            print(f"[{i}/{len(jobs)}] lambda_neg={weight:g} seed={seed}", flush=True)
            csv = out / f"{name}_{seed}_profiles.csv"
            if csv.exists():
                scores = pd.read_csv(csv, dtype={"profile": str})
                print("  Loaded completed scores")
            else:
                ck = torch.load(path, map_location="cpu", weights_only=True)
                if (ck["transform"], ck["seed"], ck["spatial"], ck["temporal"]) != (TRANSFORM, seed, "S3", "T1"):
                    raise ValueError(f"Wrong checkpoint: {path}")
                if ck["alpha"] != ALPHAS[TRANSFORM] or ck.get("lambda_neg", 0.0) != weight:
                    raise ValueError(f"Wrong alpha or penalty: {path}")
                model = DeepONetHardIC(*norm, TRANSFORM)
                model.load_state_dict(ck["model_state_dict"], strict=True)
                if not np.allclose([model.c0_mean.item(), model.c0_std.item()], norm):
                    raise ValueError(f"Normalization mismatch: {path}")
                model.to(device).eval()
                scores = evaluate(model, f, ids, x, t, device)
                del model
            if len(scores) != 2 * len(ids) or not np.isfinite(scores[METRICS].to_numpy()).all():
                raise ValueError(f"Invalid scores: {csv}")
            for mode in ("raw", "projected"):
                part = scores[scores.mode_name == mode]
                if part.profile.tolist() != ids:
                    raise ValueError(f"Profile mismatch: {csv}")
                if mode == "projected" and (part.min_prediction.min() < 0 or part.negative_count.sum()):
                    raise ValueError("Projection failed")
                if i == 1 and mode == "raw":
                    audit = part[["profile", "c0", "target_min", "target_negative_count"]]
                    save_csv(audit, out / "target_audit.csv")
                    n = int(audit.target_negative_count.sum())
                    print(f"Target minimum {audit.target_min.min():.8g}, negative points {n}")
                    if n:
                        print("Warning: negative targets found. Targets retained unchanged. Check measured errors.")
                row = dict(lambda_neg=weight, mode_name=mode, seed=seed,
                           checkpoint=str(path), **run_metrics(part))
                rows.append(row)
                print(f"  {mode}: full L2 {row['full_l2']:.5%}, negative {row['negative_fraction']:.5%}", flush=True)
            if not csv.exists():
                save_csv(scores, csv)
            save_csv(pd.DataFrame(rows), out / "run_summary.csv")
    if args.quick:
        print("Quick check only. Run without --quick for all profiles and seeds.")
    else:
        summarize(rows, out)
    print("Saved to", out)


if __name__ == "__main__":
    main()
