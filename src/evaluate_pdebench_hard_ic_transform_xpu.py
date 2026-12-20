"""Evaluate existing S3/T1 checkpoints on the fixed PDEBench test split."""
import argparse
import json
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import run_pdebench_hard_ic_transform_xpu as base

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'results/pdebench_hard_ic_transform_xpu/full_b5604deef4dc'
TRANSFORMS = ('linear', 'exp20', 'rational')
METRICS = base.METRICS
save_csv = base.save_csv
SEEDS = [21, 42, 123, 456, 789]


@torch.inference_mode()
def evaluate(model, f, ids, x, t, device):
    # All profiles share the same coordinates. Compute the trunk only once.
    xx, tt = np.meshgrid(2*(x-x.min())/(x.max()-x.min())-1,
                         (t-t.min())/(t.max()-t.min()))
    coords = torch.as_tensor(np.column_stack((xx.ravel(), tt.ravel())),
                             dtype=torch.float32, device=device)
    trunk = torch.cat([model.trunk(c) for c in coords.split(16384)])
    tau = coords[:, 1]
    if model.transform == 'linear':
        gate = tau
    elif model.transform == 'exp20':
        gate = -torch.expm1(-20.0 * tau)
    elif model.transform == 'rational':
        gate = tau / (tau + 0.05)
    else:
        raise ValueError(model.transform)
    rows = []
    for start in range(0, len(ids), 16):
        batch = ids[start:start+16]
        y = np.stack([f[p]['data'][:, :, 0] for p in batch]).astype(np.float32)
        if not np.allclose(y[:, 0], y[:, 0, :1], atol=1e-7):
            raise ValueError('Expected spatially constant initial conditions')
        c = torch.as_tensor(y[:, 0, :1].copy(), device=device)
        branch = model.branch((c-model.c0_mean)/model.c0_std)
        raw = (branch @ trunk.T) / np.sqrt(base.LATENT_DIM) + model.bias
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


def summarize(rows, out):
    runs = pd.DataFrame(rows)
    save_csv(runs, out / "run_summary.csv")
    grouped = runs.groupby("transform")[METRICS].agg(["mean", "std"])
    grouped.columns = ["_".join(c) for c in grouped.columns]
    ranked = grouped.reset_index().sort_values("full_l2_mean")
    save_csv(ranked, out / "aggregate_summary.csv")
    by_seed = runs.set_index(["transform", "seed"])[METRICS]
    diff = by_seed.loc["rational"] - by_seed.loc["exp20"]
    save_csv(diff.reset_index(), out / "rational_minus_exp20.csv")
    print("Rational vs Exp20 full L2 wins:", int((diff.full_l2 < 0).sum()), "/", len(diff))
    baseline = runs[runs["transform"] == "linear"].set_index("seed")[METRICS]
    pairs = []
    for name in TRANSFORMS[1:]:
        candidate = runs[runs["transform"] == name].set_index("seed")[METRICS]
        delta = candidate - baseline
        pairs.append(delta.assign(transform=name).reset_index())
    paired = pd.concat(pairs, ignore_index=True)
    save_csv(paired, out / "paired_seed_differences.csv")
    stats = []
    for name, part in paired.groupby("transform"):
        for metric in METRICS:
            values = part[metric]
            stats.append(dict(transform=name, metric=metric, mean_delta=values.mean(),
                              sd_delta=values.std(), wins=int((values < 0).sum())))
    save_csv(pd.DataFrame(stats), out / "paired_summary.csv")
    print(ranked[["transform","full_l2_mean","first_three_l2_mean","late_l2_mean",
                  "negative_fraction_mean"]].to_string(index=False))



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT)
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--quick", action="store_true", help="16 profiles and one seed only")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    cfg = json.loads((run / "config.json").read_text())
    if cfg["quick"] or cfg["seeds"] != SEEDS or (cfg["spatial"], cfg["temporal"]) != ("S3", "T1"):
        raise ValueError("Expected the complete five-seed S3/T1 experiment")
    base.DATA_FILE = args.data or Path(cfg["data"])
    data = base.prepare_dataset()
    for key in ("train_ids", "split_seed", "validation_ids"):
        actual = base.SPLIT_SEED if key == "split_seed" else data["val_ids" if key == "validation_ids" else key]
        if actual != cfg[key]:
            raise ValueError(f"Split mismatch: {key}")
    for key in ("c0_mean", "c0_std"):
        if not np.isclose(cfg[key], data[key]):
            raise ValueError(f"Normalization mismatch: {key}")
    ids = data["test_ids"]
    if len(ids) != 1000 or set(ids).intersection(data["train_ids"] + data["val_ids"]):
        raise ValueError("Unexpected test split")
    if args.quick:
        ids = ids[:16]
    jobs = []
    for name in TRANSFORMS:
        for seed in (SEEDS[:1] if args.quick else SEEDS):
            path = run / f"{name}_{seed}_best.pt"
            if name == "linear" and cfg.get("baseline"):
                path = (args.baseline_dir or Path(cfg["baseline"])) / f"S3_T1_{seed}_best.pt"
            if not path.is_file():
                raise FileNotFoundError(path)
            jobs.append((name, seed, path))

    prefix = "smoke_" if args.quick else "test_"
    out = run / (prefix + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir()
    print("Saving to", out, flush=True)
    (out / "test_ids.json").write_text(json.dumps(ids, indent=2))
    rows = []
    with h5py.File(base.DATA_FILE, "r") as f:
        for i, (name, seed, path) in enumerate(jobs, 1):
            print(f"[{i}/{len(jobs)}] {name} seed {seed}", flush=True)
            ck = torch.load(path, map_location="cpu", weights_only=True)
            if (ck["seed"], ck["spatial"], ck["temporal"], ck.get("transform", "linear")) != (seed, "S3", "T1", name):
                raise ValueError(f"Checkpoint metadata mismatch: {path}")
            model = base.DeepONetHardIC(cfg["c0_mean"], cfg["c0_std"], name)
            model.load_state_dict(ck["model_state_dict"], strict=True)
            model.to(base.DEVICE).eval()
            scores = evaluate(model, f, ids, data["x_grid"], data["t_grid"], base.DEVICE)
            if not np.isfinite(scores[METRICS].to_numpy()).all():
                raise ValueError(f"Invalid metrics: {path}")
            save_csv(scores, out / f"{name}_{seed}_profiles.csv")
            rows.append(dict(transform=name, seed=seed, checkpoint=str(path),
                             **scores[METRICS].mean().to_dict()))
            save_csv(pd.DataFrame(rows), out / "run_summary.csv")
            print(f"  Full L2: {rows[-1]['full_l2']:.3%}", flush=True)
            del model
    if args.quick:
        print("Smoke test only. Rerun without --quick for full results.")
    else:
        summarize(rows, out)
    print("Saved to", out)


if __name__ == "__main__":
    main()

