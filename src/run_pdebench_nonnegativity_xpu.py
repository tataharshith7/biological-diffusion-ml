"""S3/T1 non-negativity penalty sweep at rational alpha=0.0005.

Only the training objective changes. The best epoch minimizes sampled
validation MSE. All metrics use raw predictions without clipping.
Run minima are over all validation points. Mean negative magnitude is
conditional on negative predictions and is zero if there are none.
Paired differences are candidate minus unpenalized baseline.
"""
import hashlib
from pathlib import Path
import json
import random
import time

import h5py
import numpy as np
import pandas as pd
import argparse
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "data/pdebench/diff_sorp/1D_diff-sorp_NA_NA.h5"
)

OUTPUT_DIR = (
    ROOT / "results/pdebench_nonnegativity_xpu"
)

DEVICE = torch.device("xpu")

SEEDS = [21, 42, 123, 456, 789]

EPOCHS = 100
LEARNING_RATE = 1e-3

PROFILES_PER_EPOCH = 512
PROFILE_BATCH_SIZE = 8
POINTS_PER_PROFILE = 512

VALIDATION_PROFILES = 64
VALIDATION_POINTS_PER_PROFILE = 1024

HIDDEN_DIM = 128
LATENT_DIM = 128

SPLIT_SEED = 42

TRAIN_FRACTION = 0.80
VALIDATION_FRACTION = 0.10

# Evaluate every test profile.
TEST_PROFILE_LIMIT = None


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    torch.xpu.manual_seed_all(seed)


# ============================================================
# 3. DATASET PREPARATION
# ============================================================

def prepare_dataset():

    if not torch.xpu.is_available():
        raise RuntimeError(
            "Intel XPU is unavailable. "
            "CPU fallback is intentionally disabled."
        )

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"PDEBench dataset not found: {DATA_FILE}"
        )

    print("Loading PDEBench metadata...")

    with h5py.File(DATA_FILE, "r") as f:

        profile_ids = sorted(
            key for key in f.keys()
            if key.isdigit()
        )

        if not profile_ids:
            raise RuntimeError(
                "No numerical profile groups found."
            )

        # IMPORTANT:
        # The grids are stored inside each profile group.
        first_profile = f[profile_ids[0]]

        if "grid" not in first_profile:
            raise KeyError(
                f"Profile {profile_ids[0]} has no grid group."
            )

        if "data" not in first_profile:
            raise KeyError(
                f"Profile {profile_ids[0]} has no data dataset."
            )

        x_grid = np.asarray(
            first_profile["grid"]["x"],
            dtype=np.float32,
        )

        t_grid = np.asarray(
            first_profile["grid"]["t"],
            dtype=np.float32,
        )

        first_data = first_profile["data"]

        if first_data.ndim != 3:
            raise ValueError(
                f"Unexpected data shape: {first_data.shape}"
            )

        n_time, n_space, n_channels = first_data.shape

        if n_channels != 1:
            raise ValueError(
                f"Expected one concentration channel, "
                f"found {n_channels}"
            )

        if len(x_grid) != n_space:
            raise ValueError(
                "Spatial grid size does not match data."
            )

        if len(t_grid) != n_time:
            raise ValueError(
                "Temporal grid size does not match data."
            )

    # --------------------------------------------------------
    # Fixed profile split
    # --------------------------------------------------------

    rng = np.random.default_rng(SPLIT_SEED)

    shuffled = np.asarray(profile_ids)
    rng.shuffle(shuffled)

    n_total = len(shuffled)

    n_train = int(n_total * TRAIN_FRACTION)
    n_val = int(n_total * VALIDATION_FRACTION)

    train_ids = shuffled[:n_train].tolist()

    val_ids_all = shuffled[
        n_train:n_train + n_val
    ].tolist()

    test_ids = shuffled[
        n_train + n_val:
    ].tolist()

    # Fixed validation subset.
    val_rng = np.random.default_rng(2026)

    val_ids = val_rng.choice(
        val_ids_all,
        size=min(VALIDATION_PROFILES, len(val_ids_all)),
        replace=False,
    ).tolist()

    if TEST_PROFILE_LIMIT is not None:
        test_ids = test_ids[:TEST_PROFILE_LIMIT]

    with h5py.File(DATA_FILE, "r") as f:
        c0_values = np.asarray([f[p]["data"][0, 0, 0] for p in train_ids], dtype=np.float32)
    c0_mean = float(c0_values.mean())
    c0_std = float(c0_values.std())

    print(f"Total profiles: {n_total}")
    print(f"Training profiles: {len(train_ids)}")
    print(f"Validation profiles: {len(val_ids)}")
    print(f"Test profiles: {len(test_ids)}")

    print(f"Spatial points: {n_space}")
    print(f"Temporal points: {n_time}")

    print(f"Initial concentration mean: {c0_mean:.6f}")
    print(f"Initial concentration std: {c0_std:.6f}")

    print(
        f"Spatial domain: "
        f"[{x_grid.min():.4f}, {x_grid.max():.4f}]"
    )

    print(
        f"Temporal domain: "
        f"[{t_grid.min():.4f}, {t_grid.max():.4f}]"
    )

    return {
        "profile_ids": profile_ids,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
        "x_grid": x_grid,
        "t_grid": t_grid,
        "c0_mean": c0_mean,
        "c0_std": c0_std,
        "n_space": n_space,
        "n_time": n_time,
    }


# ============================================================
# 4. DEEPONET WITH HARD INITIAL CONDITION
# ============================================================

class DeepONetHardIC(nn.Module):

    def __init__(self, c0_mean, c0_std, transform="rational_0005"):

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


# ============================================================
SPATIAL = dict(S0=(10,80,10), S1=(25,65,10), S2=(40,50,10),
               S3=(55,35,10), S4=(30,40,30))
TEMPORAL = dict(Hybrid_A=(50,30,20), T1=(15,35,30,20),
                T2=(25,25,30,20), T3=(35,15,30,20), T4=(40,20,25,15))


def allocate(n, weights):
    raw = np.asarray(weights) * n / 100
    counts = np.floor(raw).astype(int)
    counts[np.argsort(-(raw-counts))[:n-counts.sum()]] += 1
    return counts


def make_sampler(data, spatial, temporal):
    t, x = data['t_grid'], data['x_grid']
    if not (np.isclose(t[0],0) and np.isclose(t[-1],500)
            and np.all(np.diff(t)>0) and 0 <= x.min() < x.max() <= 1):
        raise ValueError("Expected PDEBench x in [0,1] and increasing time from 0 to 500")
    edges = [0,100,300,500] if temporal == 'Hybrid_A' else [0,15,100,300,500]
    bands = [np.flatnonzero((t>a)&(t<=b)) for a,b in zip(edges,edges[1:])]
    zones = [np.flatnonzero(m) for m in (x<=.1,(x>.1)&(x<.9),x>=.9)]
    if any(len(b)==0 for b in bands+zones):
        raise ValueError("An experiment region contains no points")
    counts = allocate(POINTS_PER_PROFILE,TEMPORAL[temporal])

    def sample(rng):
        ti = np.concatenate([rng.choice(b,k) for b,k in zip(bands,counts)])
        xi = rng.integers(len(x),size=len(ti))
        early = ti.size if np.all(t[ti]<=100) else int((t[ti]<=100).sum())
        if spatial != 'S0':
            biased = np.concatenate([rng.choice(z,k) for z,k in
                                     zip(zones,allocate(early,SPATIAL[spatial]))])
            rng.shuffle(biased)
            xi[t[ti]<=100] = biased
        return ti, xi
    return sample

def load_profile_batch(
    h5_file,
    profile_ids,
    rng,
    n_space,
    n_time,
    t_grid,
    x_grid,
    sampler,
):
    all_c0 = []
    all_x = []
    all_t = []
    all_y = []

    for pid in profile_ids:

        pid = str(pid)

        trajectory = np.asarray(
            h5_file[pid]["data"][:, :, 0],
            dtype=np.float32,
        )

        c0 = float(trajectory[0, 0])

        time_indices, space_indices = sampler(rng)

        values = trajectory[
            time_indices,
            space_indices,
        ]

        x_values = x_grid[space_indices]
        t_values = t_grid[time_indices]

        all_c0.append(
            np.full(
                POINTS_PER_PROFILE,
                c0,
                dtype=np.float32,
            )
        )

        all_x.append(x_values)
        all_t.append(t_values)
        all_y.append(values)

    c0_array = np.concatenate(all_c0)
    x_array = np.concatenate(all_x)
    t_array = np.concatenate(all_t)
    y_array = np.concatenate(all_y)

    # Spatial normalisation to [-1, 1].
    x_min = float(x_grid.min())
    x_max = float(x_grid.max())

    x_array = (
        2.0 * (x_array - x_min) / (x_max - x_min)
    ) - 1.0

    # Temporal normalisation to [0, 1].
    t_min = float(t_grid.min())
    t_max = float(t_grid.max())

    t_array = (
        t_array - t_min
    ) / (
        t_max - t_min
    )

    arrays = [
        c0_array,
        x_array,
        t_array,
        y_array,
    ]

    tensors = [
        torch.from_numpy(a)
        .float()
        .reshape(-1, 1)
        .to(DEVICE)
        for a in arrays
    ]

    return tensors


# ============================================================
# 7. VALIDATION DATA
# ============================================================

def create_validation_samples(data):

    rng = np.random.default_rng(777)

    samples = []

    with h5py.File(DATA_FILE, "r") as f:

        for pid in data["val_ids"]:

            pid = str(pid)

            trajectory = np.asarray(
                f[pid]["data"][:, :, 0],
                dtype=np.float32,
            )

            c0 = float(trajectory[0, 0])

            flat_indices = rng.choice(
                data["n_space"] * data["n_time"],
                size=VALIDATION_POINTS_PER_PROFILE,
                replace=False,
            )

            ti = flat_indices // data["n_space"]
            xi = flat_indices % data["n_space"]

            y = trajectory[ti, xi]

            x_min = float(data["x_grid"].min())
            x_max = float(data["x_grid"].max())

            x = (
                2.0 * (data["x_grid"][xi] - x_min)
                / (x_max - x_min)
            ) - 1.0

            t_min = float(data["t_grid"].min())
            t_max = float(data["t_grid"].max())

            t = (
                data["t_grid"][ti] - t_min
            ) / (
                t_max - t_min
            )

            samples.append((
                np.full(
                    len(x),
                    c0,
                    dtype=np.float32,
                ),
                x.astype(np.float32),
                t.astype(np.float32),
                y.astype(np.float32),
            ))

    arrays = [
        np.concatenate([
            sample[i] for sample in samples
        ])
        for i in range(4)
    ]

    return [
        torch.from_numpy(a)
        .float()
        .reshape(-1, 1)
        .to(DEVICE)
        for a in arrays
    ]


def validation_loss(model, validation):

    model.eval()

    c0, x, t, y = validation

    with torch.no_grad():

        predictions = model(c0, x, t)

        loss = F.mse_loss(
            predictions,
            y,
        )

    return float(loss.item())


# ============================================================
# 8. TRAINING
# ============================================================

def train_one_run(
    data,
    sampler,
    seed,
    validation,
    weight,
):

    set_seed(seed)

    model = DeepONetHardIC(
        data["c0_mean"],
        data["c0_std"], TRANSFORM,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    profile_rng = np.random.default_rng(seed + 2000)
    rng = np.random.default_rng(seed + 1000)

    best_val = float("inf")
    best_epoch = 0
    best_state = None

    history = []

    start_time = time.time()

    with h5py.File(DATA_FILE, "r") as f:

        for epoch in range(1, EPOCHS + 1):

            model.train()

            epoch_losses = []

            selected_profiles = profile_rng.choice(
                data["train_ids"],
                size=PROFILES_PER_EPOCH,
                replace=False,
            )

            for start in range(
                0,
                PROFILES_PER_EPOCH,
                PROFILE_BATCH_SIZE,
            ):

                batch_ids = selected_profiles[
                    start:start + PROFILE_BATCH_SIZE
                ]

                c0, x, t, y = load_profile_batch(
                    f,
                    batch_ids,
                    rng,
                    data["n_space"],
                    data["n_time"],
                    data["t_grid"],
                    data["x_grid"],
                    sampler,
                )

                predictions = model(
                    c0,
                    x,
                    t,
                )

                mse = F.mse_loss(predictions, y)
                penalty = F.relu(-predictions).square().mean()
                loss = mse + weight * penalty

                optimizer.zero_grad(
                    set_to_none=True
                )

                loss.backward()
                optimizer.step()

                epoch_losses.append(torch.stack((mse.detach(), penalty.detach(), loss.detach())))

            train_mse, train_penalty, train_loss = torch.stack(epoch_losses).mean(0).cpu().tolist()
            val_loss = validation_loss(
                model,
                validation,
            )

            history.append({
                "epoch": epoch,
                "train_mse": train_mse,
                "negative_penalty": train_penalty,
                "train_loss": train_loss,
                "validation_mse": val_loss,
            })

            if not np.isfinite(train_loss) or not np.isfinite(val_loss):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}")
            if val_loss < best_val:

                best_val = val_loss
                best_epoch = epoch

                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

            if epoch == 1 or epoch % 10 == 0:

                print(
                    f"Epoch {epoch:03d}/{EPOCHS} | "
                    f"Train MSE: {train_mse:.7e} | Penalty: {train_penalty:.7e} | "
                    f"Validation MSE: {val_loss:.7e} | "
                    f"Best epoch: {best_epoch}"
                )

    training_time = time.time() - start_time

    if best_state is None:
        raise RuntimeError(
            "Training did not produce a valid checkpoint."
        )

    model.load_state_dict(best_state)
    model.eval()

    train_info = {
        "best_epoch": best_epoch,
        "best_validation_mse": best_val,
        "training_time_seconds": training_time,
        "parameter_count": sum(
            p.numel() for p in model.parameters()
        ),
    }

    return model, history, train_info


# ============================================================
# Score the best sampled-MSE checkpoint on complete validation trajectories.
@torch.no_grad()
def score(model, data):
    x,t = data['x_grid'],data['t_grid']
    xx,tt = np.meshgrid(2*(x-x.min())/(x.max()-x.min())-1,
                        (t-t.min())/(t.max()-t.min()))
    X,T = [torch.from_numpy(a.reshape(-1,1)).float().to(DEVICE) for a in (xx,tt)]
    rows = []
    with h5py.File(DATA_FILE,'r') as f:
        for pid in data['val_ids']:
            y = f[pid]['data'][:,:,0].astype(np.float32)
            if not np.allclose(y[0], y[0,0], atol=1e-7):
                raise ValueError(f"Nonconstant initial profile {pid}")
            chunks = [model(torch.full_like(u,float(y[0,0])),u,v)
                      for u,v in zip(X.split(32768),T.split(32768))]
            pred = torch.cat(chunks).cpu().numpy().reshape(y.shape)
            if not np.isfinite(pred).all():
                raise ValueError(f"Invalid prediction for {pid}")
            err = pred-y
            rel = np.linalg.norm(err,axis=1)/np.maximum(np.linalg.norm(y,axis=1),1e-12)
            rows.append(dict(profile=pid, c0=float(y[0,0]), **violation_metrics(pred), full_l2=np.linalg.norm(err)/max(np.linalg.norm(y),1e-12),
                time_l2=rel.mean(), first_three_l2=rel[1:4].mean(),
                early_l2=rel[(t>0)&(t<=100)].mean(),
                middle_l2=rel[(t>100)&(t<=300)].mean(), late_l2=rel[t>300].mean(),
                early_left_rmse=np.sqrt(np.mean(err[(t>0)&(t<=100)][:,x<=.1]**2)),
                ))
    return pd.DataFrame(rows)


TRANSFORM = "rational_0005"
ALPHA = 0.0005
ALPHAS = {TRANSFORM: ALPHA}
WEIGHTS = {"N0": 0.0, "N1": 0.1, "N2": 1.0, "N3": 10.0, "N4": 100.0}
BASELINE = ROOT / "results/pdebench_rational_alpha_fine_xpu/full_cb7adf5f98bd"
METRICS = ["full_l2", "time_l2", "first_three_l2", "early_l2", "middle_l2",
           "late_l2", "early_left_rmse", "negative_fraction", "min_prediction",
           "mean_negative_magnitude"]


def violation_metrics(pred):
    violations = -pred[pred < 0]
    count = int(violations.size)
    total = float(violations.sum(dtype=np.float64))
    return dict(negative_fraction=count / pred.size, min_prediction=float(pred.min()),
                negative_count=count, negative_sum=total,
                mean_negative_magnitude=total / count if count else 0.0)


def run_metrics(scores):
    values = scores[METRICS].mean().to_dict()
    count = int(scores.negative_count.sum())
    values["min_prediction"] = float(scores.min_prediction.min())
    values["mean_negative_magnitude"] = float(scores.negative_sum.sum()) / count if count else 0.0
    return values


def save_csv(df, path):
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def summarize(rows, out):
    runs = pd.DataFrame(rows)
    save_csv(runs, out / "run_summary.csv")
    grouped = runs.groupby("lambda_neg")[METRICS].agg(["mean", "std"])
    grouped.columns = ["_".join(c) for c in grouped.columns]
    grouped["worst_min_prediction"] = runs.groupby("lambda_neg").min_prediction.min()
    ranked = grouped.reset_index().sort_values("full_l2_mean")
    save_csv(ranked, out / "aggregate_summary.csv")
    ref = runs[runs.lambda_neg == 0].set_index("seed")[METRICS]
    pairs, stats = [], []
    for name, weight in WEIGHTS.items():
        if not weight:
            continue
        candidate = runs[runs.lambda_neg == weight].set_index("seed")[METRICS]
        delta = candidate - ref
        pairs.append(delta.assign(experiment=name, lambda_neg=weight).reset_index())
        for metric in METRICS:
            d = delta[metric]
            wins = d > 0 if metric == "min_prediction" else d < 0
            stats.append(dict(experiment=name, lambda_neg=weight, metric=metric,
                              mean_delta=d.mean(), sd_delta=d.std(), wins=int(wins.sum())))
    save_csv(pd.concat(pairs, ignore_index=True), out / "paired_seed_differences.csv")
    save_csv(pd.DataFrame(stats), out / "paired_summary.csv")
    print(ranked[["lambda_neg", "full_l2_mean", "first_three_l2_mean",
                  "negative_fraction_mean", "worst_min_prediction",
                  "mean_negative_magnitude_mean"]].to_string(index=False))


def main():
    global DATA_FILE, EPOCHS, PROFILES_PER_EPOCH, SEEDS, VALIDATION_PROFILES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_FILE)
    parser.add_argument("--baseline-dir", type=Path, default=BASELINE)
    parser.add_argument("--quick", action="store_true", help="Two epochs, one seed, separate output")
    args = parser.parse_args()
    DATA_FILE = args.data.resolve()
    reuse = not args.quick
    if args.quick:
        EPOCHS, PROFILES_PER_EPOCH, SEEDS, VALIDATION_PROFILES = 2, 16, [21], 2
    data = prepare_dataset()
    old = args.baseline_dir.resolve()
    config = dict(quick=args.quick, seeds=SEEDS, epochs=EPOCHS, split_seed=SPLIT_SEED,
                  points=POINTS_PER_PROFILE, profiles_per_epoch=PROFILES_PER_EPOCH,
                  learning_rate=LEARNING_RATE, train_ids=data["train_ids"],
                  validation_ids=data["val_ids"], c0_mean=data["c0_mean"], c0_std=data["c0_std"])
    if reuse:
        paths = [old / "config.json"] + [old / f"{TRANSFORM}_{k}_best.pt" for k in SEEDS]
        missing = [str(p) for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Missing {missing}. Set --baseline-dir.")
        previous = json.loads(paths[0].read_text())
        for key, value in config.items():
            same = (np.isclose(previous[key], value) if key.startswith("c0_")
                    else previous[key] == value)
            if not same:
                raise ValueError(f"Baseline mismatch in {key}. Check dataset.")
        if (previous["spatial"], previous["temporal"]) != ("S3", "T1"):
            raise ValueError("Expected S3/T1 rational checkpoints")
        if previous["alphas"].get(TRANSFORM) != ALPHA:
            raise ValueError("Incorrect baseline alpha")
        config["baseline_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    config.update(alpha=ALPHA, transform=TRANSFORM, weights=WEIGHTS, spatial="S3", temporal="T1", data=str(DATA_FILE),
                  baseline=str(old) if reuse else None, data_mtime=DATA_FILE.stat().st_mtime_ns,
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    encoded = json.dumps(config, sort_keys=True, indent=2)
    key = hashlib.sha256(encoded.encode()).hexdigest()[:12]
    out = OUTPUT_DIR / (("quick_" if args.quick else "full_") + key)
    out.mkdir(parents=True, exist_ok=True)
    (out/"config.json").write_text(encoded)
    print("Output:", out, flush=True)
    validation = create_validation_samples(data)
    sampler = make_sampler(data, "S3", "T1")
    jobs = [(name,seed) for name in WEIGHTS for seed in SEEDS]
    rows = []
    for i, (name,seed) in enumerate(jobs, 1):
        weight = WEIGHTS[name]
        tag = f"{name}_{seed}"
        prefix = f"[{i}/{len(jobs)}] lambda_neg={weight:g} seed={seed}"
        done = out / f"{tag}_done.json"
        existing = weight == 0 and reuse
        path = old / f"{TRANSFORM}_{seed}_best.pt" if existing else out / f"{tag}_best.pt"
        if done.exists() and path.is_file() and (out / f"{tag}_validation.csv").is_file():
            rows.append(json.loads(done.read_text()))
            print(prefix, "already complete", flush=True)
            continue
        if path.exists():
            print(prefix, "loading checkpoint", flush=True)
            ck = torch.load(path, map_location="cpu", weights_only=True)
            if (ck["seed"],ck["spatial"],ck["temporal"],ck["transform"]) != (seed,"S3","T1",TRANSFORM):
                raise ValueError(f"Wrong checkpoint metadata in {path}")
            if ck.get("alpha") != ALPHA or ck.get("lambda_neg", 0.0) != weight:
                raise ValueError(f"Wrong alpha or penalty in {path}")
            model = DeepONetHardIC(data["c0_mean"], data["c0_std"], TRANSFORM)
            model.load_state_dict(ck["model_state_dict"], strict=True)
            model.to(DEVICE).eval()
            info = ck["training_info"]
        else:
            if existing:
                raise FileNotFoundError(path)
            print(prefix, "training", flush=True)
            model, history, info = train_one_run(data, sampler, seed, validation, weight)
            save_csv(pd.DataFrame(history),out / f"{tag}_history.csv")
            tmp = path.with_suffix(".pt.tmp")
            torch.save(dict(model_state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                            experiment=name,transform=TRANSFORM,alpha=ALPHA,lambda_neg=weight,seed=seed,spatial="S3",temporal="T1",training_info=info),tmp)
            tmp.replace(path)
        print(prefix, "scoring validation profiles", flush=True)
        scores = score(model,data)
        if not np.isfinite(scores[METRICS].to_numpy()).all():
            raise ValueError(f"Invalid validation scores for {tag}")
        save_csv(scores, out / f"{tag}_validation.csv")
        row = dict(experiment=name,transform=TRANSFORM,alpha=ALPHA,lambda_neg=weight,seed=seed,checkpoint=str(path),reused_baseline=existing,
                   **info,**run_metrics(scores))
        temp = done.with_suffix(".json.tmp")
        temp.write_text(json.dumps(row,indent=2))
        temp.replace(done)
        rows.append(row)
        save_csv(pd.DataFrame(rows), out / "run_summary.csv")
        print(prefix, f"full L2 {row['full_l2']:.3%}, negative fraction {row['negative_fraction']:.4%}", flush=True)
        del model
    if not args.quick:
        summarize(rows,out)
    print("Quick check only." if args.quick else "Validation ranking by mean full-grid relative L2.")
    print("Saved to",out)


if __name__ == "__main__":
    main()
