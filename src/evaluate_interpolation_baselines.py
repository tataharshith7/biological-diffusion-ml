"""Compare training-only lookup methods against archived DeepONet profile metrics."""
import argparse
import json
from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[1]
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


def main():
    import h5py
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT/"data/pdebench/diff_sorp/1D_diff-sorp_NA_NA.h5")
    parser.add_argument("--quick", action="store_true", help="Use 16 validation queries, still index all training IDs")
    args = parser.parse_args()
    results = ROOT/"results"
    reference = results/"pdebench_projection_xpu/full_6eb097edf667"
    cfg = json.loads((results/"pdebench_nonnegativity_xpu/full_fab754d55ede/config.json").read_text())
    train = cfg["train_ids"]
    valid = json.loads((reference/"manifest.json").read_text())["ids"]
    ids = np.array([f"{i:04d}" for i in range(10000)])
    np.random.default_rng(42).shuffle(ids)
    subset = np.random.default_rng(2026).choice(ids[8000:9000], 64, replace=False).tolist()
    if (train != ids[:8000].tolist() or subset != cfg["validation_ids"] or
            valid != [p for p in ids[8000:9000] if p not in set(subset)]):
        raise ValueError("Archived splits differ from the audit protocol")
    if args.quick:
        valid = valid[:16]
    out = results/"interpolation_baselines"/(("quick_" if args.quick else "full_") +
              datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True)
    print("Output", out, flush=True)
    methods = ["mean", "nearest", "linear", "cubic_pchip"]
    times = dict.fromkeys(methods, 0.0)
    rows = []
    with h5py.File(args.data, "r") as f:
        x, t = (f[train[0]]["grid"][k][:].astype(float) for k in ("x","t"))
        if len(x)!=1024 or len(t)!=101 or t[0]!=0 or t[-1]!=500:
            raise ValueError("Unexpected grid")

        def field(pid):
            a = np.asarray(f[pid]["data"][:,:,0], dtype=np.float64)
            if a.shape != (len(t),len(x)) or not np.isfinite(a).all() or np.ptp(a[0])>1e-7:
                raise ValueError(f"Invalid trajectory {pid}")
            return a

        start = perf_counter()
        mean = np.zeros((len(t),len(x)))
        entries = []
        for i,pid in enumerate(train,1):
            a = field(pid)
            entries.append((a[0,0],pid))
            mean += a
            if i%1000 == 0:
                print("Indexed", i, "training profiles", flush=True)
        mean /= len(train)
        keys, names = zip(*sorted(entries))
        keys = np.asarray(keys)
        if np.any(np.diff(keys)<=0):
            raise ValueError("Duplicate training inputs. Inspect audit before interpolation.")
        setup = perf_counter()-start

        @lru_cache(maxsize=64)
        def lookup(i):
            return field(names[i])

        for n,pid in enumerate(valid,1):
            y = field(pid)
            c = y[0,0]
            if not keys[0] <= c <= keys[-1]:
                raise ValueError(f"{pid} would require extrapolation")
            j = int(np.clip(np.searchsorted(keys,c),1,len(keys)-1))
            left, right = keys[j-1], keys[j]
            first = min(max(j-2,0),len(keys)-4)
            # Four neighbors supply both endpoint slopes of the containing interval.
            block = np.stack([lookup(i) for i in range(first,first+4)])
            lo,hi = block[j-1-first],block[j-first]
            for method in methods:
                start = perf_counter()
                if method=="mean":
                    pred = mean.copy()
                elif method=="nearest":
                    pred = (lo if c-left <= right-c else hi).copy()
                elif method=="linear":
                    pred = lo + ((c-left)/(right-left))*(hi-lo)
                else:
                    pred = PchipInterpolator(keys[first:first+4],block,axis=0,extrapolate=False)(c)
                times[method] += perf_counter()-start
                if not np.isfinite(pred).all():
                    raise ValueError(f"Nonfinite {method} prediction for {pid}")
                for mode,arr in (("raw",pred),("projected",np.maximum(pred,0))):
                    scores = score_batch([pid],arr[None],y[None],x,t,mode)
                    rows.append(scores.assign(method=method,nearest_gap=min(c-left,right-c)))
            if n%100==0 or n==len(valid):
                print(f"Scored {n}/{len(valid)} profiles",flush=True)
    scores = pd.concat(rows,ignore_index=True)
    save_csv(scores,out/"baseline_profiles.csv")
    summary, paired = [], []
    def summarize(method,mode,part,seed):
        item = part[METRICS].mean().to_dict()
        item["min_prediction"] = part.min_prediction.min()
        item["mean_negative_magnitude"] = part.negative_sum.sum()/max(1,int(part.negative_count.sum()))
        summary.append(dict(method=method,mode=mode,seed=seed,**item,
                            median_l2=part.full_l2.median(),p95_l2=part.full_l2.quantile(.95),
                            worst_l2=part.full_l2.max()))
    for (method,mode),part in scores.groupby(["method","mode_name"]):
        summarize(method,mode,part,0)
    for label,weight in zip(["N0","N1","N2","N3"],[0,0.1,1,10]):
        for seed in [21,42,123,456,789]:
            data = pd.read_csv(reference/f"{label}_{seed}_profiles.csv",dtype={"profile":str})
            for mode in ("raw","projected"):
                part = data[data.mode_name==mode].set_index("profile").loc[valid]
                base = scores[scores.mode_name==mode]
                if not np.allclose(part.c0,base[base.method=="mean"].c0,atol=1e-8):
                    raise ValueError("Initial concentrations differ from archived run")
                summarize(f"DeepONet lambda={weight}",mode,part,seed)
                for method in methods:
                    delta = part.full_l2 - base[base.method==method].set_index("profile").loc[valid].full_l2
                    paired.append(dict(lambda_neg=weight,seed=seed,mode=mode,baseline=method,
                                       deep_minus_baseline_l2=delta.mean(),deep_wins=int((delta<0).sum()),
                                       ties=int((delta==0).sum()),profiles=len(valid)))
    runs = pd.DataFrame(summary)
    save_csv(runs,out/"run_summary.csv")
    save_csv(pd.DataFrame(paired),out/"paired_comparisons.csv")
    agg = runs.drop(columns="seed").groupby(["method","mode"]).mean().reset_index()
    agg = agg.sort_values(["mode","full_l2"])
    save_csv(agg,out/"aggregate_summary.csv")
    (out/"protocol.json").write_text(json.dumps(dict(quick=args.quick,profiles=valid,train_count=len(train),
        setup_seconds=setup,compute_ms_per_query={k:v*1000/len(valid) for k,v in times.items()},
        timing_scope="CPU array construction only, including PCHIP fit, excluding shared lookup, IO, scoring and projection. No neural timing.",
        aggregation="Neural rows average five seed statistics. Baseline seed 0 denotes deterministic predictions.",
        interpolation="Local shape-preserving cubic Hermite. Raw initial rows are not overwritten.",
        precision="Float64 baselines vs archived float32 DeepONet scores"),indent=2))
    print(agg[["method","mode","full_l2","first_three_l2","negative_fraction"]].to_string(index=False))
    print("Quick run only" if args.quick else "Full secondary validation complete",out)


if __name__ == "__main__":
    main()
