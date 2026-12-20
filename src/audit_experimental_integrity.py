"""Read-only audit of PDEBench inputs and saved experiment records. Outputs go to a new directory."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = "data/pdebench/diff_sorp/1D_diff-sorp_NA_NA.h5"
RUNS = {
    "spatiotemporal_sampling": "20261219_181358",
    "hard_ic_transform": "b5604deef4dc",
    "rational_alpha": "ac10e887f5ab",
    "rational_alpha_fine": "cb7adf5f98bd",
    "nonnegativity": "fab754d55ede",
    "rational_holdout": "08b62da803be",
    "projection": "6eb097edf667",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def split():
    ids = np.array([f"{i:04d}" for i in range(10000)])
    np.random.default_rng(42).shuffle(ids)
    val = ids[8000:9000].tolist()
    tune = np.random.default_rng(2026).choice(val, 64, replace=False).tolist()
    return dict(train=ids[:8000].tolist(), tuning=tune,
                secondary=[p for p in val if p not in set(tune)], test=ids[9000:].tolist()), val


def scan(path, groups, out, check):
    import h5py
    rows = []
    with h5py.File(path, "r") as f:
        expected = {p for ids in groups.values() for p in ids}
        actual = {p for p in f if p.isdigit()}
        check("HDF5 ID universe", actual == expected, f"{len(actual)} numeric profiles")
        if actual != expected:
            raise ValueError("Expected exactly 0000 through 9999")
        x, t = [f["0000/grid/" + k][:] for k in ("x", "t")]
        check("Grid", x.shape == (1024,) and t.shape == (101,) and
              np.all(np.diff(x) > 0) and np.all(np.diff(t) > 0) and t[0] == 0 and t[-1] == 500,
              f"{x.size} spatial, {t.size} temporal points")
        for group, ids in groups.items():
            for p in ids:
                g = f[p]
                y = g["data"][...]
                if y.shape != (101, 1024, 1) or not np.isfinite(y).all():
                    raise ValueError(f"Invalid shape or nonfinite data at {p}")
                if not all(np.array_equal(g["grid"][k][:], ref) for k, ref in (("x", x), ("t", t))):
                    raise ValueError(f"Grid mismatch at {p}")
                # Compare arrays by numerical content, independent of HDF5 metadata.
                key = hashlib.sha256(np.ascontiguousarray(y, dtype="<f8").tobytes()).hexdigest()
                rows.append(dict(profile=p, split=group, c0=float(y[0, 0, 0]),
                                 initial_span=float(np.ptp(y[0])), minimum=float(y.min()),
                                 maximum=float(y.max()), negative_count=int((y < 0).sum()),
                                 trajectory_sha256=key))
                if len(rows) % 500 == 0:
                    print(f"Scanned {len(rows)}/10000", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "profiles.csv", index=False)
    check("Constant initial conditions", df.initial_span.max() <= 1e-7,
          f"maximum spatial span {df.initial_span.max():.9g}")
    check("Nonnegative targets", df.negative_count.sum() == 0,
          f"{df.negative_count.sum()} negative points", "WARN")
    train = df[df.split == "train"].c0.to_numpy(dtype=np.float32)
    for key in ("trajectory_sha256", "c0"):
        repeated = df[df.duplicated(key, keep=False)].copy()
        repeated["cross_split"] = repeated.groupby(key).split.transform("nunique") > 1
        repeated.sort_values(key).to_csv(out / f"duplicates_{key}.csv", index=False)
        mixed = repeated[repeated.cross_split][key].nunique()
        check(f"Repeated {key}", not len(repeated),
              f"{len(repeated)} profiles in repeated groups, {mixed} groups span splits",
              "FAIL" if mixed and key == "trajectory_sha256" else "WARN")
    df.groupby("split").c0.describe(percentiles=[.01, .25, .5, .75, .99]).to_csv(out / "concentrations.csv")
    # Input proximity is a diagnostic, not proof of trajectory duplication.
    ref = df[df.split == "train"].sort_values("c0")
    values = ref.c0.to_numpy()
    query = df[df.split != "train"][["profile", "split", "c0"]].copy()
    q = query.c0.to_numpy()
    pos = np.searchsorted(values, q)
    left, right = np.maximum(0, pos-1), np.minimum(len(values)-1, pos)
    ix = np.where(abs(q-values[left]) <= abs(q-values[right]), left, right)
    query["nearest_train_id"] = ref.profile.to_numpy()[ix]
    query["absolute_gap"] = abs(q-values[ix])
    query["outside_training_range"] = (q < values[0]) | (q > values[-1])
    query.to_csv(out / "nearest_training_inputs.csv", index=False)
    for name, part in query.groupby("split"):
        check(f"{name} input coverage", True,
              f"median nearest C0 gap {part.absolute_gap.median():.4g}, {part.outside_training_range.sum()} outside training range", "INFO")
    return float(train.mean()), float(train.std())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--metadata-only", action="store_true", help="Skip HDF5 and binary checkpoint checks")
    args = parser.parse_args()
    root = args.root.resolve()
    results = root / "results"
    out = results / "integrity_audit" / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("Audit directory", out, flush=True)
    checks, hashes, differences, configs, manifests = [], [], [], {}, {}
    groups, val = split()
    paths = {n: results / f"pdebench_{n}_xpu" / ("full_" + run) for n, run in RUNS.items()}

    def check(name, ok, detail, severity="FAIL"):
        status = ("INFO" if severity == "INFO" else "PASS") if ok else severity
        checks.append(dict(status=status, check=name, detail=str(detail)))

    def read(path):
        try:
            hashes.append(dict(file=str(path.relative_to(root)), sha256=digest(path)))
            return json.loads(path.read_text())
        except (OSError, ValueError) as error:
            check(path.name, False, error)
            return {}

    def compare(label, source, expected):
        actual = [str(p).zfill(4) for p in source]
        a, e = set(actual), set(expected)
        check(label, a == e and len(actual) == len(expected),
              f"{len(actual)} IDs, {len(actual)-len(a)} repeats, {len(e-a)} missing, {len(a-e)} unexpected")
        for p in sorted(a ^ e):
            differences.append((label, p, "unexpected" if p in a else "missing"))
        return actual

    for name, folder in paths.items():
        if name in ("projection", "rational_holdout"):
            m = read(folder / "manifest.json")
            manifests[name] = m
            compare(name, m.get("ids", []), groups["secondary"])
        else:
            c = read(folder / "config.json")
            configs[name] = c
            compare(name + " training", c.get("train_ids", []), groups["train"])
            compare(name + " tuning", c.get("validation_ids", []), groups["tuning"])
            check(name + " protocol", c.get("split_seed") == 42 and not c.get("quick")
                  and c.get("seeds") == [21, 42, 123, 456, 789], "split seed 42 and five expected training seeds")
    for stage in ("temporal_sampling", "sampling_intensity_sweep"):
        d = read(results / f"pdebench_{stage}_xpu" / "profile_split.json")
        for key, expected in (("train", groups["train"]), ("test", groups["test"]),
                              ("validation", val if stage == "temporal_sampling" else groups["tuning"])):
            compare(stage + " " + key, d.get(key, []), expected)
        if stage == "temporal_sampling" and d:
            early = {str(p).zfill(4) for p in d["validation"][:64]}
            current = set(manifests["projection"].get("ids", []))
            overlap = sorted(early & current)
            (out / "earlier_validation_overlap.json").write_text(json.dumps(overlap, indent=2))
            check("Earlier temporal validation reuse", not overlap,
                  f"{len(overlap)} of the first 64 temporal validation IDs occur in projection evaluation. This is validation reuse, not evidence of training contamination.", "WARN")
    (out / "expected_splits.json").write_text(json.dumps(groups, indent=2))
    pd.DataFrame(differences, columns=["record", "profile", "issue"]).to_csv(out / "split_differences.csv", index=False)
    if args.metadata_only:
        check("Partial audit", False, "HDF5, normalization and checkpoint bytes skipped", "SKIP")
    else:
        path = args.data or root / DATA
        try:
            before = path.stat().st_mtime_ns
            norm = scan(path, groups, out, check)
            hashes.append(dict(file=path.name, sha256=digest(path)))
            check("Dataset stable during scan", before == path.stat().st_mtime_ns, "modification time comparison")
            for name, c in {**configs, **manifests}.items():
                saved = c.get("normalization", [c.get("c0_mean"), c.get("c0_std")])
                ok = len(saved) == 2 and None not in saved and np.allclose(norm, saved, rtol=1e-6, atol=1e-8)
                check(name + " normalization", ok, f"training mean and std {norm}, saved {saved}")
        except (OSError, ValueError, ImportError, KeyError) as error:
            check("Dataset scan", False, error)
        cache = {}
        for stage, m in manifests.items():
            entries = m.get("checkpoints", {})
            check(stage + " checkpoint inventory", len(entries) == 20, f"{len(entries)} recorded")
            for key, expected in entries.items():
                parts = Path(key).parts
                if len(parts) < 3 or ".." in parts or not key.endswith(".pt"):
                    check(stage, False, "Unexpected checkpoint path")
                    continue
                p = results.joinpath(*parts[-3:])
                if p not in cache:
                    cache[p] = digest(p) if p.is_file() else "missing"
                    hashes.append(dict(file=str(p.relative_to(root)), sha256=cache[p]))
                check(stage + " " + p.name, cache[p] == expected, "SHA-256 comparison with saved manifest")
    pd.DataFrame(hashes).to_csv(out / "checksums.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "checks.csv", index=False)
    report = ["# PDEBench experimental integrity audit", "",
              "Scope covers the named sampling, gate, penalty and evaluation runs. This audit cannot establish whether prior results influenced research decisions. The test set was inspected in earlier experiments.", "",
              "Exact duplicates use full trajectory hashes. Small initial concentration gaps alone do not imply leakage. Training statistics are compared with saved values, not model internals.", ""]
    for row in checks:
        report.append("- **{status}** {check} — {detail}".format(**row))
        if row["status"] != "PASS":
            print(*row.values())
    (out / "experimental_integrity_report.md").write_text("\n".join(report)+"\n")
    print("Report saved in", out)
    if any(row["status"] == "FAIL" for row in checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
