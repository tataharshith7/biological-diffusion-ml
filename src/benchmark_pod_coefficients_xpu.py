"""Residual POD coefficient benchmark. Run from src/ in the PDEBench project.
CPU FP64 QR/SVD, Gram verification and SciPy PCHIP. XPU training and scoring.
"""
import argparse, hashlib, json
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import h5py
from scipy.interpolate import PchipInterpolator
from torch import nn
ROOT = Path(__file__).resolve().parents[1]
import torch
DEVICE = torch.device("xpu")
DTYPE = torch.float32
CPU_FACTORS = True


def clock():
    torch.xpu.synchronize()
    return perf_counter()


def tensor(a):
    return torch.as_tensor(a, device=DEVICE, dtype=DTYPE)


def factor(a, kind):
    """Use double precision for the explicit CPU factorization path."""
    matrix = a.cpu().double() if CPU_FACTORS else a
    try:
        if kind == "qr":
            return torch.linalg.qr(matrix, mode="reduced")[0].to(device=DEVICE,dtype=DTYPE)
        _, s, vt = torch.linalg.svd(matrix, full_matrices=False)
        return s, vt.to(device=DEVICE,dtype=DTYPE)
    except (RuntimeError, NotImplementedError) as exc:
        if CPU_FACTORS:
            raise
        raise RuntimeError(f"XPU {kind} failed. For unsupported kernels, explicitly request --cpu-linalg.") from exc


def blocks(f, ids, residual, batch):
    for i in range(0,len(ids),batch):
        raw = np.stack([f[p]["data"][:,:,0] for p in ids[i:i+batch]])
        a = tensor(raw)
        if a.shape[1:] != (101,1024) or not torch.isfinite(a).all().item():
            raise ValueError(f"Invalid data at {ids[i]}")
        if (a[:,0]-a[:,0,:1]).abs().amax().item()>1e-7:
            raise ValueError("Expected spatially constant initial field")
        y = a.flatten(1)
        c = y[:,:1].clone()
        yield i, (y-c if residual else y), c


def project(a,b):
    """Limit FP32 dot product lengths on XPU and sum partial results in a tree."""
    if DTYPE == torch.float64:
        return a @ b
    parts = [a[:,i:i+2048] @ b[i:i+2048] for i in range(0,a.shape[1],2048)]
    while len(parts)>1:
        parts = [parts[i]+parts[i+1] for i in range(0,len(parts)-1,2)] + (parts[-1:] if len(parts)%2 else [])
    return parts[0]


def gram_error(modes):
    # Check the actual stored basis with FP64 accumulation on the host.
    gram = np.zeros((len(modes),len(modes)),dtype=np.float64)
    for slab in modes.split(4096,dim=1):
        z = slab.cpu().numpy().astype(np.float64)
        gram += z @ z.T
    return float(np.max(np.abs(gram-np.eye(len(modes)))))


def fit(f,ids,residual,ranks,batch,powers):
    width = min(len(ids)-1,ranks[-1]+24)
    # Use the same random sketch as the CPU study.
    omega = tensor(np.random.default_rng(42).standard_normal((len(ids),width)))
    total = omega.new_zeros(101*1024)
    sketch = omega.new_zeros((total.numel(),width))
    print("Building training sketch",flush=True)
    for i,y,_ in blocks(f,ids,residual,batch):
        total.add_(y.sum(0))
        sketch.addmm_(y.T,omega[i:i+len(y)])
    mean = total / len(ids)
    sketch.sub_(mean[:,None]*omega.sum(0))
    q = factor(sketch,"qr")
    del sketch, omega
    logs=[]
    for step in range(powers+1):
        print(f"Projection pass {step+1}/{powers+1}",flush=True)
        b = q.new_empty((len(ids),width))
        totals=[]
        for i,y,_ in blocks(f,ids,residual,batch):
            y = y-mean
            b[i:i+len(y)] = project(y,q)
            totals.append(y.square().sum(1))
        energy = torch.cat(totals).cpu().numpy().sum(dtype=np.float64)
        if not np.isfinite(energy) or energy<=0:
            raise ValueError("Invalid training variance")
        s,vt = factor(b,"svd")
        sv = s.cpu().numpy().astype(np.float64)
        fractions = np.cumsum(sv**2)/energy
        tol = 5e-5 if DTYPE==torch.float32 else 1e-9
        if not np.isfinite(fractions).all() or fractions[-1]>1+tol:
            raise ArithmeticError("Training energy inconsistency. Check device precision.")
        for r in ranks:
            logs.append(dict(power_steps=step,rank=r,training_energy=fractions[r-1],
                             relative_frobenius_error=np.sqrt(max(0,1-fractions[r-1]))))
        if step==powers:
            break
        del q
        u = factor(b,"qr")
        sketch = u.new_zeros((mean.numel(),width))
        for i,y,_ in blocks(f,ids,residual,batch):
            sketch.addmm_((y-mean).T,u[i:i+len(y)])
        q = factor(sketch,"qr")
        del sketch,u
    modes = vt[:ranks[-1]] @ q.T
    del q
    orth = gram_error(modes)
    initial = orth
    print(f"FP64 Gram error before correction: {orth:.3e}",flush=True)
    if not np.isfinite(orth):
        raise ArithmeticError("Nonfinite basis")
    if orth > tol and CPU_FACTORS:
        if orth > 1e-2:
            raise ArithmeticError(f"Excessive basis drift {orth}, check the factorization")
        # Unpivoted QR preserves the subspace of every leading rank.
        corrected, upper = torch.linalg.qr(modes.T.cpu().double(), mode="reduced")
        if upper.diagonal().abs().min().item() < 1e-8:
            raise ArithmeticError("Rank-deficient basis")
        modes = corrected.T.contiguous().to(device=DEVICE,dtype=DTYPE)
        del corrected,upper
        orth = gram_error(modes)
        print(f"FP64 Gram error after QR: {orth:.3e}",flush=True)
    if not np.isfinite(orth) or orth>tol:
        raise ArithmeticError(f"Basis orthogonality error {orth}. Use --cpu-linalg.")
    for row in logs:
        row.update(gram_before=initial,gram_after=orth)
    return mean,modes,sv[:len(modes)],fractions[:len(modes)],logs,orth


def save(obj, path):
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    temp.replace(path)


@torch.no_grad()
def encode(f, ids, mean, modes):
    pairs = [(c, project(y-mean, modes.T)) for _,y,c in blocks(f,ids,True,32)]
    return tuple(torch.cat(col) for col in zip(*pairs))


class Skip(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(64,64),nn.Tanh(),nn.Linear(64,64))

    def forward(self,x):
        return x + self.net(x)


class Fourier(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("freq", torch.tensor([1.,2.,4.,8.,16.,32.]))

    def forward(self,x):
        phase = x*self.freq
        return torch.cat((x,phase.sin(),phase.cos()),1)


def network(kind,r):
    if kind == "resnet":
        return nn.Sequential(nn.Linear(1,64), nn.Tanh(), Skip(), Skip(), Skip(), nn.Linear(64,r))
    layers = [Fourier()] if kind == "fourier" else []
    n = 13 if layers else 1
    for width in (64,128,128,64):
        layers.extend([nn.Linear(n,width),nn.Tanh()])
        n = width
    return nn.Sequential(*layers,nn.Linear(n,r))


def train(kind,r,seed,epochs,train_pair,tune_pair,out):
    path = out/f"{kind}_r{r}_s{seed}.pt"
    torch.manual_seed(seed)
    torch.xpu.manual_seed_all(seed)
    net = network(kind,r).to(DEVICE)
    if path.exists():
        ck = torch.load(path,map_location="cpu",weights_only=True)
        net.load_state_dict(ck["state"])
        return net.eval(),ck
    start = clock()
    x,a = train_pair
    v,b = tune_pair
    a,b = a[:,:r],b[:,:r]
    xm,xs = x.mean(),x.std().clamp_min(1e-8)
    am,scale = a.mean(0),a.std(0).clamp_min(1e-8)
    x,v = (x-xm)/xs,(v-xm)/xs
    z = (a-am)/scale
    opt = torch.optim.Adam(net.parameters(),lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    best = float("inf")
    history = []
    for epoch in range(1,epochs+1):
        net.train()
        for idx in torch.randperm(len(x),device="cpu").to(DEVICE).split(256):
            opt.zero_grad(set_to_none=True)
            loss = (net(x[idx])-z[idx]).square().mean()
            loss.backward()
            opt.step()
        schedule.step()
        net.eval()
        with torch.no_grad():
            score = (net(v)*scale+am-b).square().sum(1).mean().item()
        if not np.isfinite(score):
            raise ArithmeticError(f"Nonfinite tuning error for {path.name} at epoch {epoch}")
        history.append(score)
        if score < best:
            best,chosen = score,epoch
            state = {k:w.detach().cpu().clone() for k,w in net.state_dict().items()}
    net.load_state_dict(state)
    ck = dict(kind=kind,rank=r,seed=seed,state=state,epoch=chosen,tuning_sse=history,
              norm=[w.cpu() for w in (xm,xs,am,scale)],seconds=clock()-start,
              parameters=sum(w.numel() for w in net.parameters()))
    save(ck,path)
    return net.eval(),ck


def interpolate(x,a,query):
    # Pool identical float32 inputs to satisfy PCHIP's strictly increasing grid.
    u,inv,n = np.unique(x.cpu().numpy().ravel(),return_inverse=True,return_counts=True)
    values = np.zeros((len(u),a.shape[1]),dtype=np.float64)
    np.add.at(values,inv,a.cpu().numpy())
    q = query.cpu().numpy().ravel()
    if q.min()<u[0] or q.max()>u[-1]:
        raise ValueError("Validation outside training support. PCHIP extrapolation disabled.")
    return tensor(PchipInterpolator(u,values/n[:,None],axis=0,extrapolate=False)(q))


@torch.no_grad()
def evaluate(f,valid,mean,modes,ranks,estimates,out):
    frames = []
    for i,truth,c in blocks(f,valid,False,32):
        oracle = project(truth-c-mean,modes.T)
        target = truth.view(-1,101,1024)
        denom = truth.norm(dim=1).clamp_min(1e-12)
        early = target[:,1:4].norm(dim=2).clamp_min(1e-12)
        for r in ranks:
            ref = oracle[:,:r]
            for (rank,kind,seed),predicted in estimates.items():
                if rank != r:
                    continue
                coeff = ref if predicted is None else predicted[i:i+len(c)]
                gap = (coeff-ref).norm(dim=1)/ref.norm(dim=1).clamp_min(1e-12)
                raw = (coeff @ modes[:r]+mean)+c
                for mode,p in (("raw",raw),("projected",raw.clamp_min(0))):
                    err = p-truth
                    e = err.view(-1,101,1024)
                    stats = torch.stack([err.norm(dim=1)/denom,
                        (e[:,1:4].norm(dim=2)/early).mean(1),
                        (p<0).float().mean(1),e[:,0].abs().amax(1),gap,p.amin(1)],1)
                    frame = pd.DataFrame(stats.cpu().numpy(),columns=[
                        "full_l2","first_three_l2","negative_fraction","ic_max_abs",
                        "coefficient_l2_before_clipping","minimum"])
                    frame["profile"] = valid[i:i+len(c)]
                    frames.append(frame.assign(rank=r,method=kind,seed=seed,mode=mode))
        print(f"Scored {i+len(c)}/{len(valid)}",flush=True)
    df = pd.concat(frames,ignore_index=True)
    if not np.isfinite(df.select_dtypes(include="number")).all().all():
        raise ArithmeticError("Nonfinite validation metrics")
    df.to_csv(out/"profiles.csv",index=False)
    keys = ["rank","method","mode"]
    runs = df.groupby(keys+["seed"],as_index=False).agg(
        full_l2=("full_l2","mean"),first_three_l2=("first_three_l2","mean"),
        negative_fraction=("negative_fraction","mean"),worst_l2=("full_l2","max"),
        ic_max_abs=("ic_max_abs","max"),minimum=("minimum","min"),
        coefficient_l2=("coefficient_l2_before_clipping","mean"))
    runs.to_csv(out/"runs.csv",index=False)
    summary = runs.groupby(keys,as_index=False).agg(
        count=("seed","size"),full_l2_mean=("full_l2","mean"),full_l2_std=("full_l2","std"),
        first_three_l2_mean=("first_three_l2","mean"),negative_fraction=("negative_fraction","mean"),
        worst_l2=("worst_l2","max"),ic_max_abs=("ic_max_abs","max"),
        coefficient_l2=("coefficient_l2","mean")).sort_values(["mode","full_l2_mean"])
    summary.to_csv(out/"summary.csv",index=False)
    print(summary.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick",action="store_true")
    parser.add_argument("--epochs",type=int)
    args = parser.parse_args()
    if not torch.xpu.is_available():
        raise RuntimeError("Intel XPU required. Check the active PyTorch installation.")
    device = torch.xpu.get_device_name(0)
    print("XPU:",device,"| CPU FP64 QR/SVD and PCHIP",flush=True)
    data = ROOT/"data/pdebench/diff_sorp/1D_diff-sorp_NA_NA.h5"
    ids = np.array([f"{i:04d}" for i in range(10000)])
    np.random.default_rng(42).shuffle(ids)
    tr = ids[:8000].tolist()
    tune = np.random.default_rng(2026).choice(ids[8000:9000],64,replace=False).tolist()
    excluded = set(tune)
    valid = [p for p in ids[8000:9000].tolist() if p not in excluded]
    ranks,seeds = [32,64,128,256],[21,42,123,456,789]
    epochs = args.epochs if args.epochs is not None else (3 if args.quick else 500)
    if epochs<1:
        parser.error("epochs must be positive")
    with h5py.File(data,"r") as f:
        if sorted(k for k in f if k.isdigit()) != sorted(ids.tolist()):
            raise ValueError("Unexpected dataset IDs")
        if args.quick:
            # Include training extremes so small-sample PCHIP needs no extrapolation.
            vals = [float(f[k]["data"][0,0,0]) for k in tr]
            tr = list(dict.fromkeys([tr[np.argmin(vals)],tr[np.argmax(vals)]]+tr))[:128]
            tune,valid,ranks,seeds = tune[:8],valid[:16],[4,8],[21]
        config = dict(train=tr,tune=tune,secondary=valid,ranks=ranks,seeds=seeds,epochs=epochs,
            torch=str(torch.__version__),device=device,bytes=data.stat().st_size,
            mtime_ns=data.stat().st_mtime_ns,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            residual=True,sketch_seed=42,power=1,oversampling=24)
        digest = hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:12]
        out = ROOT/"results/pod_coefficients_xpu"/(("quick_" if args.quick else "full_")+digest)
        out.mkdir(exist_ok=True,parents=True)
        (out/"config.json").write_text(json.dumps(config,indent=2))
        print("Output",out,flush=True)
        path = out/"basis.pt"
        if path.exists():
            basis = torch.load(path,map_location="cpu",weights_only=True)
            mean,modes = basis["mean"].to(DEVICE),basis["modes"].to(DEVICE)
            if not gram_error(modes)<=5e-5:
                raise ArithmeticError("Invalid cached basis")
        else:
            start = clock()
            mean,modes,s,energy,logs,orth = fit(f,tr,True,ranks,32,1)
            pd.DataFrame(logs).to_csv(out/"energy.csv",index=False)
            save(dict(mean=mean.cpu(),modes=modes.cpu(),singular_values=torch.from_numpy(s),
                      gram_error=orth,seconds=clock()-start),path)
        cache = out/"encoding.pt"
        if cache.exists():
            pairs = torch.load(cache,map_location="cpu",weights_only=True)
            training,tuning = [tuple(w.to(DEVICE) for w in pair) for pair in pairs]
        else:
            training,tuning = [encode(f,k,mean,modes) for k in (tr,tune)]
            save([[w.cpu() for w in pair] for pair in (training,tuning)],cache)
        query = tensor(np.array([f[k]["data"][0,0,0] for k in valid])[:,None])
        estimates,records = {},[]
        for r in ranks:
            estimates[r,"oracle",-1] = None
            estimates[r,"pchip",-1] = interpolate(training[0],training[1][:,:r],query)
            for kind in ("mlp","resnet","fourier"):
                for seed in seeds:
                    print(f"Rank {r} | {kind} | seed {seed}",flush=True)
                    net,ck = train(kind,r,seed,epochs,training,tuning,out)
                    records.append({k:ck[k] for k in ("kind","rank","seed","parameters","seconds","epoch")})
                    with torch.no_grad():
                        xm,xs,am,scale = [w.to(DEVICE) for w in ck["norm"]]
                        estimates[r,kind,seed] = net((query-xm)/xs)*scale+am
        pd.DataFrame(records).to_csv(out/"fits.csv",index=False)
        evaluate(f,valid,mean,modes,ranks,estimates,out)
        print("Saved to",out)


if __name__ == "__main__":
    main()
