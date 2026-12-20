"""Training-only POD rank study. Validation uses true fields for oracle projection."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RANKS = [1, 2, 4, 8, 16, 32, 64, 128, 256]


import torch
DEVICE = torch.device("xpu")
DTYPE = torch.float32
CPU_FACTORS = False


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


def scores(f,ids,residual,batch,mean,modes,ranks,x,t,variant,split):
    columns = ["c0","full_l2","time_l2","first_three_l2","early_l2","middle_l2","late_l2",
               "left_rmse","right_rmse","early_left_rmse","max_abs_error","initial_max_error","negative_fraction"]
    i1,i2 = np.searchsorted(t,[100,300],side="right")
    l = np.searchsorted(x,.1,side="right")
    h = np.searchsorted(x,.9)
    if not (1<i1<i2<len(t) and 0<l<h<len(x)):
        raise ValueError("Empty scoring region")
    def rmse(a):
        return a.square().mean((1,2)).sqrt()
    frames=[]
    for i,y,c in blocks(f,ids,residual,batch):
        target = (y+c if residual else y).reshape(len(y),len(t),len(x))
        centered = y-mean
        coefficients = project(centered,modes.T)
        error = -centered
        den = target.square().sum(2).sqrt().clamp_min(1e-12)
        norm = target.square().sum((1,2)).sqrt().clamp_min(1e-12)
        k=0
        records=[]
        for r in ranks:
            error.addmm_(coefficients[:,k:r],modes[k:r])
            k=r
            e = error.reshape_as(target)
            full = e.square().sum((1,2)).sqrt()/norm
            rel = e.square().sum(2).sqrt()/den
            records.append(torch.stack([c[:,0],full,rel.mean(1),rel[:,1:4].mean(1),
                rel[:,1:i1].mean(1),rel[:,i1:i2].mean(1),rel[:,i2:].mean(1),
                rmse(e[:,:,:l]),rmse(e[:,:,h:]),rmse(e[:,1:i1,:l]),
                e.abs().amax((1,2)),e[:,0].abs().amax(1),((target+e)<0).to(DTYPE).mean((1,2))],dim=1))
        arr = torch.stack(records).cpu().numpy()
        tol = 2e-6 if DTYPE==torch.float32 else 1e-10
        if not np.isfinite(arr).all() or np.any(np.diff(arr[:,:,1],axis=0)>tol):
            raise ArithmeticError("Invalid nested projection errors")
        for rank,values in zip(ranks,arr):
            frames.append(pd.DataFrame(values,columns=columns).assign(
                variant=variant,split=split,rank=rank,profile=ids[i:i+len(y)]))
    return pd.concat(frames,ignore_index=True)


def mode_plot(modes,x,t,variant,out):
    fig,axes=plt.subplots(5,2,figsize=(11,13),layout="constrained",sharex=True,sharey=True)
    for i,ax in enumerate(axes.flat):
        z=modes[i].reshape(len(t),len(x))
        bound=np.abs(z).max()
        im=ax.imshow(z,origin="lower",aspect="auto",extent=[x.min(),x.max(),t.min(),t.max()],
                     cmap="RdBu_r",vmin=-bound,vmax=bound)
        ax.set_title(f"Mode {i+1}")
        fig.colorbar(im,ax=ax,format="%.1e")
    fig.supxlabel("Position")
    fig.supylabel("Time")
    fig.suptitle(variant.capitalize()+" POD | individual mode scales")
    fig.savefig(out/f"{variant}_modes.png",dpi=160)
    plt.close(fig)


@torch.inference_mode()
def main():
    global CPU_FACTORS, DTYPE
    import h5py
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"data/pdebench/diff_sorp/1D_diff-sorp_NA_NA.h5")
    parser.add_argument("--quick",action="store_true")
    parser.add_argument("--power",type=int,default=1,choices=range(1,5))
    parser.add_argument("--batch",type=int,default=32)
    parser.add_argument("--cpu-linalg",action="store_true",help="Explicit CPU QR and small SVD only")
    parser.add_argument("--fp64",action="store_true",help="Requires XPU double precision")
    args=parser.parse_args()
    if not hasattr(torch,"xpu") or not torch.xpu.is_available():
        parser.error("Intel XPU is required")
    CPU_FACTORS=args.cpu_linalg
    DTYPE=torch.float64 if args.fp64 else torch.float32
    device_name=torch.xpu.get_device_name(0)
    print("Intel XPU:",device_name,DTYPE,"Gram check: CPU FP64", "QR/SVD:", "CPU" if CPU_FACTORS else "XPU",flush=True)
    probe=tensor(np.random.default_rng(3).normal(size=(64,16)))
    q=factor(probe,"qr")
    sig,vt=factor(probe,"svd")
    if not torch.isfinite(q @ vt).all().item() or not torch.isfinite(sig).all().item():
        raise ArithmeticError("Nonfinite factorization")
    del q,sig,vt,probe
    if args.batch<1:
        parser.error("Batch size must be positive")
    ranks=RANKS[:5] if args.quick else RANKS
    ids=np.array([f"{i:04d}" for i in range(10000)])
    np.random.default_rng(42).shuffle(ids)
    train=ids[:8000].tolist()
    tuning=np.random.default_rng(2026).choice(ids[8000:9000],64,replace=False).tolist()
    secondary=[p for p in ids[8000:9000].tolist() if p not in set(tuning)]
    if args.quick:
        train,tuning,secondary=train[:128],tuning[:8],secondary[:16]
    out=ROOT/"results/pod_rank_xpu"/(("quick_" if args.quick else "full_")+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True)
    print("Output",out,flush=True)
    config=dict(gram_check="CPU float64",projection_chunk=2048,device=device_name,torch=str(torch.__version__),precision=str(DTYPE),cpu_linalg=CPU_FACTORS,quick=args.quick,train_ids=train,tuning_ids=tuning,secondary_ids=secondary,
                ranks=ranks,power_steps=args.power,batch=args.batch,sketch_seed=42,oversampling=24,
                numpy=np.__version__,dataset=args.data.name,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                metric="Raw oracle reconstruction using true evaluation coefficients. All relative errors are fractions.")
    (out/"config.json").write_text(json.dumps(config,indent=2))
    summaries=[]
    spectra=[]
    timings=[]
    with h5py.File(args.data,"r") as f:
        if sorted(k for k in f if k.isdigit())!=sorted(ids.tolist()):
            raise ValueError("Unexpected profile IDs")
        x,t=[f[train[0]]["grid"][k][:] for k in ("x","t")]
        if x.shape!=(1024,) or t.shape!=(101,) or t[0]!=0 or t[-1]!=500:
            raise ValueError("Unexpected PDEBench grid")
        for variant in ("standard","residual"):
            residual=variant=="residual"
            torch.xpu.reset_peak_memory_stats()
            print(variant,flush=True)
            start=clock()
            mean,modes,s,energy,logs,orth=fit(f,train,residual,ranks,args.batch,args.power)
            fit_seconds=clock()-start
            pd.DataFrame(logs).to_csv(out/f"{variant}_convergence.csv",index=False)
            spectra.append(pd.DataFrame(dict(variant=variant,rank=np.arange(1,len(s)+1),
                                              singular_value=s,training_energy=energy)))
            mode_plot(modes.cpu().numpy(),x,t,variant,out)
            start=clock()
            for label,subset in [("tuning",tuning),("secondary",secondary)]:
                df=scores(f,subset,residual,args.batch,mean,modes,ranks,x,t,variant,label)
                df.to_csv(out/f"{variant}_{label}_profiles.csv",index=False)
                for r,g in df.groupby("rank"):
                    row=g.drop(columns=["rank","profile","c0"]).mean(numeric_only=True).to_dict()
                    row.update(variant=variant,split=label,rank=r,training_energy=energy[r-1],
                               p95_l2=g.full_l2.quantile(.95),worst_l2=g.full_l2.max(),
                               worst_absolute=g.max_abs_error.max(),worst_initial=g.initial_max_error.max(),
                               basis_and_mean_mib=(r+1)*mean.numel()*mean.element_size()/2**20)
                    summaries.append(row)
                    print(f"{label} rank {r:3d} | mean L2 {row['full_l2']:.6%} | worst {row['worst_l2']:.6%}",flush=True)
            timings.append(dict(variant=variant,fit_seconds=fit_seconds,evaluation_and_csv_seconds=clock()-start,
                                peak_xpu_mib=torch.xpu.max_memory_allocated()/2**20,max_orthogonality_error=orth))
            del modes
    summary=pd.DataFrame(summaries)
    spectrum=pd.concat(spectra)
    summary.to_csv(out/"rank_summary.csv",index=False)
    spectrum.to_csv(out/"spectrum.csv",index=False)
    pd.DataFrame(timings).to_csv(out/"timing.csv",index=False)
    fig,axes=plt.subplots(2,2,figsize=(11,8),layout="constrained")
    for variant,color in [("standard","#2463a6"),("residual","#bd4b20")]:
        a=spectrum[spectrum.variant==variant]
        axes[0,0].semilogy(a["rank"],a.singular_value,label=variant,color=color)
        axes[0,1].semilogy(a["rank"],np.maximum(1-a.training_energy,1e-16),color=color)
        for label,style in [("tuning","--"),("secondary","-")]:
            b=summary[(summary.variant==variant)&(summary.split==label)]
            for ax,key in zip(axes[1],["full_l2","first_three_l2"]):
                ax.loglog(b["rank"],100*b[key],style,marker="o",color=color,label=f"{variant} {label}")
    for ax,title in zip(axes.flat,["Singular value","Uncaptured training energy fraction","Full relative L2 (%)","First three positive times L2 (%)"]):
        ax.set(xlabel="Rank",title=title)
        ax.grid(alpha=.25)
    axes[0,0].legend()
    axes[1,0].legend(fontsize=8)
    fig.suptitle("POD reconstruction with known coefficients")
    fig.savefig(out/"rank_analysis.png",dpi=180)
    plt.close(fig)
    print("Saved to",out)


if __name__=="__main__":
    main()
