"""SIREN training and shared PDEBench evaluation routines for scripts 8–11.
Run inside the repository's src/ directory or invoke by path. Only XPU training.
This study uses the original validation split. No final-test trajectory is read.
"""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import benchmark_pod_scarcity_xpu as study

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [21,42,123,456,789]
SIZES = [32,64,128,256,512,1024,2048,4096]
POD = {"POD-MLP":("mlp",32),"POD-Fourier":("fourier",32),"POD-ResNet":("resnet",128)}
METHODS = ["Linear","PCHIP","POD-PCHIP",*POD,"DeepONet","SIREN"]
DEFAULT = (4,128,30,1e-4)
# Prespecified fractional search. Columns are depth, width, omega and Adam LR.
SEARCH = [DEFAULT,(3,64,10,1e-4),(3,128,20,5e-4),(3,256,30,1e-4),
          (4,64,20,5e-4),(4,256,10,5e-4),(5,64,30,1e-4),
          (5,128,10,5e-4),(5,256,20,1e-4)]
MODES = ("raw","projected")


def setup():
    global torch,nn,pod,deep,h5py
    import torch
    from torch import nn
    import h5py
    import benchmark_pod_coefficients_xpu as pod
    import run_pdebench_nonnegativity_xpu as deep
    if not torch.xpu.is_available():
        raise RuntimeError("This experiment needs Intel XPU. Check PyTorch and the active venv.")
    print("XPU:",torch.xpu.get_device_name(0),flush=True)


def write_json(path,obj):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    temp.replace(path)


def protocol(f,quick):
    if sorted(k for k in f if k.isdigit()) != [f"{i:04d}" for i in range(10000)]:
        raise ValueError("Expected the 10000-profile PDEBench diffusion-sorption file")
    pool,tune,ev = study.split()
    if len(set(pool+tune+ev))!=9000:
        raise ValueError("Invalid profile split")
    c0 = {k:float(f[k]["data"][0,0,0]) for k in pool+tune+ev}
    if not np.isfinite(list(c0.values())).all():
        raise ValueError("Nonfinite input")
    if quick:
        pool = study.nested(pool,c0,21)[:128]
        tune,ev = tune[:8],ev[:12]
    ev = sorted(ev,key=c0.get)
    if min(map(c0.get,pool))>c0[ev[0]] or max(map(c0.get,pool))<c0[ev[-1]]:
        raise ValueError("Extrapolation would be needed")
    info = deep.DATA_FILE.stat()
    cfg = dict(quick=quick,train=pool,tune=tune,score=ev,seeds=SEEDS[:1] if quick else SEEDS,
               sizes=[32,64] if quick else SIZES,device=torch.xpu.get_device_name(0),
               torch=str(torch.__version__),bytes=info.st_size,mtime_ns=info.st_mtime_ns,
               hashes={Path(p).name:hashlib.sha256(Path(p).read_bytes()).hexdigest()
                       for p in (__file__,study.__file__,pod.__file__,deep.__file__)})
    tag = hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:12]
    root = ROOT/"results/final_pdebench_xpu"/(("quick_" if quick else "full_")+tag)
    root.mkdir(exist_ok=True,parents=True)
    write_json(root/"protocol.json",cfg)
    print(root,flush=True)
    return root,cfg,c0


def metadata(f,ids,tune,c0):
    x,t = [np.asarray(f[ids[0]]["grid"][k][:],dtype=np.float64).ravel() for k in ("x","t")]
    if len(x)!=1024 or len(t)!=101 or t[0]!=0 or t[-1]!=500:
        raise ValueError("Unexpected grid")
    a = np.array([c0[k] for k in ids],dtype=np.float32)
    if a.std()<=0:
        raise ValueError("Constant training inputs")
    return dict(x_grid=x,t_grid=t,n_time=101,n_space=1024,train_ids=ids,val_ids=tune,
                c0_mean=float(a.mean()),c0_std=float(a.std()))


def siren(mu, sd, cfg):
    depth,width,omega,_ = cfg
    # Sine activations and frequency-scaled initialization following Sitzmann et al.
    class Sine(nn.Module):
        def forward(self, z):
            return torch.sin(omega*z)

    class Field(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mu", torch.tensor(float(mu),dtype=torch.float32))
            self.register_buffer("sd", torch.tensor(float(sd),dtype=torch.float32))
            layers = []
            for i,(n,m) in enumerate([(3,width)]+[(width,width)]*(depth-1)+[(width,1)]):
                layer = nn.Linear(n,m)
                lim = 1/n if i == 0 else np.sqrt(6/n)/omega
                nn.init.uniform_(layer.weight,-lim,lim)
                nn.init.zeros_(layer.bias)
                layers.append(layer)
                if m>1:
                    layers.append(Sine())
            self.net = nn.Sequential(*layers)

        def forward(self,c,x,t):
            z = torch.cat(((c-self.mu)/self.sd,x,2*t-1),dim=1)
            return c + t/(t+deep.ALPHA)*self.net(z)
    return Field()


def fit_field(kind,seed,f,data,validation,out,quick,cfg,epochs):
    """Sample without replacement in repeated cycles, with fixed updates per epoch."""
    deep.set_seed(seed)
    mu,sd = data["c0_mean"],data["c0_std"]
    model = (siren(mu,sd,cfg) if kind=="SIREN" else
             deep.DeepONetHardIC(mu,sd,deep.TRANSFORM)).to(pod.DEVICE)
    out.mkdir(parents=True,exist_ok=True)
    path = out/f"{kind}_{seed}.pt"
    if not path.exists():
        opt = torch.optim.Adam(model.parameters(),lr=cfg[3] if kind=="SIREN" else 1e-3)
        sampler = deep.make_sampler(data,"S3","T1")
        prng,rng = np.random.default_rng(seed+2000),np.random.default_rng(seed+1000)
        best,history = float("inf"),[]
        start = pod.clock()
        pool = data["train_ids"]
        count = 16 if quick else 512
        for epoch in range(1,epochs+1):
            model.train()
            ids = np.concatenate([prng.choice(pool,min(len(pool),count-i),replace=False)
                                  for i in range(0,count,len(pool))])
            for j in range(0,count,8):
                c,x,t,y = deep.load_profile_batch(f,ids[j:j+8],rng,1024,101,
                                                 data["t_grid"],data["x_grid"],sampler)
                opt.zero_grad(set_to_none=True)
                pred = model(c,x,t)
                loss = (pred-y).square().mean()+torch.relu(-pred).square().mean()
                loss.backward()
                opt.step()
            val = deep.validation_loss(model,validation)
            if not np.isfinite(val):
                raise FloatingPointError(f"{kind} seed {seed} epoch {epoch}")
            history.append(val)
            if val<best:
                best,chosen = val,epoch
                state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            if epoch%20==0:
                print(f"  epoch {epoch} best tuning MSE {best:.6g}",flush=True)
        pod.save(dict(state=state,seed=seed,epoch=chosen,validation_mse=history,
                      seconds=pod.clock()-start,config=list(cfg),kind=kind,
                      parameters=sum(p.numel() for p in model.parameters())),path)
    ck = torch.load(path,map_location="cpu",weights_only=True)
    if ck["config"]!=list(cfg) or len(ck["validation_mse"])!=epochs or ck["kind"]!=kind:
        raise ValueError(f"Checkpoint configuration mismatch in {path}")
    model.load_state_dict(ck["state"])
    return model.eval(),ck


def select(f,data,validation,out,quick):
    """Only the 64 tuning IDs influence selection. Search seeds differ from final seeds."""
    path = out/"selected.json"
    if path.exists():
        return tuple(json.loads(path.read_text())["config"])
    rows = []
    candidates = list(range(2 if quick else len(SEARCH)))
    rounds = [(1,[1001],1)] if quick else [(10,[1001],3),(40,[1002,1003],1)]
    for stage,(epochs,seeds,keep) in enumerate(rounds,1):
        order = []
        for idx in candidates:
            scores = []
            for seed in seeds:
                print("SIREN search",stage,SEARCH[idx],seed,flush=True)
                folder = out/f"search/stage{stage}_candidate{idx}"
                try:
                    model,ck = fit_field("SIREN",seed,f,data,validation,folder,quick,SEARCH[idx],epochs)
                    value = min(ck["validation_mse"])
                    del model
                except FloatingPointError:
                    value = float("inf")
                rows.append(dict(stage=stage,candidate=idx,seed=seed,epochs=epochs,
                    depth=SEARCH[idx][0],width=SEARCH[idx][1],omega=SEARCH[idx][2],
                    lr=SEARCH[idx][3],tuning_mse=value))
                study.write_csv(pd.DataFrame(rows),out/"search.csv")
                scores.append(value)
            if np.isfinite(scores).all():
                order.append((float(np.mean(scores)),idx))
        if not order:
            raise ArithmeticError("No stable SIREN candidate")
        candidates = [idx for _,idx in sorted(order)[:keep]]
    choice = SEARCH[candidates[0]]
    write_json(path,dict(config=choice,fields=["depth","width","omega","lr"],
                        criterion="mean best sampled tuning MSE in last search stage"))
    return choice


def field_predictor(kind, model, data):
    x,t = data["x_grid"], data["t_grid"]
    xx,tt = np.meshgrid(2*(x-x.min())/(x.max()-x.min())-1,(t-t.min())/(t.max()-t.min()))
    coords = pod.tensor(np.column_stack((xx.ravel(),tt.ravel())))
    if kind=="DeepONet":
        with torch.no_grad():
            trunk = torch.cat([model.trunk(b) for b in coords.split(8192)])
            gate = coords[:,1]/(coords[:,1]+deep.ALPHA)
        def predict(c):
            branch = model.branch((c-model.c0_mean)/model.c0_std)
            return c + gate*((branch@trunk.T)/np.sqrt(trunk.shape[1])+model.bias)
    else:
        def predict(c):
            pieces = []
            for b in coords.split(4096):
                u,v = b.repeat(len(c),1).split(1,dim=1)
                pieces.append(model(c.expand(-1,len(b)).reshape(-1,1),u,v).reshape(len(c),-1))
            return torch.cat(pieces,dim=1)
    return lambda i,c: predict(c)


def score(f, ids, method, seed, predict, path):
    rows = []
    seconds = 0.0
    with torch.no_grad():
        for i,y,c in pod.blocks(f,ids,False,8):
            start = pod.clock()
            p = predict(i,c)
            seconds += pod.clock()-start
            if p.shape != y.shape:
                raise ValueError("Prediction shape mismatch")
            norm = y.norm(dim=1).clamp_min(1e-12)
            metrics = []
            for z in (p,p.clamp_min(0)):
                error = z-y
                metrics.append(torch.stack([error.norm(dim=1)/norm,error.square().mean(1),
                    (z<0).float().mean(1),error[:,:1024].abs().amax(1),
                    (error[:,1024:4096].reshape(-1,3,1024).norm(dim=2)/
                     y[:,1024:4096].reshape(-1,3,1024).norm(dim=2).clamp_min(1e-12)).mean(1)],1))
            stats = torch.stack(metrics).cpu().numpy()
            if not np.isfinite(stats).all():
                raise ArithmeticError(f"Invalid prediction in {path}")
            for mode,m in zip(("raw","projected"),stats):
                rows.extend((k,method,seed,mode,*values) for k,values in zip(ids[i:i+len(c)],m))
    df = pd.DataFrame(rows,columns=["profile","method","seed","mode","relative_l2",
                                    "mse","negative_fraction","ic_max_abs","early_l2"])
    df["rmse"] = np.sqrt(df.mse)
    df["prediction_seconds"] = seconds
    study.write_csv(df,path)


def summarize(df,n):
    groups = df.groupby(["method","seed","mode"],as_index=False)
    d = groups.agg(profiles=("profile","size"),l2_pct=("relative_l2","mean"),
        mse=("mse","mean"),early_pct=("early_l2","mean"),worst_pct=("relative_l2","max"),
        negative_fraction=("negative_fraction","mean"),ic_max_abs=("ic_max_abs","max"),
        prediction_seconds=("prediction_seconds","first"))
    d["rmse"] = np.sqrt(d.pop("mse"))
    d[["l2_pct","early_pct","worst_pct"]] *= 100
    return d.assign(n=n)


def checked(path,ev,m,s,n):
    d = pd.read_csv(path,dtype={"profile":str})
    if (set(d.method)!={m} or set(d.seed)!={s} or set(d["mode"])!=set(MODES)
        or len(d)!=2*len(ev) or set(d.profile)!=set(ev) or d.duplicated(["profile","mode"]).any()
        or not np.isfinite(d[["relative_l2","mse","early_l2","ic_max_abs"]]).all().all()):
        raise ValueError(f"Bad results in {path}")
    return summarize(d,n)


def do_field(kind,f,data,validation,out,ev,seeds,quick,config):
    rows = []
    for seed in seeds:
        path = out/f"scores_{kind}_{seed}.csv"
        if not path.exists():
            print(kind,seed,config,flush=True)
            model,ck = fit_field(kind,seed,f,data,validation,out,quick,config,2 if quick else 100)
            score(f,ev,kind,seed,field_predictor(kind,model,data),path)
            write_json(out/f"fit_{kind}_{seed}.json",{k:v for k,v in ck.items() if k!="state"})
            del model
        rows.append(checked(path,ev,kind,seed,len(data["train_ids"])))
    return rows


def fit_siren(f,root,cfg,c0):
    out = root/"all_train"
    out.mkdir(exist_ok=True)
    data = metadata(f,cfg["train"],cfg["tune"],c0)
    validation = deep.create_validation_samples(data)
    choice = select(f,data,validation,out,cfg["quick"])
    print("Frozen SIREN settings",choice,flush=True)
    rows = do_field("SIREN",f,data,validation,out,cfg["score"],cfg["seeds"],cfg["quick"],choice)
    runs = pd.concat(rows,ignore_index=True)
    study.write_csv(runs,out/"siren_runs.csv")
    summary = runs.groupby("mode")[["l2_pct","rmse","early_pct","negative_fraction"]].agg(["mean","std"])
    print(summary.to_string())
    summary.to_csv(out/"siren_summary.csv")


def baselines(f,tr,tune,ev,out,seeds,quick,c0):
    rows = []
    def file(m,s=-1):
        return out/f"scores_{m}_{s}.csv"
    if not all(file(m).exists() for m in METHODS[:2]):
        direct = study.direct_predictor(f,tr,c0)
        for j,m in enumerate(METHODS[:2]):
            if not file(m).exists():
                def predict(i,c):
                    return pod.tensor(np.stack([direct(c0[k])[j] for k in ev[i:i+len(c)]]))
                score(f,ev,m,-1,predict,file(m))
    tasks = [("POD-PCHIP",-1)]+[(m,s) for m in POD for s in seeds]
    if not all(file(m,s).exists() for m,s in tasks):
        high = min(16 if quick else 256,len(tr)-1)
        ranks = {m:min(r,high) for m,(_,r) in POD.items()}
        basis = out/"basis.pt"
        if basis.exists():
            mean,modes,x,a,v,b = [z.to(pod.DEVICE) for z in
                torch.load(basis,map_location="cpu",weights_only=True)]
            training,tuning = (x,a),(v,b)
        else:
            if any(out.glob("*_r*_s*.pt")):
                raise ValueError(f"Restore {basis} before reusing POD checkpoints")
            mean,modes,_,_,logs,_ = pod.fit(f,tr,True,sorted(set([high,*ranks.values()])),32,1)
            study.write_csv(pd.DataFrame(logs),out/"energy.csv")
            training = pod.encode(f,tr,mean,modes)
            tuning = pod.encode(f,tune,mean,modes)
            pod.save([z.cpu() for z in (mean,modes,*training,*tuning)],basis)
        if not file("POD-PCHIP").exists():
            q = pod.tensor(np.array([c0[k] for k in ev])[:,None])
            est = pod.interpolate(*training,q)
            score(f,ev,"POD-PCHIP",-1,lambda i,c: (est[i:i+len(c)]@modes+mean)+c,file("POD-PCHIP"))
        for m,(kind,_) in POD.items():
            r = ranks[m]
            for seed in seeds:
                if file(m,seed).exists():
                    continue
                print(m,seed,"rank",r,flush=True)
                net,ck = pod.train(kind,r,seed,3 if quick else 500,training,tuning,out)
                xm,xs,am,scale = [w.to(pod.DEVICE) for w in ck["norm"]]
                def predict(i,c):
                    return ((net((c-xm)/xs)*scale+am)@modes[:r]+mean)+c
                score(f,ev,m,seed,predict,file(m,seed))
    for m,s in [(m,-1) for m in METHODS[:2]]+tasks:
        rows.append(checked(file(m,s),ev,m,s,len(tr)))
    return rows


def case(f,out,tr,tune,ev,seeds,c0,quick,full):
    out.mkdir(exist_ok=True,parents=True)
    write_json(out/"train_ids.json",tr)
    data = metadata(f,tr,tune,c0)
    validation = deep.create_validation_samples(data)
    # A fixed preset protects reduced runs from full-data hyperparameter selection.
    if full:
        if not (out/"selected.json").exists():
            raise RuntimeError("Run train_siren_xpu.py first with the same quick/full setting.")
        choice = tuple(json.loads((out/"selected.json").read_text())["config"])
    else:
        choice = DEFAULT
    rows = do_field("SIREN",f,data,validation,out,ev,seeds,quick,choice)
    rows += do_field("DeepONet",f,data,validation,out,ev,seeds,quick,DEFAULT)
    rows += baselines(f,tr,tune,ev,out,seeds,quick,c0)
    return pd.concat(rows,ignore_index=True)


def aggregate(runs):
    return runs.groupby(["n","mode","method"],as_index=False).agg(
        repeats=("seed","size"),profiles=("profiles","first"),l2_pct=("l2_pct","mean"),
        l2_sd=("l2_pct","std"),rmse=("rmse","mean"),rmse_sd=("rmse","std"),
        early_pct=("early_pct","mean"),worst_pct=("worst_pct","max"),
        negative_fraction=("negative_fraction","mean"),ic_max_abs=("ic_max_abs","max"))


def output(root,scope,metric,runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = root/"comparisons"
    folder.mkdir(exist_ok=True)
    col,sd,label = (("l2_pct","l2_sd","Mean relative L2 (%)") if metric=="l2"
                    else ("rmse","rmse_sd","Full-field RMSE (concentration units)"))
    table = aggregate(runs)
    cols = ["n","method","mode","profiles","repeats",col,sd]
    stem = f"{scope}_{metric}"
    study.write_csv(runs,folder/f"{scope}_runs.csv")
    study.write_csv(table[cols],folder/f"{stem}.csv")
    projected = table[table["mode"]=="projected"]
    view = projected.pivot(index="n",columns="method",values=col)
    print(view.to_string(),flush=True)
    fig,ax = plt.subplots(figsize=(10,5.5))
    if scope=="full":
        vals = view.iloc[0].sort_values()
        ax.barh(vals.index,vals.values,color=["#087663" if m==vals.index[0] else "#295783" for m in vals.index])
        ax.invert_yaxis()
        ax.set(xlabel=label,xscale="log")
    else:
        for m in METHODS:
            ax.plot(view.index,view[m],marker="o",label=m)
        ax.set(xlabel="Training profiles",ylabel=label,xscale="log",yscale="log")
        ax.set_xticks(view.index,labels=[str(v) for v in view.index])
        ax.legend(fontsize=8,ncol=2)
    prefix = "Smoke test" if root.name.startswith("quick") else "PDEBench secondary validation"
    ax.set_title(f"{prefix} | {scope} training | nonnegative projection")
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(folder/f"{stem}.png",dpi=180)
    plt.close(fig)
    if all((folder/f"{s}_{m}.csv").exists() for s in ("full","reduced") for m in ("l2","rmse")):
        make_report(folder,root.name.startswith("quick"))


def make_report(folder,quick):
    lines = ["# PDEBench diffusion–sorption comparison","",
        "Smoke test only. Do not interpret as research results." if quick else
        "Exploratory secondary validation on 936 profiles. No independent test claim.",
        "", "Each relative L2 is the error norm divided by that profile's target norm, averaged over profiles and expressed in percent. "
        "RMSE is the square root of the mean squared error over all profiles and grid points, in concentration units. "
        "Both scores are computed for each run and averaged across runs. Lower is better.",
        "", "All tables below use nonnegative projection. CSV files include raw scores and sample standard deviations. "
        "Full runs use five neural initializations and one deterministic interpolation result. "
        "Reduced runs use five nested subset orders containing both training extremes. "
        "Each order is paired with one neural seed, so reduced variability combines both effects. "
        "The fixed tuning set is additional supervision beyond each training count.",
        "", "Full SIREN used a tuning search. Reduced SIREN used a preset to avoid full-pool tuning. "
        "POD ranks vary with sample count. Previously explored architectures and this validation set informed the study. "
        "This comparison concerns prediction accuracy for scalar initial concentrations, not equal compute budgets or arbitrary fields."]
    for scope in ("full","reduced"):
        runs = pd.read_csv(folder/f"{scope}_runs.csv")
        tab = aggregate(runs)
        tab = tab[tab["mode"]=="projected"]
        lines += ["",f"## {scope.capitalize()} training","",
                  f"![Relative L2]({scope}_l2.png)","",f"![RMSE]({scope}_rmse.png)"]
        for n,g in tab.groupby("n"):
            lines += ["",f"### {n} training profiles","","| Method | Mean L2 (%) | RMSE |","|---|---:|---:|"]
            for row in g.sort_values("l2_pct").itertuples():
                lines.append(f"| {row.method} | {row.l2_pct:.6g} | {row.rmse:.6g} |")
            if quick:
                continue
            for col,label in [("l2_pct","mean relative L2"),("rmse","RMSE")]:
                neural = g[g.method.isin(METHODS[3:])]
                def leaders(frame):
                    return ", ".join(frame.loc[frame[col]==frame[col].min(),"method"])
                lines += ["",f"Lowest observed {label} overall was achieved by **{leaders(g)}**. "
                          f"The neural leader was **{leaders(neural)}**."]
    lines += ["","## Interpretation","",
        "Check whether both metrics favor the same method. Relative L2 weights each simulation by its own signal scale. "
        "RMSE gives more influence to large absolute errors. Local interpolation can exploit dense sampling along the single concentration axis. "
        "POD compresses trajectories but introduces truncation and coefficient prediction errors. "
        "SIREN and DeepONet learn joint field representations. These are possible explanations, not causal findings.",
        "", "The separate gap study, out-of-range prediction and independent biological validation are outside this comparison."]
    (folder/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main(scope=None,metric=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick",action="store_true",help="Small pipeline test only")
    args = parser.parse_args()
    setup()
    with h5py.File(deep.DATA_FILE,"r") as f:
        root,cfg,c0 = protocol(f,args.quick)
        if scope is None:
            fit_siren(f,root,cfg,c0)
            return
        pool,tune,ev,seeds = (cfg[k] for k in ("train","tune","score","seeds"))
        if scope=="full":
            runs = case(f,root/"all_train",pool,tune,ev,seeds,c0,args.quick,True)
        else:
            parts = []
            for n in cfg["sizes"]:
                for seed in seeds:
                    print("Reduced",n,"subset",seed,flush=True)
                    tr = study.nested(pool,c0,seed)[:n]
                    out = root/"reduced"/f"n{n:04d}_s{seed}"
                    part = case(f,out,tr,tune,ev,[seed],c0,args.quick,False)
                    parts.append(part.assign(subset_seed=seed))
            runs = pd.concat(parts,ignore_index=True)
        output(root,scope,metric,runs)


if __name__=="__main__":
    main()
