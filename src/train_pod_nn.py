"""PDEBench POD-NN. CPU randomized SVD and PyTorch coefficient regression."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd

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


def batches(ids, size=32):
    for i in range(0,len(ids),size):
        yield i, ids[i:i+size]


def read(f, ids):
    y = np.stack([f[p]["data"][:,:,0] for p in ids]).astype(np.float64)
    if y.shape[1:] != (101,1024) or not np.isfinite(y).all() or np.ptp(y[:,0,:],axis=1).max()>1e-7:
        raise ValueError("Expected finite trajectories with constant initial concentration")
    return y[:,0,0].copy(), y.reshape(len(ids),-1)


def fit_basis(f, ids, rank, residual):
    # Random range finder for the transpose of the centered snapshot matrix.
    # Only a block of fields and a thin basis are held in memory.
    rng = np.random.default_rng(42)
    omega = rng.normal(size=(len(ids),rank+12))
    total = np.zeros(101*1024)
    sketch = np.zeros((total.size,omega.shape[1]))
    c = np.empty(len(ids))
    for i,b in batches(ids):
        v,y = read(f,b)
        c[i:i+len(b)] = v
        if residual:
            y -= v[:,None]
        total += y.sum(0)
        sketch += y.T @ omega[i:i+len(b)]
    mean = total / len(ids)
    sketch -= mean[:,None]*omega.sum(0)
    q = np.linalg.qr(sketch,mode="reduced")[0]
    del sketch
    small = np.empty((len(ids),q.shape[1]))
    energy = 0.
    for i,b in batches(ids):
        v,y = read(f,b)
        if residual:
            y -= v[:,None]
        y -= mean
        small[i:i+len(b)] = y @ q
        energy += np.sum(y*y)
    _,s,vt = np.linalg.svd(small,full_matrices=False)
    if energy <= 0:
        raise ValueError("No training variance")
    modes = vt[:rank] @ q.T
    coeff = small @ vt[:rank].T
    return dict(mean=mean,modes=modes,coeff=coeff,c0=c,energy=np.cumsum(s[:rank]**2)/energy,
                singular_values=s[:rank],residual=np.array(residual))


def encode(y,c,pod):
    centered = y-pod['mean']
    if pod['residual']:
        centered -= c[:,None]
    return centered @ pod['modes'].T


def decode(a,c,pod):
    y = a @ pod['modes'][:a.shape[1]] + pod['mean']
    if pod['residual']:
        y += c[:,None]
    return y


def select_rank(f,ids,pod,out):
    c,y = read(f,ids)
    a = encode(y,c,pod)
    rows = []
    for r in range(1,len(pod["modes"])+1):
        err = decode(a[:,:r],c,pod)-y
        rel = np.linalg.norm(err,axis=1)/np.maximum(np.linalg.norm(y,axis=1),1e-12)
        rows.append(dict(rank=r,training_energy=pod['energy'][r-1],
                         tuning_oracle_l2=rel.mean(),p95=np.quantile(rel,.95)))
    save_csv(pd.DataFrame(rows),out/'rank_curve.csv')
    return c,a,next((row["rank"] for row in rows if row["tuning_oracle_l2"]<=1e-4),len(rows))


def train(pod,vc,va,r,seed,epochs,device,out):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    if device=="xpu":
        torch.xpu.manual_seed_all(seed)
    c,a = pod['c0'],pod['coeff'][:,:r]
    cm,cs = c.mean(),c.std()
    am,scale = a.mean(0),np.maximum(a.std(0),1e-12)
    def tensor(x):
        return torch.as_tensor(x,dtype=torch.float32,device=device)
    x = tensor(((c-cm)/cs)[:,None])
    y = tensor((a-am)/scale)
    vx = tensor(((vc-cm)/cs)[:,None])
    vy = tensor((va[:,:r]-am)/scale)
    weights = tensor(scale/scale.max())
    model = nn.Sequential(nn.Linear(1,64),nn.Tanh(),nn.Linear(64,128),nn.Tanh(),
                          nn.Linear(128,128),nn.Tanh(),nn.Linear(128,64),nn.Tanh(),
                          nn.Linear(64,r)).to(device)
    opt = torch.optim.Adam(model.parameters(),lr=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=1e-5)
    best = float("inf")
    history = []
    start = time.perf_counter()
    for epoch in range(1,epochs+1):
        model.train()
        losses = []
        for ix in torch.randperm(len(c),device=device).split(256):
            loss = (model(x[ix])-y[ix]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach()*len(ix))
        sched.step()
        model.eval()
        with torch.no_grad():
            # Unscaled coefficient error equals the variable part of field SSE.
            val = ((model(vx)-vy)*weights).square().sum(1).mean().item()
        if not np.isfinite(val):
            raise FloatingPointError("Invalid validation loss")
        history.append(dict(epoch=epoch,train_standardized_mse=torch.stack(losses).sum().item()/len(c),
                            tuning_coefficient_sse=val*scale.max()**2))
        if val<best:
            best,chosen = val,epoch
            state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch==1 or epoch%50==0:
            print(f"Seed {seed} epoch {epoch} best epoch {chosen}",flush=True)
    model.load_state_dict(state)
    save_csv(pd.DataFrame(history),out/f"history_{seed}.csv")
    torch.save(dict(state_dict=state,seed=seed,rank=r,epoch=chosen,c_mean=float(cm),c_std=float(cs),
                    a_mean=torch.from_numpy(am),a_std=torch.from_numpy(scale)),out/f"model_{seed}.pt")
    def predict(v):
        with torch.no_grad():
            return model(tensor(((v-cm)/cs)[:,None])).cpu().numpy()*scale+am
    return predict,chosen,time.perf_counter()-start


def main():
    import h5py
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"data/pdebench/diff_sorp/1D_diff-sorp_NA_NA.h5")
    parser.add_argument("--device",choices=["cpu","xpu","cuda"],default="xpu")
    parser.add_argument("--rank",type=int,help="Fix rank instead of selecting on 64 tuning profiles")
    parser.add_argument("--epochs",type=int,default=500)
    parser.add_argument("--residual",action="store_true",help="Apply POD to C minus C0")
    parser.add_argument("--quick",action="store_true")
    args = parser.parse_args()
    if args.device!="cpu" and not getattr(torch,args.device).is_available():
        parser.error("Requested accelerator unavailable. Use --device cpu or install the appropriate PyTorch build.")
    if args.epochs<1 or (args.rank is not None and not 1<=args.rank<=64):
        parser.error("Use positive epochs and rank between 1 and 64")
    from datetime import datetime,timezone
    results = ROOT/'results'
    out = results/'pod_nn'/(("quick_" if args.quick else "full_")+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True)
    print("Output",out,flush=True)
    ids = np.array([f"{i:04d}" for i in range(10000)])
    np.random.default_rng(42).shuffle(ids)
    tr = ids[:8000].tolist()
    tune = np.random.default_rng(2026).choice(ids[8000:9000],64,replace=False).tolist()
    valid = [p for p in ids[8000:9000].tolist() if p not in set(tune)]
    seeds = [21,42,123,456,789]
    epochs = args.epochs
    if args.quick:
        tr,tune,valid,seeds,epochs = tr[:128],tune[:8],valid[:16],seeds[:1],3
    with h5py.File(args.data,'r') as f:
        if sorted(k for k in f if k.isdigit())!=sorted(ids.tolist()):
            raise ValueError("Dataset IDs differ from the audited split")
        x,t = (f[tr[0]]['grid'][k][:] for k in ('x','t'))
        print("Fitting randomized POD on training fields",flush=True)
        start = time.perf_counter()
        pod = fit_basis(f,tr,args.rank or (8 if args.quick else 32),args.residual)
        vc,va,auto = select_rank(f,tune,pod,out)
        r = args.rank or auto
        pod['modes'] = pod['modes'][:r]
        np.savez(out/'pod_basis.npz',mean=pod['mean'],modes=pod['modes'],residual=pod['residual'])
        print("Selected rank",r,"training energy",pod["energy"][r-1],flush=True)
        cfg = dict(train_ids=tr,tuning_ids=tune,validation_ids=valid,seeds=seeds,epochs=epochs,
                   rank=r,rank_fixed=args.rank is not None,residual=args.residual,quick=args.quick,
                   torch=str(torch.__version__),numpy=np.__version__,device=args.device,
                   pod_seconds=time.perf_counter()-start,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        (out/'config.json').write_text(json.dumps(cfg,indent=2))
        models = {seed:train(pod,vc,va,r,seed,epochs,args.device,out) for seed in seeds}
        frames = []
        for i,b in batches(valid):
            c,y = read(f,b)
            exact = encode(y,c,pod)
            oracle = decode(exact,c,pod)
            norm = np.maximum(np.linalg.norm(y,axis=1),1e-12)
            target = y.reshape(len(b),len(t),len(x))
            trunc = np.linalg.norm(oracle-y,axis=1)/norm
            for seed,(predict,epoch,seconds) in models.items():
                a = predict(c)
                nn_err = np.linalg.norm(a-exact,axis=1)/norm
                field = decode(a,c,pod).reshape(target.shape)
                for mode,pred in [('raw',field),('projected',np.maximum(field,0))]:
                    df = score_batch(b,pred,target,x,t,mode)
                    df['seed'],df['best_epoch'],df['training_seconds'] = seed,epoch,seconds
                    df['oracle_l2'],df['coefficient_l2'] = trunc,nn_err
                    df['initial_max_error'] = abs(pred[:,0]-target[:,0]).max(1)
                    if mode=='raw' and not np.allclose(df.full_l2**2,trunc**2+nn_err**2,atol=1e-12,rtol=1e-6):
                        raise ValueError("POD error decomposition failed")
                    frames.append(df)
        scores = pd.concat(frames,ignore_index=True)
    save_csv(scores,out/'profiles.csv')
    rows = []
    for (seed,mode),d in scores.groupby(['seed','mode_name']):
        row = d[METRICS+['oracle_l2','coefficient_l2','training_seconds','best_epoch']].mean().to_dict()
        row.update(seed=seed,mode=mode,min_prediction=d.min_prediction.min(),
                   mean_negative_magnitude=d.negative_sum.sum()/max(1,d.negative_count.sum()),
                   initial_max_error=d.initial_max_error.max(),p95_l2=d.full_l2.quantile(.95))
        rows.append(row)
    runs = pd.DataFrame(rows)
    save_csv(runs,out/'run_summary.csv')
    agg = runs.drop(columns='seed').groupby("mode").agg(["mean","std"])
    agg.columns = ['_'.join(k) for k in agg.columns]
    save_csv(agg.reset_index(),out/'aggregate_summary.csv')
    print(agg[['full_l2_mean','oracle_l2_mean','coefficient_l2_mean','negative_fraction_mean']])
    if not args.quick:
        ref = results/'interpolation_baselines/full_20261220_162817_162156'
        if (ref/'aggregate_summary.csv').exists() and json.loads((ref/'protocol.json').read_text())['profiles']==valid:
            prior = pd.read_csv(ref/'aggregate_summary.csv')
            current = runs.groupby('mode')[METRICS].mean().reset_index()
            current['method'] = 'Residual POD-NN' if args.residual else 'POD-NN'
            table = pd.concat([prior[current.columns],current],ignore_index=True).sort_values(['mode','full_l2'])
            save_csv(table,out/'comparison.csv')
            print(table[['method','mode','full_l2']].to_string(index=False))
        else:
            print("Archived matching comparison unavailable. POD-NN results saved separately.")
    print("Saved to",out)


if __name__ == '__main__':
    main()
