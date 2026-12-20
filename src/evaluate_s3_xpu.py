"""Compare existing S3 checkpoints. Run from the project root with python3 src/evaluate_s3_xpu.py."""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import run_pdebench_spatiotemporal_sampling_xpu as base

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'results/pdebench_spatiotemporal_sampling_xpu/full_20261219_181358'
STRATEGIES = ('Hybrid_A', 'T1')
SEEDS = [21, 42, 123, 456, 789]


@torch.inference_mode()
def evaluate(model, f, ids, x, t, device):
    # All profiles share the same coordinates. Compute the trunk only once.
    xx, tt = np.meshgrid(2*(x-x.min())/(x.max()-x.min())-1,
                         (t-t.min())/(t.max()-t.min()))
    coords = torch.as_tensor(np.column_stack((xx.ravel(), tt.ravel())),
                             dtype=torch.float32, device=device)
    trunk = torch.cat([model.trunk(c) for c in coords.split(16384)])
    rows = []
    for start in range(0, len(ids), 16):
        batch = ids[start:start+16]
        y = np.stack([f[p]['data'][:, :, 0] for p in batch]).astype(np.float32)
        if not np.allclose(y[:, 0], y[:, 0, :1], atol=1e-7):
            raise ValueError('Expected spatially constant initial conditions')
        c = torch.as_tensor(y[:, 0, :1].copy(), device=device)
        branch = model.branch((c-model.c0_mean)/model.c0_std)
        raw = (branch @ trunk.T) / np.sqrt(base.LATENT_DIM) + model.bias
        pred = (c + coords[:, 1]*raw).cpu().numpy().reshape(y.shape)
        if not np.isfinite(pred).all() or not np.isfinite(y).all():
            raise ValueError('Nonfinite targets or predictions')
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,default=DEFAULT)
    parser.add_argument('--data',type=Path)
    parser.add_argument('--device',choices=['cpu','xpu'],default='xpu')
    args = parser.parse_args()
    run = args.run_dir
    cfg = json.loads((run/'config.json').read_text())
    if cfg['quick'] or cfg['seeds'] != SEEDS:
        raise ValueError('Use the completed five-seed experiment')
    jobs = [(s,k,run/f'S3_{s}_{k}_best.pt') for k in SEEDS for s in STRATEGIES]
    missing = [str(p) for _,_,p in jobs if not p.is_file()]
    if missing:
        raise FileNotFoundError('Missing checkpoints in original run folder: '+', '.join(missing))
    device = torch.device(args.device)
    if args.device == 'xpu' and not torch.xpu.is_available():
        raise RuntimeError('Intel XPU unavailable. Use --device cpu for CPU evaluation.')
    data = args.data or Path(cfg['data'])
    out = run / datetime.now().strftime('test_%Y%m%d_%H%M%S')
    frames = []
    with h5py.File(data,'r') as f:
        ids = np.array(sorted(p for p in f if p.isdigit()))
        np.random.default_rng(cfg['split_seed']).shuffle(ids)
        if (len(ids)!=10000 or ids[:8000].tolist()!=cfg['train_ids']
                or not set(cfg['validation_ids']).issubset(ids[8000:9000])):
            raise ValueError('Dataset IDs or split do not match the training run')
        test = ids[9000:].tolist()
        grid = f[test[0]]['grid']
        x,t = [np.asarray(grid[a],dtype=np.float32) for a in ('x','t')]
        if len(t)!=101 or not np.allclose(t,np.arange(101)*5) or len(x)!=1024:
            raise ValueError('Unexpected PDEBench grid')
        out.mkdir()
        print('Results:',out,flush=True)
        (out/'test_ids.json').write_text(json.dumps(test))
        for i,(s,k,path) in enumerate(jobs,1):
            print(f'[{i}/10] S3 {s} seed {k}',flush=True)
            start = time.monotonic()
            ck = torch.load(path,map_location='cpu',weights_only=True)
            if (ck['spatial'],ck['temporal'],ck['seed']) != ('S3',s,k):
                raise ValueError(f'Checkpoint metadata mismatch in {path}')
            model = base.DeepONetHardIC(cfg['c0_mean'],cfg['c0_std'])
            model.load_state_dict(ck['model_state_dict'],strict=True)
            df = evaluate(model.to(device).eval(),f,test,x,t,device)
            df['seed'],df['strategy'] = k,s
            df.to_csv(out/f'S3_{s}_{k}.csv',index=False)
            frames.append(df)
            print(f"  Full L2 {df.full_l2.mean():.3%} in {time.monotonic()-start:.1f}s",flush=True)

    results = pd.concat(frames,ignore_index=True)
    metrics = results.columns.drop(['profile','seed','strategy','c0']).tolist()
    means = results.groupby(['strategy','seed'])[metrics].mean()
    means.to_csv(out/'seed_summary.csv')
    summary = means.groupby(level='strategy').agg(['mean','std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary.to_csv(out/'aggregate_summary.csv')
    paired = results.set_index(['strategy','seed','profile'])[metrics]
    diff = paired.loc['T1']-paired.loc['Hybrid_A']
    diff.to_csv(out/'paired_profile_differences.csv')
    delta = diff.groupby(level='seed').mean()
    delta.to_csv(out/'paired_seed_differences.csv')
    avg = diff.groupby(level='profile').mean()
    comparison = pd.DataFrame(dict(mean_delta=delta.mean(),sd_across_seeds=delta.std(),
        T1_seed_wins=(delta<0).sum(),T1_profile_wins_after_seed_average=(avg<0).sum()))
    comparison.to_csv(out/'paired_summary.csv')
    print(summary[['full_l2_mean','full_l2_std','first_three_l2_mean','late_l2_mean']])
    print('T1 minus Hybrid A. Negative values favor T1.')
    print(comparison.to_string())
    print('Saved to',out)


if __name__ == '__main__':
    main()
