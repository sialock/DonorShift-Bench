"""Reproduce the five synthetic nested-CV cohorts; no real patient data."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from donorshift.nested import run_nested

SCENARIOS={
 'reference': dict(marker=10., donor_sd=.22, dropout=0., alpha=5., marker_shift=0.),
 'batch_shift': dict(marker=10., donor_sd=.85, dropout=0., alpha=5., marker_shift=0.),
 'dropout': dict(marker=10., donor_sd=.22, dropout=.35, alpha=5., marker_shift=0.),
 'imbalance': dict(marker=10., donor_sd=.22, dropout=0., alpha=.6, marker_shift=0.),
 'combined_hard': dict(marker=4., donor_sd=.85, dropout=.35, alpha=.6, marker_shift=.5),
}
CLASSES=np.array(['B_cell','CD4_T','Epithelial','Myeloid'])
N_DONORS=6; N_CELLS=40; N_GENES=64

def generate(seed,p):
 rng=np.random.default_rng(seed); rows=[]
 for d in range(N_DONORS):
  donor_scale=np.exp(rng.normal(0,p['donor_sd'],N_GENES))
  donor_type_probs=rng.dirichlet(np.ones(4)*p['alpha'])
  marker_mod=np.exp(rng.normal(0,p['marker_shift'],16))
  types=np.concatenate([np.arange(4),rng.choice(4,N_CELLS-4,p=donor_type_probs)])
  rng.shuffle(types)
  for i,ci in enumerate(types):
   rate=rng.uniform(.35,1.1,N_GENES)*donor_scale
   sl=slice(4*ci,4*(ci+1)); rate[sl]*=p['marker']*marker_mod[sl]
   rate*=rng.gamma(3.,1/3.,N_GENES)
   counts=rng.poisson(rate); counts[rng.random(N_GENES)<p['dropout']]=0
   rows.append((f'D{d+1:02d}_cell_{i:04d}',f'D{d+1:02d}',CLASSES[ci],*counts))
 return pd.DataFrame(rows,columns=['cell_id','donor_id','cell_type']+[f'GENE_{i+1:03d}' for i in range(N_GENES)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/nested_synthetic'))
    args = parser.parse_args()
    tables = []
    for i, (name, settings) in enumerate(SCENARIOS.items()):
        out = args.output / f'{name}_{2001+i}'
        out.mkdir(parents=True, exist_ok=True)
        path = out / 'counts.csv'
        generate(2001+i, settings).to_csv(path, index=False)
        summary = run_nested(path, out)
        table = pd.read_csv(out / 'metrics.csv')
        table['scenario'] = name
        tables.append(table)
        print(name, summary.accuracy.to_dict(), flush=True)
    metrics = pd.concat(tables, ignore_index=True)
    metrics.to_csv(args.output / 'all_metrics.csv', index=False)
    metrics.groupby('model').agg(accuracy=('accuracy','mean'), macro_f1=('macro_f1','mean'),
        mcc=('mcc','mean'), worst_donor=('accuracy','min'), folds=('donor','size')).to_csv(args.output / 'summary.csv')
