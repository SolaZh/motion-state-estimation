"""Print compact, reproducible statistics used in the report."""
from pathlib import Path
import pandas as pd
import numpy as np

root = Path('results/formal')
fixed = pd.read_csv(root/'supplementary/fixed_weight_trial_metrics.csv')
base = pd.read_csv(root/'trial_metrics.csv')
paired = pd.read_csv(root/'supplementary/fixed_weight_paired_comparisons.csv')
conditions = fixed.condition_id.unique()
metrics = ['velocity_rmse_m_s','relative_displacement_rmse_m','endpoint_displacement_error_m']
for name,data in [('fixed',fixed),('tuned',base[base.condition_id.isin(conditions)])]:
    print('\n',name)
    print(data.groupby(['condition_id','loss'])[metrics].mean().round(5).to_string())
for kind in ('weight','factorial'):
    rows=paired[(paired.comparison_type==kind)&(paired.metric=='relative_displacement_rmse_m')]
    if kind == 'factorial': rows=rows[rows.contrast=='temporal_by_sign_interaction']
    print('\n',kind,rows[['regime','condition_id','comparator','mean_difference','bootstrap_mean_ci_lower','bootstrap_mean_ci_upper']].round(5).to_string(index=False))
print('\nranking: condition, pairwise signature disagreement, best-set mismatch')
for condition in conditions:
    t=base[base.condition_id==condition]
    pair=best=0
    for _,g in t.groupby('trial_id'):
        v=g.set_index('loss').velocity_rmse_m_s
        d=g.set_index('loss').relative_displacement_rmse_m
        order=['quadratic','l1','huber']
        def signature(x):
            return tuple(0 if abs(x[a]-x[b])<=1e-8 else np.sign(x[a]-x[b]) for a,b in [('quadratic','l1'),('quadratic','huber'),('l1','huber')])
        pair+=signature(v)!=signature(d)
        best+=set(v.index[v<=v.min()+1e-8]) != set(d.index[d<=d.min()+1e-8])
    print(condition,pair,best)
