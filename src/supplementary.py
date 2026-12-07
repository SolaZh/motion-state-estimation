"""Paired fixed-weight ablation using the frozen formal test manifest."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import ProjectConfig
from .formal_config import FormalExperimentConfig
from .formal_experiments import (_base_metadata, _condition_scenario, _make_trial_context,
    _solve_record, formal_conditions, load_seed_manifest)
from .formal_statistics import (ACCURACY_METRICS, _difference_record,
    aggregate_formal_metrics, paired_loss_comparisons)

ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT / 'results' / 'formal'
OUT = FORMAL / 'supplementary'
CONDITIONS = tuple(formal_conditions()[:5])
KEYS = ('split', 'trial_id', 'dataset_id', 'profile_id', 'simulation_seed',
        'corruption_seed', 'same_sign_polarity', 'condition_id', 'temporal_pattern',
        'sign_pattern', 'outlier_count', 'outlier_indices', 'outlier_values_m_s')


def validate_reuse(row: pd.Series, expected: dict, loss: str) -> None:
    """Reject unmatched identity, corruption, solver status or loss parameters."""
    for key in KEYS:
        actual = '' if pd.isna(row[key]) else str(row[key])
        wanted = '' if pd.isna(expected[key]) else str(expected[key])
        if actual != wanted:
            raise ValueError(f'Reuse mismatch {key}: {actual!r} != {wanted!r}')
    if row['loss'] != loss or float(row['lambda_obs']) != 1.0:
        raise ValueError('Reuse loss or observation weight mismatch')
    if loss == 'huber' and float(row['kappa']) != 0.25:
        raise ValueError('Reuse Huber threshold mismatch')
    if row['solver_status'] != 'optimal':
        raise ValueError('Cannot reuse non-optimal solve')


def run() -> None:
    cfg = FormalExperimentConfig()
    saved = json.loads((FORMAL / 'configuration.json').read_text())
    if saved['baseline_project_config'] != ProjectConfig().to_dict():
        raise ValueError('Current project configuration differs from frozen configuration')
    selected = json.loads((FORMAL / 'selected_hyperparameters.json').read_text())['selected']
    assert [(selected[x]['lambda_obs'], selected[x]['kappa']) for x in ('quadratic','l1','huber')] == [(0.1,None),(0.3,None),(1.0,0.25)]
    manifest = load_seed_manifest(FORMAL)
    val = manifest[manifest['split'] == 'validation']
    test = manifest[manifest['split'] == 'test']
    assert len(test) == 50 and len(val) == 20
    assert set(val.simulation_seed).isdisjoint(test.simulation_seed)
    assert set(val.corruption_seed).isdisjoint(test.corruption_seed)
    main = pd.read_csv(FORMAL / 'trial_metrics.csv')
    reference = pd.read_csv(FORMAL / 'gaussian_quadratic_reference.csv')
    OUT.mkdir(parents=True, exist_ok=True)
    config = {'conditions': [c.condition_id for c in CONDITIONS], 'test_trials': 50,
        'lambda_obs': {'quadratic': 1.0, 'l1': 1.0, 'huber': 1.0},
        'huber_kappa': 0.25, 'bootstrap_resamples': cfg.bootstrap_resamples,
        'bootstrap_seed': cfg.bootstrap_seed, 'reuse': '250 formal Huber and 50 Gaussian quadratic reference',
        'solver_settings': {k: saved['baseline_project_config'][k] for k in ('solver','solver_eps_abs','solver_eps_rel','solver_max_iter')},
        'warm_start': False, 'polishing': True,
        'limitation': 'Historical inputs are regenerated from saved seeds and metadata; original full data arrays and source hashes were not archived.'}
    (OUT / 'fixed_weight_configuration.json').write_text(json.dumps(config, indent=2)+'\n')
    path = OUT / 'fixed_weight_trial_metrics.csv'
    previous = pd.read_csv(path) if path.exists() else pd.DataFrame()
    records = previous.to_dict('records') if not previous.empty else []
    done = {(r['trial_id'],r['condition_id'],r['loss']) for r in records}
    calls = 0
    for _, manifest_row in test.iterrows():
        context = _make_trial_context(manifest_row, cfg)
        for condition in CONDITIONS:
            scenario = _condition_scenario(context, condition)
            for loss in ('quadratic','l1','huber'):
                key = (context.manifest['trial_id'],condition.condition_id,loss)
                if key in done:
                    continue
                if loss == 'huber' or (loss == 'quadratic' and condition.condition_id == 'gaussian'):
                    source = main if loss == 'huber' else reference
                    match = source[(source.trial_id == key[0]) & (source.condition_id == key[1]) & (source.loss == loss)]
                    if len(match) != 1:
                        raise ValueError(f'Expected exactly one reusable record: {key}')
                    expected = _base_metadata(context, scenario, condition, loss=loss, lambda_obs=1.0, kappa=0.25 if loss == 'huber' else None)
                    validate_reuse(match.iloc[0], expected, loss)
                    record = match.iloc[0].to_dict()
                    record['result_origin'] = 'formal_huber' if loss == 'huber' else 'gaussian_reference'
                else:
                    record = _solve_record(context, scenario, condition, loss=loss, lambda_obs=1.0, kappa=None)
                    calls += 1
                    record['result_origin'] = 'new_solve'
                records.append(record)
                done.add(key)
        pd.DataFrame(records).to_csv(path,index=False)
    frame = pd.DataFrame(records)
    assert len(frame) == 750 and not frame.duplicated(['trial_id','condition_id','loss']).any()
    aggregate_formal_metrics(frame,cfg).to_csv(OUT / 'fixed_weight_aggregate_metrics.csv',index=False)
    paired = paired_loss_comparisons(frame,cfg)
    paired['regime'] = 'fixed'
    mainbase = main[main.condition_id.isin([c.condition_id for c in CONDITIONS])]
    tuned = paired_loss_comparisons(mainbase,cfg)
    tuned['regime'] = 'tuned'
    extra = []
    for condition in CONDITIONS:
        for loss in ('quadratic','l1'):
            fixed = frame[(frame.condition_id == condition.condition_id)&(frame.loss == loss)].set_index('trial_id')
            baseline = mainbase[(mainbase.condition_id == condition.condition_id)&(mainbase.loss == loss)].set_index('trial_id')
            assert fixed.index.equals(baseline.index)
            assert (fixed.dataset_id == baseline.dataset_id).all()
            for metric in ACCURACY_METRICS:
                delta = (fixed[metric]-baseline[metric]).to_numpy()
                record = _difference_record(delta,config=cfg,seed_label=f'fixed-tuned|{condition.condition_id}|{loss}|{metric}',metadata={'comparison_type':'weight','condition_id':condition.condition_id,'metric':metric,'contrast':'fixed_minus_tuned','comparator':loss,'reference':loss})
                record['regime'] = 'fixed_vs_tuned'
                extra.append(record)
    pd.concat([paired,tuned,pd.DataFrame(extra)],ignore_index=True).to_csv(OUT / 'fixed_weight_paired_comparisons.csv',index=False)
    summary = {'new_solver_calls_this_run':calls,'new_unique_solver_calls':int((frame.result_origin=='new_solve').sum()),
        'reused_huber':int((frame.result_origin=='formal_huber').sum()),'reused_gaussian_quadratic':int((frame.result_origin=='gaussian_reference').sum()),
        'total_rows':len(frame),'failure_count':int((frame.solver_status!='optimal').sum()),
        'note':'Reuse verified by regenerated corruption metadata and frozen configuration; original full arrays and historical source hashes were not archived.'}
    (OUT / 'fixed_weight_run_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    fig, axes = plt.subplots(1,2,figsize=(9,3.3),sharex=True)
    labels = ['Gaussian','Isol. mixed','Contig. mixed','Isol. same','Contig. same']
    colors = {'quadratic':'#c44e52','l1':'#4c72b0','huber':'#55a868'}
    for ax,metric,title in zip(axes,('velocity_rmse_m_s','relative_displacement_rmse_m'),('Velocity RMSE (m/s)','Relative displacement RMSE (m)'),strict=True):
        for loss in ('quadratic','l1','huber'):
            for data,style in ((mainbase,'--'),(frame,'-')):
                means = [data[(data.condition_id==c.condition_id)&(data.loss==loss)][metric].mean() for c in CONDITIONS]
                ax.plot(range(5),means,style,marker='o',color=colors[loss],label=f'{loss} '+('tuned' if style=='--' else 'fixed'))
        ax.set_title(title); ax.set_xticks(range(5),labels,rotation=30,ha='right'); ax.grid(alpha=.2)
    axes[1].legend(fontsize=7,ncol=2); fig.tight_layout()
    fig.savefig(ROOT/'figures'/'formal'/'fixed_weight_comparison.pdf'); plt.close(fig)
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    run()
