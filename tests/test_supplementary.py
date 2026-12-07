"""Audit the fixed-weight ablation against the frozen paired records."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.supplementary import validate_reuse

ROOT = Path(__file__).resolve().parents[1] / 'results' / 'formal'


def test_ablation_coverage_and_matched_data():
    frame = pd.read_csv(ROOT / 'supplementary' / 'fixed_weight_trial_metrics.csv')
    assert len(frame) == 750
    assert not frame.duplicated(['trial_id', 'condition_id', 'loss']).any()
    assert set(frame.solver_status) == {'optimal'}
    assert frame.result_origin.value_counts().to_dict() == {'new_solve':450,'formal_huber':250,'gaussian_reference':50}
    assert (frame.lambda_obs == 1).all()
    assert (frame.loc[frame.loss == 'huber', 'kappa'] == .25).all()
    base = pd.read_csv(ROOT / 'trial_metrics.csv')
    paired = frame.merge(base, on=['trial_id','condition_id','loss'], suffixes=('_fixed','_tuned'), validate='one_to_one')
    assert len(paired) == 750
    for col in ('dataset_id','profile_id','simulation_seed','corruption_seed','outlier_indices','outlier_values_m_s'):
        assert paired[col+'_fixed'].fillna('').equals(paired[col+'_tuned'].fillna(''))
    summary = json.loads((ROOT/'supplementary'/'fixed_weight_run_summary.json').read_text())
    assert summary['failure_count'] == 0 and summary['new_unique_solver_calls'] == 450


def test_saved_paired_weight_difference_recomputed():
    fixed = pd.read_csv(ROOT/'supplementary'/'fixed_weight_trial_metrics.csv')
    base = pd.read_csv(ROOT/'trial_metrics.csv')
    paired = pd.read_csv(ROOT/'supplementary'/'fixed_weight_paired_comparisons.csv')
    for condition in fixed.condition_id.unique():
        for loss in ('quadratic','l1'):
            f = fixed[(fixed.condition_id==condition)&(fixed.loss==loss)].set_index('trial_id')
            b = base[(base.condition_id==condition)&(base.loss==loss)].set_index('trial_id')
            for metric in ('velocity_rmse_m_s','relative_displacement_rmse_m'):
                row = paired[(paired.regime=='fixed_vs_tuned')&(paired.condition_id==condition)&(paired.comparator==loss)&(paired.metric==metric)].iloc[0]
                assert row.paired_count == 50
                assert np.isclose(row.mean_difference,(f[metric]-b[metric]).mean())


def test_reuse_rejects_changed_corruption():
    row = pd.read_csv(ROOT/'trial_metrics.csv').query("loss == 'huber'").iloc[0]
    expected = row.to_dict()
    expected['outlier_indices'] = 'unexpected'
    try:
        validate_reuse(row,expected,'huber')
    except ValueError:
        pass
    else:
        raise AssertionError('Mismatch was not rejected')
