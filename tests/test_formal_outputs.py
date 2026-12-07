"""Consistency checks for the completed Phase 3A output files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT / "results" / "formal"


def test_formal_output_coverage_and_status() -> None:
    trials = pd.read_csv(FORMAL / "trial_metrics.csv")
    assert len(trials) == 2_850
    assert trials["trial_id"].nunique() == 50
    assert trials["condition_id"].nunique() == 19
    assert set(trials["solver_status"]) == {"optimal"}
    counts = trials.groupby(["condition_id", "loss"])["trial_id"].nunique()
    assert set(counts) == {50}
    assert not trials.duplicated(["trial_id", "condition_id", "loss"]).any()

    validation = pd.read_csv(FORMAL / "validation_results.csv")
    assert len(validation) == 4_700
    assert set(validation["solver_status"]) == {"optimal"}


def test_frozen_hyperparameters_match_every_formal_row() -> None:
    selected = json.loads(
        (FORMAL / "selected_hyperparameters.json").read_text(encoding="utf-8")
    )["selected"]
    trials = pd.read_csv(FORMAL / "trial_metrics.csv")
    for loss, parameters in selected.items():
        rows = trials.loc[trials["loss"] == loss]
        np.testing.assert_allclose(rows["lambda_obs"], parameters["lambda_obs"])
        if parameters["kappa"] is None:
            assert rows["kappa"].isna().all()
        else:
            np.testing.assert_allclose(rows["kappa"], parameters["kappa"])


def test_paired_rows_reuse_identical_dataset_and_corruption() -> None:
    trials = pd.read_csv(FORMAL / "trial_metrics.csv")
    grouped = trials.groupby(["trial_id", "condition_id"])
    assert (grouped["dataset_id"].nunique() == 1).all()
    assert (grouped["outlier_indices"].nunique(dropna=False) == 1).all()
    assert (grouped["outlier_values_m_s"].nunique(dropna=False) == 1).all()

    deduplicated = trials.drop_duplicates(["trial_id", "condition_id"])
    for _, trial in deduplicated.groupby("trial_id"):
        by_condition = trial.set_index("condition_id")
        np.testing.assert_array_equal(
            np.fromstring(
                by_condition.loc[
                    "isolated_mixed_r0.10_m5", "outlier_values_m_s"
                ],
                sep=" ",
            ),
            np.fromstring(
                by_condition.loc[
                    "contiguous_mixed_r0.10_m5", "outlier_values_m_s"
                ],
                sep=" ",
            ),
        )
        np.testing.assert_array_equal(
            np.fromstring(
                by_condition.loc[
                    "isolated_same_r0.10_m5", "outlier_values_m_s"
                ],
                sep=" ",
            ),
            np.fromstring(
                by_condition.loc[
                    "contiguous_same_r0.10_m5", "outlier_values_m_s"
                ],
                sep=" ",
            ),
        )
        for temporal in ("isolated", "contiguous"):
            mixed = by_condition.loc[f"{temporal}_mixed_r0.10_m5"]
            same = by_condition.loc[f"{temporal}_same_r0.10_m5"]
            assert mixed["outlier_indices"] == same["outlier_indices"]
            np.testing.assert_allclose(
                np.abs(np.fromstring(mixed["outlier_values_m_s"], sep=" ")),
                np.abs(np.fromstring(same["outlier_values_m_s"], sep=" ")),
            )


def test_formal_seed_splits_and_same_sign_balance() -> None:
    manifest = pd.read_json(FORMAL / "seed_manifest.json")
    validation = manifest.loc[manifest["split"] == "validation"]
    test = manifest.loc[manifest["split"] == "test"]
    assert set(validation["simulation_seed"]).isdisjoint(test["simulation_seed"])
    assert set(validation["corruption_seed"]).isdisjoint(test["corruption_seed"])
    assert test["same_sign_polarity"].value_counts().to_dict() == {1: 25, -1: 25}


def test_formal_decomposition_and_anchor_tolerances() -> None:
    trials = pd.read_csv(FORMAL / "trial_metrics.csv")
    assert trials["displacement_identity_max_error_m"].max() < 1e-10

    prior = pd.read_csv(FORMAL / "position_prior_results.csv")
    assert prior["max_position_translation_error_m"].max() < 2e-9
    assert prior["max_velocity_change_m_s"].max() < 1e-9
    assert prior["bias_change_m_s2"].abs().max() < 1e-10


def test_aggregate_counts_and_run_summary_are_consistent() -> None:
    aggregate = pd.read_csv(FORMAL / "aggregate_metrics.csv")
    assert set(aggregate["successful_count"]) == {50}
    assert set(aggregate["failure_count"]) == {0}
    summary = json.loads(
        (FORMAL / "formal_run_summary.json").read_text(encoding="utf-8")
    )
    assert summary["total_solver_calls"] == 7_633
    assert summary["formal_failures"] == 0
    assert summary["validation_failures"] == 0

