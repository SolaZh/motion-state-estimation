"""Focused verification for the Phase 3A formal experiment machinery."""

from dataclasses import replace

import numpy as np
import pandas as pd

from src.config import ProjectConfig
from src.estimators import estimate
from src.formal_config import (
    FormalExperimentConfig,
    create_seed_manifest,
    profile_by_id,
)
from src.formal_experiments import formal_conditions
from src.formal_statistics import (
    aggregate_formal_metrics,
    rank_disagreement_frequency,
    summarize_validation,
)
from src.simulation import build_corruption_basis, build_corruption_scenario


def test_seed_manifest_has_disjoint_splits_and_balanced_polarities() -> None:
    config = FormalExperimentConfig()
    manifest = pd.DataFrame.from_records(create_seed_manifest(config))
    validation = manifest.loc[manifest["split"] == "validation"]
    test = manifest.loc[manifest["split"] == "test"]
    assert len(validation) == 20
    assert len(test) == 50
    assert set(validation["simulation_seed"]).isdisjoint(test["simulation_seed"])
    assert set(validation["corruption_seed"]).isdisjoint(test["corruption_seed"])
    assert 1505 not in set(manifest["simulation_seed"])
    assert 1506 not in set(manifest["corruption_seed"])
    assert test["same_sign_polarity"].value_counts().to_dict() == {1: 25, -1: 25}
    assert validation["same_sign_polarity"].value_counts().to_dict() == {
        1: 10,
        -1: 10,
    }


def test_acceleration_profile_schedule_is_reproducible() -> None:
    config = FormalExperimentConfig()
    first = create_seed_manifest(config)
    second = create_seed_manifest(config)
    assert first == second
    time = np.arange(200) * 0.1
    original = profile_by_id("original").evaluate(time)
    expected = 0.5 * np.sin(0.6 * time) + 0.2 * np.cos(1.2 * time)
    np.testing.assert_allclose(original, expected)


def test_formal_conditions_are_unique_and_reuse_overlaps() -> None:
    conditions = formal_conditions()
    identifiers = [condition.condition_id for condition in conditions]
    assert len(conditions) == 19
    assert len(set(identifiers)) == 19
    assert identifiers.count("gaussian") == 1
    assert identifiers.count("isolated_mixed_r0.10_m5") == 1
    assert identifiers.count("contiguous_mixed_r0.10_m5") == 1


def test_corruption_basis_matches_temporal_and_sign_conditions() -> None:
    rng = np.random.default_rng(12345)
    basis = build_corruption_basis(rng, sample_count=201, max_count=60)
    nominal = np.linspace(-1.0, 1.0, 201)
    isolated_mixed = build_corruption_scenario(
        nominal,
        basis,
        name="isolated_mixed",
        count=20,
        magnitude_m_s=0.5,
        temporal_pattern="isolated",
        sign_pattern="mixed",
    )
    contiguous_mixed = build_corruption_scenario(
        nominal,
        basis,
        name="contiguous_mixed",
        count=20,
        magnitude_m_s=0.5,
        temporal_pattern="contiguous",
        sign_pattern="mixed",
    )
    assert np.all(np.diff(isolated_mixed.outlier_indices) > 1)
    assert np.all(np.diff(contiguous_mixed.outlier_indices) == 1)
    np.testing.assert_array_equal(
        isolated_mixed.outliers[isolated_mixed.outlier_indices],
        contiguous_mixed.outliers[contiguous_mixed.outlier_indices],
    )
    assert np.sum(isolated_mixed.outliers > 0.0) == 10
    assert np.sum(isolated_mixed.outliers < 0.0) == 10

    isolated_same = build_corruption_scenario(
        nominal,
        basis,
        name="isolated_same",
        count=20,
        magnitude_m_s=0.5,
        temporal_pattern="isolated",
        sign_pattern="same",
        same_sign_polarity=-1,
    )
    np.testing.assert_array_equal(
        isolated_same.outlier_indices,
        isolated_mixed.outlier_indices,
    )
    assert np.all(isolated_same.outliers[isolated_same.outlier_mask] == -0.5)


def test_corruption_counts_follow_declared_rounding() -> None:
    basis = build_corruption_basis(
        np.random.default_rng(10),
        sample_count=201,
        max_count=60,
    )
    nominal = np.zeros(201)
    for fraction, expected in ((0.0, 0), (0.05, 10), (0.10, 20), (0.20, 40), (0.30, 60)):
        count = round(fraction * 201)
        scenario = build_corruption_scenario(
            nominal,
            basis,
            name=f"r{fraction}",
            count=count,
            magnitude_m_s=0.5,
            temporal_pattern="none" if count == 0 else "isolated",
            sign_pattern="none" if count == 0 else "mixed",
        )
        assert scenario.outlier_indices.size == expected


def test_validation_selection_uses_equal_scenario_mean() -> None:
    config = replace(
        FormalExperimentConfig(),
        lambda_candidates=(0.1, 1.0),
        huber_kappa_candidates=(0.5, 1.5),
    )
    rows: list[dict[str, object]] = []
    scenarios = ("g", "im", "cm", "is", "cs")
    configurations = (
        ("q01", "quadratic", 0.1, np.nan, 2.0),
        ("q1", "quadratic", 1.0, np.nan, 1.0),
        ("l01", "l1", 0.1, np.nan, 0.8),
        ("l1", "l1", 1.0, np.nan, 1.2),
        ("h0105", "huber", 0.1, 0.5, 1.3),
        ("h0115", "huber", 0.1, 1.5, 1.1),
        ("h105", "huber", 1.0, 0.5, 0.7),
        ("h115", "huber", 1.0, 1.5, 0.9),
    )
    for config_id, loss, lambda_obs, kappa, score in configurations:
        for scenario in scenarios:
            rows.append(
                {
                    "estimator_config_id": config_id,
                    "loss": loss,
                    "lambda_obs": lambda_obs,
                    "kappa": kappa,
                    "scenario": scenario,
                    "solver_status": "optimal",
                    "velocity_rmse_m_s": score,
                    "relative_displacement_rmse_m": 2.0 * score,
                    "endpoint_displacement_error_m": 3.0 * score,
                }
            )
    _, selected = summarize_validation(pd.DataFrame(rows), config)
    assert selected["quadratic"]["lambda_obs"] == 1.0
    assert selected["l1"]["lambda_obs"] == 0.1
    assert selected["huber"]["lambda_obs"] == 1.0
    assert selected["huber"]["kappa"] == 0.5


def test_formal_aggregation_and_rank_disagreement() -> None:
    config = replace(FormalExperimentConfig(), bootstrap_resamples=100)
    rows: list[dict[str, object]] = []
    values = {
        "quadratic": (3.0, 1.0),
        "l1": (1.0, 2.0),
        "huber": (2.0, 3.0),
    }
    for trial_index in range(2):
        for loss, (velocity, displacement) in values.items():
            rows.append(
                {
                    "trial_id": f"t{trial_index}",
                    "condition_id": "c",
                    "loss": loss,
                    "solver_status": "optimal",
                    "velocity_rmse_m_s": velocity + trial_index,
                    "absolute_position_rmse_m": displacement,
                    "relative_displacement_rmse_m": displacement,
                    "endpoint_displacement_error_m": displacement,
                    "bias_absolute_error_m_s2": 0.1,
                }
            )
    frame = pd.DataFrame(rows)
    aggregate = aggregate_formal_metrics(frame, config)
    quadratic_velocity = aggregate.loc[
        (aggregate["condition_id"] == "c")
        & (aggregate["loss"] == "quadratic")
        & (aggregate["metric"] == "velocity_rmse_m_s")
    ].iloc[0]
    assert quadratic_velocity["mean"] == 3.5
    disagreement = rank_disagreement_frequency(frame, tolerance=1e-10)
    assert disagreement.loc[0, "rank_disagreement_frequency"] == 1.0


def test_estimator_reports_formal_timing_fields() -> None:
    config = replace(ProjectConfig(), duration_s=0.5)
    acceleration = np.zeros(config.motion_intervals)
    observations = np.zeros(config.state_samples)
    result = estimate(acceleration, observations, config, "quadratic")
    assert result.construction_time_s >= 0.0
    assert result.solver_time_s >= 0.0
    assert result.total_time_s >= result.construction_time_s
    assert result.solver_iterations is not None

