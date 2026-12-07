"""Tests for project metrics and the displacement diagnostic."""

from dataclasses import replace

import numpy as np

from src.config import ProjectConfig
from src.estimators import EstimatorResult, estimate
from src.metrics import (
    compute_metrics,
    displacement_diagnostic,
    relative_displacement_error,
    root_mean_square,
)
from src.simulation import generate_simulation


def test_metric_definitions_on_known_arrays() -> None:
    assert root_mean_square(np.array([3.0, 4.0])) == np.sqrt(12.5)
    truth = np.array([2.0, 3.0, 5.0])
    estimate_position = np.array([3.0, 5.0, 8.0])
    expected_relative = np.array([0.0, 1.0, 2.0])
    np.testing.assert_array_equal(
        relative_displacement_error(estimate_position, truth),
        expected_relative,
    )


def test_compute_metrics_reports_absolute_relative_and_bias_errors() -> None:
    config = replace(ProjectConfig(), duration_s=0.2)
    simulation = generate_simulation(config)
    position = simulation.true_position_m + np.array([1.0, 2.0, 3.0])
    velocity = simulation.true_velocity_m_s + np.array([0.1, -0.1, 0.2])
    dummy = EstimatorResult(
        position_m=position,
        velocity_m_s=velocity,
        bias_m_s2=simulation.true_bias_m_s2 + 0.03,
        objective_value=4.0,
        solver_status="optimal",
        solver_time_s=0.01,
        wall_time_s=0.02,
        process_residual=np.zeros((config.motion_intervals, 2)),
        normalized_observation_residual=np.zeros(config.state_samples),
        loss_type="quadratic",
        dcp_compliant=True,
    )
    metrics = compute_metrics(dummy, simulation)
    np.testing.assert_allclose(
        metrics["velocity_rmse_m_s"],
        np.sqrt((0.1**2 + 0.1**2 + 0.2**2) / 3),
    )
    np.testing.assert_allclose(
        metrics["absolute_position_rmse_m"],
        np.sqrt((1.0**2 + 2.0**2 + 3.0**2) / 3),
    )
    np.testing.assert_allclose(
        metrics["relative_displacement_rmse_m"],
        np.sqrt((0.0**2 + 1.0**2 + 2.0**2) / 3),
    )
    np.testing.assert_allclose(metrics["endpoint_displacement_error_m"], 2.0)
    np.testing.assert_allclose(metrics["bias_error_m_s2"], 0.03)


def test_displacement_decomposition_holds_for_estimator_output() -> None:
    config = replace(ProjectConfig(), duration_s=1.0)
    simulation = generate_simulation(config)
    result = estimate(
        simulation.acceleration_measurements_m_s2,
        simulation.scenarios["isolated"].velocity_observations,
        config,
        "huber",
    )
    diagnostic = displacement_diagnostic(result, simulation, config)
    assert diagnostic.max_identity_error_m < 1e-10
    np.testing.assert_allclose(
        diagnostic.predicted_relative_error_m,
        diagnostic.actual_relative_error_m,
        atol=1e-10,
    )
