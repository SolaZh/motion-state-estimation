"""Verification tests for synthetic motion and corruption generation."""

from dataclasses import replace

import numpy as np

from src.config import ProjectConfig
from src.simulation import generate_simulation, integrate_motion


def test_constant_acceleration_matches_closed_form() -> None:
    config = replace(
        ProjectConfig(),
        duration_s=1.0,
        true_initial_position_m=1.2,
        true_initial_velocity_m_s=-0.3,
    )
    acceleration_value = 0.4
    acceleration = np.full(config.motion_intervals, acceleration_value)
    discrepancy = np.zeros((config.motion_intervals, 2))
    state = integrate_motion(acceleration, discrepancy, config)
    time = np.arange(config.state_samples) * config.sampling_interval_s
    expected_position = (
        config.true_initial_position_m
        + config.true_initial_velocity_m_s * time
        + 0.5 * acceleration_value * time**2
    )
    expected_velocity = (
        config.true_initial_velocity_m_s + acceleration_value * time
    )
    np.testing.assert_allclose(state[0], expected_position, atol=1e-14)
    np.testing.assert_allclose(state[1], expected_velocity, atol=1e-14)


def test_dimensions_and_effective_covariance_are_correct() -> None:
    config = ProjectConfig()
    data = generate_simulation(config)
    assert data.true_state.shape == (2, 201)
    assert data.true_acceleration_m_s2.shape == (200,)
    assert data.acceleration_measurements_m_s2.shape == (200,)
    assert data.model_discrepancy.shape == (200, 2)
    assert data.velocity_noise_m_s.shape == (201,)
    expected = (
        config.model_discrepancy_covariance
        + config.acceleration_noise_std_m_s2**2
        * np.outer(config.input_vector, config.input_vector)
    )
    np.testing.assert_allclose(config.effective_process_covariance, expected)
    assert np.all(np.linalg.eigvalsh(expected) > 0.0)


def test_simulation_is_reproducible() -> None:
    config = ProjectConfig()
    first = generate_simulation(config)
    second = generate_simulation(config)
    np.testing.assert_array_equal(first.true_state, second.true_state)
    np.testing.assert_array_equal(
        first.acceleration_measurements_m_s2,
        second.acceleration_measurements_m_s2,
    )
    for name in first.scenarios:
        np.testing.assert_array_equal(
            first.scenarios[name].velocity_observations,
            second.scenarios[name].velocity_observations,
        )


def test_empirical_effective_covariance_matches_theory() -> None:
    config = ProjectConfig()
    rng = np.random.default_rng(20261202)
    sample_count = 100_000
    discrepancy = rng.multivariate_normal(
        np.zeros(2),
        config.model_discrepancy_covariance,
        size=sample_count,
    )
    acceleration_noise = rng.normal(
        0.0,
        config.acceleration_noise_std_m_s2,
        size=sample_count,
    )
    effective = (
        discrepancy
        - acceleration_noise[:, None] * config.input_vector[None, :]
    )
    empirical = np.cov(effective, rowvar=False, ddof=1)
    eigenvalues, eigenvectors = np.linalg.eigh(
        config.effective_process_covariance
    )
    inverse_sqrt = (
        eigenvectors
        @ np.diag(1.0 / np.sqrt(eigenvalues))
        @ eigenvectors.T
    )
    whitened = inverse_sqrt @ empirical @ inverse_sqrt
    np.testing.assert_allclose(whitened, np.eye(2), atol=0.02, rtol=0.02)


def test_isolated_and_contiguous_outliers_are_matched() -> None:
    config = ProjectConfig()
    data = generate_simulation(config)
    isolated = data.scenarios["isolated"]
    contiguous = data.scenarios["contiguous"]
    assert isolated.outlier_indices.size == config.outlier_count
    assert contiguous.outlier_indices.size == config.outlier_count
    assert np.all(np.diff(isolated.outlier_indices) > 1)
    assert np.all(np.diff(contiguous.outlier_indices) == 1)
    np.testing.assert_array_equal(
        isolated.outliers[isolated.outlier_indices],
        contiguous.outliers[contiguous.outlier_indices],
    )
    np.testing.assert_array_equal(
        data.scenarios["gaussian"].velocity_observations,
        data.nominal_velocity_observations_m_s,
    )
