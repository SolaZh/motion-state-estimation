"""Numerical verification of the shared estimator implementations."""

from dataclasses import replace

import numpy as np

from src.config import ProjectConfig
from src.estimators import (
    build_estimator_problem,
    estimate,
    estimate_quadratic_wls,
    evaluate_objective,
)
from src.simulation import acceleration_profile, generate_simulation, integrate_motion


def _small_config() -> ProjectConfig:
    return replace(
        ProjectConfig(),
        duration_s=1.0,
        solver_eps_abs=1e-9,
        solver_eps_rel=1e-9,
    )


def _noiseless_data(
    config: ProjectConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    acceleration = acceleration_profile(
        np.arange(config.motion_intervals) * config.sampling_interval_s
    )
    state = integrate_motion(
        acceleration,
        np.zeros((config.motion_intervals, 2)),
        config,
    )
    acceleration_measurement = (
        acceleration + config.true_acceleration_bias_m_s2
    )
    velocity_observation = state[1].copy()
    return state, acceleration_measurement, velocity_observation


def test_all_estimators_are_dcp_and_recover_noiseless_trajectory() -> None:
    base = _small_config()
    config = replace(
        base,
        prior_position_mean_m=base.true_initial_position_m,
        prior_velocity_mean_m_s=base.true_initial_velocity_m_s,
        prior_bias_mean_m_s2=base.true_acceleration_bias_m_s2,
    )
    truth, acceleration, observation = _noiseless_data(config)
    for loss_type in ("quadratic", "l1", "huber"):
        problem = build_estimator_problem(
            acceleration,
            observation,
            config,
            loss_type,
        )
        assert problem.problem.is_dcp()
        result = estimate(acceleration, observation, config, loss_type)
        assert result.solver_status == "optimal"
        np.testing.assert_allclose(result.position_m, truth[0], atol=2e-6)
        np.testing.assert_allclose(result.velocity_m_s, truth[1], atol=2e-6)
        np.testing.assert_allclose(
            result.bias_m_s2,
            config.true_acceleration_bias_m_s2,
            atol=2e-6,
        )


def test_quadratic_cvxpy_matches_independent_wls() -> None:
    config = _small_config()
    data = generate_simulation(config)
    observations = data.scenarios["gaussian"].velocity_observations
    cvxpy_result = estimate(
        data.acceleration_measurements_m_s2,
        observations,
        config,
        "quadratic",
    )
    wls_result = estimate_quadratic_wls(
        data.acceleration_measurements_m_s2,
        observations,
        config,
    )
    np.testing.assert_allclose(
        cvxpy_result.position_m,
        wls_result.position_m,
        rtol=2e-6,
        atol=2e-7,
    )
    np.testing.assert_allclose(
        cvxpy_result.velocity_m_s,
        wls_result.velocity_m_s,
        rtol=2e-6,
        atol=2e-7,
    )
    np.testing.assert_allclose(
        cvxpy_result.bias_m_s2,
        wls_result.bias_m_s2,
        rtol=2e-6,
        atol=2e-7,
    )
    np.testing.assert_allclose(
        cvxpy_result.objective_value,
        wls_result.objective_value,
        rtol=2e-7,
        atol=2e-8,
    )


def test_direct_and_auxiliary_huber_are_equivalent() -> None:
    config = _small_config()
    data = generate_simulation(config)
    observations = data.scenarios["isolated"].velocity_observations
    direct = estimate(
        data.acceleration_measurements_m_s2,
        observations,
        config,
        "huber",
    )
    auxiliary = estimate(
        data.acceleration_measurements_m_s2,
        observations,
        config,
        "huber",
        huber_auxiliary=True,
    )
    np.testing.assert_allclose(direct.position_m, auxiliary.position_m, atol=2e-6)
    np.testing.assert_allclose(direct.velocity_m_s, auxiliary.velocity_m_s, atol=2e-6)
    np.testing.assert_allclose(direct.bias_m_s2, auxiliary.bias_m_s2, atol=2e-6)
    np.testing.assert_allclose(
        direct.objective_value,
        auxiliary.objective_value,
        rtol=2e-6,
        atol=2e-7,
    )


def test_position_prior_mean_translates_only_position() -> None:
    config = _small_config()
    data = generate_simulation(config)
    observations = data.scenarios["gaussian"].velocity_observations
    baseline = estimate(
        data.acceleration_measurements_m_s2,
        observations,
        config,
        "quadratic",
    )
    shift = 1.75
    shifted_config = replace(
        config,
        prior_position_mean_m=config.prior_position_mean_m + shift,
    )
    shifted = estimate(
        data.acceleration_measurements_m_s2,
        observations,
        shifted_config,
        "quadratic",
    )
    np.testing.assert_allclose(
        shifted.position_m - baseline.position_m,
        shift,
        atol=2e-6,
    )
    np.testing.assert_allclose(
        shifted.velocity_m_s,
        baseline.velocity_m_s,
        atol=2e-6,
    )
    np.testing.assert_allclose(shifted.bias_m_s2, baseline.bias_m_s2, atol=2e-6)


def test_finite_position_prior_variance_does_not_change_point_estimate() -> None:
    config = _small_config()
    data = generate_simulation(config)
    observations = data.scenarios["gaussian"].velocity_observations
    tight = estimate(
        data.acceleration_measurements_m_s2,
        observations,
        replace(config, prior_position_std_m=0.1),
        "quadratic",
    )
    loose = estimate(
        data.acceleration_measurements_m_s2,
        observations,
        replace(config, prior_position_std_m=10.0),
        "quadratic",
    )
    np.testing.assert_allclose(tight.position_m, loose.position_m, atol=3e-6)
    np.testing.assert_allclose(tight.velocity_m_s, loose.velocity_m_s, atol=3e-6)
    np.testing.assert_allclose(tight.bias_m_s2, loose.bias_m_s2, atol=3e-6)


def test_soft_prior_and_hard_anchor_have_same_point_estimate() -> None:
    config = _small_config()
    data = generate_simulation(config)
    observations = data.scenarios["gaussian"].velocity_observations
    soft = estimate(
        data.acceleration_measurements_m_s2,
        observations,
        config,
        "quadratic",
    )
    hard = estimate(
        data.acceleration_measurements_m_s2,
        observations,
        config,
        "quadratic",
        hard_position_anchor=True,
    )
    np.testing.assert_allclose(soft.position_m, hard.position_m, atol=2e-6)
    np.testing.assert_allclose(soft.velocity_m_s, hard.velocity_m_s, atol=2e-6)
    np.testing.assert_allclose(soft.bias_m_s2, hard.bias_m_s2, atol=2e-6)


def test_removing_position_prior_restores_translation_ambiguity() -> None:
    config = _small_config()
    data = generate_simulation(config)
    observations = data.scenarios["gaussian"].velocity_observations
    estimate_with_anchor = estimate(
        data.acceleration_measurements_m_s2,
        observations,
        config,
        "quadratic",
    )
    baseline = evaluate_objective(
        estimate_with_anchor.position_m,
        estimate_with_anchor.velocity_m_s,
        estimate_with_anchor.bias_m_s2,
        data.acceleration_measurements_m_s2,
        observations,
        config,
        "quadratic",
        include_position_prior=False,
    )
    shifted = evaluate_objective(
        estimate_with_anchor.position_m + 3.0,
        estimate_with_anchor.velocity_m_s,
        estimate_with_anchor.bias_m_s2,
        data.acceleration_measurements_m_s2,
        observations,
        config,
        "quadratic",
        include_position_prior=False,
    )
    np.testing.assert_allclose(baseline, shifted, rtol=0.0, atol=1e-10)
