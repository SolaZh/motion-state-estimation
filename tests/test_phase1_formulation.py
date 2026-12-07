"""Independent algebra checks for the Phase 1 formulation."""

from __future__ import annotations

import cvxpy as cp
import numpy as np


def _stacked_matrices(
    horizon: int = 4, dt: float = 0.1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return prior, process, and observation maps for a small test problem."""
    state_dim = 2
    variable_dim = state_dim * (horizon + 1) + 1
    bias_index = variable_dim - 1

    transition = np.array([[1.0, dt], [0.0, 1.0]])
    input_map = np.array([0.5 * dt**2, dt])

    prior_map = np.zeros((3, variable_dim))
    prior_map[0, 0] = 1.0 / 2.0
    prior_map[1, 1] = 1.0 / 0.4
    prior_map[2, bias_index] = 1.0 / 0.3

    process_map = np.zeros((state_dim * horizon, variable_dim))
    for step in range(horizon):
        rows = slice(state_dim * step, state_dim * (step + 1))
        current = slice(state_dim * step, state_dim * (step + 1))
        following = slice(state_dim * (step + 1), state_dim * (step + 2))
        process_map[rows, current] = -transition
        process_map[rows, following] = np.eye(state_dim)
        process_map[rows, bias_index] = input_map

    observation_map = np.zeros((horizon + 1, variable_dim))
    for step in range(horizon + 1):
        observation_map[step, state_dim * step + 1] = 1.0 / 0.2

    return prior_map, process_map, observation_map


def test_full_prior_removes_translation_nullspace() -> None:
    prior_map, process_map, _ = _stacked_matrices()
    variable_dim = prior_map.shape[1]
    weighted_joint_map = np.vstack((prior_map, process_map))

    translation = np.zeros(variable_dim)
    translation[0:-1:2] = 1.0

    assert np.linalg.matrix_rank(weighted_joint_map) == variable_dim

    prior_without_position = prior_map[1:, :]
    unanchored_map = np.vstack((prior_without_position, process_map))
    assert np.linalg.matrix_rank(unanchored_map) == variable_dim - 1
    np.testing.assert_allclose(unanchored_map @ translation, 0.0, atol=1e-12)


def test_qp_expansion_matches_sum_of_squares() -> None:
    rng = np.random.default_rng(1505)
    prior_map, process_map, observation_map = _stacked_matrices()
    variable_dim = prior_map.shape[1]

    prior_target = rng.normal(size=prior_map.shape[0])
    process_target = rng.normal(size=process_map.shape[0])
    observation_target = rng.normal(size=observation_map.shape[0])
    process_weight = np.kron(
        np.eye(process_map.shape[0] // 2),
        np.array([[3.0, 0.4], [0.4, 2.0]]),
    )
    observation_weight = 1.7

    hessian = (
        prior_map.T @ prior_map
        + process_map.T @ process_weight @ process_map
        + observation_weight * observation_map.T @ observation_map
    )
    linear = (
        -prior_map.T @ prior_target
        - process_map.T @ process_weight @ process_target
        - observation_weight * observation_map.T @ observation_target
    )
    constant = (
        0.5 * prior_target @ prior_target
        + 0.5 * process_target @ process_weight @ process_target
        + 0.5 * observation_weight * observation_target @ observation_target
    )

    for _ in range(5):
        z = rng.normal(size=variable_dim)
        original = (
            0.5 * np.linalg.norm(prior_map @ z - prior_target) ** 2
            + 0.5
            * (process_map @ z - process_target)
            @ process_weight
            @ (process_map @ z - process_target)
            + 0.5
            * observation_weight
            * np.linalg.norm(observation_target - observation_map @ z) ** 2
        )
        expanded = 0.5 * z @ hessian @ z + linear @ z + constant
        np.testing.assert_allclose(original, expanded, rtol=1e-12, atol=1e-12)


def test_huber_outlier_envelope_matches_piecewise_definition() -> None:
    threshold = 1.35
    residual = np.linspace(-4.0, 4.0, 1001)
    outlier = np.sign(residual) * np.maximum(np.abs(residual) - threshold, 0.0)
    envelope = 0.5 * (residual - outlier) ** 2 + threshold * np.abs(outlier)
    piecewise = np.where(
        np.abs(residual) <= threshold,
        0.5 * residual**2,
        threshold * np.abs(residual) - 0.5 * threshold**2,
    )
    np.testing.assert_allclose(envelope, piecewise, rtol=1e-13, atol=1e-13)


def test_all_auxiliary_formulations_are_dcp() -> None:
    rng = np.random.default_rng(1505)
    prior_map, process_map, observation_map = _stacked_matrices(horizon=2)
    variable_dim = prior_map.shape[1]
    observation_count = observation_map.shape[0]

    prior_target = rng.normal(size=prior_map.shape[0])
    process_target = rng.normal(size=process_map.shape[0])
    observation_target = rng.normal(size=observation_count)

    z = cp.Variable(variable_dim)
    shared = (
        0.5 * cp.sum_squares(prior_map @ z - prior_target)
        + 0.5 * cp.sum_squares(process_map @ z - process_target)
    )
    residual = observation_target - observation_map @ z

    quadratic = cp.Problem(cp.Minimize(shared + 0.5 * cp.sum_squares(residual)))

    epigraph = cp.Variable(observation_count, nonneg=True)
    absolute = cp.Problem(
        cp.Minimize(shared + cp.sum(epigraph)),
        [-epigraph <= residual, residual <= epigraph],
    )

    outlier = cp.Variable(observation_count)
    magnitude = cp.Variable(observation_count, nonneg=True)
    huber = cp.Problem(
        cp.Minimize(
            shared
            + 0.5 * cp.sum_squares(residual - outlier)
            + 1.35 * cp.sum(magnitude)
        ),
        [-magnitude <= outlier, outlier <= magnitude],
    )

    assert quadratic.is_dcp()
    assert absolute.is_dcp()
    assert huber.is_dcp()


def test_cvxpy_huber_atom_requires_one_half_factor() -> None:
    threshold = 1.35
    residual = np.linspace(-4.0, 4.0, 1001)
    expected = np.where(
        np.abs(residual) <= threshold,
        0.5 * residual**2,
        threshold * np.abs(residual) - 0.5 * threshold**2,
    )
    cvxpy_value = (0.5 * cp.huber(residual, threshold)).value
    np.testing.assert_allclose(cvxpy_value, expected, rtol=1e-13, atol=1e-13)


def test_independent_linear_solve_matches_cvxpy_quadratic_estimator() -> None:
    rng = np.random.default_rng(1505)
    prior_map, process_map, observation_map = _stacked_matrices(horizon=3)
    variable_dim = prior_map.shape[1]

    prior_target = rng.normal(size=prior_map.shape[0])
    process_target = rng.normal(size=process_map.shape[0])
    observation_target = rng.normal(size=observation_map.shape[0])
    process_weight = np.kron(
        np.eye(process_map.shape[0] // 2),
        np.array([[3.0, 0.4], [0.4, 2.0]]),
    )
    observation_weight = 1.7

    hessian = (
        prior_map.T @ prior_map
        + process_map.T @ process_weight @ process_map
        + observation_weight * observation_map.T @ observation_map
    )
    right_hand_side = (
        prior_map.T @ prior_target
        + process_map.T @ process_weight @ process_target
        + observation_weight * observation_map.T @ observation_target
    )
    independent_solution = np.linalg.solve(hessian, right_hand_side)

    z = cp.Variable(variable_dim)
    objective = (
        0.5 * cp.sum_squares(prior_map @ z - prior_target)
        + 0.5
        * cp.quad_form(
            process_map @ z - process_target,
            process_weight,
        )
        + 0.5
        * observation_weight
        * cp.sum_squares(observation_target - observation_map @ z)
    )
    problem = cp.Problem(cp.Minimize(objective))
    problem.solve(solver="OSQP")

    assert problem.status == cp.OPTIMAL
    np.testing.assert_allclose(
        z.value, independent_solution, rtol=1e-6, atol=1e-7
    )
    np.testing.assert_allclose(
        hessian @ independent_solution,
        right_hand_side,
        rtol=1e-11,
        atol=1e-11,
    )


def test_position_prior_mean_variance_and_hard_anchor_invariance() -> None:
    rng = np.random.default_rng(1505)
    horizon = 4
    _, process_map, observation_map = _stacked_matrices(horizon=horizon)
    variable_dim = process_map.shape[1]
    bias_index = variable_dim - 1
    position_indices = np.arange(0, bias_index, 2)
    velocity_and_bias_indices = np.setdiff1d(
        np.arange(variable_dim), position_indices
    )

    process_target = rng.normal(size=process_map.shape[0])
    observation_target = rng.normal(size=observation_map.shape[0])
    process_weight = np.kron(
        np.eye(horizon),
        np.array([[3.0, 0.4], [0.4, 2.0]]),
    )
    observation_weight = 1.7

    def assemble_and_solve(
        position_mean: float, position_sigma: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        prior_map = np.zeros((3, variable_dim))
        prior_map[0, 0] = 1.0 / position_sigma
        prior_map[1, 1] = 1.0 / 0.4
        prior_map[2, bias_index] = 1.0 / 0.3
        prior_target = np.array(
            [position_mean / position_sigma, -0.2 / 0.4, 0.05 / 0.3]
        )
        hessian = (
            prior_map.T @ prior_map
            + process_map.T @ process_weight @ process_map
            + observation_weight * observation_map.T @ observation_map
        )
        right_hand_side = (
            prior_map.T @ prior_target
            + process_map.T @ process_weight @ process_target
            + observation_weight * observation_map.T @ observation_target
        )
        return np.linalg.solve(hessian, right_hand_side), hessian, right_hand_side

    position_mean = 2.4
    tight_solution, _, _ = assemble_and_solve(position_mean, 0.2)
    loose_solution, soft_hessian, soft_rhs = assemble_and_solve(
        position_mean, 20.0
    )

    np.testing.assert_allclose(tight_solution, loose_solution, atol=2e-10)
    np.testing.assert_allclose(loose_solution[0], position_mean, atol=2e-10)

    mean_shift = -1.25
    shifted_solution, _, _ = assemble_and_solve(
        position_mean + mean_shift, 20.0
    )
    np.testing.assert_allclose(
        shifted_solution[position_indices] - loose_solution[position_indices],
        mean_shift,
        atol=2e-10,
    )
    np.testing.assert_allclose(
        shifted_solution[velocity_and_bias_indices],
        loose_solution[velocity_and_bias_indices],
        atol=2e-10,
    )
    np.testing.assert_allclose(
        shifted_solution[position_indices] - shifted_solution[0],
        loose_solution[position_indices] - loose_solution[0],
        atol=2e-10,
    )

    free_indices = np.arange(1, variable_dim)
    hard_solution = np.empty(variable_dim)
    hard_solution[0] = position_mean
    hard_solution[free_indices] = np.linalg.solve(
        soft_hessian[np.ix_(free_indices, free_indices)],
        soft_rhs[free_indices]
        - soft_hessian[np.ix_(free_indices, [0])].ravel() * position_mean,
    )
    np.testing.assert_allclose(hard_solution, loose_solution, atol=2e-10)


def test_process_residual_corrects_trapezoidal_drift_identity() -> None:
    rng = np.random.default_rng(1505)
    horizon = 8
    dt = 0.1

    true_velocity = rng.normal(size=horizon + 1)
    true_position = np.empty(horizon + 1)
    true_position[0] = -0.7
    true_position[1:] = true_position[0] + np.cumsum(
        0.5 * dt * (true_velocity[:-1] + true_velocity[1:])
    )

    estimated_position = rng.normal(size=horizon + 1)
    estimated_velocity = rng.normal(size=horizon + 1)
    estimated_input = rng.normal(size=horizon)

    position_residual = (
        estimated_position[1:]
        - estimated_position[:-1]
        - dt * estimated_velocity[:-1]
        - 0.5 * dt**2 * estimated_input
    )
    velocity_residual = (
        estimated_velocity[1:]
        - estimated_velocity[:-1]
        - dt * estimated_input
    )
    residual_correction = position_residual - 0.5 * dt * velocity_residual

    velocity_error = estimated_velocity - true_velocity
    trapezoidal_error_increment = 0.5 * dt * (
        velocity_error[:-1] + velocity_error[1:]
    )
    predicted_relative_error = np.concatenate(
        (
            np.array([0.0]),
            np.cumsum(trapezoidal_error_increment + residual_correction),
        )
    )
    actual_relative_error = (
        estimated_position - estimated_position[0]
    ) - (true_position - true_position[0])

    np.testing.assert_allclose(
        predicted_relative_error,
        actual_relative_error,
        rtol=1e-12,
        atol=1e-12,
    )
