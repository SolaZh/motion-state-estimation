"""Shared CVXPY estimators and an independent weighted least-squares solve."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import cvxpy as cp
import numpy as np
from numpy.typing import NDArray
from scipy import linalg

from .config import ProjectConfig


FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
LossType = Literal["quadratic", "l1", "huber"]


@dataclass(frozen=True)
class EstimatorResult:
    """Numerical output returned by every estimator implementation."""

    position_m: FloatArray
    velocity_m_s: FloatArray
    bias_m_s2: float
    objective_value: float
    solver_status: str
    solver_time_s: float
    wall_time_s: float
    process_residual: FloatArray
    normalized_observation_residual: FloatArray
    loss_type: str
    dcp_compliant: bool
    construction_time_s: float = float("nan")
    total_time_s: float = float("nan")
    solver_iterations: int | None = None


@dataclass(frozen=True)
class EstimatorProblem:
    """CVXPY objects retained for DCP and equivalence verification."""

    problem: cp.Problem
    state: cp.Variable
    bias: cp.Variable
    process_residual: cp.Expression
    observation_residual: cp.Expression
    observation_indices: NDArray[np.int64]
    auxiliary_outlier: cp.Variable | None


def _validate_inputs(
    acceleration: FloatArray,
    velocity_observations: FloatArray,
    config: ProjectConfig,
) -> None:
    if acceleration.shape != (config.motion_intervals,):
        raise ValueError(
            f"acceleration must have shape ({config.motion_intervals},)"
        )
    if velocity_observations.shape != (config.state_samples,):
        raise ValueError(
            f"velocity_observations must have shape ({config.state_samples},)"
        )


def build_estimator_problem(
    acceleration: FloatArray,
    velocity_observations: FloatArray,
    config: ProjectConfig,
    loss_type: LossType,
    *,
    lambda_obs: float | None = None,
    kappa: float | None = None,
    observation_mask: BoolArray | None = None,
    huber_auxiliary: bool = False,
    include_position_prior: bool = True,
    hard_position_anchor: bool = False,
) -> EstimatorProblem:
    """Construct the common estimator with one selected observation loss."""

    acceleration = np.asarray(acceleration, dtype=float)
    velocity_observations = np.asarray(velocity_observations, dtype=float)
    _validate_inputs(acceleration, velocity_observations, config)

    if lambda_obs is None:
        lambda_obs = config.observation_weight
    if kappa is None:
        kappa = config.huber_threshold
    if lambda_obs <= 0 or kappa <= 0:
        raise ValueError("lambda_obs and kappa must be positive")

    if observation_mask is None:
        observation_mask = np.isfinite(velocity_observations)
    else:
        observation_mask = np.asarray(observation_mask, dtype=bool)
        if observation_mask.shape != (config.state_samples,):
            raise ValueError("observation_mask has the wrong shape")
        observation_mask = observation_mask & np.isfinite(velocity_observations)
    observation_indices = np.flatnonzero(observation_mask).astype(np.int64)
    if observation_indices.size == 0:
        raise ValueError("At least one velocity observation is required")

    state = cp.Variable((2, config.state_samples), name="state")
    bias = cp.Variable(name="bias")

    corrected_acceleration = cp.reshape(
        acceleration - bias,
        (1, config.motion_intervals),
        order="C",
    )
    process_residual = (
        state[:, 1:]
        - config.transition_matrix @ state[:, :-1]
        - config.input_vector[:, None] @ corrected_acceleration
    )
    process_inverse = np.linalg.inv(config.effective_process_covariance)
    process_whitener = np.linalg.cholesky(process_inverse).T

    prior_terms: list[cp.Expression] = [
        0.5
        * cp.square(
            (state[1, 0] - config.prior_velocity_mean_m_s)
            / config.prior_velocity_std_m_s
        ),
        0.5
        * cp.square(
            (bias - config.prior_bias_mean_m_s2)
            / config.prior_bias_std_m_s2
        ),
    ]
    constraints: list[cp.Constraint] = []
    if hard_position_anchor:
        constraints.append(state[0, 0] == config.prior_position_mean_m)
    elif include_position_prior:
        prior_terms.insert(
            0,
            0.5
            * cp.square(
                (state[0, 0] - config.prior_position_mean_m)
                / config.prior_position_std_m
            ),
        )

    prior_objective = sum(prior_terms)
    process_objective = 0.5 * cp.sum_squares(
        process_whitener @ process_residual
    )
    observation_residual = (
        velocity_observations[observation_indices]
        - state[1, observation_indices]
    ) / config.velocity_noise_std_m_s

    auxiliary_outlier: cp.Variable | None = None
    if loss_type == "quadratic":
        observation_objective = 0.5 * cp.sum_squares(observation_residual)
    elif loss_type == "l1":
        observation_objective = cp.norm1(observation_residual)
    elif loss_type == "huber" and huber_auxiliary:
        auxiliary_outlier = cp.Variable(
            observation_indices.size,
            name="normalized_outlier",
        )
        observation_objective = (
            0.5 * cp.sum_squares(observation_residual - auxiliary_outlier)
            + kappa * cp.norm1(auxiliary_outlier)
        )
    elif loss_type == "huber":
        observation_objective = 0.5 * cp.sum(
            cp.huber(observation_residual, M=kappa)
        )
    else:
        raise ValueError(f"Unsupported loss_type: {loss_type}")

    objective = cp.Minimize(
        prior_objective
        + process_objective
        + lambda_obs * observation_objective
    )
    return EstimatorProblem(
        problem=cp.Problem(objective, constraints),
        state=state,
        bias=bias,
        process_residual=process_residual,
        observation_residual=observation_residual,
        observation_indices=observation_indices,
        auxiliary_outlier=auxiliary_outlier,
    )


def estimate(
    acceleration: FloatArray,
    velocity_observations: FloatArray,
    config: ProjectConfig,
    loss_type: LossType,
    *,
    lambda_obs: float | None = None,
    kappa: float | None = None,
    observation_mask: BoolArray | None = None,
    huber_auxiliary: bool = False,
    include_position_prior: bool = True,
    hard_position_anchor: bool = False,
) -> EstimatorResult:
    """Solve one estimator through the common CVXPY problem."""

    total_start = perf_counter()
    construction_start = perf_counter()
    artifacts = build_estimator_problem(
        acceleration,
        velocity_observations,
        config,
        loss_type,
        lambda_obs=lambda_obs,
        kappa=kappa,
        observation_mask=observation_mask,
        huber_auxiliary=huber_auxiliary,
        include_position_prior=include_position_prior,
        hard_position_anchor=hard_position_anchor,
    )
    construction_time = perf_counter() - construction_start
    if not artifacts.problem.is_dcp():
        raise ValueError("Estimator problem is not DCP compliant")

    start = perf_counter()
    artifacts.problem.solve(
        solver=config.solver,
        eps_abs=config.solver_eps_abs,
        eps_rel=config.solver_eps_rel,
        max_iter=config.solver_max_iter,
        polishing=True,
        warm_start=False,
        verbose=False,
    )
    wall_time = perf_counter() - start
    if artifacts.problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
        raise RuntimeError(
            f"{loss_type} estimator failed with status "
            f"{artifacts.problem.status}"
        )
    if artifacts.state.value is None or artifacts.bias.value is None:
        raise RuntimeError("Solver returned no primal solution")

    solver_time = artifacts.problem.solver_stats.solve_time
    solver_iterations = artifacts.problem.solver_stats.num_iters
    position = np.asarray(artifacts.state.value[0], dtype=float)
    velocity = np.asarray(artifacts.state.value[1], dtype=float)
    bias_value = float(artifacts.bias.value)
    process_value = np.asarray(artifacts.process_residual.value, dtype=float).T
    observation_value = np.asarray(
        artifacts.observation_residual.value,
        dtype=float,
    )
    total_time = perf_counter() - total_start
    return EstimatorResult(
        position_m=position,
        velocity_m_s=velocity,
        bias_m_s2=bias_value,
        objective_value=float(artifacts.problem.value),
        solver_status=str(artifacts.problem.status),
        solver_time_s=float(solver_time if solver_time is not None else np.nan),
        wall_time_s=wall_time,
        process_residual=process_value,
        normalized_observation_residual=observation_value,
        loss_type=(
            "huber_auxiliary"
            if loss_type == "huber" and huber_auxiliary
            else loss_type
        ),
        dcp_compliant=True,
        construction_time_s=construction_time,
        total_time_s=total_time,
        solver_iterations=(
            int(solver_iterations) if solver_iterations is not None else None
        ),
    )


def _stacked_matrices(
    acceleration: FloatArray,
    velocity_observations: FloatArray,
    config: ProjectConfig,
    observation_mask: BoolArray | None = None,
) -> tuple[
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
]:
    """Assemble P, c, F, g, W, G, and d for weighted least squares."""

    acceleration = np.asarray(acceleration, dtype=float)
    velocity_observations = np.asarray(velocity_observations, dtype=float)
    _validate_inputs(acceleration, velocity_observations, config)
    if observation_mask is None:
        observation_mask = np.isfinite(velocity_observations)
    observation_indices = np.flatnonzero(observation_mask)

    state_dimension = 2
    variable_dimension = state_dimension * config.state_samples + 1
    bias_index = variable_dimension - 1

    p_matrix = np.zeros((3, variable_dimension), dtype=float)
    p_matrix[0, 0] = 1.0 / config.prior_position_std_m
    p_matrix[1, 1] = 1.0 / config.prior_velocity_std_m_s
    p_matrix[2, bias_index] = 1.0 / config.prior_bias_std_m_s2
    c_vector = np.array(
        [
            config.prior_position_mean_m / config.prior_position_std_m,
            config.prior_velocity_mean_m_s / config.prior_velocity_std_m_s,
            config.prior_bias_mean_m_s2 / config.prior_bias_std_m_s2,
        ],
        dtype=float,
    )

    f_matrix = np.zeros(
        (state_dimension * config.motion_intervals, variable_dimension),
        dtype=float,
    )
    g_vector = np.zeros(state_dimension * config.motion_intervals, dtype=float)
    for k in range(config.motion_intervals):
        rows = slice(state_dimension * k, state_dimension * (k + 1))
        current = slice(state_dimension * k, state_dimension * (k + 1))
        following = slice(
            state_dimension * (k + 1),
            state_dimension * (k + 2),
        )
        f_matrix[rows, current] = -config.transition_matrix
        f_matrix[rows, following] = np.eye(state_dimension)
        f_matrix[rows, bias_index] = config.input_vector
        g_vector[rows] = config.input_vector * acceleration[k]

    process_inverse = np.linalg.inv(config.effective_process_covariance)
    w_matrix = np.kron(np.eye(config.motion_intervals), process_inverse)

    g_observation = np.zeros(
        (observation_indices.size, variable_dimension),
        dtype=float,
    )
    for row, k in enumerate(observation_indices):
        g_observation[row, state_dimension * k + 1] = (
            1.0 / config.velocity_noise_std_m_s
        )
    d_vector = (
        velocity_observations[observation_indices]
        / config.velocity_noise_std_m_s
    )
    return (
        p_matrix,
        c_vector,
        f_matrix,
        g_vector,
        w_matrix,
        g_observation,
        d_vector,
    )


def estimate_quadratic_wls(
    acceleration: FloatArray,
    velocity_observations: FloatArray,
    config: ProjectConfig,
    *,
    lambda_obs: float | None = None,
    observation_mask: BoolArray | None = None,
) -> EstimatorResult:
    """Solve the quadratic estimator independently from CVXPY."""

    total_start = perf_counter()
    if lambda_obs is None:
        lambda_obs = config.observation_weight
    construction_start = perf_counter()
    (
        p_matrix,
        c_vector,
        f_matrix,
        g_vector,
        w_matrix,
        g_observation,
        d_vector,
    ) = _stacked_matrices(
        acceleration,
        velocity_observations,
        config,
        observation_mask,
    )
    hessian = (
        p_matrix.T @ p_matrix
        + f_matrix.T @ w_matrix @ f_matrix
        + lambda_obs * g_observation.T @ g_observation
    )
    right_hand_side = (
        p_matrix.T @ c_vector
        + f_matrix.T @ w_matrix @ g_vector
        + lambda_obs * g_observation.T @ d_vector
    )
    construction_time = perf_counter() - construction_start

    start = perf_counter()
    solution = linalg.solve(
        hessian,
        right_hand_side,
        assume_a="pos",
        check_finite=True,
    )
    wall_time = perf_counter() - start
    state_flat = solution[:-1]
    state = state_flat.reshape(config.state_samples, 2).T
    bias = float(solution[-1])
    process_residual_flat = f_matrix @ solution - g_vector
    process_residual = process_residual_flat.reshape(
        config.motion_intervals,
        2,
    )
    normalized_observation_residual = d_vector - g_observation @ solution
    objective = (
        0.5 * np.linalg.norm(p_matrix @ solution - c_vector) ** 2
        + 0.5
        * process_residual_flat
        @ w_matrix
        @ process_residual_flat
        + 0.5
        * lambda_obs
        * np.linalg.norm(normalized_observation_residual) ** 2
    )
    total_time = perf_counter() - total_start
    return EstimatorResult(
        position_m=state[0],
        velocity_m_s=state[1],
        bias_m_s2=bias,
        objective_value=float(objective),
        solver_status="analytical_optimal",
        solver_time_s=wall_time,
        wall_time_s=wall_time,
        process_residual=process_residual,
        normalized_observation_residual=normalized_observation_residual,
        loss_type="quadratic_wls",
        dcp_compliant=True,
        construction_time_s=construction_time,
        total_time_s=total_time,
        solver_iterations=None,
    )


def evaluate_objective(
    position_m: FloatArray,
    velocity_m_s: FloatArray,
    bias_m_s2: float,
    acceleration: FloatArray,
    velocity_observations: FloatArray,
    config: ProjectConfig,
    loss_type: LossType,
    *,
    lambda_obs: float | None = None,
    kappa: float | None = None,
    include_position_prior: bool = True,
) -> float:
    """Evaluate the mathematical objective at explicit numerical values."""

    if lambda_obs is None:
        lambda_obs = config.observation_weight
    if kappa is None:
        kappa = config.huber_threshold
    position_m = np.asarray(position_m, dtype=float)
    velocity_m_s = np.asarray(velocity_m_s, dtype=float)
    state = np.vstack((position_m, velocity_m_s))
    process_residual = (
        state[:, 1:]
        - config.transition_matrix @ state[:, :-1]
        - config.input_vector[:, None]
        * (np.asarray(acceleration, dtype=float) - bias_m_s2)[None, :]
    )
    q_inverse = np.linalg.inv(config.effective_process_covariance)
    process_value = 0.5 * np.einsum(
        "ki,ij,kj->",
        process_residual.T,
        q_inverse,
        process_residual.T,
    )
    prior_value = (
        0.5
        * (
            (velocity_m_s[0] - config.prior_velocity_mean_m_s)
            / config.prior_velocity_std_m_s
        )
        ** 2
        + 0.5
        * (
            (bias_m_s2 - config.prior_bias_mean_m_s2)
            / config.prior_bias_std_m_s2
        )
        ** 2
    )
    if include_position_prior:
        prior_value += 0.5 * (
            (position_m[0] - config.prior_position_mean_m)
            / config.prior_position_std_m
        ) ** 2

    valid = np.isfinite(velocity_observations)
    residual = (
        np.asarray(velocity_observations, dtype=float)[valid]
        - velocity_m_s[valid]
    ) / config.velocity_noise_std_m_s
    if loss_type == "quadratic":
        loss_value = 0.5 * np.sum(residual**2)
    elif loss_type == "l1":
        loss_value = np.sum(np.abs(residual))
    elif loss_type == "huber":
        absolute = np.abs(residual)
        loss_value = np.sum(
            np.where(
                absolute <= kappa,
                0.5 * residual**2,
                kappa * absolute - 0.5 * kappa**2,
            )
        )
    else:
        raise ValueError(f"Unsupported loss_type: {loss_type}")
    return float(prior_value + process_value + lambda_obs * loss_value)
