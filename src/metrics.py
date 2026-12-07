"""Accuracy metrics and displacement-error decomposition diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .config import ProjectConfig
from .estimators import EstimatorResult
from .simulation import SimulationData


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class DisplacementDiagnostic:
    """Terms in the process-residual-corrected displacement identity."""

    actual_relative_error_m: FloatArray
    predicted_relative_error_m: FloatArray
    velocity_accumulation_m: FloatArray
    process_residual_correction_m: FloatArray
    max_identity_error_m: float


def root_mean_square(values: FloatArray) -> float:
    values = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(values**2)))


def relative_displacement_error(
    estimated_position_m: FloatArray,
    true_position_m: FloatArray,
) -> FloatArray:
    estimated = np.asarray(estimated_position_m, dtype=float)
    truth = np.asarray(true_position_m, dtype=float)
    return (estimated - estimated[0]) - (truth - truth[0])


def compute_metrics(
    estimate: EstimatorResult,
    simulation: SimulationData,
) -> dict[str, float | str | bool]:
    velocity_error = estimate.velocity_m_s - simulation.true_velocity_m_s
    position_error = estimate.position_m - simulation.true_position_m
    relative_error = relative_displacement_error(
        estimate.position_m,
        simulation.true_position_m,
    )
    return {
        "velocity_rmse_m_s": root_mean_square(velocity_error),
        "absolute_position_rmse_m": root_mean_square(position_error),
        "relative_displacement_rmse_m": root_mean_square(relative_error),
        "endpoint_displacement_error_m": float(abs(relative_error[-1])),
        "estimated_bias_m_s2": estimate.bias_m_s2,
        "bias_error_m_s2": (
            estimate.bias_m_s2 - simulation.true_bias_m_s2
        ),
        "objective_value": estimate.objective_value,
        "solver_status": estimate.solver_status,
        "solver_time_s": estimate.solver_time_s,
        "wall_time_s": estimate.wall_time_s,
        "construction_time_s": estimate.construction_time_s,
        "total_time_s": estimate.total_time_s,
        "solver_iterations": estimate.solver_iterations,
        "dcp_compliant": estimate.dcp_compliant,
    }


def displacement_diagnostic(
    estimate: EstimatorResult,
    simulation: SimulationData,
    config: ProjectConfig,
) -> DisplacementDiagnostic:
    """Evaluate the exact displacement decomposition from Phase 1."""

    velocity_error = estimate.velocity_m_s - simulation.true_velocity_m_s
    velocity_increments = (
        0.5
        * config.sampling_interval_s
        * (velocity_error[:-1] + velocity_error[1:])
    )
    velocity_accumulation = np.concatenate(
        (np.array([0.0]), np.cumsum(velocity_increments))
    )

    true_state = simulation.true_state
    true_process_residual = (
        true_state[:, 1:]
        - config.transition_matrix @ true_state[:, :-1]
        - config.input_vector[:, None]
        * (
            simulation.acceleration_measurements_m_s2
            - simulation.true_bias_m_s2
        )[None, :]
    ).T
    estimated_correction = (
        estimate.process_residual[:, 0]
        - 0.5
        * config.sampling_interval_s
        * estimate.process_residual[:, 1]
    )
    true_correction = (
        true_process_residual[:, 0]
        - 0.5
        * config.sampling_interval_s
        * true_process_residual[:, 1]
    )
    correction_accumulation = np.concatenate(
        (
            np.array([0.0]),
            np.cumsum(estimated_correction - true_correction),
        )
    )
    predicted = velocity_accumulation + correction_accumulation
    actual = relative_displacement_error(
        estimate.position_m,
        simulation.true_position_m,
    )
    return DisplacementDiagnostic(
        actual_relative_error_m=actual,
        predicted_relative_error_m=predicted,
        velocity_accumulation_m=velocity_accumulation,
        process_residual_correction_m=correction_accumulation,
        max_identity_error_m=float(np.max(np.abs(actual - predicted))),
    )
