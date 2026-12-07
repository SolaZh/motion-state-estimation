"""Configuration for the reproducible Phase 2 preliminary demonstration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ProjectConfig:
    """Numerical configuration with SI units encoded in field names."""

    duration_s: float = 20.0
    sampling_interval_s: float = 0.1

    true_initial_position_m: float = 0.0
    true_initial_velocity_m_s: float = 0.0
    true_acceleration_bias_m_s2: float = 0.1

    acceleration_noise_std_m_s2: float = 0.05
    velocity_noise_std_m_s: float = 0.1

    model_discrepancy_position_std_m: float = 0.001
    model_discrepancy_velocity_std_m_s: float = 0.01

    prior_position_mean_m: float = 0.0
    prior_velocity_mean_m_s: float = 0.0
    prior_bias_mean_m_s2: float = 0.0
    prior_position_std_m: float = 0.5
    prior_velocity_std_m_s: float = 0.2
    prior_bias_std_m_s2: float = 0.2

    observation_weight: float = 1.0
    huber_threshold: float = 1.5

    outlier_fraction: float = 0.10
    outlier_sigma_multiple: float = 5.0

    simulation_seed: int = 1505
    corruption_seed: int = 1506

    solver: str = "OSQP"
    solver_eps_abs: float = 1e-8
    solver_eps_rel: float = 1e-8
    solver_max_iter: int = 200_000

    def __post_init__(self) -> None:
        positive = {
            "duration_s": self.duration_s,
            "sampling_interval_s": self.sampling_interval_s,
            "acceleration_noise_std_m_s2": self.acceleration_noise_std_m_s2,
            "velocity_noise_std_m_s": self.velocity_noise_std_m_s,
            "model_discrepancy_position_std_m": (
                self.model_discrepancy_position_std_m
            ),
            "model_discrepancy_velocity_std_m_s": (
                self.model_discrepancy_velocity_std_m_s
            ),
            "prior_position_std_m": self.prior_position_std_m,
            "prior_velocity_std_m_s": self.prior_velocity_std_m_s,
            "prior_bias_std_m_s2": self.prior_bias_std_m_s2,
            "observation_weight": self.observation_weight,
            "huber_threshold": self.huber_threshold,
            "outlier_sigma_multiple": self.outlier_sigma_multiple,
        }
        invalid = [name for name, value in positive.items() if value <= 0]
        if invalid:
            raise ValueError(f"Configuration values must be positive: {invalid}")
        if not 0.0 < self.outlier_fraction < 0.5:
            raise ValueError("outlier_fraction must lie strictly between 0 and 0.5")
        interval_count = self.duration_s / self.sampling_interval_s
        if not np.isclose(interval_count, round(interval_count)):
            raise ValueError(
                "duration_s must be an integer multiple of the sampling interval"
            )

    @property
    def motion_intervals(self) -> int:
        return int(round(self.duration_s / self.sampling_interval_s))

    @property
    def state_samples(self) -> int:
        return self.motion_intervals + 1

    @property
    def transition_matrix(self) -> FloatArray:
        dt = self.sampling_interval_s
        return np.array([[1.0, dt], [0.0, 1.0]], dtype=float)

    @property
    def input_vector(self) -> FloatArray:
        dt = self.sampling_interval_s
        return np.array([0.5 * dt**2, dt], dtype=float)

    @property
    def model_discrepancy_covariance(self) -> FloatArray:
        return np.diag(
            [
                self.model_discrepancy_position_std_m**2,
                self.model_discrepancy_velocity_std_m_s**2,
            ]
        )

    @property
    def effective_process_covariance(self) -> FloatArray:
        b_vector = self.input_vector
        acceleration_covariance = (
            self.acceleration_noise_std_m_s2**2
            * np.outer(b_vector, b_vector)
        )
        return self.model_discrepancy_covariance + acceleration_covariance

    @property
    def outlier_count(self) -> int:
        return int(round(self.outlier_fraction * self.state_samples))

    @property
    def outlier_magnitude_m_s(self) -> float:
        return self.outlier_sigma_multiple * self.velocity_noise_std_m_s

    def to_dict(self) -> dict[str, object]:
        values: dict[str, object] = asdict(self)
        values.update(
            {
                "motion_intervals": self.motion_intervals,
                "state_samples": self.state_samples,
                "transition_matrix": self.transition_matrix.tolist(),
                "input_vector": self.input_vector.tolist(),
                "model_discrepancy_covariance": (
                    self.model_discrepancy_covariance.tolist()
                ),
                "effective_process_covariance": (
                    self.effective_process_covariance.tolist()
                ),
                "outlier_count": self.outlier_count,
                "outlier_magnitude_m_s": self.outlier_magnitude_m_s,
                "units": {
                    "time": "s",
                    "position": "m",
                    "velocity": "m/s",
                    "acceleration_and_bias": "m/s^2",
                    "normalized_observation_residual": "dimensionless",
                },
            }
        )
        return values

    def write_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
