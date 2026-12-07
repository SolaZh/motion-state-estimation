"""Reproducible synthetic motion and corruption scenarios."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .config import ProjectConfig


FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class ScenarioData:
    """One velocity-observation corruption scenario."""

    name: str
    velocity_observations: FloatArray
    outliers: FloatArray
    outlier_mask: BoolArray
    outlier_indices: IntArray


@dataclass(frozen=True)
class CorruptionBasis:
    """Reusable locations and mixed signs for matched formal conditions."""

    sample_count: int
    max_count: int
    isolated_priority_indices: IntArray
    contiguous_start: int
    mixed_sign_sequence: FloatArray


@dataclass(frozen=True)
class SimulationData:
    """Ground truth, sensor samples, noises, and matched scenarios."""

    time_s: FloatArray
    interval_time_s: FloatArray
    true_state: FloatArray
    true_acceleration_m_s2: FloatArray
    true_bias_m_s2: float
    model_discrepancy: FloatArray
    acceleration_noise_m_s2: FloatArray
    velocity_noise_m_s: FloatArray
    acceleration_measurements_m_s2: FloatArray
    nominal_velocity_observations_m_s: FloatArray
    scenarios: dict[str, ScenarioData]

    @property
    def true_position_m(self) -> FloatArray:
        return self.true_state[0]

    @property
    def true_velocity_m_s(self) -> FloatArray:
        return self.true_state[1]

    def effective_process_noise(self, config: ProjectConfig) -> FloatArray:
        return (
            self.model_discrepancy
            - self.acceleration_noise_m_s2[:, None] * config.input_vector[None, :]
        )

    def save_npz(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, FloatArray | float] = {
            "time_s": self.time_s,
            "interval_time_s": self.interval_time_s,
            "true_state": self.true_state,
            "true_acceleration_m_s2": self.true_acceleration_m_s2,
            "true_bias_m_s2": self.true_bias_m_s2,
            "model_discrepancy": self.model_discrepancy,
            "acceleration_noise_m_s2": self.acceleration_noise_m_s2,
            "velocity_noise_m_s": self.velocity_noise_m_s,
            "acceleration_measurements_m_s2": (
                self.acceleration_measurements_m_s2
            ),
            "nominal_velocity_observations_m_s": (
                self.nominal_velocity_observations_m_s
            ),
        }
        for name, scenario in self.scenarios.items():
            arrays[f"{name}_velocity_observations_m_s"] = (
                scenario.velocity_observations
            )
            arrays[f"{name}_outliers_m_s"] = scenario.outliers
            arrays[f"{name}_outlier_mask"] = scenario.outlier_mask
            arrays[f"{name}_outlier_indices"] = scenario.outlier_indices
        np.savez_compressed(path, **arrays)


def acceleration_profile(time_s: FloatArray) -> FloatArray:
    """Smooth nonconstant acceleration in m/s^2."""

    return 0.5 * np.sin(0.6 * time_s) + 0.2 * np.cos(1.2 * time_s)


def integrate_motion(
    acceleration_m_s2: FloatArray,
    model_discrepancy: FloatArray,
    config: ProjectConfig,
) -> FloatArray:
    """Integrate the configured discrete motion model."""

    intervals = acceleration_m_s2.size
    if model_discrepancy.shape != (intervals, 2):
        raise ValueError("model_discrepancy must have shape (intervals, 2)")
    state = np.empty((2, intervals + 1), dtype=float)
    state[:, 0] = [
        config.true_initial_position_m,
        config.true_initial_velocity_m_s,
    ]
    transition = config.transition_matrix
    input_vector = config.input_vector
    for k in range(intervals):
        state[:, k + 1] = (
            transition @ state[:, k]
            + input_vector * acceleration_m_s2[k]
            + model_discrepancy[k]
        )
    return state


def sample_nonadjacent_indices(
    rng: np.random.Generator,
    count: int,
    sample_count: int,
) -> IntArray:
    """Sample sorted interior indices with no adjacent pair."""

    low = 1
    high = sample_count - 2
    available = high - low + 1
    if count == 0:
        return np.array([], dtype=np.int64)
    if count < 0 or available < 2 * count - 1:
        raise ValueError("Cannot draw the requested nonadjacent interior indices")
    compressed = np.sort(
        rng.choice(available - count + 1, size=count, replace=False)
    )
    return (compressed + np.arange(count) + low).astype(np.int64)


def build_corruption_basis(
    rng: np.random.Generator,
    *,
    sample_count: int,
    max_count: int,
) -> CorruptionBasis:
    """Predeclare nested matched corruptions for one formal trial."""

    isolated = sample_nonadjacent_indices(rng, max_count, sample_count)
    isolated_priority = isolated.copy()
    rng.shuffle(isolated_priority)

    max_start = sample_count - max_count - 1
    if max_count < 0 or max_start < 1:
        raise ValueError("max_count does not fit within the interior samples")
    contiguous_start = int(rng.integers(1, max_start + 1))

    mixed_signs = np.empty(max_count, dtype=float)
    paired_count = max_count // 2
    for pair_index in range(paired_count):
        pair = np.array([1.0, -1.0])
        rng.shuffle(pair)
        mixed_signs[2 * pair_index : 2 * pair_index + 2] = pair
    if max_count % 2:
        mixed_signs[-1] = float(rng.choice(np.array([-1.0, 1.0])))

    return CorruptionBasis(
        sample_count=sample_count,
        max_count=max_count,
        isolated_priority_indices=isolated_priority,
        contiguous_start=contiguous_start,
        mixed_sign_sequence=mixed_signs,
    )


def build_corruption_scenario(
    nominal_velocity_observations_m_s: FloatArray,
    basis: CorruptionBasis,
    *,
    name: str,
    count: int,
    magnitude_m_s: float,
    temporal_pattern: str,
    sign_pattern: str,
    same_sign_polarity: int = 1,
) -> ScenarioData:
    """Apply one controlled corruption condition to fixed nominal data."""

    nominal = np.asarray(nominal_velocity_observations_m_s, dtype=float)
    if nominal.shape != (basis.sample_count,):
        raise ValueError("nominal observations do not match the corruption basis")
    if count < 0 or count > basis.max_count:
        raise ValueError("count must lie between zero and basis.max_count")
    if magnitude_m_s < 0.0:
        raise ValueError("magnitude_m_s must be nonnegative")

    if temporal_pattern == "isolated":
        indices = np.sort(basis.isolated_priority_indices[:count])
    elif temporal_pattern == "contiguous":
        indices = np.arange(
            basis.contiguous_start,
            basis.contiguous_start + count,
            dtype=np.int64,
        )
    elif temporal_pattern == "none" and count == 0:
        indices = np.array([], dtype=np.int64)
    else:
        raise ValueError(f"Unsupported temporal pattern: {temporal_pattern}")

    if sign_pattern == "mixed":
        values = basis.mixed_sign_sequence[:count] * magnitude_m_s
    elif sign_pattern == "same":
        if same_sign_polarity not in {-1, 1}:
            raise ValueError("same_sign_polarity must be -1 or 1")
        values = np.full(count, same_sign_polarity * magnitude_m_s)
    elif sign_pattern == "none" and count == 0:
        values = np.array([], dtype=float)
    else:
        raise ValueError(f"Unsupported sign pattern: {sign_pattern}")

    outliers = np.zeros(basis.sample_count, dtype=float)
    outliers[indices] = values
    mask = np.zeros(basis.sample_count, dtype=bool)
    mask[indices] = True
    return ScenarioData(
        name=name,
        velocity_observations=nominal + outliers,
        outliers=outliers,
        outlier_mask=mask,
        outlier_indices=indices,
    )


def generate_simulation(
    config: ProjectConfig,
    *,
    true_acceleration_m_s2: FloatArray | None = None,
) -> SimulationData:
    """Generate one truth sequence and three matched observation scenarios."""

    rng = np.random.default_rng(config.simulation_seed)
    interval_time = (
        np.arange(config.motion_intervals, dtype=float)
        * config.sampling_interval_s
    )
    time = np.arange(config.state_samples, dtype=float) * config.sampling_interval_s
    if true_acceleration_m_s2 is None:
        true_acceleration = acceleration_profile(interval_time)
    else:
        true_acceleration = np.asarray(true_acceleration_m_s2, dtype=float)
        if true_acceleration.shape != (config.motion_intervals,):
            raise ValueError(
                "true_acceleration_m_s2 must have one value per motion interval"
            )
        true_acceleration = true_acceleration.copy()

    model_discrepancy = rng.multivariate_normal(
        mean=np.zeros(2),
        cov=config.model_discrepancy_covariance,
        size=config.motion_intervals,
    )
    acceleration_noise = rng.normal(
        loc=0.0,
        scale=config.acceleration_noise_std_m_s2,
        size=config.motion_intervals,
    )
    velocity_noise = rng.normal(
        loc=0.0,
        scale=config.velocity_noise_std_m_s,
        size=config.state_samples,
    )

    true_state = integrate_motion(true_acceleration, model_discrepancy, config)
    acceleration_measurements = (
        true_acceleration
        + config.true_acceleration_bias_m_s2
        + acceleration_noise
    )
    nominal_velocity_observations = true_state[1] + velocity_noise

    corruption_rng = np.random.default_rng(config.corruption_seed)
    count = config.outlier_count
    magnitude = config.outlier_magnitude_m_s
    positive_count = count // 2
    outlier_values = np.concatenate(
        (
            np.full(positive_count, magnitude),
            np.full(count - positive_count, -magnitude),
        )
    )
    corruption_rng.shuffle(outlier_values)

    isolated_indices = sample_nonadjacent_indices(
        corruption_rng,
        count=count,
        sample_count=config.state_samples,
    )
    if count:
        max_start = config.state_samples - count - 1
        contiguous_start = int(corruption_rng.integers(1, max_start + 1))
        contiguous_indices = np.arange(
            contiguous_start,
            contiguous_start + count,
            dtype=np.int64,
        )
    else:
        contiguous_indices = np.array([], dtype=np.int64)

    scenarios: dict[str, ScenarioData] = {}
    for name, indices in (
        ("gaussian", np.array([], dtype=np.int64)),
        ("isolated", isolated_indices),
        ("contiguous", contiguous_indices),
    ):
        outliers = np.zeros(config.state_samples, dtype=float)
        if indices.size:
            outliers[indices] = outlier_values
        mask = outliers != 0.0
        scenarios[name] = ScenarioData(
            name=name,
            velocity_observations=nominal_velocity_observations + outliers,
            outliers=outliers,
            outlier_mask=mask,
            outlier_indices=indices,
        )

    return SimulationData(
        time_s=time,
        interval_time_s=interval_time,
        true_state=true_state,
        true_acceleration_m_s2=true_acceleration,
        true_bias_m_s2=config.true_acceleration_bias_m_s2,
        model_discrepancy=model_discrepancy,
        acceleration_noise_m_s2=acceleration_noise,
        velocity_noise_m_s=velocity_noise,
        acceleration_measurements_m_s2=acceleration_measurements,
        nominal_velocity_observations_m_s=nominal_velocity_observations,
        scenarios=scenarios,
    )
