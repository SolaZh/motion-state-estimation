"""Predeclared configuration and seed manifests for Phase 3A."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from math import ceil
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class AccelerationProfileSpec:
    """Two-harmonic smooth acceleration profile in SI units."""

    profile_id: str
    amplitude_1_m_s2: float
    frequency_1_rad_s: float
    phase_1_rad: float
    amplitude_2_m_s2: float
    frequency_2_rad_s: float
    phase_2_rad: float

    def evaluate(self, time_s: FloatArray) -> FloatArray:
        time = np.asarray(time_s, dtype=float)
        return (
            self.amplitude_1_m_s2
            * np.sin(self.frequency_1_rad_s * time + self.phase_1_rad)
            + self.amplitude_2_m_s2
            * np.cos(self.frequency_2_rad_s * time + self.phase_2_rad)
        )


ACCELERATION_PROFILES: tuple[AccelerationProfileSpec, ...] = (
    AccelerationProfileSpec("original", 0.50, 0.60, 0.00, 0.20, 1.20, 0.00),
    AccelerationProfileSpec("profile_b", 0.45, 0.50, 0.40, 0.25, 1.05, -0.20),
    AccelerationProfileSpec("profile_c", 0.60, 0.70, -0.30, 0.15, 1.40, 0.50),
    AccelerationProfileSpec("profile_d", 0.40, 0.55, 0.80, 0.30, 1.25, 0.10),
)


@dataclass(frozen=True)
class FormalExperimentConfig:
    """Frozen design choices declared before formal test evaluation."""

    validation_trial_count: int = 20
    test_trial_count: int = 50

    lambda_candidates: tuple[float, ...] = (0.1, 0.3, 1.0, 3.0, 10.0)
    huber_kappa_candidates: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 3.0)

    outlier_fraction_candidates: tuple[float, ...] = (
        0.0,
        0.05,
        0.10,
        0.20,
        0.30,
    )
    outlier_magnitude_sigma_candidates: tuple[float, ...] = (
        1.0,
        3.0,
        5.0,
        10.0,
        20.0,
    )
    baseline_outlier_fraction: float = 0.10
    baseline_outlier_magnitude_sigma: float = 5.0

    position_prior_means_m: tuple[float, ...] = (0.0, 0.1, 0.5, 1.0)
    validation_primary_metric: str = "velocity_rmse_m_s"
    validation_scenario_weighting: str = "equal"
    hyperparameter_tie_tolerance: float = 1e-12
    rank_tie_tolerance: float = 1e-8
    bootstrap_resamples: int = 2_000

    validation_profile_manifest_seed: int = 21_000
    validation_simulation_seed_start: int = 31_000
    validation_corruption_seed_start: int = 41_000
    test_profile_manifest_seed: int = 71_000
    test_simulation_seed_start: int = 51_000
    test_corruption_seed_start: int = 61_000
    bootstrap_seed: int = 81_000

    rounding_rule: str = "nearest integer using round(fraction * state_samples)"
    warm_start: bool = False
    timing_warmup_solves_per_loss: int = 1
    representative_condition_id: str = "contiguous_same_r0.10_m5"
    representative_selection_rule: str = (
        "trial whose quadratic relative-displacement RMSE is closest to the "
        "condition median; ties use the lowest trial index"
    )

    def to_dict(self) -> dict[str, object]:
        values: dict[str, object] = asdict(self)
        values["acceleration_profile_distribution"] = {
            "type": "balanced discrete uniform schedule",
            "profiles": [asdict(profile) for profile in ACCELERATION_PROFILES],
            "original_profile_retained": True,
        }
        values["validation_scenarios"] = [
            "gaussian",
            "isolated_mixed",
            "contiguous_mixed",
            "isolated_same",
            "contiguous_same",
        ]
        values["preliminary_seeds_reserved"] = {
            "simulation_seed": 1505,
            "corruption_seed": 1506,
        }
        values["expected_unique_formal_conditions"] = 19
        values["expected_solver_calls_initial_grid"] = {
            "smoke": 15,
            "validation": (
                self.validation_trial_count
                * 5
                * (
                    2 * len(self.lambda_candidates)
                    + len(self.lambda_candidates)
                    * len(self.huber_kappa_candidates)
                )
            ),
            "formal_accuracy_and_timing": self.test_trial_count * 19 * 3,
            "timing_warmup": 3 * self.timing_warmup_solves_per_loss,
            "position_prior": len(self.position_prior_means_m) * 3,
            "representative_decomposition": 3,
        }
        values["reuse_rules"] = {
            "zero_outlier_temporal_patterns": "reuse gaussian condition",
            "ratio_0.10_magnitude_5sigma": "reuse mixed-sign baseline",
            "magnitude_5sigma_ratio_0.10": "reuse mixed-sign baseline",
            "mixed_sign_factorial_cells": "reuse mixed-sign baseline",
        }
        return values

    def write_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


def _balanced_profile_schedule(count: int, seed: int) -> list[str]:
    profile_ids = [profile.profile_id for profile in ACCELERATION_PROFILES]
    schedule = (profile_ids * ceil(count / len(profile_ids)))[:count]
    rng = np.random.default_rng(seed)
    rng.shuffle(schedule)
    return schedule


def create_seed_manifest(
    config: FormalExperimentConfig,
) -> list[dict[str, int | str]]:
    """Create explicit, disjoint validation and formal-test seed records."""

    records: list[dict[str, int | str]] = []
    for split, count, profile_seed, simulation_start, corruption_start in (
        (
            "validation",
            config.validation_trial_count,
            config.validation_profile_manifest_seed,
            config.validation_simulation_seed_start,
            config.validation_corruption_seed_start,
        ),
        (
            "test",
            config.test_trial_count,
            config.test_profile_manifest_seed,
            config.test_simulation_seed_start,
            config.test_corruption_seed_start,
        ),
    ):
        profiles = _balanced_profile_schedule(count, profile_seed)
        for trial_index in range(count):
            records.append(
                {
                    "split": split,
                    "trial_index": trial_index,
                    "trial_id": f"{split}_{trial_index:03d}",
                    "dataset_id": (
                        f"{split}_{trial_index:03d}_s"
                        f"{simulation_start + trial_index}_c"
                        f"{corruption_start + trial_index}"
                    ),
                    "profile_id": profiles[trial_index],
                    "simulation_seed": simulation_start + trial_index,
                    "corruption_seed": corruption_start + trial_index,
                    "same_sign_polarity": 1 if trial_index % 2 == 0 else -1,
                }
            )
    return records


def profile_by_id(profile_id: str) -> AccelerationProfileSpec:
    for profile in ACCELERATION_PROFILES:
        if profile.profile_id == profile_id:
            return profile
    raise KeyError(f"Unknown acceleration profile: {profile_id}")

