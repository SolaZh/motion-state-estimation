"""Resumable validation and formal paired experiments for Phase 3A."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import platform
from typing import Any, Iterable

import cvxpy as cp
import numpy as np
import pandas as pd
import scipy

from .config import ProjectConfig
from .estimators import LossType, estimate
from .formal_config import (
    FormalExperimentConfig,
    create_seed_manifest,
    profile_by_id,
)
from .formal_statistics import (
    aggregate_formal_metrics,
    paired_loss_comparisons,
    rank_disagreement_frequency,
    summarize_validation,
)
from .metrics import compute_metrics, displacement_diagnostic, root_mean_square
from .simulation import (
    CorruptionBasis,
    ScenarioData,
    SimulationData,
    build_corruption_basis,
    build_corruption_scenario,
    generate_simulation,
)


LOSS_TYPES: tuple[LossType, ...] = ("quadratic", "l1", "huber")
SUCCESS_STATUSES = {"optimal", "optimal_inaccurate"}


@dataclass(frozen=True)
class ConditionSpec:
    condition_id: str
    temporal_pattern: str
    sign_pattern: str
    outlier_fraction: float
    magnitude_sigma: float
    experiment_tags: str


@dataclass(frozen=True)
class TrialContext:
    manifest: dict[str, Any]
    estimator_config: ProjectConfig
    simulation: SimulationData
    corruption_basis: CorruptionBasis


def _write_json(path: Path, values: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(values, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _software_and_hardware_record() -> dict[str, object]:
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "pandas_version": pd.__version__,
        "cvxpy_version": cp.__version__,
        "installed_solvers": cp.installed_solvers(),
        "primary_solver": ProjectConfig().solver,
    }


def prepare_formal_experiment(
    config: FormalExperimentConfig,
    results_directory: Path,
) -> pd.DataFrame:
    """Write the frozen configuration and split manifest before evaluation."""

    results_directory.mkdir(parents=True, exist_ok=True)
    config_values = config.to_dict()
    config_values["environment"] = _software_and_hardware_record()
    config_values["baseline_project_config"] = ProjectConfig().to_dict()
    config_values["configuration_status"] = "predeclared before formal testing"
    _write_json(results_directory / "configuration.json", config_values)

    manifest = pd.DataFrame.from_records(create_seed_manifest(config))
    manifest.to_json(
        results_directory / "seed_manifest.json",
        orient="records",
        indent=2,
    )
    return manifest


def load_seed_manifest(results_directory: Path) -> pd.DataFrame:
    path = results_directory / "seed_manifest.json"
    if not path.exists():
        raise FileNotFoundError("Run formal-prepare before formal experiments")
    return pd.read_json(path)


def _make_trial_context(
    manifest_row: pd.Series | dict[str, Any],
    formal_config: FormalExperimentConfig,
) -> TrialContext:
    row = dict(manifest_row)
    estimator_config = replace(
        ProjectConfig(),
        simulation_seed=int(row["simulation_seed"]),
        corruption_seed=int(row["corruption_seed"]),
    )
    profile = profile_by_id(str(row["profile_id"]))
    interval_time = (
        np.arange(estimator_config.motion_intervals, dtype=float)
        * estimator_config.sampling_interval_s
    )
    simulation = generate_simulation(
        estimator_config,
        true_acceleration_m_s2=profile.evaluate(interval_time),
    )
    max_count = int(
        round(
            max(formal_config.outlier_fraction_candidates)
            * estimator_config.state_samples
        )
    )
    basis = build_corruption_basis(
        np.random.default_rng(int(row["corruption_seed"])),
        sample_count=estimator_config.state_samples,
        max_count=max_count,
    )
    return TrialContext(row, estimator_config, simulation, basis)


def _condition_scenario(
    context: TrialContext,
    condition: ConditionSpec,
) -> ScenarioData:
    count = int(
        round(
            condition.outlier_fraction
            * context.estimator_config.state_samples
        )
    )
    magnitude = (
        condition.magnitude_sigma
        * context.estimator_config.velocity_noise_std_m_s
    )
    return build_corruption_scenario(
        context.simulation.nominal_velocity_observations_m_s,
        context.corruption_basis,
        name=condition.condition_id,
        count=count,
        magnitude_m_s=magnitude,
        temporal_pattern=condition.temporal_pattern,
        sign_pattern=condition.sign_pattern,
        same_sign_polarity=int(context.manifest["same_sign_polarity"]),
    )


def validation_conditions() -> tuple[ConditionSpec, ...]:
    return (
        ConditionSpec("gaussian", "none", "none", 0.0, 0.0, "validation"),
        ConditionSpec(
            "isolated_mixed",
            "isolated",
            "mixed",
            0.10,
            5.0,
            "validation",
        ),
        ConditionSpec(
            "contiguous_mixed",
            "contiguous",
            "mixed",
            0.10,
            5.0,
            "validation",
        ),
        ConditionSpec(
            "isolated_same",
            "isolated",
            "same",
            0.10,
            5.0,
            "validation",
        ),
        ConditionSpec(
            "contiguous_same",
            "contiguous",
            "same",
            0.10,
            5.0,
            "validation",
        ),
    )


def formal_conditions() -> tuple[ConditionSpec, ...]:
    conditions: list[ConditionSpec] = [
        ConditionSpec(
            "gaussian",
            "none",
            "none",
            0.0,
            0.0,
            "baseline;ratio_zero;timing",
        ),
        ConditionSpec(
            "isolated_mixed_r0.10_m5",
            "isolated",
            "mixed",
            0.10,
            5.0,
            "baseline;ratio;magnitude;factorial;timing",
        ),
        ConditionSpec(
            "contiguous_mixed_r0.10_m5",
            "contiguous",
            "mixed",
            0.10,
            5.0,
            "baseline;ratio;magnitude;factorial;timing",
        ),
        ConditionSpec(
            "isolated_same_r0.10_m5",
            "isolated",
            "same",
            0.10,
            5.0,
            "factorial;timing",
        ),
        ConditionSpec(
            "contiguous_same_r0.10_m5",
            "contiguous",
            "same",
            0.10,
            5.0,
            "factorial;timing",
        ),
    ]
    for fraction in (0.05, 0.20, 0.30):
        for temporal in ("isolated", "contiguous"):
            conditions.append(
                ConditionSpec(
                    f"{temporal}_mixed_r{fraction:.2f}_m5",
                    temporal,
                    "mixed",
                    fraction,
                    5.0,
                    "ratio",
                )
            )
    for magnitude in (1.0, 3.0, 10.0, 20.0):
        magnitude_label = f"{magnitude:g}"
        for temporal in ("isolated", "contiguous"):
            conditions.append(
                ConditionSpec(
                    f"{temporal}_mixed_r0.10_m{magnitude_label}",
                    temporal,
                    "mixed",
                    0.10,
                    magnitude,
                    "magnitude",
                )
            )
    identifiers = [condition.condition_id for condition in conditions]
    if len(conditions) != 19 or len(set(identifiers)) != len(identifiers):
        raise AssertionError("Formal conditions must contain 19 unique cases")
    return tuple(conditions)


def _parameter_label(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def validation_parameter_grid(
    formal_config: FormalExperimentConfig,
) -> list[dict[str, object]]:
    configurations: list[dict[str, object]] = []
    for loss in ("quadratic", "l1"):
        for lambda_obs in formal_config.lambda_candidates:
            configurations.append(
                {
                    "estimator_config_id": (
                        f"{loss}_lambda_{_parameter_label(lambda_obs)}"
                    ),
                    "loss": loss,
                    "lambda_obs": lambda_obs,
                    "kappa": float("nan"),
                }
            )
    for lambda_obs in formal_config.lambda_candidates:
        for kappa in formal_config.huber_kappa_candidates:
            configurations.append(
                {
                    "estimator_config_id": (
                        f"huber_lambda_{_parameter_label(lambda_obs)}_"
                        f"kappa_{_parameter_label(kappa)}"
                    ),
                    "loss": "huber",
                    "lambda_obs": lambda_obs,
                    "kappa": kappa,
                }
            )
    return configurations


def _base_metadata(
    context: TrialContext,
    scenario: ScenarioData,
    condition: ConditionSpec,
    *,
    loss: str,
    lambda_obs: float,
    kappa: float | None,
) -> dict[str, object]:
    return {
        "split": context.manifest["split"],
        "trial_index": int(context.manifest["trial_index"]),
        "trial_id": context.manifest["trial_id"],
        "dataset_id": context.manifest["dataset_id"],
        "profile_id": context.manifest["profile_id"],
        "simulation_seed": int(context.manifest["simulation_seed"]),
        "corruption_seed": int(context.manifest["corruption_seed"]),
        "same_sign_polarity": int(context.manifest["same_sign_polarity"]),
        "condition_id": condition.condition_id,
        "scenario": condition.condition_id,
        "experiment_tags": condition.experiment_tags,
        "temporal_pattern": condition.temporal_pattern,
        "sign_pattern": condition.sign_pattern,
        "outlier_fraction": condition.outlier_fraction,
        "outlier_count": int(scenario.outlier_indices.size),
        "magnitude_sigma": condition.magnitude_sigma,
        "magnitude_m_s": (
            condition.magnitude_sigma
            * context.estimator_config.velocity_noise_std_m_s
        ),
        "outlier_indices": " ".join(map(str, scenario.outlier_indices.tolist())),
        "outlier_values_m_s": " ".join(
            f"{value:.12g}" for value in scenario.outliers[scenario.outlier_mask]
        ),
        "loss": loss,
        "lambda_obs": lambda_obs,
        "kappa": kappa,
    }


def _solve_record(
    context: TrialContext,
    scenario: ScenarioData,
    condition: ConditionSpec,
    *,
    loss: LossType,
    lambda_obs: float,
    kappa: float | None,
) -> dict[str, object]:
    metadata = _base_metadata(
        context,
        scenario,
        condition,
        loss=loss,
        lambda_obs=lambda_obs,
        kappa=kappa,
    )
    try:
        result = estimate(
            context.simulation.acceleration_measurements_m_s2,
            scenario.velocity_observations,
            context.estimator_config,
            loss,
            lambda_obs=lambda_obs,
            kappa=kappa,
        )
        metrics = compute_metrics(result, context.simulation)
        diagnostic = displacement_diagnostic(
            result,
            context.simulation,
            context.estimator_config,
        )
        return {
            **metadata,
            **metrics,
            "bias_absolute_error_m_s2": abs(float(metrics["bias_error_m_s2"])),
            "signed_endpoint_displacement_error_m": float(
                diagnostic.actual_relative_error_m[-1]
            ),
            "velocity_accumulation_endpoint_m": float(
                diagnostic.velocity_accumulation_m[-1]
            ),
            "process_correction_endpoint_m": float(
                diagnostic.process_residual_correction_m[-1]
            ),
            "velocity_accumulation_rmse_m": root_mean_square(
                diagnostic.velocity_accumulation_m
            ),
            "process_correction_rmse_m": root_mean_square(
                diagnostic.process_residual_correction_m
            ),
            "displacement_identity_max_error_m": (
                diagnostic.max_identity_error_m
            ),
            "failure_message": "",
        }
    except Exception as error:  # retain failures instead of discarding them
        return {
            **metadata,
            "solver_status": "exception",
            "failure_message": f"{type(error).__name__}: {error}",
        }


def _checkpoint(records: list[dict[str, object]], path: Path) -> pd.DataFrame:
    frame = pd.DataFrame.from_records(records)
    frame.to_csv(path, index=False)
    return frame


def run_smoke_test(
    formal_config: FormalExperimentConfig,
    results_directory: Path,
) -> pd.DataFrame:
    """Exercise all scenarios and losses on one validation dataset."""

    manifest = load_seed_manifest(results_directory)
    row = manifest.loc[manifest["split"] == "validation"].iloc[0]
    context = _make_trial_context(row, formal_config)
    records: list[dict[str, object]] = []
    for condition in validation_conditions():
        scenario = _condition_scenario(context, condition)
        for loss in LOSS_TYPES:
            record = _solve_record(
                context,
                scenario,
                condition,
                loss=loss,
                lambda_obs=1.0,
                kappa=1.5 if loss == "huber" else None,
            )
            record["estimator_config_id"] = f"smoke_{loss}"
            records.append(record)
    return _checkpoint(records, results_directory / "smoke_results.csv")


def run_validation(
    formal_config: FormalExperimentConfig,
    results_directory: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, float | bool | None]]]:
    """Run or resume the complete independent validation grid."""

    path = results_directory / "validation_results.csv"
    existing = pd.read_csv(path) if path.exists() else pd.DataFrame()
    records = existing.to_dict("records") if not existing.empty else []
    completed = (
        set(
            zip(
                existing["trial_id"],
                existing["scenario"],
                existing["estimator_config_id"],
                strict=True,
            )
        )
        if not existing.empty
        else set()
    )
    manifest = load_seed_manifest(results_directory)
    validation_rows = manifest.loc[manifest["split"] == "validation"]
    parameter_grid = validation_parameter_grid(formal_config)
    for _, manifest_row in validation_rows.iterrows():
        context = _make_trial_context(manifest_row, formal_config)
        for condition in validation_conditions():
            scenario = _condition_scenario(context, condition)
            for parameter in parameter_grid:
                key = (
                    context.manifest["trial_id"],
                    condition.condition_id,
                    parameter["estimator_config_id"],
                )
                if key in completed:
                    continue
                loss = str(parameter["loss"])
                kappa_raw = parameter["kappa"]
                kappa = float(kappa_raw) if pd.notna(kappa_raw) else None
                record = _solve_record(
                    context,
                    scenario,
                    condition,
                    loss=loss,  # type: ignore[arg-type]
                    lambda_obs=float(parameter["lambda_obs"]),
                    kappa=kappa,
                )
                record["estimator_config_id"] = parameter["estimator_config_id"]
                records.append(record)
                completed.add(key)
        _checkpoint(records, path)

    results = pd.DataFrame.from_records(records)
    summary, selected = summarize_validation(results, formal_config)
    summary.to_csv(results_directory / "validation_summary.csv", index=False)
    _write_json(
        results_directory / "selected_hyperparameters.json",
        {
            "selection_criterion": (
                "minimum equally weighted mean velocity RMSE across the five "
                "validation scenarios"
            ),
            "tie_breaking": (
                "within 1e-12, choose smaller lambda and then smaller kappa"
            ),
            "selected": selected,
            "quadratic_gaussian_reference_lambda": 1.0,
            "test_data_inspected_during_selection": False,
        },
    )
    return results, summary, selected


def run_validation_extension(
    formal_config: FormalExperimentConfig,
    results_directory: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, float | bool | None]]]:
    """Extend only lower boundaries selected on the initial validation grid."""

    initial_selection_path = results_directory / "selected_hyperparameters.json"
    initial_selection = json.loads(initial_selection_path.read_text(encoding="utf-8"))
    extension_parameters: list[dict[str, object]] = []
    for lambda_obs in (0.03, 0.01):
        extension_parameters.append(
            {
                "estimator_config_id": (
                    f"quadratic_lambda_{_parameter_label(lambda_obs)}"
                ),
                "loss": "quadratic",
                "lambda_obs": lambda_obs,
                "kappa": float("nan"),
            }
        )
    for kappa in (0.25, 0.10):
        for lambda_obs in formal_config.lambda_candidates:
            extension_parameters.append(
                {
                    "estimator_config_id": (
                        f"huber_lambda_{_parameter_label(lambda_obs)}_"
                        f"kappa_{_parameter_label(kappa)}"
                    ),
                    "loss": "huber",
                    "lambda_obs": lambda_obs,
                    "kappa": kappa,
                }
            )
    _write_json(
        results_directory / "validation_extension.json",
        {
            "trigger": "initial optimum on lower grid boundary",
            "initial_selected": initial_selection["selected"],
            "test_data_inspected": False,
            "additional_quadratic_lambda_candidates": [0.03, 0.01],
            "additional_huber_kappa_candidates": [0.25, 0.10],
            "huber_lambda_candidates_held_at_initial_grid": list(
                formal_config.lambda_candidates
            ),
        },
    )

    path = results_directory / "validation_results.csv"
    existing = pd.read_csv(path)
    records = existing.to_dict("records")
    completed = set(
        zip(
            existing["trial_id"],
            existing["scenario"],
            existing["estimator_config_id"],
            strict=True,
        )
    )
    manifest = load_seed_manifest(results_directory)
    validation_rows = manifest.loc[manifest["split"] == "validation"]
    for _, manifest_row in validation_rows.iterrows():
        context = _make_trial_context(manifest_row, formal_config)
        for condition in validation_conditions():
            scenario = _condition_scenario(context, condition)
            for parameter in extension_parameters:
                key = (
                    context.manifest["trial_id"],
                    condition.condition_id,
                    parameter["estimator_config_id"],
                )
                if key in completed:
                    continue
                kappa_raw = parameter["kappa"]
                kappa = float(kappa_raw) if pd.notna(kappa_raw) else None
                record = _solve_record(
                    context,
                    scenario,
                    condition,
                    loss=str(parameter["loss"]),  # type: ignore[arg-type]
                    lambda_obs=float(parameter["lambda_obs"]),
                    kappa=kappa,
                )
                record["estimator_config_id"] = parameter["estimator_config_id"]
                records.append(record)
                completed.add(key)
        _checkpoint(records, path)

    results = pd.DataFrame.from_records(records)
    summary, selected = summarize_validation(results, formal_config)
    summary.to_csv(results_directory / "validation_summary.csv", index=False)
    _write_json(
        initial_selection_path,
        {
            "selection_criterion": (
                "minimum equally weighted mean velocity RMSE across the five "
                "validation scenarios"
            ),
            "tie_breaking": (
                "within 1e-12, choose smaller lambda and then smaller kappa"
            ),
            "initial_grid_selected": initial_selection["selected"],
            "validation_extension_applied": True,
            "selected": selected,
            "quadratic_gaussian_reference_lambda": 1.0,
            "test_data_inspected_during_selection": False,
        },
    )
    return results, summary, selected


def load_selected_hyperparameters(
    results_directory: Path,
) -> dict[str, dict[str, float | bool | None]]:
    path = results_directory / "selected_hyperparameters.json"
    if not path.exists():
        raise FileNotFoundError("Run formal-validation before formal testing")
    values = json.loads(path.read_text(encoding="utf-8"))
    return values["selected"]


def _warm_up_estimators(
    context: TrialContext,
    selected: dict[str, dict[str, float | bool | None]],
) -> int:
    gaussian = _condition_scenario(context, formal_conditions()[0])
    calls = 0
    for loss in LOSS_TYPES:
        parameters = selected[loss]
        estimate(
            context.simulation.acceleration_measurements_m_s2,
            gaussian.velocity_observations,
            context.estimator_config,
            loss,
            lambda_obs=float(parameters["lambda_obs"]),
            kappa=(
                float(parameters["kappa"])
                if parameters["kappa"] is not None
                else None
            ),
        )
        calls += 1
    return calls


def run_formal_trials(
    formal_config: FormalExperimentConfig,
    results_directory: Path,
) -> tuple[pd.DataFrame, int]:
    """Run or resume the 19 unique paired formal conditions."""

    selected = load_selected_hyperparameters(results_directory)
    path = results_directory / "trial_metrics.csv"
    existing = pd.read_csv(path) if path.exists() else pd.DataFrame()
    records = existing.to_dict("records") if not existing.empty else []
    completed = (
        set(
            zip(
                existing["trial_id"],
                existing["condition_id"],
                existing["loss"],
                strict=True,
            )
        )
        if not existing.empty
        else set()
    )
    manifest = load_seed_manifest(results_directory)
    test_rows = manifest.loc[manifest["split"] == "test"]
    warmup_calls = 0
    if existing.empty:
        warmup_context = _make_trial_context(test_rows.iloc[0], formal_config)
        warmup_calls = _warm_up_estimators(warmup_context, selected)

    for _, manifest_row in test_rows.iterrows():
        context = _make_trial_context(manifest_row, formal_config)
        for condition in formal_conditions():
            scenario = _condition_scenario(context, condition)
            for loss in LOSS_TYPES:
                key = (
                    context.manifest["trial_id"],
                    condition.condition_id,
                    loss,
                )
                if key in completed:
                    continue
                parameters = selected[loss]
                kappa = (
                    float(parameters["kappa"])
                    if parameters["kappa"] is not None
                    else None
                )
                records.append(
                    _solve_record(
                        context,
                        scenario,
                        condition,
                        loss=loss,
                        lambda_obs=float(parameters["lambda_obs"]),
                        kappa=kappa,
                    )
                )
                completed.add(key)
        _checkpoint(records, path)
    return pd.DataFrame.from_records(records), warmup_calls


def _write_formal_aggregates(
    results: pd.DataFrame,
    formal_config: FormalExperimentConfig,
    results_directory: Path,
) -> None:
    aggregate_formal_metrics(results, formal_config).to_csv(
        results_directory / "aggregate_metrics.csv",
        index=False,
    )
    paired_loss_comparisons(results, formal_config).to_csv(
        results_directory / "paired_comparisons.csv",
        index=False,
    )
    rank_disagreement_frequency(
        results,
        tolerance=formal_config.rank_tie_tolerance,
    ).to_csv(results_directory / "rank_disagreement.csv", index=False)
    solver_columns = [
        "trial_id",
        "dataset_id",
        "condition_id",
        "loss",
        "lambda_obs",
        "kappa",
        "solver_status",
        "solver_iterations",
        "construction_time_s",
        "solver_time_s",
        "wall_time_s",
        "total_time_s",
        "failure_message",
    ]
    results[solver_columns].to_csv(
        results_directory / "solver_statistics.csv",
        index=False,
    )


def run_position_prior_verification(
    formal_config: FormalExperimentConfig,
    results_directory: Path,
) -> pd.DataFrame:
    """Verify translation behavior on one fixed formal-test dataset."""

    selected = load_selected_hyperparameters(results_directory)
    manifest = load_seed_manifest(results_directory)
    row = manifest.loc[manifest["split"] == "test"].iloc[0]
    context = _make_trial_context(row, formal_config)
    gaussian_condition = formal_conditions()[0]
    gaussian = _condition_scenario(context, gaussian_condition)
    records: list[dict[str, object]] = []
    baseline_results: dict[str, Any] = {}
    for loss in LOSS_TYPES:
        parameters = selected[loss]
        kappa = (
            float(parameters["kappa"])
            if parameters["kappa"] is not None
            else None
        )
        for prior_mean in formal_config.position_prior_means_m:
            shifted_config = replace(
                context.estimator_config,
                prior_position_mean_m=prior_mean,
            )
            result = estimate(
                context.simulation.acceleration_measurements_m_s2,
                gaussian.velocity_observations,
                shifted_config,
                loss,
                lambda_obs=float(parameters["lambda_obs"]),
                kappa=kappa,
            )
            if prior_mean == formal_config.position_prior_means_m[0]:
                baseline_results[loss] = result
            baseline = baseline_results[loss]
            metrics = compute_metrics(result, context.simulation)
            records.append(
                {
                    "trial_id": context.manifest["trial_id"],
                    "loss": loss,
                    "prior_position_mean_m": prior_mean,
                    "estimated_initial_position_m": result.position_m[0],
                    "absolute_position_rmse_m": metrics["absolute_position_rmse_m"],
                    "relative_displacement_rmse_m": metrics[
                        "relative_displacement_rmse_m"
                    ],
                    "velocity_rmse_m_s": metrics["velocity_rmse_m_s"],
                    "estimated_bias_m_s2": result.bias_m_s2,
                    "max_position_translation_error_m": float(
                        np.max(
                            np.abs(
                                (result.position_m - baseline.position_m)
                                - prior_mean
                            )
                        )
                    ),
                    "max_velocity_change_m_s": float(
                        np.max(np.abs(result.velocity_m_s - baseline.velocity_m_s))
                    ),
                    "bias_change_m_s2": result.bias_m_s2 - baseline.bias_m_s2,
                    "solver_status": result.solver_status,
                }
            )
    frame = pd.DataFrame.from_records(records)
    frame.to_csv(results_directory / "position_prior_results.csv", index=False)
    return frame


def run_gaussian_quadratic_reference(
    formal_config: FormalExperimentConfig,
    results_directory: Path,
    formal_results: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    """Retain lambda=1 quadratic Gaussian results as a declared reference."""

    selected = load_selected_hyperparameters(results_directory)
    selected_lambda = float(selected["quadratic"]["lambda_obs"])
    path = results_directory / "gaussian_quadratic_reference.csv"
    if np.isclose(selected_lambda, 1.0):
        reference = formal_results.loc[
            (formal_results["condition_id"] == "gaussian")
            & (formal_results["loss"] == "quadratic")
        ].copy()
        reference["reference_reused_selected_configuration"] = True
        reference.to_csv(path, index=False)
        return reference, 0

    manifest = load_seed_manifest(results_directory)
    records: list[dict[str, object]] = []
    gaussian_condition = formal_conditions()[0]
    for _, row in manifest.loc[manifest["split"] == "test"].iterrows():
        context = _make_trial_context(row, formal_config)
        scenario = _condition_scenario(context, gaussian_condition)
        record = _solve_record(
            context,
            scenario,
            gaussian_condition,
            loss="quadratic",
            lambda_obs=1.0,
            kappa=None,
        )
        record["reference_reused_selected_configuration"] = False
        records.append(record)
    frame = pd.DataFrame.from_records(records)
    frame.to_csv(path, index=False)
    return frame, len(frame)


def run_representative_decomposition(
    formal_config: FormalExperimentConfig,
    results_directory: Path,
    formal_results: pd.DataFrame,
) -> tuple[pd.DataFrame, str]:
    """Regenerate one predeclared median representative case for diagnostics."""

    selected = load_selected_hyperparameters(results_directory)
    candidates = formal_results.loc[
        (formal_results["condition_id"] == formal_config.representative_condition_id)
        & (formal_results["loss"] == "quadratic")
        & (formal_results["solver_status"].isin(SUCCESS_STATUSES))
    ].copy()
    median_value = float(candidates["relative_displacement_rmse_m"].median())
    candidates["distance_to_median"] = np.abs(
        candidates["relative_displacement_rmse_m"] - median_value
    )
    chosen = candidates.sort_values(["distance_to_median", "trial_index"]).iloc[0]
    trial_id = str(chosen["trial_id"])
    manifest = load_seed_manifest(results_directory)
    row = manifest.loc[manifest["trial_id"] == trial_id].iloc[0]
    context = _make_trial_context(row, formal_config)
    condition = next(
        item
        for item in formal_conditions()
        if item.condition_id == formal_config.representative_condition_id
    )
    scenario = _condition_scenario(context, condition)
    records: list[dict[str, object]] = []
    for loss in LOSS_TYPES:
        parameters = selected[loss]
        result = estimate(
            context.simulation.acceleration_measurements_m_s2,
            scenario.velocity_observations,
            context.estimator_config,
            loss,
            lambda_obs=float(parameters["lambda_obs"]),
            kappa=(
                float(parameters["kappa"])
                if parameters["kappa"] is not None
                else None
            ),
        )
        diagnostic = displacement_diagnostic(
            result,
            context.simulation,
            context.estimator_config,
        )
        for sample, time_s in enumerate(context.simulation.time_s):
            records.append(
                {
                    "trial_id": trial_id,
                    "condition_id": condition.condition_id,
                    "loss": loss,
                    "sample": sample,
                    "time_s": time_s,
                    "signed_relative_displacement_error_m": (
                        diagnostic.actual_relative_error_m[sample]
                    ),
                    "accumulated_velocity_error_m": (
                        diagnostic.velocity_accumulation_m[sample]
                    ),
                    "accumulated_process_correction_m": (
                        diagnostic.process_residual_correction_m[sample]
                    ),
                    "predicted_relative_displacement_error_m": (
                        diagnostic.predicted_relative_error_m[sample]
                    ),
                }
            )
    frame = pd.DataFrame.from_records(records)
    frame.to_csv(results_directory / "displacement_decomposition.csv", index=False)
    _write_json(
        results_directory / "representative_case.json",
        {
            "trial_id": trial_id,
            "condition_id": condition.condition_id,
            "selection_rule": formal_config.representative_selection_rule,
            "quadratic_condition_median_relative_displacement_rmse_m": median_value,
            "selected_quadratic_relative_displacement_rmse_m": float(
                chosen["relative_displacement_rmse_m"]
            ),
        },
    )
    return frame, trial_id


def finalize_formal_outputs(
    formal_config: FormalExperimentConfig,
    results_directory: Path,
    *,
    warmup_calls: int,
) -> dict[str, object]:
    """Aggregate completed trials and write run-level counts."""

    validation = pd.read_csv(results_directory / "validation_results.csv")
    formal = pd.read_csv(results_directory / "trial_metrics.csv")
    _write_formal_aggregates(formal, formal_config, results_directory)
    prior = run_position_prior_verification(formal_config, results_directory)
    reference, reference_calls = run_gaussian_quadratic_reference(
        formal_config,
        results_directory,
        formal,
    )
    decomposition, representative_trial = run_representative_decomposition(
        formal_config,
        results_directory,
        formal,
    )
    smoke_path = results_directory / "smoke_results.csv"
    smoke_count = len(pd.read_csv(smoke_path)) if smoke_path.exists() else 0
    failures = int((formal["solver_status"].isin(SUCCESS_STATUSES) == 0).sum())
    validation_failures = int(
        (validation["solver_status"].isin(SUCCESS_STATUSES) == 0).sum()
    )
    summary: dict[str, object] = {
        "smoke_solver_calls": smoke_count,
        "validation_solver_calls": len(validation),
        "formal_solver_calls": len(formal),
        "timing_warmup_solver_calls": warmup_calls,
        "position_prior_solver_calls": len(prior),
        "gaussian_reference_solver_calls": reference_calls,
        "representative_decomposition_solver_calls": int(
            decomposition["loss"].nunique()
        ),
        "total_solver_calls": (
            smoke_count
            + len(validation)
            + len(formal)
            + warmup_calls
            + len(prior)
            + reference_calls
            + int(decomposition["loss"].nunique())
        ),
        "validation_failures": validation_failures,
        "formal_failures": failures,
        "gaussian_reference_rows": len(reference),
        "representative_trial_id": representative_trial,
        "completed_unique_formal_conditions": int(formal["condition_id"].nunique()),
        "completed_formal_trials": int(formal["trial_id"].nunique()),
    }
    _write_json(results_directory / "formal_run_summary.json", summary)
    return summary

