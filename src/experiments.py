"""Orchestration and persistence for the nine-solve preliminary demonstration."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import platform

import cvxpy as cp
import numpy as np
import pandas as pd
import scipy

from .config import ProjectConfig
from .estimators import EstimatorResult, LossType, estimate
from .metrics import compute_metrics, displacement_diagnostic
from .plotting import generate_preliminary_figures
from .simulation import SimulationData, generate_simulation


LOSS_TYPES: tuple[LossType, ...] = ("quadratic", "l1", "huber")
SCENARIO_ORDER = ("gaussian", "isolated", "contiguous")


@dataclass(frozen=True)
class PreliminaryRun:
    simulation: SimulationData
    estimates: dict[tuple[str, str], EstimatorResult]
    metrics: pd.DataFrame


def _measurement_frame(
    simulation: SimulationData,
    config: ProjectConfig,
) -> pd.DataFrame:
    intervals = config.motion_intervals
    samples = config.state_samples

    def pad_interval(values: np.ndarray) -> np.ndarray:
        padded = np.full(samples, np.nan, dtype=float)
        padded[:intervals] = values
        return padded

    frame = pd.DataFrame(
        {
            "time_s": simulation.time_s,
            "true_position_m": simulation.true_position_m,
            "true_velocity_m_s": simulation.true_velocity_m_s,
            "true_acceleration_m_s2": pad_interval(
                simulation.true_acceleration_m_s2
            ),
            "acceleration_measurement_m_s2": pad_interval(
                simulation.acceleration_measurements_m_s2
            ),
            "acceleration_noise_m_s2": pad_interval(
                simulation.acceleration_noise_m_s2
            ),
            "model_discrepancy_position_m": pad_interval(
                simulation.model_discrepancy[:, 0]
            ),
            "model_discrepancy_velocity_m_s": pad_interval(
                simulation.model_discrepancy[:, 1]
            ),
            "velocity_noise_m_s": simulation.velocity_noise_m_s,
            "nominal_velocity_observation_m_s": (
                simulation.nominal_velocity_observations_m_s
            ),
        }
    )
    for name, scenario in simulation.scenarios.items():
        frame[f"{name}_velocity_observation_m_s"] = (
            scenario.velocity_observations
        )
        frame[f"{name}_outlier_m_s"] = scenario.outliers
        frame[f"{name}_outlier_label"] = scenario.outlier_mask.astype(int)
    return frame


def _estimate_frame(
    simulation: SimulationData,
    estimates: dict[tuple[str, str], EstimatorResult],
) -> pd.DataFrame:
    records: list[dict[str, float | str]] = []
    for (scenario_name, loss_name), result in estimates.items():
        for k, time_s in enumerate(simulation.time_s):
            records.append(
                {
                    "scenario": scenario_name,
                    "loss": loss_name,
                    "sample": k,
                    "time_s": float(time_s),
                    "estimated_position_m": float(result.position_m[k]),
                    "estimated_velocity_m_s": float(result.velocity_m_s[k]),
                    "estimated_bias_m_s2": result.bias_m_s2,
                }
            )
    return pd.DataFrame.from_records(records)


def _write_latex_metrics_table(metrics: pd.DataFrame, path: Path) -> None:
    scenario_labels = {
        "gaussian": "Gaussian",
        "isolated": "Isolated",
        "contiguous": "Contiguous",
    }
    loss_labels = {
        "quadratic": "Quadratic",
        "l1": r"$L_1$",
        "huber": "Huber",
    }
    lines = [
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Scenario & Loss & $\mathrm{RMSE}_v$ & $\mathrm{RMSE}_{d}$ & $e_{\mathrm{end}}$ \\",
        r" & & (m/s) & (m) & (m) \\",
        r"\midrule",
    ]
    for scenario_name in SCENARIO_ORDER:
        for loss_name in LOSS_TYPES:
            row = metrics.loc[
                (metrics["scenario"] == scenario_name)
                & (metrics["loss"] == loss_name)
            ].iloc[0]
            lines.append(
                "{} & {} & {:.4f} & {:.4f} & {:.4f} \\\\".format(
                    scenario_labels[scenario_name],
                    loss_labels[loss_name],
                    row["velocity_rmse_m_s"],
                    row["relative_displacement_rmse_m"],
                    row["endpoint_displacement_error_m"],
                )
            )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_diagnostics(
    simulation: SimulationData,
    estimates: dict[tuple[str, str], EstimatorResult],
    config: ProjectConfig,
    path: Path,
) -> None:
    effective_noise = simulation.effective_process_noise(config)
    diagnostics: dict[str, object] = {
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "cvxpy_version": cp.__version__,
        "installed_solvers": cp.installed_solvers(),
        "effective_process_covariance_eigenvalues": np.linalg.eigvalsh(
            config.effective_process_covariance
        ).tolist(),
        "sample_effective_process_covariance": np.cov(
            effective_noise,
            rowvar=False,
            ddof=1,
        ).tolist(),
        "outlier_indices": {
            name: scenario.outlier_indices.tolist()
            for name, scenario in simulation.scenarios.items()
        },
        "outlier_values": {
            name: scenario.outliers[scenario.outlier_mask].tolist()
            for name, scenario in simulation.scenarios.items()
        },
        "displacement_identity_max_error_m": {},
    }
    identity_errors = diagnostics["displacement_identity_max_error_m"]
    if not isinstance(identity_errors, dict):
        raise TypeError("Unexpected diagnostics container")
    for key, result in estimates.items():
        diagnostic = displacement_diagnostic(result, simulation, config)
        identity_errors[f"{key[0]}::{key[1]}"] = (
            diagnostic.max_identity_error_m
        )
    path.write_text(
        json.dumps(diagnostics, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def run_preliminary(
    config: ProjectConfig,
    *,
    results_directory: Path,
    figures_directory: Path,
) -> PreliminaryRun:
    """Run exactly nine main estimator solves and save reproducible outputs."""

    results_directory.mkdir(parents=True, exist_ok=True)
    figures_directory.mkdir(parents=True, exist_ok=True)
    config.write_json(results_directory / "config.json")
    simulation = generate_simulation(config)
    simulation.save_npz(results_directory / "dataset.npz")
    _measurement_frame(simulation, config).to_csv(
        results_directory / "measurements.csv",
        index=False,
    )

    estimates: dict[tuple[str, str], EstimatorResult] = {}
    metric_records: list[dict[str, float | str | bool]] = []
    for scenario_name in SCENARIO_ORDER:
        scenario = simulation.scenarios[scenario_name]
        for loss_name in LOSS_TYPES:
            result = estimate(
                simulation.acceleration_measurements_m_s2,
                scenario.velocity_observations,
                config,
                loss_name,
                lambda_obs=config.observation_weight,
                kappa=config.huber_threshold,
            )
            estimates[(scenario_name, loss_name)] = result
            metrics = compute_metrics(result, simulation)
            diagnostic = displacement_diagnostic(result, simulation, config)
            metric_records.append(
                {
                    "scenario": scenario_name,
                    "loss": loss_name,
                    **metrics,
                    "displacement_identity_max_error_m": (
                        diagnostic.max_identity_error_m
                    ),
                }
            )

    metric_frame = pd.DataFrame.from_records(metric_records)
    metric_frame.to_csv(results_directory / "metrics.csv", index=False)
    _estimate_frame(simulation, estimates).to_csv(
        results_directory / "estimates.csv",
        index=False,
    )
    _write_latex_metrics_table(
        metric_frame,
        results_directory / "metrics_table.tex",
    )
    _write_diagnostics(
        simulation,
        estimates,
        config,
        results_directory / "diagnostics.json",
    )
    generate_preliminary_figures(
        simulation,
        estimates,
        metric_frame,
        figures_directory,
    )
    return PreliminaryRun(
        simulation=simulation,
        estimates=estimates,
        metrics=metric_frame,
    )
