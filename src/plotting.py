"""Publication-quality vector figures from actual preliminary outputs."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "ece1505-matplotlib"),
)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .estimators import EstimatorResult
from .metrics import relative_displacement_error
from .simulation import SimulationData


LOSS_COLORS = {
    "quadratic": "#C0392B",
    "l1": "#276FBF",
    "huber": "#2E8B57",
}
LOSS_LABELS = {
    "quadratic": "Quadratic",
    "l1": r"$L_1$",
    "huber": "Huber",
}
SCENARIO_LABELS = {
    "gaussian": "Gaussian noise",
    "isolated": "Isolated outliers",
    "contiguous": "Contiguous outliers",
}
TRUTH_COLOR = "#263238"
OBSERVATION_COLOR = "#90A4AE"
OUTLIER_COLOR = "#B85C00"


def configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8,
            "mathtext.fontset": "stix",
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "legend.frameon": False,
            "savefig.bbox": "tight",
        }
    )


def _save(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(figure)


def plot_acceleration(simulation: SimulationData, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(6.7, 2.4))
    axis.plot(
        simulation.interval_time_s,
        simulation.true_acceleration_m_s2,
        color=TRUTH_COLOR,
        linewidth=1.5,
        label="True acceleration",
    )
    axis.plot(
        simulation.interval_time_s,
        simulation.acceleration_measurements_m_s2,
        color=OBSERVATION_COLOR,
        linewidth=0.8,
        alpha=0.85,
        label="Measured acceleration",
    )
    axis.set_xlabel("Time (s)")
    axis.set_ylabel(r"Acceleration (m/s$^2$)")
    axis.grid(True, linewidth=0.35, alpha=0.35)
    axis.legend(ncol=2, loc="upper right")
    figure.tight_layout()
    _save(figure, path)


def plot_observation_scenarios(
    simulation: SimulationData,
    path: Path,
) -> None:
    figure, axes = plt.subplots(
        3,
        1,
        figsize=(6.7, 5.4),
        sharex=True,
    )
    for axis, (scenario_name, scenario) in zip(
        axes,
        simulation.scenarios.items(),
        strict=True,
    ):
        axis.plot(
            simulation.time_s,
            simulation.true_velocity_m_s,
            color=TRUTH_COLOR,
            linewidth=1.4,
            label="True velocity",
        )
        axis.scatter(
            simulation.time_s,
            scenario.velocity_observations,
            color=OBSERVATION_COLOR,
            s=5,
            alpha=0.65,
            label="Observations",
        )
        if np.any(scenario.outlier_mask):
            axis.scatter(
                simulation.time_s[scenario.outlier_mask],
                scenario.velocity_observations[scenario.outlier_mask],
                color=OUTLIER_COLOR,
                s=11,
                label="Injected outliers",
                zorder=3,
            )
        axis.set_ylabel("Velocity\n(m/s)")
        axis.set_title(SCENARIO_LABELS[scenario_name], loc="left", fontsize=8)
        axis.grid(True, linewidth=0.35, alpha=0.3)
    axes[0].legend(ncol=3, loc="upper right", fontsize=7)
    axes[-1].set_xlabel("Time (s)")
    figure.tight_layout(h_pad=0.65)
    _save(figure, path)


def plot_velocity_estimates(
    simulation: SimulationData,
    estimates: dict[tuple[str, str], EstimatorResult],
    path: Path,
) -> None:
    figure, axes = plt.subplots(
        3,
        1,
        figsize=(6.7, 5.4),
        sharex=True,
    )
    for axis, scenario_name in zip(
        axes,
        simulation.scenarios,
        strict=True,
    ):
        axis.plot(
            simulation.time_s,
            simulation.true_velocity_m_s,
            color=TRUTH_COLOR,
            linewidth=1.6,
            label="Ground truth",
        )
        for loss_name in LOSS_COLORS:
            estimate = estimates[(scenario_name, loss_name)]
            axis.plot(
                simulation.time_s,
                estimate.velocity_m_s,
                color=LOSS_COLORS[loss_name],
                linewidth=1.0,
                label=LOSS_LABELS[loss_name],
            )
        axis.set_ylabel("Velocity\n(m/s)")
        axis.set_title(SCENARIO_LABELS[scenario_name], loc="left", fontsize=8)
        axis.grid(True, linewidth=0.35, alpha=0.3)
    axes[0].legend(ncol=4, loc="upper right", fontsize=7)
    axes[-1].set_xlabel("Time (s)")
    figure.tight_layout(h_pad=0.65)
    _save(figure, path)


def plot_position_estimates(
    simulation: SimulationData,
    estimates: dict[tuple[str, str], EstimatorResult],
    path: Path,
) -> None:
    figure, axes = plt.subplots(
        3,
        1,
        figsize=(6.7, 5.4),
        sharex=True,
    )
    for axis, scenario_name in zip(
        axes,
        simulation.scenarios,
        strict=True,
    ):
        axis.plot(
            simulation.time_s,
            simulation.true_position_m,
            color=TRUTH_COLOR,
            linewidth=1.6,
            label="Ground truth",
        )
        for loss_name in LOSS_COLORS:
            estimate = estimates[(scenario_name, loss_name)]
            axis.plot(
                simulation.time_s,
                estimate.position_m,
                color=LOSS_COLORS[loss_name],
                linewidth=1.0,
                label=LOSS_LABELS[loss_name],
            )
        axis.set_ylabel("Position\n(m)")
        axis.set_title(SCENARIO_LABELS[scenario_name], loc="left", fontsize=8)
        axis.grid(True, linewidth=0.35, alpha=0.3)
    axes[0].legend(ncol=4, loc="upper left", fontsize=7)
    axes[-1].set_xlabel("Time (s)")
    figure.tight_layout(h_pad=0.65)
    _save(figure, path)


def plot_relative_displacement_errors(
    simulation: SimulationData,
    estimates: dict[tuple[str, str], EstimatorResult],
    path: Path,
) -> None:
    figure, axes = plt.subplots(
        3,
        1,
        figsize=(6.7, 5.4),
        sharex=True,
    )
    for axis, scenario_name in zip(
        axes,
        simulation.scenarios,
        strict=True,
    ):
        axis.axhline(0.0, color=TRUTH_COLOR, linewidth=0.7)
        for loss_name in LOSS_COLORS:
            estimate = estimates[(scenario_name, loss_name)]
            error = relative_displacement_error(
                estimate.position_m,
                simulation.true_position_m,
            )
            axis.plot(
                simulation.time_s,
                error,
                color=LOSS_COLORS[loss_name],
                linewidth=1.1,
                label=LOSS_LABELS[loss_name],
            )
        axis.set_ylabel("Relative error\n(m)")
        axis.set_title(SCENARIO_LABELS[scenario_name], loc="left", fontsize=8)
        axis.grid(True, linewidth=0.35, alpha=0.3)
    axes[0].legend(ncol=3, loc="upper right", fontsize=7)
    axes[-1].set_xlabel("Time (s)")
    figure.tight_layout(h_pad=0.65)
    _save(figure, path)


def plot_rmse_comparison(metrics: pd.DataFrame, path: Path) -> None:
    # Absolute-position RMSE remains in the saved metrics. It is omitted from
    # this primary figure because the Phase 2 anchor makes it numerically
    # redundant with relative-displacement RMSE for the current experiment.
    metric_columns = [
        ("velocity_rmse_m_s", "Velocity RMSE\n(m/s)"),
        ("relative_displacement_rmse_m", "Relative displacement RMSE\n(m)"),
    ]
    figure, axes = plt.subplots(1, 2, figsize=(6.4, 2.35))
    x = np.arange(3, dtype=float)
    bar_width = 0.24
    for axis, (column, label) in zip(axes, metric_columns, strict=True):
        for offset_index, loss_name in enumerate(LOSS_COLORS):
            values = [
                float(
                    metrics.loc[
                        (metrics["scenario"] == scenario)
                        & (metrics["loss"] == loss_name),
                        column,
                    ].iloc[0]
                )
                for scenario in SCENARIO_LABELS
            ]
            axis.bar(
                x + (offset_index - 1) * bar_width,
                values,
                width=bar_width,
                color=LOSS_COLORS[loss_name],
                label=LOSS_LABELS[loss_name],
            )
        axis.set_xticks(x)
        axis.set_xticklabels(
            ["Gaussian", "Isolated", "Contiguous"],
            rotation=15,
            ha="right",
        )
        axis.set_ylabel(label, fontsize=9)
        axis.tick_params(axis="both", labelsize=8)
        axis.grid(True, axis="y", linewidth=0.35, alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        fontsize=8,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.88), w_pad=2.0)
    _save(figure, path)


def generate_preliminary_figures(
    simulation: SimulationData,
    estimates: dict[tuple[str, str], EstimatorResult],
    metrics: pd.DataFrame,
    output_directory: Path,
) -> None:
    configure_plot_style()
    plot_acceleration(simulation, output_directory / "acceleration.pdf")
    plot_observation_scenarios(
        simulation,
        output_directory / "observation_scenarios.pdf",
    )
    plot_velocity_estimates(
        simulation,
        estimates,
        output_directory / "velocity_estimates.pdf",
    )
    plot_position_estimates(
        simulation,
        estimates,
        output_directory / "position_estimates.pdf",
    )
    plot_relative_displacement_errors(
        simulation,
        estimates,
        output_directory / "relative_displacement_error.pdf",
    )
    plot_rmse_comparison(metrics, output_directory / "rmse_comparison.pdf")
