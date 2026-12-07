"""Publication-quality vector figures for formal Phase 3A outputs."""

from __future__ import annotations

import json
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


LOSS_COLORS = {
    "quadratic": "#C0392B",
    "l1": "#276FBF",
    "huber": "#2E8B57",
}
LOSS_LABELS = {"quadratic": "Quadratic", "l1": r"$L_1$", "huber": "Huber"}
TRUTH_COLOR = "#263238"
SECONDARY_COLOR = "#607D8B"


def configure_style() -> None:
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


def _aggregate_lookup(
    aggregate: pd.DataFrame,
    condition_id: str,
    loss: str,
    metric: str,
) -> pd.Series:
    return aggregate.loc[
        (aggregate["condition_id"] == condition_id)
        & (aggregate["loss"] == loss)
        & (aggregate["metric"] == metric)
    ].iloc[0]


def _mean_and_error(row: pd.Series) -> tuple[float, tuple[float, float]]:
    mean = float(row["mean"])
    return mean, (
        mean - float(row["bootstrap_mean_ci_lower"]),
        float(row["bootstrap_mean_ci_upper"]) - mean,
    )


def plot_hyperparameter_sensitivity(
    validation_summary: pd.DataFrame,
    selected: dict[str, dict[str, object]],
    path: Path,
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(7.2, 2.45))
    criterion = "equal_scenario_mean_velocity_rmse_m_s"
    for axis, loss in zip(axes[:2], ("quadratic", "l1"), strict=True):
        rows = validation_summary.loc[validation_summary["loss"] == loss].sort_values(
            "lambda_obs"
        )
        axis.plot(
            rows["lambda_obs"],
            rows[criterion],
            marker="o",
            color=LOSS_COLORS[loss],
            linewidth=1.3,
        )
        axis.axvline(
            float(selected[loss]["lambda_obs"]),
            color=TRUTH_COLOR,
            linestyle="--",
            linewidth=0.8,
        )
        axis.set_xscale("log")
        axis.set_xlabel(r"Observation weight $\lambda$")
        axis.set_ylabel("Validation velocity RMSE\n(m/s)")
        axis.set_title(LOSS_LABELS[loss])
        axis.grid(True, linewidth=0.35, alpha=0.3)

    huber = validation_summary.loc[validation_summary["loss"] == "huber"]
    heatmap = huber.pivot(index="kappa", columns="lambda_obs", values=criterion)
    image = axes[2].imshow(heatmap.to_numpy(), origin="lower", aspect="auto", cmap="viridis")
    axes[2].set_xticks(np.arange(len(heatmap.columns)))
    axes[2].set_xticklabels([f"{value:g}" for value in heatmap.columns])
    axes[2].set_yticks(np.arange(len(heatmap.index)))
    axes[2].set_yticklabels([f"{value:g}" for value in heatmap.index])
    axes[2].set_xlabel(r"Observation weight $\lambda$")
    axes[2].set_ylabel(r"Huber threshold $\kappa$")
    axes[2].set_title("Huber validation RMSE")
    chosen_lambda = float(selected["huber"]["lambda_obs"])
    chosen_kappa = float(selected["huber"]["kappa"])
    chosen_x = list(heatmap.columns).index(chosen_lambda)
    chosen_y = list(heatmap.index).index(chosen_kappa)
    axes[2].scatter(chosen_x, chosen_y, marker="s", facecolors="none", edgecolors="white", s=80, linewidths=1.2)
    colorbar = figure.colorbar(image, ax=axes[2], fraction=0.047, pad=0.04)
    colorbar.set_label("Velocity RMSE (m/s)")
    figure.tight_layout(w_pad=1.4)
    _save(figure, path)


def _bar_comparison(
    aggregate: pd.DataFrame,
    conditions: list[tuple[str, str]],
    path: Path,
    *,
    label_rotation: float = 15.0,
) -> None:
    metrics = [
        ("velocity_rmse_m_s", "Velocity RMSE\n(m/s)"),
        ("relative_displacement_rmse_m", "Relative displacement RMSE\n(m)"),
    ]
    figure, axes = plt.subplots(1, 2, figsize=(6.7, 2.45))
    x = np.arange(len(conditions), dtype=float)
    width = 0.24
    for axis, (metric, ylabel) in zip(axes, metrics, strict=True):
        for offset, loss in enumerate(LOSS_COLORS):
            means: list[float] = []
            lower: list[float] = []
            upper: list[float] = []
            for condition_id, _ in conditions:
                mean, error = _mean_and_error(
                    _aggregate_lookup(aggregate, condition_id, loss, metric)
                )
                means.append(mean)
                lower.append(error[0])
                upper.append(error[1])
            axis.bar(
                x + (offset - 1) * width,
                means,
                width=width,
                color=LOSS_COLORS[loss],
                label=LOSS_LABELS[loss],
                yerr=np.array([lower, upper]),
                error_kw={"elinewidth": 0.7, "capsize": 2},
            )
        axis.set_xticks(x)
        axis.set_xticklabels(
            [label for _, label in conditions],
            rotation=label_rotation,
            ha="right" if label_rotation else "center",
        )
        axis.set_ylabel(ylabel)
        axis.grid(True, axis="y", linewidth=0.35, alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.88), w_pad=1.6)
    _save(figure, path)


def plot_baseline_comparison(aggregate: pd.DataFrame, path: Path) -> None:
    _bar_comparison(
        aggregate,
        [
            ("gaussian", "Gaussian"),
            ("isolated_mixed_r0.10_m5", "Isolated"),
            ("contiguous_mixed_r0.10_m5", "Contiguous"),
        ],
        path,
    )


def plot_corruption_pattern_comparison(aggregate: pd.DataFrame, path: Path) -> None:
    _bar_comparison(
        aggregate,
        [
            ("isolated_mixed_r0.10_m5", "Iso.\nmixed"),
            ("contiguous_mixed_r0.10_m5", "Contig.\nmixed"),
            ("isolated_same_r0.10_m5", "Iso.\nsame sign"),
            ("contiguous_same_r0.10_m5", "Contig.\nsame sign"),
        ],
        path,
        label_rotation=0.0,
    )


def _sensitivity_condition(
    temporal: str,
    *,
    fraction: float,
    magnitude: float,
) -> str:
    if fraction == 0.0:
        return "gaussian"
    if np.isclose(fraction, 0.10) and np.isclose(magnitude, 5.0):
        return f"{temporal}_mixed_r0.10_m5"
    if np.isclose(magnitude, 5.0):
        return f"{temporal}_mixed_r{fraction:.2f}_m5"
    return f"{temporal}_mixed_r0.10_m{magnitude:g}"


def _plot_sensitivity(
    aggregate: pd.DataFrame,
    x_values: tuple[float, ...],
    *,
    varying: str,
    path: Path,
) -> None:
    metrics = [
        ("velocity_rmse_m_s", "Velocity RMSE (m/s)"),
        ("relative_displacement_rmse_m", "Relative displacement RMSE (m)"),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(6.8, 4.8), sharex="col")
    for column, temporal in enumerate(("isolated", "contiguous")):
        for row_index, (metric, ylabel) in enumerate(metrics):
            axis = axes[row_index, column]
            for loss in LOSS_COLORS:
                means: list[float] = []
                lowers: list[float] = []
                uppers: list[float] = []
                for value in x_values:
                    fraction = value if varying == "fraction" else 0.10
                    magnitude = value if varying == "magnitude" else 5.0
                    condition = _sensitivity_condition(
                        temporal,
                        fraction=fraction,
                        magnitude=magnitude,
                    )
                    mean, error = _mean_and_error(
                        _aggregate_lookup(aggregate, condition, loss, metric)
                    )
                    means.append(mean)
                    lowers.append(error[0])
                    uppers.append(error[1])
                axis.errorbar(
                    x_values,
                    means,
                    yerr=np.array([lowers, uppers]),
                    color=LOSS_COLORS[loss],
                    label=LOSS_LABELS[loss],
                    marker="o",
                    markersize=3.5,
                    linewidth=1.2,
                    capsize=2,
                )
            axis.set_ylabel(ylabel)
            axis.grid(True, linewidth=0.35, alpha=0.3)
            if row_index == 0:
                axis.set_title(f"{temporal.capitalize()} mixed-sign outliers")
            if row_index == 1:
                axis.set_xlabel(
                    "Outlier proportion"
                    if varying == "fraction"
                    else r"Outlier magnitude ($\sigma_v$)"
                )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.01))
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.94), h_pad=1.2, w_pad=1.2)
    _save(figure, path)


def plot_outlier_ratio_sensitivity(aggregate: pd.DataFrame, path: Path) -> None:
    _plot_sensitivity(
        aggregate,
        (0.0, 0.05, 0.10, 0.20, 0.30),
        varying="fraction",
        path=path,
    )


def plot_outlier_magnitude_sensitivity(aggregate: pd.DataFrame, path: Path) -> None:
    _plot_sensitivity(
        aggregate,
        (1.0, 3.0, 5.0, 10.0, 20.0),
        varying="magnitude",
        path=path,
    )


def plot_displacement_decomposition(data: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(3, 1, figsize=(6.7, 5.4), sharex=True)
    for axis, loss in zip(axes, LOSS_COLORS, strict=True):
        rows = data.loc[data["loss"] == loss].sort_values("sample")
        axis.plot(
            rows["time_s"],
            rows["signed_relative_displacement_error_m"],
            color=TRUTH_COLOR,
            linewidth=1.4,
            label="Signed displacement error",
        )
        axis.plot(
            rows["time_s"],
            rows["accumulated_velocity_error_m"],
            color=LOSS_COLORS[loss],
            linewidth=1.1,
            linestyle="--",
            label="Accumulated velocity error",
        )
        axis.plot(
            rows["time_s"],
            rows["accumulated_process_correction_m"],
            color=SECONDARY_COLOR,
            linewidth=1.1,
            linestyle=":",
            label="Process-residual correction",
        )
        axis.axhline(0.0, color="#B0BEC5", linewidth=0.6)
        axis.set_ylabel("Displacement\ncontribution (m)")
        axis.set_title(LOSS_LABELS[loss], loc="left", fontsize=8)
        axis.grid(True, linewidth=0.35, alpha=0.3)
    axes[0].legend(ncol=3, loc="upper left", fontsize=7)
    axes[-1].set_xlabel("Time (s)")
    figure.tight_layout(h_pad=0.7)
    _save(figure, path)


def plot_position_prior_verification(data: pd.DataFrame, path: Path) -> None:
    panels = [
        ("estimated_initial_position_m", r"Estimated $p_0$ (m)"),
        ("absolute_position_rmse_m", "Absolute position RMSE (m)"),
        ("relative_displacement_rmse_m", "Relative displacement RMSE (m)"),
        ("velocity_rmse_m_s", "Velocity RMSE (m/s)"),
        ("estimated_bias_m_s2", r"Estimated bias (m/s$^2$)"),
        ("max_position_translation_error_m", "Translation identity error (m)"),
    ]
    figure, axes = plt.subplots(2, 3, figsize=(7.2, 4.6))
    for axis, (column, ylabel) in zip(axes.flat, panels, strict=True):
        for loss in LOSS_COLORS:
            rows = data.loc[data["loss"] == loss].sort_values("prior_position_mean_m")
            axis.plot(
                rows["prior_position_mean_m"],
                rows[column],
                marker="o",
                color=LOSS_COLORS[loss],
                linewidth=1.1,
                label=LOSS_LABELS[loss],
            )
        if column == "estimated_initial_position_m":
            limits = data["prior_position_mean_m"].to_numpy()
            axis.plot(limits, limits, color=TRUTH_COLOR, linestyle="--", linewidth=0.8, label="Anchor")
        if column == "max_position_translation_error_m":
            axis.set_yscale("log")
        axis.set_xlabel(r"Position-prior mean $\mu_p$ (m)")
        axis.set_ylabel(ylabel)
        axis.grid(True, linewidth=0.35, alpha=0.3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.01))
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.94), h_pad=1.0, w_pad=1.1)
    _save(figure, path)


def plot_computational_performance(results: pd.DataFrame, path: Path) -> None:
    timing_rows = results.loc[
        results["experiment_tags"].str.contains("timing")
        & results["solver_status"].isin(["optimal", "optimal_inaccurate"])
    ]
    panels = [
        ("construction_time_s", "Problem construction (ms)"),
        ("solver_time_s", "Solver-reported time (ms)"),
        ("total_time_s", "Total estimation time (ms)"),
    ]
    figure, axes = plt.subplots(1, 3, figsize=(6.9, 2.55))
    for axis, (column, ylabel) in zip(axes, panels, strict=True):
        values = [
            1000.0 * timing_rows.loc[timing_rows["loss"] == loss, column].dropna().to_numpy()
            for loss in LOSS_COLORS
        ]
        boxes = axis.boxplot(
            values,
            tick_labels=[LOSS_LABELS[loss] for loss in LOSS_COLORS],
            patch_artist=True,
            showfliers=False,
        )
        for box, loss in zip(boxes["boxes"], LOSS_COLORS, strict=True):
            box.set_facecolor(LOSS_COLORS[loss])
            box.set_alpha(0.85)
        axis.set_ylabel(ylabel)
        axis.tick_params(axis="x", rotation=15)
        axis.grid(True, axis="y", linewidth=0.35, alpha=0.3)
    figure.tight_layout(w_pad=1.2)
    _save(figure, path)


def generate_formal_figures(results_directory: Path, figures_directory: Path) -> None:
    configure_style()
    figures_directory.mkdir(parents=True, exist_ok=True)
    validation_summary = pd.read_csv(results_directory / "validation_summary.csv")
    selected = json.loads(
        (results_directory / "selected_hyperparameters.json").read_text(encoding="utf-8")
    )["selected"]
    aggregate = pd.read_csv(results_directory / "aggregate_metrics.csv")
    results = pd.read_csv(results_directory / "trial_metrics.csv")
    decomposition = pd.read_csv(results_directory / "displacement_decomposition.csv")
    prior = pd.read_csv(results_directory / "position_prior_results.csv")

    plot_hyperparameter_sensitivity(
        validation_summary,
        selected,
        figures_directory / "hyperparameter_sensitivity.pdf",
    )
    plot_baseline_comparison(
        aggregate,
        figures_directory / "baseline_comparison.pdf",
    )
    plot_outlier_ratio_sensitivity(
        aggregate,
        figures_directory / "outlier_ratio_sensitivity.pdf",
    )
    plot_outlier_magnitude_sensitivity(
        aggregate,
        figures_directory / "outlier_magnitude_sensitivity.pdf",
    )
    plot_corruption_pattern_comparison(
        aggregate,
        figures_directory / "corruption_pattern_comparison.pdf",
    )
    plot_displacement_decomposition(
        decomposition,
        figures_directory / "displacement_decomposition.pdf",
    )
    plot_position_prior_verification(
        prior,
        figures_directory / "position_prior_verification.pdf",
    )
    plot_computational_performance(
        results,
        figures_directory / "computational_performance.pdf",
    )

