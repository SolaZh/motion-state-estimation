"""Statistical aggregation for paired Phase 3A experiments."""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .formal_config import FormalExperimentConfig


FloatArray = NDArray[np.float64]

ACCURACY_METRICS = (
    "velocity_rmse_m_s",
    "absolute_position_rmse_m",
    "relative_displacement_rmse_m",
    "endpoint_displacement_error_m",
    "bias_absolute_error_m_s2",
)


def stable_seed(base_seed: int, label: str) -> int:
    return int(base_seed + zlib.crc32(label.encode("utf-8"))) % (2**32)


def bootstrap_mean_ci(
    values: FloatArray,
    *,
    resamples: int,
    seed: int,
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan")
    if values.size == 1:
        scalar = float(values[0])
        return scalar, scalar
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(resamples, values.size))
    means = values[indices].mean(axis=1)
    lower, upper = np.quantile(means, [0.025, 0.975])
    return float(lower), float(upper)


def summarize_validation(
    results: pd.DataFrame,
    config: FormalExperimentConfig,
) -> tuple[pd.DataFrame, dict[str, dict[str, float | bool | None]]]:
    """Apply equal scenario weighting and freeze one configuration per loss."""

    successful = results.loc[results["solver_status"].isin(["optimal", "optimal_inaccurate"])].copy()
    scenario_means = (
        successful.groupby(
            ["estimator_config_id", "loss", "lambda_obs", "kappa", "scenario"],
            dropna=False,
        )[
            [
                "velocity_rmse_m_s",
                "relative_displacement_rmse_m",
                "endpoint_displacement_error_m",
            ]
        ]
        .mean()
        .reset_index()
    )
    summary = (
        scenario_means.groupby(
            ["estimator_config_id", "loss", "lambda_obs", "kappa"],
            dropna=False,
        )
        .agg(
            equal_scenario_mean_velocity_rmse_m_s=("velocity_rmse_m_s", "mean"),
            equal_scenario_mean_relative_displacement_rmse_m=(
                "relative_displacement_rmse_m",
                "mean",
            ),
            equal_scenario_mean_endpoint_error_m=(
                "endpoint_displacement_error_m",
                "mean",
            ),
            scenario_count=("scenario", "nunique"),
        )
        .reset_index()
    )

    selected: dict[str, dict[str, float | bool | None]] = {}
    criterion = "equal_scenario_mean_velocity_rmse_m_s"
    for loss in ("quadratic", "l1", "huber"):
        candidates = summary.loc[summary["loss"] == loss].copy()
        if candidates.empty:
            raise ValueError(f"No successful validation configuration for {loss}")
        best_value = float(candidates[criterion].min())
        tied = candidates.loc[
            candidates[criterion] <= best_value + config.hyperparameter_tie_tolerance
        ].sort_values(["lambda_obs", "kappa"], na_position="first")
        row = tied.iloc[0]
        lambda_value = float(row["lambda_obs"])
        kappa_value = (
            float(row["kappa"]) if pd.notna(row["kappa"]) else None
        )
        lambda_min = float(candidates["lambda_obs"].min())
        lambda_max = float(candidates["lambda_obs"].max())
        at_boundary = lambda_value in {lambda_min, lambda_max}
        if kappa_value is not None:
            kappa_min = float(candidates["kappa"].min())
            kappa_max = float(candidates["kappa"].max())
            at_boundary = at_boundary or kappa_value in {kappa_min, kappa_max}
        selected[loss] = {
            "lambda_obs": lambda_value,
            "kappa": kappa_value,
            "validation_score": float(row[criterion]),
            "at_initial_grid_boundary": bool(at_boundary),
        }
    return summary, selected


def aggregate_formal_metrics(
    results: pd.DataFrame,
    config: FormalExperimentConfig,
) -> pd.DataFrame:
    """Return long-form central tendency and bootstrap uncertainty."""

    records: list[dict[str, float | int | str]] = []
    for (condition_id, loss), group in results.groupby(["condition_id", "loss"]):
        successful = group.loc[
            group["solver_status"].isin(["optimal", "optimal_inaccurate"])
        ]
        for metric in ACCURACY_METRICS:
            values = successful[metric].to_numpy(dtype=float)
            lower, upper = bootstrap_mean_ci(
                values,
                resamples=config.bootstrap_resamples,
                seed=stable_seed(config.bootstrap_seed, f"{condition_id}|{loss}|{metric}"),
            )
            records.append(
                {
                    "condition_id": str(condition_id),
                    "loss": str(loss),
                    "metric": metric,
                    "trial_count": int(group["trial_id"].nunique()),
                    "successful_count": int(values.size),
                    "failure_count": int(len(group) - len(successful)),
                    "mean": float(np.mean(values)) if values.size else float("nan"),
                    "std": (
                        float(np.std(values, ddof=1))
                        if values.size > 1
                        else 0.0 if values.size == 1 else float("nan")
                    ),
                    "median": float(np.median(values)) if values.size else float("nan"),
                    "bootstrap_mean_ci_lower": lower,
                    "bootstrap_mean_ci_upper": upper,
                }
            )
    return pd.DataFrame.from_records(records)


def _difference_record(
    values: FloatArray,
    *,
    config: FormalExperimentConfig,
    seed_label: str,
    metadata: dict[str, str],
) -> dict[str, float | int | str]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    lower, upper = bootstrap_mean_ci(
        values,
        resamples=config.bootstrap_resamples,
        seed=stable_seed(config.bootstrap_seed, seed_label),
    )
    return {
        **metadata,
        "paired_count": int(values.size),
        "mean_difference": float(np.mean(values)) if values.size else float("nan"),
        "std_difference": (
            float(np.std(values, ddof=1))
            if values.size > 1
            else 0.0 if values.size == 1 else float("nan")
        ),
        "median_difference": float(np.median(values)) if values.size else float("nan"),
        "bootstrap_mean_ci_lower": lower,
        "bootstrap_mean_ci_upper": upper,
    }


def paired_loss_comparisons(
    results: pd.DataFrame,
    config: FormalExperimentConfig,
) -> pd.DataFrame:
    """Compute loss contrasts and the predeclared 2x2 factorial contrasts."""

    successful = results.loc[
        results["solver_status"].isin(["optimal", "optimal_inaccurate"])
    ]
    records: list[dict[str, float | int | str]] = []
    loss_pairs = (("l1", "quadratic"), ("huber", "quadratic"), ("huber", "l1"))
    for condition_id, group in successful.groupby("condition_id"):
        for metric in ACCURACY_METRICS:
            pivot = group.pivot(index="trial_id", columns="loss", values=metric)
            for comparator, reference in loss_pairs:
                if comparator not in pivot or reference not in pivot:
                    continue
                values = (pivot[comparator] - pivot[reference]).dropna().to_numpy()
                label = f"{condition_id}|{metric}|{comparator}-{reference}"
                records.append(
                    _difference_record(
                        values,
                        config=config,
                        seed_label=label,
                        metadata={
                            "comparison_type": "loss",
                            "condition_id": str(condition_id),
                            "metric": metric,
                            "contrast": f"{comparator}_minus_{reference}",
                            "comparator": comparator,
                            "reference": reference,
                        },
                    )
                )

    factorial_ids = {
        "isolated_mixed": "isolated_mixed_r0.10_m5",
        "contiguous_mixed": "contiguous_mixed_r0.10_m5",
        "isolated_same": "isolated_same_r0.10_m5",
        "contiguous_same": "contiguous_same_r0.10_m5",
    }
    factorial = successful.loc[
        successful["condition_id"].isin(factorial_ids.values())
    ]
    for loss in ("quadratic", "l1", "huber"):
        loss_rows = factorial.loc[factorial["loss"] == loss]
        for metric in ACCURACY_METRICS:
            pivot = loss_rows.pivot(index="trial_id", columns="condition_id", values=metric)
            if not set(factorial_ids.values()).issubset(pivot.columns):
                continue
            im = pivot[factorial_ids["isolated_mixed"]]
            cm = pivot[factorial_ids["contiguous_mixed"]]
            iss = pivot[factorial_ids["isolated_same"]]
            cs = pivot[factorial_ids["contiguous_same"]]
            contrasts = {
                "contiguous_minus_isolated_mixed": cm - im,
                "contiguous_minus_isolated_same": cs - iss,
                "same_minus_mixed_isolated": iss - im,
                "same_minus_mixed_contiguous": cs - cm,
                "temporal_by_sign_interaction": (cs - iss) - (cm - im),
            }
            for contrast_name, series in contrasts.items():
                values = series.dropna().to_numpy()
                label = f"factorial|{loss}|{metric}|{contrast_name}"
                records.append(
                    _difference_record(
                        values,
                        config=config,
                        seed_label=label,
                        metadata={
                            "comparison_type": "factorial",
                            "condition_id": "factorial_r0.10_m5",
                            "metric": metric,
                            "contrast": contrast_name,
                            "comparator": loss,
                            "reference": "paired_condition",
                        },
                    )
                )
    return pd.DataFrame.from_records(records)


def _pairwise_signature(values: dict[str, float], tolerance: float) -> tuple[int, int, int]:
    pairs = (("l1", "quadratic"), ("huber", "quadratic"), ("huber", "l1"))
    signature: list[int] = []
    for first, second in pairs:
        difference = values[first] - values[second]
        if abs(difference) <= tolerance:
            signature.append(0)
        else:
            signature.append(-1 if difference < 0.0 else 1)
    return tuple(signature)  # type: ignore[return-value]


def rank_disagreement_frequency(
    results: pd.DataFrame,
    *,
    tolerance: float,
) -> pd.DataFrame:
    """Count trials whose pairwise velocity and displacement rankings differ."""

    successful = results.loc[
        results["solver_status"].isin(["optimal", "optimal_inaccurate"])
    ]
    records: list[dict[str, float | int | str]] = []
    for condition_id, group in successful.groupby("condition_id"):
        disagreements = 0
        comparable = 0
        for _, trial in group.groupby("trial_id"):
            if set(trial["loss"]) != {"quadratic", "l1", "huber"}:
                continue
            velocity = dict(zip(trial["loss"], trial["velocity_rmse_m_s"], strict=True))
            displacement = dict(
                zip(
                    trial["loss"],
                    trial["relative_displacement_rmse_m"],
                    strict=True,
                )
            )
            comparable += 1
            disagreements += int(
                _pairwise_signature(velocity, tolerance)
                != _pairwise_signature(displacement, tolerance)
            )
        records.append(
            {
                "condition_id": str(condition_id),
                "comparable_trial_count": comparable,
                "rank_disagreement_count": disagreements,
                "rank_disagreement_frequency": (
                    disagreements / comparable if comparable else float("nan")
                ),
                "tie_tolerance": tolerance,
            }
        )
    return pd.DataFrame.from_records(records)

