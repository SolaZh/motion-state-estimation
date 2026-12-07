"""Command-line entry point for the Phase 2 preliminary demonstration."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import ProjectConfig
from src.experiments import run_preliminary
from src.formal_config import FormalExperimentConfig
from src.formal_experiments import (
    finalize_formal_outputs,
    prepare_formal_experiment,
    run_formal_trials,
    run_smoke_test,
    run_validation,
    run_validation_extension,
)
from src.formal_plotting import generate_formal_figures


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ECE1505 motion-estimation preliminary demonstration"
    )
    parser.add_argument(
        "command",
        choices=(
            "preliminary",
            "formal-prepare",
            "formal-smoke",
            "formal-validation",
            "formal-validation-extend",
            "formal-test",
            "formal-plots",
            "formal-all",
        ),
        help="Run one reproducible project stage",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=None,
    )
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    if arguments.command == "preliminary":
        results_directory = arguments.results_dir or Path("results/preliminary")
        figures_directory = arguments.figures_dir or Path("figures/preliminary")
        run = run_preliminary(
            ProjectConfig(),
            results_directory=results_directory,
            figures_directory=figures_directory,
        )
        columns = [
            "scenario",
            "loss",
            "velocity_rmse_m_s",
            "relative_displacement_rmse_m",
            "endpoint_displacement_error_m",
            "bias_error_m_s2",
            "solver_status",
        ]
        print(run.metrics[columns].to_string(index=False))
        print(f"\nSaved results to {results_directory.resolve()}")
        print(f"Saved figures to {figures_directory.resolve()}")
        return

    formal_config = FormalExperimentConfig()
    results_directory = arguments.results_dir or Path("results/formal")
    figures_directory = arguments.figures_dir or Path("figures/formal")

    if arguments.command in {"formal-prepare", "formal-all"}:
        manifest = prepare_formal_experiment(formal_config, results_directory)
        print(f"Prepared {len(manifest)} validation/test manifest records.")
        if arguments.command == "formal-prepare":
            return

    if arguments.command in {"formal-smoke", "formal-all"}:
        smoke = run_smoke_test(formal_config, results_directory)
        print(f"Smoke test completed {len(smoke)} solver calls.")
        if arguments.command == "formal-smoke":
            return

    if arguments.command in {"formal-validation", "formal-all"}:
        validation, _, selected = run_validation(formal_config, results_directory)
        print(f"Validation contains {len(validation)} completed solver calls.")
        print(f"Selected hyperparameters: {selected}")
        if arguments.command == "formal-validation":
            return
        if any(
            bool(parameters["at_initial_grid_boundary"])
            for parameters in selected.values()
        ):
            raise RuntimeError(
                "A selected hyperparameter is on the initial grid boundary; "
                "review validation-only extension before formal testing."
            )

    if arguments.command == "formal-validation-extend":
        validation, _, selected = run_validation_extension(
            formal_config,
            results_directory,
        )
        print(
            f"Extended validation contains {len(validation)} completed "
            "solver calls."
        )
        print(f"Selected hyperparameters after extension: {selected}")
        return

    if arguments.command in {"formal-test", "formal-all"}:
        formal, warmup_calls = run_formal_trials(formal_config, results_directory)
        summary = finalize_formal_outputs(
            formal_config,
            results_directory,
            warmup_calls=warmup_calls,
        )
        print(f"Formal trial table contains {len(formal)} solver calls.")
        print(f"Run summary: {summary}")
        if arguments.command == "formal-test":
            return

    if arguments.command in {"formal-plots", "formal-all"}:
        generate_formal_figures(results_directory, figures_directory)
        print(f"Saved formal figures to {figures_directory.resolve()}")


if __name__ == "__main__":
    main()
