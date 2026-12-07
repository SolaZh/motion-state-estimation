# Comparing Convex Loss Functions for Motion State Estimation

This repository contains the ECE1505 final-project source code and reproducible numerical results for comparing convex loss functions in motion state estimation.

## Current status

Phase 1 theory, the Phase 2 preliminary implementation, and the Phase 3A formal
numerical experiments are complete. The workspace now contains the shared
estimators, independent mathematical checks, preserved preliminary outputs,
20 validation trials, and 50 paired formal test trials across 19 unique
conditions.

The preliminary outputs use one trajectory and one random seed. They are
demonstration results, not formal Monte Carlo conclusions. Formal outputs are
stored separately under `results/formal/`.

## Environment setup

The configured local environment uses Python 3.12 in .venv. From PowerShell:

    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt

Run the verification suite:

    python -m pytest -q -p no:cacheprovider

Run the preliminary nine-solve demonstration:

    python main.py preliminary

Reproduce the formal workflow stage by stage:

    python main.py formal-prepare
    python main.py formal-smoke
    python main.py formal-validation
    python main.py formal-validation-extend
    python main.py formal-test
    python main.py formal-plots

The Phase 2 implementation uses NumPy, SciPy, CVXPY, Matplotlib, Pandas,
and pytest as declared in `requirements.txt`. The preliminary estimators use
OSQP through CVXPY; the configured environment also exposes CLARABEL, SCS,
SCIPY, and HIGHS. The formal timing protocol uses one warm-up per loss,
disables warm starts, and records construction, solver, and total times.

## Repository layout

- `src`: simulation, estimators, metrics, experiment orchestration, and plotting.
- `tests`: mathematical and numerical verification tests.
- `results`: generated numerical tables and machine-readable outputs.
- `figures/generate_loss_functions.py`: optional figure-generation helper.

The formal implementation checkpoints trial-level CSV files and skips completed
trial/configuration keys when a numerical stage is resumed.
