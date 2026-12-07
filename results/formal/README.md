# Formal Phase 3A results

This directory contains the frozen configuration, validation records, formal
paired trials, statistical summaries, diagnostics, and timing data for Phase 3A.
No file in `results/preliminary/` was regenerated or modified.

## Core files

- `configuration.json`: predeclared design, baseline model, software, hardware,
  reuse rules, and expected call counts.
- `seed_manifest.json`: explicit disjoint validation/test dataset identifiers,
  seeds, profile assignments, and same-sign polarity.
- `validation_results.csv`: all initial and validation-only extension solves.
- `validation_summary.csv`: equally weighted scenario scores by parameter set.
- `selected_hyperparameters.json`: frozen global estimator parameters.
- `trial_metrics.csv`: 50 paired trials across 19 unique formal conditions and
  three losses.
- `aggregate_metrics.csv`: mean, standard deviation, median, and bootstrap 95%
  confidence interval for every condition, loss, and primary metric.
- `paired_comparisons.csv`: loss contrasts and factorial paired contrasts.
- `rank_disagreement.csv`: velocity-versus-displacement ranking disagreement.
- `solver_statistics.csv`: construction, solver, wall, total time, iterations,
  status, and failure message for every formal solve.
- `displacement_decomposition.csv`: signed time-series decomposition for the
  predeclared median representative case.
- `position_prior_results.csv`: prior-mean translation verification.
- `formal_run_summary.json`: completed call counts, failures, and coverage.

## Completion status

- 20 validation trials and 50 formal test trials;
- 4,700 validation solves after the boundary extension;
- 2,850 unique formal condition/loss solves;
- 7,633 total calls including smoke, warm-up, reference, anchor, and
  representative diagnostic solves;
- zero validation or formal solver failures;
- every formal condition has 50 paired trials for each loss.

See `docs/formal_results_analysis.md` for evidence-based interpretation and
`figures/formal/` for the vector figures.

