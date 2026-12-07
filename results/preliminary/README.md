# Preliminary results

These outputs come from one 20 s synthetic trajectory with simulation seed
1505 and corruption seed 1506. They are preliminary demonstration results,
not formal Monte Carlo conclusions.

## Frozen demonstration settings

- 0.1 s sampling interval and 201 state samples.
- Acceleration noise standard deviation 0.05 m/s^2.
- Velocity noise standard deviation 0.1 m/s.
- Observation weight 1 and Huber threshold 1.5.
- Twenty matched outliers of magnitude 0.5 m/s in the isolated and
  contiguous scenarios.

The exact configuration is stored in config.json.

## Main metrics

| Scenario | Loss | Velocity RMSE (m/s) | Relative displacement RMSE (m) | Endpoint error (m) |
|---|---:|---:|---:|---:|
| Gaussian | Quadratic | 0.0295 | 0.2079 | 0.2910 |
| Gaussian | L1 | 0.0265 | 0.1563 | 0.1892 |
| Gaussian | Huber | 0.0292 | 0.2075 | 0.2876 |
| Isolated | Quadratic | 0.0423 | 0.1787 | 0.2922 |
| Isolated | L1 | 0.0307 | 0.2064 | 0.2683 |
| Isolated | Huber | 0.0327 | 0.2253 | 0.3406 |
| Contiguous | Quadratic | 0.0338 | 0.2052 | 0.2910 |
| Contiguous | L1 | 0.0262 | 0.1436 | 0.1713 |
| Contiguous | Huber | 0.0284 | 0.1519 | 0.2100 |

## Preliminary observations

- Both nonquadratic losses reduced velocity RMSE relative to quadratic loss
  in the two corrupted scenarios for this seed.
- In the isolated scenario, velocity and relative-displacement rankings
  differed: quadratic loss had the lowest relative-displacement RMSE even
  though it had the highest velocity RMSE.
- In the contiguous scenario, L1 and Huber had lower velocity and
  displacement RMSE than quadratic loss.
- The contiguous scenario was not uniformly worse than the isolated
  scenario. Temporal placement and error accumulation matter.
- The Gaussian realization also favored L1. One realization cannot test
  average Gaussian efficiency, so this is not a general conclusion.
- L1 required more OSQP solve time than quadratic or Huber in these nine
  solves, but every solve completed in milliseconds. This is not a formal
  runtime benchmark.

## Limitations

The settings have not been validated, and the results use one trajectory,
one noise realization, and one corruption placement per pattern. Phase 3
must use separate validation data and repeated paired trials.
