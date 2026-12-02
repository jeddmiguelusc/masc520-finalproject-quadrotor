# results/

Every number in the README, poster and report is read from a file in this folder. Nothing here
is edited by hand: each file is written by the script named below. The test-set files are frozen
(tag `v0.9-results`).

## Start here

| File | What it is | Written by |
|---|---|---|
| `main_table.md` | All final test numbers with 95% CIs, and the hypothesis verdicts | `scripts/make_main_table.py` |
| `figures/F2`-`F7` | Report figures, from the test outputs | `scripts/make_figures.py` |

## Test set (evaluated once, Nov 28, 2026)

| File | What it is |
|---|---|
| `test_models.json` | One-step metrics, CIs, speed bins, paired comparisons |
| `test_uncertainty.json` | Ensemble calibration, coverage, σ vs speed (H4) |
| `test_rollout_translational.json`, `test_rollout_full.json` | Rollout position errors (+ per-start errors in the `.npz` files) |
| `test_timeseries.npz` | Predictions on the fastest test flight (figure F4) |
| `test_run.json`, `test_run.lock` | Record of the single run (git hash, registry hash, timing). The lock makes `evaluate_test.py` refuse a second run; don't delete it |

All written by `scripts/evaluate_test.py`.

## Final validation results (used to make every decision before the test run)

| File | What it is | Written by |
|---|---|---|
| `val_baselines.json`, `noise_floor.json` | Baselines P0a, P0b, B1, B2 and a target noise estimate | `scripts/eval_baselines.py` |
| `val_models_final.json`, `val_uncertainty_final.json` | Every final model on validation | `scripts/eval_models.py --final` |
| `rollout_horizons_val_final.json`, `rollout_horizons_val_full_final.json` | Rollouts at 0.1 / 0.25 / 0.5 s (translational and full 6-DOF) | `scripts/eval_rollout_horizons.py --final` |
| `val_rollout_final.json` | Rollout RMS view, both integrators | `scripts/eval_rollout.py --final` |
| `uncertainty_val_final.json` | Calibration curves, NLL, aleatoric vs epistemic | `scripts/eval_uncertainty.py` |
| `error_analysis_val_final*.{json,md}` | Error by trajectory type x speed, worst flights | `scripts/error_analysis.py` |

## Data checks

`frame_tests.json` (quaternion and acceleration conventions), `target_tests.json`,
`hover_thrust_fit.json`, `ground_contact.json`, `splits_summary.json`, `flight_summary.csv`,
`example_flights.json`, and the EDA figures `figures/eda_*.png`. Written by the tests,
`scripts/make_splits.py` and the EDA notebook.

## Training records

- `runs.csv`: one row per training run (git hash, full config, validation scores, wall time).
- `sweep_thu.json` / `.log`: the hyperparameter sweep (8 configs per model, same budget for each).
- `finetune_rollout_seed*.json` / `.log`: the rollout-loss fine-tune (H5).
- `overnight_*.log`, `eval_*.log`, `timing_bench.*`: console logs of the training queues,
  evaluations and the epoch-timing benchmark.

## Earlier versions (kept for the record, not used for any final number)

Written before the Nov 28 fixes to the rollout code and the switch to the final-model registry.
The `*_final` files above replace them.

`val_models.json`, `val_models_thu.json`, `val_models_act_default.json`, `val_uncertainty.json`,
`val_uncertainty_thu.json`, `val_rollout.json`, `rollout_horizons_val.json` (+ `_errors.npz`).

## Poster

`figures/poster/`: larger-type versions of the figures (P3-P6, `scripts/make_poster_figures.py`)
and the poster tables (T1-T7, `scripts/make_poster_tables.py`). Same frozen numbers, formatted
for the poster.
