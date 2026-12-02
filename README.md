# Learning quadrotor aerodynamics from flight data

MASC 520 (Deep Learning) final project, USC, Fall 2026. Solo project by Jedd Miguel.

This project replicates the core idea of NeuroBEM (Bauersfeld et al., RSS 2021): a quadrotor's
aerodynamic forces and torques can be learned from flight logs, and a neural network does better
when it only has to learn what a simple physics model leaves over. I then pushed on three
questions the paper doesn't answer directly:

1. What happens when the model is tested at speeds it never saw during training?
2. Does an ensemble *know* when it is out of its depth (does its uncertainty grow with speed)?
3. Do good one-step predictions still hold up when the model is integrated forward in time?

![Force error vs speed on the test flights](results/figures/F3_force_rmse_vs_speed.png)

## Results at a glance

All numbers below come from the test set, which I evaluated **once** (Nov 28, 2026), after every
modeling decision was fixed. The full tables with 95% confidence intervals, rollout results and
uncertainty metrics are in [`results/main_table.md`](results/main_table.md).

One-step prediction error on the 10 test flights (RMSE, lower is better; single models are the
mean over 3 seeds):

| Model | What it is | Force [N] | Torque [N·m] |
|---|---|---|---|
| P0b | physics only: ω² thrust + linear rotor drag, 15 fitted coefficients | 0.492 | 0.0158 |
| B1 | ridge regression on degree-2 features of the current sample | 0.341 | 0.0103 |
| B2 | ridge regression on the last 50 ms of velocity and body rates only | 0.294 | 0.0028 |
| M1 | MLP on the current sample | 0.263 | 0.0068 |
| M2 | physics prior + MLP that learns the residual | 0.225 | 0.0070 |
| M3 | physics prior + temporal conv net (TCN) over 50 ms of history | 0.183 | 0.0027 |
| M3ens | ensemble of 3 M3-style networks with Gaussian outputs | **0.149** | **0.0023** |

For context, NeuroBEM reports 0.335 N on its own test trajectories. That is a different flight
split, so it is a reference point, not a head-to-head comparison.

### What I found

I fixed five hypotheses (seven pass/fail criteria) before the test run. Verdicts:

| | Hypothesis | Verdict |
|---|---|---|
| H1 | Trained only on slow flight (≤ 5 m/s), the physics prior helps the network at higher speeds | Partly supported: force error above 5 m/s drops from 0.960 N (M1_Bs) to 0.874 N (M2_Bs), clearly on 2 of 3 seeds |
| H2a | Giving the model 50 ms of history helps | Supported for one-step error (force and torque, every seed). But in full 6-DOF rollouts M3 drifts *more* than M2 at 0.5 s above 5 m/s (15.83 vs 10.90 cm median) |
| H2b | Actuator-only history (motor speeds, no state history) helps | Partly supported: small one-step gain, and less drift than M2 in full rollouts on every seed (4.78 vs 5.27 cm at 0.5 s) |
| H3 | M3 lands within 25% of NeuroBEM's 0.335 N | Supported (0.183 N vs a 0.419 N threshold) |
| H4a | The ensemble's uncertainty is calibrated and grows with speed | Supported: 90% intervals cover 0.894 of force errors; σ is 3.08× larger above 5 m/s |
| H4b | Same, when the ensemble only saw slow flight | Partly supported: σ grows 7.44× but not enough; 90% intervals cover only 0.800 of force errors above 5 m/s |
| H5 | Fine-tuning with a rollout loss reduces rollout drift | Not supported: no measurable change at 0.25 s, and one-step force error got worse on every seed |

The surprise was B2. Plain ridge regression on the last 50 ms of velocity and body rates was the
best model under speed extrapolation (0.585 N above 5 m/s, vs 0.874 N for M2_Bs). The force and
torque targets are tied to accelerations, so a model that sees a short history can partly recover
them by differencing its inputs. I read the history-based gains above with that in mind.

## How the evaluation works

- **Data.** NeuroBEM's processed flight logs (400 Hz). 94 flights after dropping one logged at
  164 Hz. Split by flight into 66 train / 18 validation / 10 test, stratified by trajectory type
  and top speed. Test flights peak between 6.22 and 17.72 m/s.
  ([`results/splits_summary.json`](results/splits_summary.json))
- **Speed extrapolation (B_s).** Same flights, but training and validation keep only samples
  with |v| ≤ 5 m/s. Models are then scored on the test samples above 5 m/s.
- **Inputs.** Body velocity, body rates, gravity in the body frame, motor speeds and their
  derivatives, battery voltage. Never the measured accelerations, since the targets come from them.
- **Metric.** RMSE as defined in the paper's Table II, so the numbers are on the same scale.
  Confidence intervals resample whole flights (samples within a flight are correlated).
- **Rollouts.** Start from the recorded state, drive with the recorded motor speeds, and
  integrate the model's forces with RK4 for up to 0.5 s. An "oracle" row integrates the recorded
  forces instead, which shows how much drift comes from the data itself.
- **Test set.** Touched once. `scripts/evaluate_test.py` writes a lock file
  (`results/test_run.lock`) before reading any test data and refuses to run a second time. The
  hypothesis thresholds were written into [`docs/decisions.md`](docs/decisions.md) and
  [`configs/final_models.yaml`](configs/final_models.yaml) before that run.

## Quickstart

Python 3.12 or newer. I ran everything on Python 3.14 on an Apple Silicon Mac, training on the
MPS GPU.

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt      # CPU-only PyTorch on Linux/Windows; regular wheel (with MPS) on Mac

bash scripts/download_data.sh        # ~627 MB from the authors' server, see data/README.md
python scripts/verify_data.py
python scripts/make_splits.py --check
pytest tests/                        # some tests need the downloaded data
```

## Reproducing the results

**From the committed results (no data or GPU needed).** The table and figures are rebuilt from
the JSON files the test run wrote:

```bash
python scripts/make_main_table.py    # -> results/main_table.md
python scripts/make_figures.py       # -> results/figures/F2-F7
```

**The full pipeline**, in the order I ran it:

1. **Splits:** `python scripts/make_splits.py` (writes `data/splits.json`; `--check` verifies it).
2. **Baselines** P0a, P0b, B1, B2 and a noise-floor estimate: `python scripts/eval_baselines.py`
3. **Training:** `python -m src.train --config configs/<config>.yaml --seed <0|1|2>`. Each run
   appends its git hash and full config to `results/runs.csv`.

   | Label | Config | Label | Config |
   |---|---|---|---|
   | M1 | `m1_mlp_tuned` | M1_Bs | `m1_mlp_Bs_tuned` |
   | M2 | `m2_hybrid_mlp_tuned` | M2_Bs | `m2_hybrid_mlp_Bs_tuned` |
   | M3 | `m3_hybrid_tcn` | M3ens_Bs members | `m3_ensemble_member_Bs` |
   | M3act | `m3_hybrid_tcn_act` | M4 (transformer, exploratory) | `m4_hybrid_transformer` |
   | M3ens members | `m3_ensemble_member` | | |

   M2roll (H5) is a fine-tune of M2: `python scripts/finetune_rollout.py --seed <k> --lambda-1step 10`.
   [`configs/final_models.yaml`](configs/final_models.yaml) maps every label to its exact
   checkpoints. The hyperparameter sweep and the training queues I actually ran are
   `scripts/sweep_thu.sh` and `scripts/overnight_*.sh`. On the Mac, M3 takes about 4 to 5 s per
   epoch; don't train the TCN on CPU, it is roughly 90× slower.
4. **Validation analysis:** `scripts/eval_models.py --final`, `scripts/eval_rollout_horizons.py --final`
   (and `--mode full`), `scripts/eval_uncertainty.py`, `scripts/error_analysis.py`.
5. **Test run:** `scripts/evaluate_test.py`. Already done, so it will refuse; `--from-saved`
   re-derives the statistics from the saved raw outputs, and `--dry-run` runs the same pipeline
   on validation data.
6. **Table and figures:** `scripts/make_main_table.py`, `scripts/make_figures.py`.

Model checkpoints and prediction caches are not in the repo (size).

## Repo map

```
configs/    one YAML per model; final_models.yaml says which runs each label means
data/       README (source, citation), splits.json; raw data is downloaded, not committed
src/
  data/     loading, frame conventions, force/torque targets, splits, windowed datasets
  models/   physics prior (P0b), MLP, TCN, transformer, ensembles
  eval/     metrics, baselines, bootstrap CIs, model registry
  sim/      differentiable RK4 / semi-implicit Euler rollouts
  train.py  training entry point
scripts/    data download, evaluation, the one-time test run, tables and figures
tests/      frame conventions, targets, leakage between splits, models, rollouts, test-run guard
results/    every reported number (JSON/CSV/logs), main_table.md, figures/
notebooks/  01_eda.ipynb (exploration only; no project logic lives there)
docs/       decisions.md: my decision log
```

## Data

The NeuroBEM dataset is not redistributed here: the authors' server states no license, and the
processed data is ~627 MB. `scripts/download_data.sh` fetches it from the original source. See
[`data/README.md`](data/README.md).

## AI assistance

I used AI tools heavily on this project, which the course allows. Claude (Anthropic) wrote most
of the code from my specifications and helped plan and review the analysis; Codex and Antigravity
did read-only code reviews. I made the design and evaluation decisions, ran every experiment on
my own machine, and logged the decisions in [`docs/decisions.md`](docs/decisions.md). Every
number I report is read from a file in `results/`.

## Reference

Bauersfeld, L., Kaufmann, E., Foehn, P., Sun, S., and Scaramuzza, D. "NeuroBEM: Hybrid
Aerodynamic Quadrotor Model." *Robotics: Science and Systems (RSS) XVII*, 2021.
[arXiv:2106.08015](https://arxiv.org/abs/2106.08015)
