# Decision log

One entry per checkpoint (CP). For each: what I decided, why, and what I rejected.

## CP0: Setup

- I don't commit the dataset: the processed data is about 627 MB, way over GitHub's file limits, and the authors' server states no license.
- Instead, a script downloads it from the authors' server. The data is logged at 400 Hz, which is plenty to work with.
- I only download the processed data, the Readme, Flights.txt and testset.txt, and skip the raw logs.

## CP1: Loader, frame conventions, first look at the data

- Quaternions are Hamilton, stored as qx, qy, qz, qw, rotating body to world. The deciding test compared the position derivative with the body velocity rotated to the world frame.
- The acc columns are specific force (what the accelerometer reads), not kinematic acceleration (0.23 vs 9.81 m/s^2 residual). So the force target is F = m*acc, with no gravity subtracted.
- Fitted the hover thrust coefficient k, but k drifts about 5% between flight days.
- So the physics prior is refit on the training split only.

## CP2: Targets, ground-contact trimming

- Targets: force F = m*acc and torque M = J*ang_acc + w x Jw, both in the body frame.
- The angular acceleration column matches the derivative of the body rates.
- I only keep data in flight. Samples in ground contact are cut, since the contact force is not aerodynamic.

## CP3: Metrics, baselines, noise floor

- I use NeuroBEM's own Table II error definition (RMS over samples and the three components).
- Confidence intervals resample whole flights.
- Rejected resampling individual samples, since samples within a flight are correlated and the intervals would be too narrow.
- Rough noise-floor estimate of the targets: F = 0.007 N, M = 0.0022 N*m.

## CP4: Tuning, a new baseline, rollout simulator

- Every model gets the same tuning budget: 8 configs on split A with seed 0.
- The slow-only (B_s) models and the ensemble members reuse split A's choice, since B_s validation only has slow samples.
- Disclosure: I changed the selection metric partway through the sweep. Validation loss picked an M1 config with 15% worse force error, so I switched to the paper metric.
- Models with a history window can partly recover the targets by differencing their own inputs.
- Added baseline B2 (ridge regression on the last 50 ms of velocity and body rates only) and M3act (M3 with only actuator history) to measure this.
- B2 turned out to be the best model under speed extrapolation.
- Ensemble uses 3 members instead of 5.
- Wrote a differentiable rollout simulator (RK4 and semi-implicit Euler, translational and full 6-DOF).

## CP5: TCN, ensemble, transformer

- Every model is trained on 3 seeds.
- M3 reached 0.181 N on validation and the 3-member ensemble 0.155 N.
- M4 (transformer) was trained on 3 seeds without a sweep and came out about equal to M3, so I report it as exploratory only.

## CP6: Rollouts, rollout fine-tune, code review, uncertainty

- Rollouts are scored by median position error at 0.1, 0.25 and 0.5 s from 200 start points per flight.
- Even the recorded forces drift at high speed in translational mode, so I always show this "oracle" row and judge high-speed behavior in full 6-DOF mode.
- Rollout fine-tune (H5): the first setting failed, so I tried two more and kept the best one.
- Disclosure: those 3 settings were only tried on seed 0, and selection used validation start points from the same flights as the evaluation.
- After a code review with three AI agents, I fixed the RK4 inner steps, set one rule for diverged rollouts (counted as 10 m), and added a registry (configs/final_models.yaml) that pins each model label to its exact checkpoints.
- Disclosure: the data loader reads every file, test included, into memory before splitting. No reported number uses test data.
- Final models: M1 and M2 use their tuned configs, M3 and the ensemble use the default config.
- The tuned TCN tied on average but varied 4 times more across seeds and made a worse ensemble.
- Uncertainty is scored with Gaussian NLL and 90% interval coverage. The mixture NLL blows up under extrapolation, so it isn't the headline.
- The hardest validation flight is the worst for every model, physics included, so the problem is the flight itself and not one model.
- Disclosure: the 10 m cap also writes "10" into the velocity summaries of diverged rollouts. I don't use velocity rollout numbers anywhere.

## CP7: Test-run plan and hypothesis thresholds

Test set: A/test, 10 flights, 164,111 samples, evaluated once by scripts/evaluate_test.py.
Metric: paper-definition RMSE (F N, M N·m); paired diffs a − b per seed, 95% flight-bootstrap CI
(2000 resamples, seed 0). Rollouts: eval_rollout_horizons definition, RK4, 200 starts per flight,
median; failure policy = non-finite or > 10 m -> 10 m, counts reported.

Verdict scale (per-seed paired CIs): Supported = all 3 seeds exclude 0 in the predicted direction;
Partly = 1–2 seeds, none against; Not supported = none; Contradicted = ≥2 seeds significant against
(1 for a seed-free pair); otherwise Mixed. Ensembles: single CI. Primary metric sets the verdict;
secondaries reported only. Several metrics in one criterion: all equal -> that verdict; else any
Contradicted -> Mixed; else any Supported/Partly -> Partly supported; else any Mixed -> Mixed; else
Not supported. Five primary tests, no multiplicity correction; everything else is exploratory.

- H1 (hybrid > NN-only, extrapolation): primary M2_Bs − M1_Bs, F, A/test |v| > 5 < 0.
  Secondary: M (prior's torque terms are weak on B_s: train R² 0.09–0.47); M2_Bs − P0b(B_s).
- H2a (state + actuator history): primary M3 − M2, F and M, A/test all < 0.
  Secondary (pre-stated from validation): history hurts long closed rollouts: M3 − M2 full-mode
  median 0.5 s, all and |v| > 5.
- H2b (actuator-only history): primary M3act − M2, F < 0. Secondary: M; full-mode 0.5 s.
- H3 (replication): 3-seed mean M3 F on A/test ≤ 0.419 N (0.335 × 1.25), one-sided; CI reported.
  One-sided reading fixed after seeing validation (M3 0.181 N). Paper's 0.335 N is on its own test
  set: indicative comparison. Secondary: M3ens F; M3 torque vs 0.012 N·m (descriptive).
- H4a (in-distribution, M3ens on A/test) and H4b (extrapolation, M3ens_Bs on A/test |v| > 5):
  sigma rises = sigma ratio (|v|>5 / ≤5) CI lower bound > 1; coverage = 90%-interval coverage
  point estimate ≥ 0.85; both required for F and M. Supported = both criteria, F and M;
  Partly = sigma rises but coverage fails, or one target only. Headline NLL = Gaussian.
  90% interval = working definition since Nov 26 (not switched to 2-sigma).
- H5 (stretch): primary M2roll − M2, translational RK4 median position error at 0.25 s,
  A/test all < 0. Secondary: full mode 0.25 / 0.5 s; translational 0.5 s; one-step F cost (M2roll − M2).

Models in the test run (configs/final_models.yaml, key `test`; machine-readable copy of these rules
in `test.hypotheses`):
Tier 1 (verdict-bearing / headline): M1, M2, M3, M3ens, M3act, M2roll, M1_Bs, M2_Bs, M3ens_Bs;
baselines P0a/P0b/B1/B2 fit on A, P0b/B1/B2 fit on B_s; rollout oracle.
Tier 2 (reported, no verdict, cannot replace a headline model): M3tuned, M3ens_tuned, M4.
Not evaluated on test: M3act_tuned, M3_Bs, M3tuned_Bs, M3ens_tuned_Bs. RMS rollout view
(eval_rollout.py) not run on test (one rollout definition).
Headline fixed before the run: A = M1, M2, M3 (Wed default), M3ens (Wed default); B_s = M1_Bs, M2_Bs.
Baselines are scored inside evaluate_test.py; no other script touches test.
Dry run of the same pipeline on A/val reproduced all 176 committed validation numbers (0 mismatches).

### Correction (added after the test run)

- The entry above was written before the test run; since then only punctuation and the heading changed. The version used for the run is in commit b488f65 (its hash matches the one in results/test_run.lock).
- "Five primary tests" should read seven primary criteria across five hypotheses, since H2 and H4 are each split into a and b.
- The test set was evaluated once. Verdicts are in results/main_table.md.

## After the freeze: presentation only

- A final read-only review by two other AI tools found no number or verdict errors.
- Presentation fixes changed labels and notes only, no numbers.
- A fresh clone of the repo reproduced every baseline number and the main table exactly.
- On the poster, NeuroBEM's numbers are context only, never "better than NeuroBEM", since their test set is different.
