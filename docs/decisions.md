# Decision log

One entry per checkpoint, written by the author. Format: what was decided, why, evidence (file/number).

## CP0 — Setup (2026-11-24)

- "Data from NeuroBEM server is accessable and accesses and skips raw data and goes through flights, readme, and testset. Raw data not committed to the repo because the zip is too big for Github's limits."

## CP1

## CP2
- "Decide to only include data in flight, cutting al the samples when in contact. This is because the physics is entirely different and influences the flight data."
## CP7 — Test-run plan and hypothesis thresholds (2026-11-28, written before the test run)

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
  Secondary (pre-stated from validation): history hurts long closed rollouts — M3 − M2 full-mode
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
