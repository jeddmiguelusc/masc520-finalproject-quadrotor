"""CP7: the ONE evaluation on the test set (A/test; B_s/test is the same flights).

    .venv/bin/python scripts/evaluate_test.py --dry-run     # same pipeline on A/val -> cache/dryrun_val/ (run first)
    .venv/bin/python scripts/evaluate_test.py               # the test run: once, from Jedd's terminal
    .venv/bin/python scripts/evaluate_test.py --from-saved  # re-derive statistics from the saved test outputs
                                                            # (no model, no data file is touched again)

What runs is fixed by the `test:` block of configs/final_models.yaml (written before the run, see
docs/decisions.md, CP7) - nothing on the command line can change it in a real run:
  - one-step: every tier-1 / tier-2 label (registry runs and ensembles, every checkpoint checked
    against the registry) and the baselines P0a / P0b / B1 / B2 refitted on each split's train part
    with the val-chosen ridge alphas (results/val_baselines.json; P0b coefficients must match);
    metrics and CIs as scripts/eval_models.py, plus a flight-bootstrap CI of the 3-seed mean, CIs
    per speed bin (F3), trajectory type x speed cells (F7) and the registry's paired diffs.
  - uncertainty (H4): scripts/eval_uncertainty.py statistics for the listed ensembles.
  - rollouts: scripts/eval_rollout_horizons.py protocol (RK4, 200 starts per flight, 0.1/0.25/0.5 s,
    median + IQR) in both modes, oracle + P0b reference rows, failure policy of
    src/eval/rollout_stats.py (non-finite or > 10 m = diverged, set to 10 m everywhere), the registry's
    rollout pairs and every label against the oracle.
  - F4 time series: the A/test flight with the highest max speed, ensembles' mean and sigma.

Outputs (real run):  results/test_models.json, test_uncertainty.json, test_rollout_translational.json,
  test_rollout_full.json, test_rollout_errors_<mode>.npz, test_timeseries.npz, test_run.json (manifest),
  results/test_run.lock; raw predictions in cache/test_raw.npz (git-ignored, 100-300 MB).
Dry run: the same files under cache/dryrun_val/ (eval part = A/val), plus a check of every number
  against the committed validation results (results/*_final.json): printed OK / MISMATCH.

Guards in a real run (any failure -> exit before the test part is read):
  - results/test_run.lock or any results/test_*.json exists -> refuse (the test set is used once);
  - tracked files must be committed (git status clean), docs/decisions.md must hold a CP7 entry,
    the registry must hold a `test:` block;
  - the lock is written BEFORE the test data are loaded and records git hash, registry and
    decisions.md hashes; after the raw outputs are saved their sha256 goes into the lock, and
    --from-saved only accepts files with that hash.
If a real run crashes after the lock was written, do NOT delete the lock to start again: if the raw
outputs were saved (lock status "raw_saved"), use --from-saved; otherwise stop and decide by hand
(the attempt must be disclosed either way).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dataset import frame_pieces, load_part, part_filter, read_splits, segment_ids  # noqa: E402
from src.data.load import REPO, load_all, parse_flights  # noqa: E402
from src.eval import metrics as Mx  # noqa: E402
from src.eval.baselines import ConstantModel, KinematicFIR, PhysicsModel, RidgePoly2  # noqa: E402
from src.eval.evaluate import paired, score, scored_rows  # noqa: E402
from src.eval.predcache import combine_np  # noqa: E402
from src.eval.registry import load_registry  # noqa: E402
from src.eval.rollout_stats import boot_idx, boot_rows, capped, flight_groups  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent
LOCK_NAME = "test_run.lock"
BASE_NAMES = ("P0a", "P0b", "B1", "B2")


def _load_script(name):
    spec = importlib.util.spec_from_file_location(f"_cp7_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


U = _load_script("eval_uncertainty")       # group_stats, member_stats, FlightBoot, GROUPS
EA = _load_script("error_analysis")        # cell_sse, bin_label, rmse_FM, COARSE_BINS
RH = _load_script("eval_rollout_horizons") # run_rollouts, load_run, MeanOf, summarize, paired_median_diff
EM = _load_script("eval_models")           # predict


# ---------------------------------------------------------------- guards
def git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as e:
        raise SystemExit(f"REFUSED: git {' '.join(args)} failed ({e}); the test run needs a git checkout")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_repo_state(reg) -> dict:
    """Real run only: refuse unless the repo is committed and the CP7 plan is written down."""
    head = git("rev-parse", "--short", "HEAD")
    dirty = git("status", "--porcelain", "--untracked-files=no")
    if dirty:
        raise SystemExit(f"REFUSED: uncommitted changes to tracked files - commit first:\n{dirty}")
    dec = REPO / "docs" / "decisions.md"
    if not dec.exists() or "CP7" not in dec.read_text():
        raise SystemExit("REFUSED: docs/decisions.md has no CP7 entry (thresholds must be written before the run)")
    if git("ls-files", "docs/decisions.md") != "docs/decisions.md":
        raise SystemExit("REFUSED: docs/decisions.md is not committed")
    if not reg.test:
        raise SystemExit("REFUSED: configs/final_models.yaml has no `test:` block")
    must_track = ["scripts/evaluate_test.py", "configs/final_models.yaml", "src/eval/registry.py",
                  "src/eval/rollout_stats.py", "scripts/eval_models.py", "scripts/eval_uncertainty.py",
                  "scripts/eval_rollout_horizons.py", "scripts/error_analysis.py"]
    untracked = [f for f in must_track if git("ls-files", f) != f]
    if untracked:
        raise SystemExit(f"REFUSED: not committed: {untracked}")
    return {"git": head, "decisions_sha256": sha256_file(dec)[:16]}


def refuse_second_run(results: Path) -> None:
    lock = results / LOCK_NAME
    if lock.exists():
        st = json.loads(lock.read_text())
        raise SystemExit(f"REFUSED: the test set was already used (results/{LOCK_NAME}: status {st.get('status')}, "
                         f"started {st.get('started')}). Second runs are not allowed. If the raw outputs were saved "
                         f"(status raw_saved / completed), --from-saved re-derives the statistics without the models.")
    old = sorted(p.name for p in results.glob("test_*.json"))
    if old:
        raise SystemExit(f"REFUSED: test outputs already exist ({old}); the test set is evaluated once")


def write_lock(results: Path, d: dict) -> None:
    (results / LOCK_NAME).write_text(json.dumps(d, indent=1))


# ---------------------------------------------------------------- helpers
def now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def tested_labels(reg) -> list[str]:
    return list(reg.test["tier1"]) + list(reg.test.get("tier2", []))


def seed_of(run: str) -> int:
    return int(run.rsplit("_seed", 1)[1])


def predict_run(run: str, rows: dict, device, reg) -> tuple[np.ndarray, np.ndarray | None]:
    """scripts/eval_models.predict on one registry checkpoint (provenance checked first)."""
    import torch
    from src.models import build_model
    em = EM
    ck = torch.load(REPO / "checkpoints" / run / "best.pt", map_location=device, weights_only=False)
    cfg = ck["config"]
    reg.check_checkpoint(run, cfg)
    model = build_model(cfg["model"]); model.load_state_dict(ck["model"]); model.to(device).eval()
    P, V = em.predict(model, rows, int(cfg["data"]["max_window"]), device)
    return P.astype(np.float32), (None if V is None else V.astype(np.float32))


def fit_baselines(split: str, names: list[str], splits, df, rows: dict, val_base: dict) -> dict:
    """Refit on <split>/train exactly as scripts/eval_baselines.py (alphas = the val choice)."""
    tr = scored_rows(load_part(split, "train", splits, df))
    vb = val_base["splits"][split]
    out = {}
    for name in names:
        if name == "P0a":
            P = ConstantModel().fit(tr["X"], tr["Y"]).predict(rows["X"])
        elif name == "P0b":
            m = PhysicsModel().fit(tr["X"], tr["Y"])
            ref = [np.asarray(c) for c in vb["P0b_coefs"]]
            if len(ref) != len(m.coefs) or not all(np.allclose(a, b, rtol=1e-6, atol=1e-9) for a, b in zip(m.coefs, ref)):
                raise ValueError(f"P0b refitted on {split}/train differs from results/val_baselines.json")
            P = m.predict(rows["X"])
        elif name == "B1":
            P = RidgePoly2().fit_stats(tr["X"], tr["Y"]).set_alpha(vb["B1_alpha"]).predict(rows["X"])
        elif name == "B2":
            P = KinematicFIR().fit_stats_rows(tr).set_alpha(vb["B2_alpha"]).predict_rows(rows)
        else:
            raise ValueError(name)
        out[name] = np.asarray(P, np.float32)
        print(f"[baseline] {name} fitted on {split}/train ({len(tr['Y']):,} samples)")
    return out


# ---------------------------------------------------------------- stage 1: raw outputs (touches the data)
def compute_raw(reg, part: str, device, n_starts: int | None, batch: int) -> dict:
    """Everything that needs the models or the data: predictions, ensemble members, rollout errors."""
    t = reg.test
    allow = part == "test"
    splits, df = read_splits(), load_all()
    if allow and list(splits["B_s"]["test"]) != list(splits["A"]["test"]):
        raise ValueError("B_s/test is expected to be A/test")
    pieces = load_part("A", part, splits, df, allow_test=allow)
    rows = scored_rows(pieces)
    ws = rows["ws"]
    raw = {"meta": {"part": part, "eval": f"A_{part}", "n_samples": int(len(rows["Y"]))},
           "rows": {"Y": rows["Y"].astype(np.float32), "flights": rows["flights"].astype(str),
                    "speed": rows["speed"].astype(np.float64), "owner": ws.owner, "ends": ws.ends,
                    "piece_start": ws.piece_bounds[:, 0], "piece_ids": np.array(ws.piece_ids, dtype=str)},
           "pred": {}, "var": {}, "rollout": {}}
    print(f"A/{part}: {len(rows['Y']):,} scored samples in {len(set(rows['flights']))} flights")
    val_base = json.loads((REPO / "results" / "val_baselines.json").read_text())
    for split, names in t["baselines"].items():
        for name, P in fit_baselines(split, names, splits, df, rows, val_base).items():
            raw["pred"][f"baseline:{split}:{name}"] = P
    runs = []
    for lab in tested_labels(reg):
        runs += reg.ensemble_members()[lab] if reg.is_ensemble(lab) else reg.models[lab]["runs"]
    for run in dict.fromkeys(runs):
        ts = time.time()
        P, V = predict_run(run, rows, device, reg)
        raw["pred"][run] = P
        if V is not None:
            raw["var"][run] = V
        print(f"[predict] {run} ({time.time() - ts:.1f} s)")

    # ---- rollouts
    from src.sim import rollout as R
    from src.sim.pool import EpisodePool
    ro = t["rollout"]
    steps = [int(round(h / R.DT)) for h in ro["horizons_s"]]
    ids = set(segment_ids("A", part, splits, allow_test=allow))
    sub = df[df["segment_id"].astype(str).isin(ids)]
    pool = EpisodePool(frame_pieces(sub, part_filter("A", part, splits)), max(steps))
    sel = pool.select_per_flight(n_starts or int(ro["n_starts_per_flight"]))
    flights, speed0 = pool.flights[sel], pool.start_speed(sel)
    print(f"rollout pool A/{part}: {len(pool)} valid starts, {len(sel)} selected; |v0|>5: {(speed0 > 5).sum()}")
    coefs = val_base["splits"]["A"]["P0b_coefs"]
    loaded = {}

    def model_of(run):
        if run not in loaded:
            m, cfg = RH.load_run(run, device)
            reg.check_checkpoint(run, cfg, "A")
            loaded[run] = m
        return loaded[run]

    sources = [("oracle", "oracle", None, lambda: RH._Oracle()),
               ("P0b", "P0b", None, lambda: R.ModelForce(R.physics_model_from_coefs(coefs).to(device)))]
    for lab in ro["labels"]:
        if reg.is_ensemble(lab):
            mem = reg.ensemble_members()[lab]
            sources.append((lab, lab, None, lambda mem=mem: R.ModelForce(RH.MeanOf([model_of(r) for r in mem]))))
        else:
            for run in reg.models[lab]["runs"]:
                sources.append((run, lab, seed_of(run), lambda run=run: R.ModelForce(model_of(run))))
    for mode in ro["modes"]:
        names, labels, seeds, pos, vel = [], [], [], [], []
        for name, lab, seed, make in sources:
            ts = time.time()
            e = RH.run_rollouts(make(), pool, sel, steps, mode, ro["integrator"], device, batch)
            names.append(name); labels.append(lab); seeds.append(-1 if seed is None else seed)
            pos.append(e["pos"]); vel.append(e["vel"])
            med = "  ".join(f"{h:g}s {np.median(capped(e['pos'][:, j])) * 100:.2f}" for j, h in enumerate(ro["horizons_s"]))
            print(f"[rollout {mode}] {name:>32} median cm {med} ({time.time() - ts:.1f} s)")
        raw["rollout"][mode] = {"names": np.array(names), "labels": np.array(labels), "seeds": np.array(seeds),
                                "pos": np.stack(pos), "vel": np.stack(vel), "flights": flights.astype(str),
                                "start_speed": speed0, "start_rows": pool.starts[sel],
                                "horizons_s": np.array(ro["horizons_s"], float)}
    return raw


def save_raw(raw: dict, path: Path) -> str:
    flat = {"__meta__": np.array(json.dumps(raw["meta"]))}
    for k, v in raw["rows"].items():
        flat[f"rows/{k}"] = v
    for k, v in raw["pred"].items():
        flat[f"pred/{k}"] = v
    for k, v in raw["var"].items():
        flat[f"var/{k}"] = v
    for mode, d in raw["rollout"].items():
        for k, v in d.items():
            flat[f"rollout/{mode}/{k}"] = v
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **flat)
    return sha256_file(path)


def load_raw(path: Path) -> dict:
    raw = {"rows": {}, "pred": {}, "var": {}, "rollout": defaultdict(dict)}
    with np.load(path, allow_pickle=False) as z:
        raw["meta"] = json.loads(str(z["__meta__"]))
        for k in z.files:
            if k == "__meta__":
                continue
            top, rest = k.split("/", 1)
            if top == "rollout":
                mode, kk = rest.split("/", 1)
                raw["rollout"][mode][kk] = z[k]
            else:
                raw[top][rest] = z[k]
    raw["rollout"] = dict(raw["rollout"])
    return raw


# ---------------------------------------------------------------- stage 2: statistics (no data, no models)
def _rows(raw: dict) -> dict:
    r = raw["rows"]
    return {"Y": r["Y"].astype(np.float64), "flights": r["flights"], "speed": r["speed"]}


def seed_mean_ci(sses: list, b: int = 2000) -> dict:
    """Flight-bootstrap CI of the mean over seeds of each metric (same flight draws for every seed)."""
    idx = Mx._resample_idx(len(sses[0].flights), b, 0)
    reps = [Mx._boot(s, idx) for s in sses]
    pts = [Mx.table(s) for s in sses]
    out = {}
    for k in Mx.METRICS:
        r = np.mean([x[k] for x in reps], axis=0)
        v = np.array([p[k] for p in pts])
        out[k] = [float(v.mean()), *np.percentile(r, [2.5, 97.5]).tolist()]
        out[k + "_sd"] = float(v.std(ddof=1)) if len(v) > 1 else None
    return out


def by_speed_ci(Y, P_list, speed, flights) -> dict:
    """Per fine speed bin: point (mean over seeds) and flight-bootstrap CI, F and M (F3)."""
    out = {}
    for lab, lo, hi in zip(Mx.speed_bin_labels(), Mx.SPEED_BINS[:-1], Mx.SPEED_BINS[1:]):
        m = (speed >= lo) & (speed < hi)
        if not m.any():
            continue
        sses = [Mx.flight_sse(Y[m], P[m], flights[m]) for P in P_list]
        c = seed_mean_ci(sses)
        out[lab] = {"n": int(m.sum()), "n_flights": int(len(sses[0].flights)),
                    "F": c["F"], "M": c["M"], "Fz": c["Fz"], "Fxy": c["Fxy"]}
    return out


def one_step_stats(reg, raw: dict) -> dict:
    t = reg.test
    rows = _rows(raw)
    ev = raw["meta"]["eval"]
    Y, fl, sp = rows["Y"], rows["flights"], rows["speed"]
    out = {"eval": ev, "n_samples": int(len(Y)), "n_flights": int(len(np.unique(fl))),
           "labels": {}, "baselines": {}, "paired": [], "error_cells": {}}
    table = {}                                     # (split, label, seed or None) -> (score, run name)
    preds = {}                                     # (split, label) -> [P per seed] (ensembles / baselines: one)
    for split, names in t["baselines"].items():
        for name in names:
            P = raw["pred"][f"baseline:{split}:{name}"].astype(np.float64)
            sc = score(rows, P)
            table[(split, name, None)] = (sc, f"baseline:{split}:{name}")
            preds[(split, name)] = [P]
            out["baselines"][f"{name}|{split}"] = {"split": split, "label": name, "score": sc,
                                                   "by_speed_ci": by_speed_ci(Y, [P], sp, fl)}
    for lab in tested_labels(reg):
        split = reg.split_of(lab)
        tier = "tier1" if lab in t["tier1"] else "tier2"
        if reg.is_ensemble(lab):
            mem = reg.ensemble_members()[lab]
            ens = combine_np([raw["pred"][r].astype(np.float64) for r in mem],
                             [raw["var"][r].astype(np.float64) if r in raw["var"] else None for r in mem])
            sc = score(rows, ens["mean"])
            table[(split, lab, None)] = (sc, lab)
            preds[(split, lab)] = [ens["mean"]]
            out["labels"][lab] = {"split": split, "tier": tier, "ensemble": True, "members": mem, "score": sc,
                                  "by_speed_ci": by_speed_ci(Y, [ens["mean"]], sp, fl)}
        else:
            runs = reg.models[lab]["runs"]
            per = {}
            Ps = []
            for r in runs:
                P = raw["pred"][r].astype(np.float64)
                per[r] = sc = score(rows, P)
                table[(split, lab, seed_of(r))] = (sc, r)
                Ps.append(P)
            preds[(split, lab)] = Ps
            sm = {}
            for sub in ("all", "gt5"):
                sses = [Mx.flight_sse(Y[m], P[m], fl[m]) for P in Ps
                        for m in [(sp > 5.0) if sub == "gt5" else np.ones(len(Y), bool)]]
                if sses[0].n.sum():
                    sm[sub] = seed_mean_ci(sses)
            out["labels"][lab] = {"split": split, "tier": tier, "ensemble": False, "runs": runs,
                                  "per_seed": per, "seed_mean": sm, "by_speed_ci": by_speed_ci(Y, Ps, sp, fl)}
        c = out["labels"][lab]
        f = c["score"]["all"]["ci95"]["F"] if c["ensemble"] else c["seed_mean"]["all"]["F"]
        print(f"[{ev}] {lab:>12} ({tier}) F {f[0]:.3f} [{f[1]:.3f}, {f[2]:.3f}] N")

    # ---- pairs (seed-matched; ensembles and baselines are seed-free)
    def side(split, lab, s):
        if (split, lab, s) in table:
            return table[(split, lab, s)]
        return table.get((split, lab, None), (None, None))
    for a, b, sub in t["pairs_1step"]:
        split = reg.split_of(a)
        seeds = sorted({s for (sp_, la, s) in table if sp_ == split and la in (a, b) and s is not None}) or [None]
        for s in seeds:
            (A_, ra), (B_, rb) = side(split, a, s), side(split, b, s)
            if A_ is None or B_ is None:
                raise ValueError(f"pair {a} - {b}: missing side")
            d = paired(A_, B_, sub)
            out["paired"].append({"split": split, "eval": ev, "a": a, "b": b, "a_run": ra, "b_run": rb,
                                  "subset": sub, "seed": s, "diff_ci95_p": d})
            print(f"paired [{sub}, seed {s}] {a} - {b}: F {d['F'][0]:+.4f} [{d['F'][1]:+.4f},{d['F'][2]:+.4f}]  "
                  f"M {d['M'][0]:+.5f} [{d['M'][1]:+.5f},{d['M'][2]:+.5f}]")

    # ---- trajectory type x speed cells (F7): headline A labels + P0b (A)
    types = flight_types()
    ty = np.array([types.get(f, "unknown") for f in fl])
    for lab in ["P0b"] + list(reg.headline.get("A", [])):
        key = ("A", lab)
        if key not in preds:
            continue
        res = {}
        for bins_name, bins in (("fine", Mx.SPEED_BINS), ("coarse", EA.COARSE_BINS)):
            bl = EA.bin_label(sp, bins)
            per_seed = []
            for P in preds[key]:
                cs = EA.cell_sse((P - Y) ** 2, [ty, bl])
                per_seed.append({k: EA.rmse_FM(v[0], v[1]) for k, v in cs.items()})
            summ = EA.summarise(per_seed)
            nfl = {}
            for k in summ:
                m = (ty == k[0]) & (bl == k[1])
                nfl[k] = int(len(np.unique(fl[m])))
            res[bins_name] = [{"type": k[0], "bin": k[1], **v, "n": int(((ty == k[0]) & (bl == k[1])).sum()),
                               "n_flights": nfl[k], "thin": nfl[k] < 2} for k, v in sorted(summ.items(), key=lambda kv: EA.cell_order(kv[0]))]
        out["error_cells"][lab] = res
    return out


def flight_types() -> dict:
    return dict(zip(*parse_flights()[["flight_id", "trajectory_type"]].to_numpy().T))


def uncertainty_stats(reg, raw: dict) -> dict:
    rows = _rows(raw)
    Y, fl, sp = rows["Y"], rows["flights"], rows["speed"]
    boot = U.FlightBoot(fl)
    out = {"eval": raw["meta"]["eval"], "definitions": {"coverage_z": U.COVERAGE, "coverage_nominal": U.NOMINAL,
                                                        "curve_levels": U.CURVE_LEVELS,
                                                        "ci": "percentile flight bootstrap, 2000 resamples, seed 0"},
           "ensembles": {}}
    for lab in reg.test["uncertainty"]:
        mem = reg.ensemble_members()[lab]
        mp = [(raw["pred"][r].astype(np.float64), raw["var"][r].astype(np.float64)) for r in mem]
        ens = combine_np([m for m, _ in mp], [v for _, v in mp]) | {"members": mem, "member_preds": mp}
        res = {}
        for g, sl in U.GROUPS.items():
            res[g] = U.group_stats(Y, ens, sp, fl, sl, boot)
            res[g]["members_alone"] = U.member_stats(Y, mp, mem, sp, sl)
        out["ensembles"][lab] = {"split": reg.split_of(lab), "members": mem, "eval": {raw["meta"]["eval"]: res}}
        for g in U.GROUPS:
            s = res[g]["subsets"]
            r = res[g].get("sigma_ratio_gt5_over_le5", [np.nan] * 3)
            print(f"[uncertainty {lab}] {g}: cov90 all {s['all']['coverage']['90'][0]:.3f}"
                  + (f" gt5 {s['gt5']['coverage']['90'][0]:.3f}" if "gt5" in s else "")
                  + f"  sigma ratio {r[0]:.2f} [{r[1]:.2f}, {r[2]:.2f}]")
    return out


def seed_mean_median_ci(errs: list[np.ndarray], flights: np.ndarray, b: int = 2000) -> list[float]:
    """Flight-bootstrap CI of the mean over seeds of the median error (same draws for every seed)."""
    e = [capped(x) for x in errs]
    fl, groups = flight_groups(flights)
    reps = [np.mean([np.median(x[r]) for x in e]) for r in boot_rows(groups, boot_idx(len(fl), b, 0))]
    return [float(np.mean([np.median(x) for x in e])), *np.percentile(reps, [2.5, 97.5]).tolist()]


def rollout_stats(reg, raw: dict, mode: str) -> dict:
    d = raw["rollout"][mode]
    names, labels, seeds = list(d["names"]), list(d["labels"]), [None if s < 0 else int(s) for s in d["seeds"]]
    hz = [float(h) for h in d["horizons_s"]]
    flights, speed0 = d["flights"], d["start_speed"]
    masks = {k: (speed0 > lo) & (speed0 <= hi) for k, (lo, hi) in RH.SUBSETS.items()}
    out = {"eval": raw["meta"]["eval"], "mode": mode, "integrator": reg.test["rollout"]["integrator"],
           "horizons_s": hz, "n_starts": int(len(flights)), "n_gt5": int(masks["gt5"].sum()),
           "starts_per_flight": {str(f): int((flights == f).sum()) for f in np.unique(flights)},
           "failure_policy": "non-finite or > 10 m = diverged, set to 10 m in every statistic",
           "models": {}, "label_summary": {}, "paired": []}
    for i, n in enumerate(names):
        res = {"label": labels[i], "seed": seeds[i], "pos_err_m": {}, "vel_err_mps": {}}
        for sub, m in masks.items():
            if not m.any():
                continue
            res["pos_err_m"][sub] = {f"{h:g}": RH.summarize(d["pos"][i][m, j], flights[m]) for j, h in enumerate(hz)}
            res["vel_err_mps"][sub] = {f"{h:g}": {k: v for k, v in RH.summarize(d["vel"][i][m, j], flights[m]).items()
                                                  if k in ("median", "p25", "p75", "iqr", "n_diverged")}
                                       for j, h in enumerate(hz)}
        out["models"][n] = res
    by_label = defaultdict(dict)
    for i, n in enumerate(names):
        by_label[labels[i]][seeds[i]] = i
    for lab, bs in by_label.items():                  # one row per label: seed-mean median with CI
        idx = [bs[s] for s in sorted(bs, key=lambda s: -1 if s is None else s)]
        ent = {"seeds": [seeds[i] for i in idx]}
        for sub, m in masks.items():
            if not m.any():
                continue
            for j, h in enumerate(hz):
                ent[f"{sub}|{h:g}"] = {"median": seed_mean_median_ci([d["pos"][i][m, j] for i in idx], flights[m]),
                                       "n_diverged": int(sum(out["models"][names[i]]["pos_err_m"][sub][f"{h:g}"]["n_diverged"]
                                                             for i in idx))}
        out["label_summary"][lab] = ent
    pairs = [tuple(p) for p in reg.test["pairs_rollout"]]
    pairs += [(lab, "oracle") for lab in by_label if lab != "oracle"]
    for la, lb in pairs:
        ss = sorted({s for s in list(by_label[la]) + list(by_label[lb]) if s is not None}) or [None]
        for s in ss:
            ia = by_label[la].get(s, by_label[la].get(None)); ib = by_label[lb].get(s, by_label[lb].get(None))
            for sub, m in masks.items():
                if not m.any():
                    continue
                for j, h in enumerate(hz):
                    r = RH.paired_median_diff(d["pos"][ia][m, j], d["pos"][ib][m, j], flights[m])
                    out["paired"].append({"a": la, "b": lb, "a_run": names[ia], "b_run": names[ib], "seed": s,
                                          "subset": sub, "horizon_s": h, **r})
    for lab, ent in out["label_summary"].items():
        if "all|0.25" in ent:
            m = ent["all|0.25"]["median"]
            print(f"[rollout {mode}] {lab:>12}: median 0.25 s {m[0] * 100:.2f} cm [{m[1] * 100:.2f}, {m[2] * 100:.2f}]")
    return out


def timeseries(reg, raw: dict) -> dict:
    """F4: the piece around the fastest sample of the fastest flight; ensembles' mean and sigma."""
    r = raw["rows"]
    sp, fl = r["speed"], r["flights"]
    fastest = max(np.unique(fl), key=lambda f: sp[fl == f].max())
    i = int(np.argmax(np.where(fl == fastest, sp, -1)))
    k = int(r["owner"][i])
    m = r["owner"] == k
    t = (r["ends"][m] - r["piece_start"][k]) * 0.0025
    out = {"flight": np.array(fastest), "piece_id": np.array(str(r["piece_ids"][k])), "t_s": t, "speed": sp[m],
           "Y": r["Y"][m]}
    labs = [lab for lab in reg.test["uncertainty"]]
    for lab in labs:
        mem = reg.ensemble_members()[lab]
        ens = combine_np([raw["pred"][x][m].astype(np.float64) for x in mem],
                         [raw["var"][x][m].astype(np.float64) for x in mem])
        out[f"{lab}/mean"] = ens["mean"].astype(np.float32)
        out[f"{lab}/sigma"] = np.sqrt(ens["var"]).astype(np.float32)
    out["labels"] = np.array(labs)
    return out


# ---------------------------------------------------------------- dry-run check vs committed validation
def check_against_val(reg, models: dict, unc: dict, ro: dict) -> list[dict]:
    """Every dry-run number that also exists in results/*_final.json must match it."""
    res = REPO / "results"
    checks = []

    def add(what, here, there, rtol):
        if there is None:
            checks.append({"what": what, "here": here, "committed": None, "status": "no_reference"})
            return
        ok = abs(here - there) <= rtol * max(abs(there), 1e-12) + 1e-9
        checks.append({"what": what, "here": here, "committed": there, "status": "ok" if ok else "MISMATCH"})

    def j(name):
        p = res / name
        return json.loads(p.read_text()) if p.exists() else None

    vm = j("val_models_final.json") or {"runs": {}, "ensembles": {}}
    for lab, c in models["labels"].items():
        if c["ensemble"]:
            ref = vm["ensembles"].get(lab, {}).get("eval", {}).get("A_val", {}).get("all", {}).get("ci95", {}).get("F", [None])[0]
            add(f"one-step {lab} F", c["score"]["all"]["ci95"]["F"][0], ref, 1e-4)
        else:
            for r, sc in c["per_seed"].items():
                ref = vm["runs"].get(r, {}).get("eval", {}).get("A_val", {}).get("all", {}).get("ci95", {}).get("F", [None])[0]
                add(f"one-step {r} F", sc["all"]["ci95"]["F"][0], ref, 1e-4)
                refm = vm["runs"].get(r, {}).get("eval", {}).get("A_val", {}).get("all", {}).get("ci95", {}).get("M", [None])[0]
                add(f"one-step {r} M", sc["all"]["ci95"]["M"][0], refm, 1e-4)
    vb = j("val_baselines.json")
    for k, c in models["baselines"].items():
        ref = vb["splits"][c["split"]].get("eval", {}).get("A_val", {}).get(c["label"], {}).get("all", {}).get("ci95", {}).get("F", [None])[0]
        add(f"baseline {k} F", c["score"]["all"]["ci95"]["F"][0], ref, 1e-4)
    uv = j("uncertainty_val_final.json") or {"ensembles": {}}
    for lab, e in unc["ensembles"].items():
        for g in ("F", "M"):
            here = e["eval"]["A_val"][g]["subsets"]["all"]
            there = uv["ensembles"].get(lab, {}).get("eval", {}).get("A_val", {}).get(g, {}).get("subsets", {}).get("all")
            add(f"uncertainty {lab} {g} cov90", here["coverage"]["90"][0], there and there["coverage"]["90"][0], 1e-4)
            add(f"uncertainty {lab} {g} sigma_rms", here["sigma_rms"][0], there and there["sigma_rms"][0], 1e-4)
    for mode, fname in (("translational", "rollout_horizons_val_final.json"), ("full", "rollout_horizons_val_full_final.json")):
        if mode not in ro or j(fname) is None:
            continue
        ref = j(fname)["models"]
        for n, mres in ro[mode]["models"].items():
            r = ref.get(n)
            for h in ("0.25", "0.5"):
                there = r["pos_err_m"]["all"][h]["median"] if r else None
                add(f"rollout {mode} {n} {h} s median", mres["pos_err_m"]["all"][h]["median"], there, 1e-3)
    return checks


# ---------------------------------------------------------------- main
def write_json(path: Path, d: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="whole pipeline on A/val -> cache/dryrun_val/")
    ap.add_argument("--from-saved", action="store_true", help="statistics from the saved raw test outputs only")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch", type=int, default=1024, help="rollout batch (does not change results)")
    ap.add_argument("--n-starts", type=int, default=None, help="dry run only: fewer rollout starts (quick check)")
    ap.add_argument("--registry", default=None, help="dry run only (tests): another registry file")
    a = ap.parse_args(argv)
    t0 = time.time()
    if a.dry_run and a.from_saved:
        raise SystemExit("--dry-run and --from-saved are exclusive")
    real = not a.dry_run
    if real and (a.n_starts is not None or a.registry is not None):
        raise SystemExit("REFUSED: --n-starts / --registry are for the dry run only; the test run uses the registry as committed")
    reg = load_registry(a.registry) if a.registry else load_registry()
    if not reg.test:
        raise SystemExit("configs/final_models.yaml has no `test:` block")
    results = REPO / "results"
    out_dir = results if real else REPO / "cache" / "dryrun_val"
    raw_path = (REPO / "cache" / "test_raw.npz") if real else out_dir / "raw.npz"
    pre = "test_" if real else "dryrun_"
    part = "test" if real else "val"
    lock = None

    if real and a.from_saved:
        lock_p = results / LOCK_NAME
        if not lock_p.exists():
            raise SystemExit("--from-saved: no results/test_run.lock, so there is no test run to re-derive")
        lock = json.loads(lock_p.read_text())
        if lock.get("raw_sha256") is None or not raw_path.exists() or sha256_file(raw_path) != lock["raw_sha256"]:
            raise SystemExit("--from-saved: cache/test_raw.npz missing or not the file recorded in the lock")
        if lock.get("registry_sha256") != reg.sha256:
            raise SystemExit("--from-saved: the registry changed since the test run")
        raw = load_raw(raw_path)
        lock.setdefault("rederived", []).append(now())
        print(f"re-deriving statistics from {raw_path.relative_to(REPO)} (test run of {lock['started']}); "
              "no model and no data file is read")
    else:
        if real:
            refuse_second_run(results)
            state = check_repo_state(reg)
            lock = {"status": "started", "started": now(), "registry_sha256": reg.sha256, **state,
                    "host": platform.node(), "argv": sys.argv[1:]}
            write_lock(results, lock)           # BEFORE the test part is read
            print(f"lock written (results/{LOCK_NAME}); git {state['git']}, registry {reg.sha256}")
        from src.train import pick_device
        device = pick_device(a.device)
        print(f"{'TEST RUN' if real else 'DRY RUN (A/val)'} on {device}")
        raw = compute_raw(reg, part, device, None if real else a.n_starts, a.batch)
        digest = save_raw(raw, raw_path)
        print(f"raw outputs saved: {raw_path.relative_to(REPO)} ({raw_path.stat().st_size / 1e6:.0f} MB)")
        if real:
            lock.update(status="raw_saved", raw_sha256=digest, raw_saved=now())
            write_lock(results, lock)
        raw = load_raw(raw_path)                # statistics always come from the saved file

    models = one_step_stats(reg, raw)
    unc = uncertainty_stats(reg, raw)
    ro = {mode: rollout_stats(reg, raw, mode) for mode in raw["rollout"]}
    ts = timeseries(reg, raw)
    common = {"source": "scripts/evaluate_test.py", "part": part, "registry": reg.info(),
              "registry_test": reg.test, "splits_sha256": read_splits()["meta"]["sha256"],
              "raw_file": str(raw_path.relative_to(REPO)), "written": now()}
    files = {f"{pre}models.json": {**common, **models}, f"{pre}uncertainty.json": {**common, **unc}}
    for mode, d in ro.items():
        files[f"{pre}rollout_{mode}.json"] = {**common, **d}
    for name, d in files.items():
        write_json(out_dir / name, d)
    for mode in raw["rollout"]:
        r = raw["rollout"][mode]
        np.savez_compressed(out_dir / f"{pre}rollout_errors_{mode}.npz", **r)
    np.savez_compressed(out_dir / f"{pre}timeseries.npz", **ts)
    manifest = {**common, "wall_time_s": round(time.time() - t0, 1),
                "files": sorted(list(files) + [f"{pre}rollout_errors_{m}.npz" for m in raw["rollout"]] + [f"{pre}timeseries.npz"])}
    if not real:
        checks = check_against_val(reg, models, unc, ro)
        manifest["checks_vs_validation"] = checks
        cnt = {k: sum(c["status"] == k for c in checks) for k in ("ok", "MISMATCH", "no_reference")}
        for c in checks:
            if c["status"] != "ok":
                print(f"{c['status']:>12} {c['what']}: here {c['here']} vs committed {c['committed']}")
        print(f"dry-run checks vs results/*_final.json: {cnt['ok']} OK, {cnt['MISMATCH']} MISMATCH, "
              f"{cnt['no_reference']} without a committed reference")
        manifest["checks_summary"] = cnt
    write_json(out_dir / f"{pre}run.json", manifest)
    if real:
        lock.update(status="completed", completed=now())
        write_lock(results, lock)
    print(f"wrote {len(manifest['files']) + 1} files to {out_dir.relative_to(REPO)}/ ({manifest['wall_time_s']:.0f} s)")
    return manifest


if __name__ == "__main__":
    main()
