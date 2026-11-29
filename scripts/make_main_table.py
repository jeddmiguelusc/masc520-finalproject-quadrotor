"""CP7: results/main_table.md from the test outputs - mean [95% CI] tables and one verdict line per hypothesis.

    .venv/bin/python scripts/make_main_table.py              # results/test_*.json -> results/main_table.md
    .venv/bin/python scripts/make_main_table.py --dry-run    # cache/dryrun_val/dryrun_*.json -> cache/dryrun_val/main_table.md

Reads only the JSON files written by scripts/evaluate_test.py (no data, no models). Every number in
the table is copied from those files; verdicts apply the rules in the `test.hypotheses` block of the
registry *as recorded in the test outputs* (so a later registry edit cannot change a verdict) - the
same rules as docs/decisions.md, CP7:

  per-seed 95% CI of a - b (negative = a better):
    Contradicted     >= 2 seeds (1 for a seed-free pair) with the CI above 0
    Supported        every seed's CI below 0
    Partly supported some below 0, none above
    Mixed            some below, some above
    Not supported    otherwise
  several metrics: all equal -> that verdict; else any Contradicted -> Mixed; else any Supported /
    Partly -> Partly supported; else any Mixed -> Mixed; else Not supported
  threshold (H3): Supported if the statistic <= max, else Not supported
  uncertainty (H4): per group (F, M) "rises" = sigma ratio gt5/le5 CI lower bound > 1, "covers" =
    coverage point estimate >= min_coverage; Supported = both for every group; Partly = some group
    rises or passes both; else Not supported
Units: F in N, M in N·m (paper Table II definition), rollout errors in cm.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PAPER = {"BEM": (0.982, 0.074), "NN only": (0.438, 0.014), "NeuroBEM": (0.335, 0.012)}   # Table II, own test set
ORDER_A = ["M1", "M2", "M3", "M3act", "M2roll", "M3ens", "M3tuned", "M3ens_tuned", "M4"]
ORDER_BS = ["M1_Bs", "M2_Bs", "M3ens_Bs"]
ROLL_ORDER = ["oracle", "P0b"] + ORDER_A


# ---------------------------------------------------------------- verdict rules
def scale_verdict(cis: list) -> str:
    """cis: one CI per seed; the last two entries of each are (lo, hi) of a - b."""
    n = len(cis)
    good = sum(1 for c in cis if c[-1] < 0)
    bad = sum(1 for c in cis if c[-2] > 0)
    if bad >= min(2, n):
        return "Contradicted"
    if good == n:
        return "Supported"
    if good and not bad:
        return "Partly supported"
    if good and bad:
        return "Mixed"
    return "Not supported"


def combine_verdicts(vs: list[str]) -> str:
    if len(set(vs)) == 1:
        return vs[0]
    if "Contradicted" in vs:
        return "Mixed"
    if any(v in ("Supported", "Partly supported") for v in vs):
        return "Partly supported"
    if "Mixed" in vs:
        return "Mixed"
    return "Not supported"


# ---------------------------------------------------------------- formatting
def ci(c, k=3, scale=1.0) -> str:
    if c is None:
        return "n/a"
    return f"{c[0] * scale:.{k}f} [{c[1] * scale:.{k}f}, {c[2] * scale:.{k}f}]"


def dci(c, k=3, scale=1.0) -> str:
    """a - b with CI (signed)."""
    return f"{c[0] * scale:+.{k}f} [{c[-2] * scale:+.{k}f}, {c[-1] * scale:+.{k}f}]"


def one_step_ci(models: dict, lab: str, sub: str, met: str):
    c = models["labels"].get(lab)
    if c is None:
        return None
    if c["ensemble"]:
        s = c["score"].get(sub, {})
        return s.get("ci95", {}).get(met)
    s = c["seed_mean"].get(sub)
    return s and s[met]


def base_ci(models: dict, name: str, split: str, sub: str, met: str):
    c = models["baselines"].get(f"{name}|{split}")
    return c and c["score"].get(sub, {}).get("ci95", {}).get(met)


# ---------------------------------------------------------------- hypotheses
def pair_1step(models: dict, c: dict) -> list[dict]:
    return [p for p in models["paired"] if p["a"] == c["a"] and p["b"] == c["b"] and p["subset"] == c["subset"]]


def pair_rollout(ro: dict, c: dict) -> list[dict]:
    r = ro.get(c["mode"], {"paired": []})
    return [p for p in r["paired"] if p["a"] == c["a"] and p["b"] == c["b"] and p["subset"] == c["subset"]
            and abs(p["horizon_s"] - c["horizon_s"]) < 1e-9]


def judge(c: dict, models: dict, unc: dict, ro: dict) -> tuple[str, str, str]:
    """(description, evidence, verdict) for one criterion."""
    k = c["kind"]
    if k == "pair_1step":
        ps = sorted(pair_1step(models, c), key=lambda p: (p["seed"] is None, p["seed"]))
        parts, vs = [], []
        for met in c["metrics"]:
            cis = [p["diff_ci95_p"][met][:3] for p in ps]          # [diff, lo, hi] (4th entry = p)
            v = scale_verdict(cis)
            vs.append(v)
            nd = 4 if met.startswith("M") else 3
            parts.append(f"{met}: " + "; ".join((f"s{p['seed']} " if p["seed"] is not None else "") + dci(p["diff_ci95_p"][met][:3], nd)
                                                for p in ps) + f" → {v}")
        unit = "/".join(c["metrics"])
        return (f"{c['a']} − {c['b']}, one-step {unit}, {c['subset']}", " · ".join(parts), combine_verdicts(vs))
    if k == "pair_rollout":
        ps = sorted(pair_rollout(ro, c), key=lambda p: (p["seed"] is None, p["seed"]))
        cis = [[p["diff_median"], *p["ci95"]] for p in ps]
        v = scale_verdict(cis)
        ev = "; ".join((f"s{p['seed']} " if p["seed"] is not None else "") + dci([p["diff_median"], *p["ci95"]], 3, 100)
                       for p in ps) + " cm"
        div = sum(p["n_diverged_a"] + p["n_diverged_b"] for p in ps)
        if div:
            ev += f" ({div} diverged rollouts, capped at 10 m)"
        return (f"{c['a']} − {c['b']}, {c['mode']} rollout median at {c['horizon_s']:g} s, {c['subset']}", ev, v)
    if k == "threshold":
        lab = models["labels"][c["label"]]
        if c["stat"] == "seed_mean" and not lab["ensemble"]:
            x = lab["seed_mean"][c["subset"]][c["metric"]]
            per = [lab["per_seed"][r][c["subset"]]["ci95"][c["metric"]][0] for r in lab["runs"]]
            ev = f"3-seed mean {ci(x)} (seeds " + ", ".join(f"{v:.3f}" for v in per) + ")"
        else:
            x = lab["score"][c["subset"]]["ci95"][c["metric"]]
            ev = ci(x)
        v = "Supported" if x[0] <= c["max"] else "Not supported"
        return (f"{c['label']} {c['metric']} ({c['subset']}) ≤ {c['max']:g}", ev, v)
    if k == "uncertainty":
        e = unc["ensembles"][c["ensemble"]]["eval"][unc["eval"]]
        rises, covers, parts = {}, {}, []
        for g in c["groups"]:
            r = e[g].get("sigma_ratio_gt5_over_le5")
            cov = e[g]["subsets"][c["coverage_subset"]]["coverage"][c["level"]]
            rises[g] = r is not None and r[1] > 1
            covers[g] = cov[0] >= c["min_coverage"]
            parts.append(f"{g}: σ ratio >5/≤5 {ci(r, 2)} ({'rises' if rises[g] else 'does not rise'}); "
                         f"{c['level']}% coverage ({c['coverage_subset']}) {ci(cov)} "
                         f"({'≥' if covers[g] else '<'} {c['min_coverage']:g})")
        full = [rises[g] and covers[g] for g in c["groups"]]
        if all(full):
            v = "Supported"
        elif any(rises.values()) or any(full):
            v = "Partly supported"
        else:
            v = "Not supported"
        return (f"{c['ensemble']}: σ rises with speed and {c['level']}% coverage ≥ {c['min_coverage']:g} "
                f"({c['coverage_subset']})", " · ".join(parts), v)
    raise ValueError(k)


def direction(cis: list, a: str, b: str) -> str:
    """Secondary rows: report the direction only (k of n seeds significant), no verdict."""
    n = len(cis)
    lo = sum(1 for c in cis if c[-1] < 0)
    hi = sum(1 for c in cis if c[-2] > 0)
    unit = "seeds" if n > 1 else "CI"
    parts = []
    if lo:
        parts.append(f"{a} lower on {lo}/{n} {unit}")
    if hi:
        parts.append(f"{a} higher on {hi}/{n} {unit}")
    if not parts:
        parts.append(f"no significant difference ({n} {unit})")
    return "; ".join(parts) + f" (vs {b})"


def describe(c: dict, models: dict, unc: dict, ro: dict) -> str:
    """Direction text for a secondary criterion (thresholds: met / not met)."""
    k = c["kind"]
    if k == "pair_1step":
        ps = sorted(pair_1step(models, c), key=lambda p: (p["seed"] is None, p["seed"]))
        return " · ".join(f"{met}: " + direction([p["diff_ci95_p"][met][:3] for p in ps], c["a"], c["b"])
                          for met in c["metrics"])
    if k == "pair_rollout":
        ps = sorted(pair_rollout(ro, c), key=lambda p: (p["seed"] is None, p["seed"]))
        return direction([[p["diff_median"], *p["ci95"]] for p in ps], c["a"], c["b"])
    v = judge(c, models, unc, ro)[2]
    return "threshold met" if v == "Supported" else ("threshold not met" if v == "Not supported" else v)


# ---------------------------------------------------------------- main
def load(d: Path, pre: str) -> tuple[dict, dict, dict, dict]:
    models = json.loads((d / f"{pre}models.json").read_text())
    unc = json.loads((d / f"{pre}uncertainty.json").read_text())
    ro = {}
    for mode in ("translational", "full"):
        p = d / f"{pre}rollout_{mode}.json"
        if p.exists():
            ro[mode] = json.loads(p.read_text())
    run = json.loads((d / f"{pre}run.json").read_text()) if (d / f"{pre}run.json").exists() else {}
    return models, unc, ro, run


def main(argv=None) -> str:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    d, pre = (REPO / "cache" / "dryrun_val", "dryrun_") if a.dry_run else (REPO / "results", "test_")
    models, unc, ro, run = load(d, pre)
    t = models["registry_test"]
    ev = models["eval"]
    L = []
    w = L.append
    title = "DRY RUN on A/val - NOT test results" if a.dry_run else "Main results (A/test, evaluated once)"
    w(f"# {title}\n")
    w(f"Source: `scripts/evaluate_test.py` -> `{d.relative_to(REPO)}/{pre}*.json` (written {models.get('written')}); "
      f"registry sha256 `{models['registry']['sha256']}`; eval set {ev}: {models['n_samples']:,} scored samples "
      f"(window ends with 19 earlier samples in the same piece; the split itself has more contact-trimmed samples), "
      f"{models['n_flights']} flights. Generated by `scripts/make_main_table.py`.\n")
    w("Paper RMSE (NeuroBEM Table II definition): F in N, M in N·m. Single models: mean over seeds, "
      "95% CI = flight bootstrap (2000) of the seed mean. Ensembles and baselines: one model, flight-bootstrap CI.\n")

    # ---- table 1
    w(f"## 1. One-step error, split A models on {ev}\n")
    w("| Model | Tier | F all | M all | F >5 m/s | M >5 m/s |")
    w("|---|---|---|---|---|---|")
    for name in ("P0a", "P0b", "B1", "B2"):
        if f"{name}|A" in models["baselines"]:
            w(f"| {name} | baseline | {ci(base_ci(models, name, 'A', 'all', 'F'))} | {ci(base_ci(models, name, 'A', 'all', 'M'), 4)} | "
              f"{ci(base_ci(models, name, 'A', 'gt5', 'F'))} | {ci(base_ci(models, name, 'A', 'gt5', 'M'), 4)} |")
    for lab in ORDER_A:
        if lab in models["labels"]:
            tier = models["labels"][lab]["tier"].replace("tier", "")
            w(f"| {lab} | {tier} | {ci(one_step_ci(models, lab, 'all', 'F'))} | {ci(one_step_ci(models, lab, 'all', 'M'), 4)} | "
              f"{ci(one_step_ci(models, lab, 'gt5', 'F'))} | {ci(one_step_ci(models, lab, 'gt5', 'M'), 4)} |")
    for k, (f, m) in PAPER.items():
        w(f"| {k} (paper, own test set) | reference | {f:.3f} | {m:.3f} | | |")
    w("")
    w("Paper rows (Bauersfeld et al. 2021, Table II) are an external reference on the paper's own test "
      "trajectories, not a head-to-head comparison: A/test is a different flight split, contact samples are "
      "trimmed, and windowed models see 50 ms of state history (B2 uses that history alone).\n")

    # ---- table 2
    w(f"## 2. Speed extrapolation: trained on |v| ≤ 5 m/s (B_s), scored on {ev}\n")
    w("| Model | F >5 m/s | M >5 m/s | F all | M all |")
    w("|---|---|---|---|---|")
    for name in ("P0b", "B1", "B2"):
        if f"{name}|B_s" in models["baselines"]:
            w(f"| {name} (B_s) | {ci(base_ci(models, name, 'B_s', 'gt5', 'F'))} | {ci(base_ci(models, name, 'B_s', 'gt5', 'M'), 4)} | "
              f"{ci(base_ci(models, name, 'B_s', 'all', 'F'))} | {ci(base_ci(models, name, 'B_s', 'all', 'M'), 4)} |")
    for lab in ORDER_BS:
        if lab in models["labels"]:
            w(f"| {lab} | {ci(one_step_ci(models, lab, 'gt5', 'F'))} | {ci(one_step_ci(models, lab, 'gt5', 'M'), 4)} | "
              f"{ci(one_step_ci(models, lab, 'all', 'F'))} | {ci(one_step_ci(models, lab, 'all', 'M'), 4)} |")
    w("")

    # ---- table 3
    for mode, r in ro.items():
        hz = [f"{h:g}" for h in r["horizons_s"] if h >= 0.25]
        w(f"## 3{'a' if mode == 'translational' else 'b'}. Rollout position error, {mode} mode "
          f"({r['integrator']}, {r['n_starts']} starts, {r['n_gt5']} with |v0| > 5): median cm [95% CI]\n")
        w(f"Translational mode replays the recorded attitude and body rates (predicted torque unused); full mode "
          f"integrates all 6 DOF. The oracle integrates the recorded force/torque targets: a recorded-input "
          f"reference, not a proven lower bound. Single models: mean over seeds of the median.\n")
        w("| Model | " + " | ".join(f"{h} s all" for h in hz) + " | " + " | ".join(f"{h} s >5" for h in hz)
          + f" | failed at {hz[-1]} s (seed × start evaluations) |")
        w("|---|" + "---|" * (2 * len(hz) + 1))
        for lab in ROLL_ORDER:
            s = r["label_summary"].get(lab)
            if s is None:
                continue
            cells = [ci(s.get(f"{sub}|{h}", {}).get("median"), 2, 100) for sub in ("all", "gt5") for h in hz]
            div = s.get(f"all|{hz[-1]}", {}).get("n_diverged", 0)        # failed at the last horizon, summed over seeds
            tot = max(1, len(s.get("seeds", [None]))) * r["n_starts"]
            w(f"| {lab} | " + " | ".join(cells) + f" | {div} / {tot:,} |")
        w("")

    # ---- table 4
    w(f"## 4. Uncertainty (H4), {ev}\n")
    w("| Ensemble | Subset | F 90% cov | F 2σ cov | F σ ratio >5/≤5 | F RMSE / σ_rms | F NLL (Gaussian, nats/comp.) | M 90% cov | M σ ratio >5/≤5 |")
    w("|---|---|---|---|---|---|---|---|---|")
    for lab, e in unc["ensembles"].items():
        x = e["eval"][unc["eval"]]
        for sub in ("all", "le5", "gt5"):
            if sub not in x["F"]["subsets"]:
                continue
            F, M = x["F"]["subsets"][sub], x["M"]["subsets"][sub]
            rF = ci(x["F"].get("sigma_ratio_gt5_over_le5"), 2) if sub == "all" else ""
            rM = ci(x["M"].get("sigma_ratio_gt5_over_le5"), 2) if sub == "all" else ""
            w(f"| {lab} | {sub} | {ci(F['coverage']['90'])} | {ci(F['coverage']['2sigma'])} | {rF} | "
              f"{F['rmse_over_sigma_rms']:.2f} | {F['nll_gauss'][0]:+.3f} | {ci(M['coverage']['90'])} | {rM} |")
    w("")

    # ---- table 5: verdicts
    w("## 5. Hypotheses (rules fixed before the run: docs/decisions.md, CP7; registry `test.hypotheses`)\n")
    w("| Hypothesis | Test | Evidence | Verdict |")
    w("|---|---|---|---|")
    verdicts = {}
    for h, spec in t["hypotheses"].items():
        desc, evid, v = judge(spec["primary"], models, unc, ro)
        verdicts[h] = v
        w(f"| {h} | **primary**: {desc} | {evid} | **{v}** |")
        for c in spec.get("secondary", []):
            d2, e2, _ = judge(c, models, unc, ro)
            w(f"| {h} | secondary: {d2} | {re.sub(r" → [A-Za-z ]+?(?= ·|$)", "", e2)} | {describe(c, models, unc, ro)} |")
    w("")
    w("**Verdict lines**\n")
    for h, v in verdicts.items():
        w(f"- **{h}: {v}**")
    w("")
    w("Verdict scale (primary rows only): Supported = every seed's 95% CI of a − b below 0; Partly supported = "
      "some below 0, none above; Mixed = some below, some above; Contradicted = ≥ 2 seeds (1 for a seed-free "
      "pair) above 0; Not supported = otherwise. Secondary rows report direction only (how many seeds' CIs "
      "exclude 0, and which way); for H2a the validation-stage expectation was that M3 is higher in long full "
      "rollouts. Seven primary criteria across five hypotheses (H2 and H4 split into a/b), fixed in "
      "docs/decisions.md and the registry before the single test run and after validation; no multiplicity "
      "correction; everything else is exploratory. Tier-2 rows are reported only and cannot replace a headline "
      "model. CIs are flight-resampling intervals conditional on the evaluated seeds.")
    txt = "\n".join(L) + "\n"
    out = d / "main_table.md"
    out.write_text(txt)
    print(txt)
    print(f"wrote {out.relative_to(REPO)}")
    return txt


if __name__ == "__main__":
    main()
