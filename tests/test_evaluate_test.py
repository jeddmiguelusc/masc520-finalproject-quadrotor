"""CP7: scripts/evaluate_test.py, scripts/make_figures.py and scripts/make_main_table.py on synthetic
flights in a temporary repo layout (no dataset, no real checkpoints). The real test part is never
read here: the fake splits have their own synthetic "test" flight."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synthetic_flights import flights  # noqa: E402

from src.data.dataset import load_part  # noqa: E402
from src.eval.baselines import PhysicsModel  # noqa: E402
from src.eval.evaluate import scored_rows  # noqa: E402
from src.eval.registry import load_registry  # noqa: E402
from src.models import build_model  # noqa: E402

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"

REG = """
models:
  M1:    {split: A, runs: [m1_mlp_tuned_seed0, m1_mlp_tuned_seed1]}
  M2:    {split: A, runs: [m2_hybrid_mlp_tuned_seed0, m2_hybrid_mlp_tuned_seed1]}
  M1_Bs: {split: B_s, runs: [m1_mlp_Bs_tuned_seed0, m1_mlp_Bs_tuned_seed1]}
  M2_Bs: {split: B_s, runs: [m2_hybrid_mlp_Bs_tuned_seed0, m2_hybrid_mlp_Bs_tuned_seed1]}
ensembles:
  M3ens:    {split: A,   members: [m3_ens_seed0, m3_ens_seed1]}
  M3ens_Bs: {split: B_s, members: [m3_ens_Bs_seed0, m3_ens_Bs_seed1]}
headline: {A: [M1, M2, M3ens], B_s: [M1_Bs, M2_Bs]}
pairs_1step: {A: [[M2, M1, A_val, all]]}
pairs_rollout: [[M2, M1]]
test:
  tier1: [M1, M2, M3ens, M1_Bs, M2_Bs, M3ens_Bs]
  tier2: []
  baselines: {A: [P0a, P0b, B1, B2], B_s: [P0b, B1, B2]}
  uncertainty: [M3ens, M3ens_Bs]
  rollout: {labels: [M1, M2, M3ens], modes: [translational, full], integrator: rk4,
            horizons_s: [0.1, 0.25], n_starts_per_flight: 30}
  timeseries: {label: M3ens, flight: fastest}
  pairs_1step:
    - [M2_Bs, M1_Bs, gt5]
    - [M2_Bs, P0b, gt5]
    - [M2, M1, all]
    - [M3ens, M2, all]
  pairs_rollout:
    - [M2, M1]
    - [M3ens, M2]
  hypotheses:
    H1:
      primary: {kind: pair_1step, a: M2_Bs, b: M1_Bs, subset: gt5, metrics: [F]}
      secondary:
        - {kind: pair_1step, a: M2_Bs, b: P0b, subset: gt5, metrics: [F, M]}
    H2a:
      primary: {kind: pair_1step, a: M2, b: M1, subset: all, metrics: [F, M]}
      secondary:
        - {kind: pair_rollout, a: M2, b: M1, mode: full, horizon_s: 0.25, subset: all}
    H3:
      primary: {kind: threshold, label: M2, metric: F, subset: all, stat: seed_mean, max: 0.419}
    H4a:
      primary: {kind: uncertainty, ensemble: M3ens, coverage_subset: all, level: "90", min_coverage: 0.85, groups: [F, M]}
    H5:
      primary: {kind: pair_rollout, a: M2, b: M1, mode: translational, horizon_s: 0.25, subset: all}
"""


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def fake(tmp_path, monkeypatch):
    df = flights(n_flights=5, segs=2, n=1400)
    fl = sorted(df["flight_id"].unique())
    seg = lambda f: sorted(df.loc[df.flight_id == f, "segment_id"].unique())  # noqa: E731
    # flight 5 is the fast one (7 m/s): its two segments go one to val and one to test, so both parts
    # have samples above 5 m/s (synthetic data only)
    tr, va, te = seg(fl[0]) + seg(fl[1]), seg(fl[2]) + seg(fl[4])[:1], seg(fl[3]) + seg(fl[4])[1:]
    splits = {"meta": {"sha256": "synthetic"},
              "A": {"train": tr, "val": va, "test": te},
              "B_s": {"train": tr, "val": va, "test": te, "filter": {"train": {"max_speed": 5.0}, "val": {"max_speed": 5.0}}}}
    (tmp_path / "results").mkdir()
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "final_models.yaml").write_text(REG)
    vb = {"splits": {}}
    torch.manual_seed(0)
    for sp in ("A", "B_s"):
        rows = scored_rows(load_part(sp, "train", splits, df))
        p0b = PhysicsModel().fit(rows["X"], rows["Y"])
        vb["splits"][sp] = {"P0b_coefs": [c.tolist() for c in p0b.coefs], "B1_alpha": 1e-3, "B2_alpha": 1e-6, "eval": {}}
        X, Y = rows["X"], rows["Y"]
        suf = "" if sp == "A" else "_Bs"
        for run, mc in ((f"m1_mlp{suf}_tuned", {"type": "mlp", "prior": False, "hidden": [16]}),
                        (f"m2_hybrid_mlp{suf}_tuned", {"type": "mlp", "prior": True, "hidden": [16]}),
                        (f"m3_ens{suf}", {"type": "tcn", "prior": True, "window": 20, "channels": 8,
                                          "head_hidden": 8, "nll": True})):
            for s in (0, 1):
                m = build_model(mc)
                m.fit_normalisers(X, X, Y)
                cfg = {"name": run, "seed": s, "model": mc, "data": {"split": sp, "max_window": 20}}
                d = tmp_path / "checkpoints" / f"{run}_seed{s}"
                d.mkdir(parents=True)
                torch.save({"model": m.state_dict(), "config": cfg}, d / "best.pt")
    (tmp_path / "results" / "val_baselines.json").write_text(json.dumps(vb))
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "splits.json").write_text(json.dumps(splits))
    mx = df.assign(sp=np.linalg.norm(df[["vel_x", "vel_y", "vel_z"]].to_numpy(), axis=1)).groupby("flight_id")["sp"].max()
    (tmp_path / "results" / "flight_summary.csv").write_text(
        "flight_id,max_speed\n" + "".join(f"{f},{v:.3f}\n" for f, v in mx.items()))
    types = {f: ("lemniscate" if i % 2 else "circle") for i, f in enumerate(fl)}
    mods = {n: _load(n) for n in ("evaluate_test", "make_main_table", "make_figures")}
    et = mods["evaluate_test"]
    for mod in (et, et.RH, et.EM, mods["make_main_table"], mods["make_figures"]):
        monkeypatch.setattr(mod, "REPO", tmp_path, raising=False)
    import src.eval.registry as regmod
    monkeypatch.setattr(et, "load_registry", lambda p=None: regmod.load_registry(tmp_path / "configs" / "final_models.yaml"))
    monkeypatch.setattr(et, "load_all", lambda: df)
    monkeypatch.setattr(et, "read_splits", lambda: splits)
    monkeypatch.setattr(et, "flight_types", lambda: types)
    return tmp_path, mods, splits, df


def test_registry_test_block_validates(tmp_path):
    p = tmp_path / "r.yaml"
    p.write_text(REG)
    assert load_registry(p).test["tier1"][0] == "M1"
    p.write_text(REG.replace("tier2: []", "tier2: [M1]"))
    with pytest.raises(ValueError, match="both tiers"):
        load_registry(p)
    p.write_text(REG.replace("- [M3ens, M2, all]", "- [M3ens, M2_Bs, all]"))
    with pytest.raises(ValueError, match="different splits"):
        load_registry(p)
    p.write_text(REG.replace("a: M2, b: M1, mode: translational", "a: M2, b: M3ens, mode: translational"))
    with pytest.raises(ValueError, match="rollout pair"):
        load_registry(p)


def test_real_registry_has_a_consistent_test_block():
    reg = load_registry()
    assert reg.test and set(reg.test["hypotheses"]) == {"H1", "H2a", "H2b", "H3", "H4a", "H4b", "H5"}
    assert set(reg.headline["A"]) <= set(reg.test["tier1"]) and set(reg.headline["B_s"]) <= set(reg.test["tier1"])


def test_dry_run_never_reads_test_and_writes_everything(fake, monkeypatch):
    root, mods, splits, df = fake
    et = mods["evaluate_test"]
    seen = []
    real_load_part = et.load_part
    monkeypatch.setattr(et, "load_part", lambda k, p, *a, **kw: (seen.append((k, p, kw.get("allow_test"))),
                                                                  real_load_part(k, p, *a, **kw))[1])
    man = et.main(["--dry-run", "--device", "cpu", "--batch", "64"])
    assert all(p != "test" and not allow for _, p, allow in seen)
    out = root / "cache" / "dryrun_val"
    for f in ("dryrun_models.json", "dryrun_uncertainty.json", "dryrun_rollout_translational.json",
              "dryrun_rollout_full.json", "dryrun_timeseries.npz", "dryrun_run.json", "raw.npz"):
        assert (out / f).exists(), f
    assert not (root / "results" / "test_run.lock").exists()
    m = json.loads((out / "dryrun_models.json").read_text())
    assert m["part"] == "val" and m["eval"] == "A_val"
    assert set(m["labels"]) == {"M1", "M2", "M3ens", "M1_Bs", "M2_Bs", "M3ens_Bs"}
    assert set(m["baselines"]) == {"P0a|A", "P0b|A", "B1|A", "B2|A", "P0b|B_s", "B1|B_s", "B2|B_s"}
    sm = m["labels"]["M2"]["seed_mean"]["all"]["F"]
    per = [m["labels"]["M2"]["per_seed"][r]["all"]["ci95"]["F"][0] for r in m["labels"]["M2"]["runs"]]
    assert np.isclose(sm[0], np.mean(per)) and sm[1] <= sm[0] <= sm[2]
    h1 = [p for p in m["paired"] if p["a"] == "M2_Bs" and p["b"] == "P0b"]
    assert len(h1) == 2 and all(p["b_run"] == "baseline:B_s:P0b" for p in h1)          # B_s's own baseline
    assert {p["seed"] for p in m["paired"] if p["a"] == "M3ens"} == {0, 1}
    assert m["error_cells"]["M2"]["coarse"] and "thin" in m["error_cells"]["M2"]["coarse"][0]
    r = json.loads((out / "dryrun_rollout_full.json").read_text())
    assert {"oracle", "P0b", "M1", "M2", "M3ens"} == set(r["label_summary"])
    assert any(p["a"] == "M2" and p["b"] == "oracle" for p in r["paired"])
    assert r["n_starts"] == 60                                       # 30 per val flight, 2 flights
    u = json.loads((out / "dryrun_uncertainty.json").read_text())
    assert "coverage" in u["ensembles"]["M3ens"]["eval"]["A_val"]["F"]["subsets"]["all"]
    assert man["checks_summary"]["MISMATCH"] == 0 and man["checks_vs_validation"]   # no committed refs here


def test_real_run_guards(fake, monkeypatch):
    root, mods, splits, df = fake
    et = mods["evaluate_test"]
    with pytest.raises(SystemExit, match="dry run only"):
        et.main(["--n-starts", "5"])
    # repo check fails (no git here) -> refused before any data are read, and no lock is left behind
    monkeypatch.setattr(et, "load_part", lambda *a, **k: pytest.fail("data read before the guards"))
    with pytest.raises(SystemExit, match="REFUSED"):
        et.main(["--device", "cpu"])
    assert not (root / "results" / "test_run.lock").exists()
    # an existing lock or test output refuses a second run
    (root / "results" / "test_run.lock").write_text(json.dumps({"status": "completed", "started": "x"}))
    with pytest.raises(SystemExit, match="already used"):
        et.main(["--device", "cpu"])
    (root / "results" / "test_run.lock").unlink()
    (root / "results" / "test_models.json").write_text("{}")
    with pytest.raises(SystemExit, match="already exist"):
        et.main(["--device", "cpu"])


def test_real_run_once_then_from_saved(fake, monkeypatch):
    root, mods, splits, df = fake
    et = mods["evaluate_test"]
    monkeypatch.setattr(et, "check_repo_state", lambda reg: {"git": "abc1234", "decisions_sha256": "d" * 16})
    et.main(["--device", "cpu", "--batch", "64"])
    lock = json.loads((root / "results" / "test_run.lock").read_text())
    assert lock["status"] == "completed" and lock["raw_sha256"]
    m = json.loads((root / "results" / "test_models.json").read_text())
    assert m["part"] == "test" and m["eval"] == "A_test"
    with pytest.raises(SystemExit, match="already used"):
        et.main(["--device", "cpu"])
    # statistics re-derived from the saved raw file only: identical numbers, no data or model access
    monkeypatch.setattr(et, "load_all", lambda: pytest.fail("data read in --from-saved"))
    monkeypatch.setattr(et, "predict_run", lambda *a, **k: pytest.fail("model run in --from-saved"))
    before = (root / "results" / "test_models.json").read_text()
    et.main(["--from-saved"])
    a, b = json.loads(before), json.loads((root / "results" / "test_models.json").read_text())
    assert a["labels"]["M2"]["seed_mean"] == b["labels"]["M2"]["seed_mean"]
    assert json.loads((root / "results" / "test_run.lock").read_text())["rederived"]
    # a tampered raw file is refused
    with open(root / "cache" / "test_raw.npz", "ab") as f:
        f.write(b"x")
    with pytest.raises(SystemExit, match="not the file recorded"):
        et.main(["--from-saved"])

    # ---- table and figures from the test outputs
    mt = mods["make_main_table"]
    txt = mt.main([])
    assert "| H1 |" in txt and "| H4a |" in txt and "Verdict" in txt
    md = (root / "results" / "main_table.md").read_text()
    assert "[" in md and "]" in md and "oracle" in md
    mf = mods["make_figures"]
    made = mf.main([])
    assert {"F2", "F3", "F4", "F5", "F6", "F7"} <= set(made)
    for p in made.values():
        assert Path(p).exists() and Path(p).stat().st_size > 1000


def test_verdict_scale():
    mt = _load("make_main_table")
    v = mt.scale_verdict
    neg, pos, ns = [-2, -3, -1], [1, 0.5, 2], [-1, 1]
    assert v([neg, neg, neg]) == "Supported"
    assert v([neg, ns, neg]) == "Partly supported"
    assert v([neg, pos, ns]) == "Mixed"
    assert v([pos, pos, neg]) == "Contradicted"
    assert v([ns, ns, pos]) == "Not supported"
    assert v([pos]) == "Contradicted" and v([neg]) == "Supported"
    c = mt.combine_verdicts
    assert c(["Supported", "Supported"]) == "Supported"
    assert c(["Supported", "Not supported"]) == "Partly supported"
    assert c(["Supported", "Contradicted"]) == "Mixed"
    assert c(["Not supported", "Not supported"]) == "Not supported"


def test_judge_reads_the_one_step_ci_not_the_p_value():
    mt = _load("make_main_table")
    paired = [{"a": "X", "b": "Y", "subset": "all", "seed": s, "diff_ci95_p": {"F": [-0.2, -0.3, -0.1, 0.0]}}
              for s in (0, 1, 2)]
    _, ev, v = mt.judge({"kind": "pair_1step", "a": "X", "b": "Y", "subset": "all", "metrics": ["F"]},
                        {"paired": paired}, {}, {})
    assert v == "Supported" and "[-0.300, -0.100]" in ev
    paired[0]["diff_ci95_p"]["F"] = [0.2, 0.1, 0.3, 1.0]
    paired[1]["diff_ci95_p"]["F"] = [0.2, 0.1, 0.3, 1.0]
    assert mt.judge({"kind": "pair_1step", "a": "X", "b": "Y", "subset": "all", "metrics": ["F"]},
                    {"paired": paired}, {}, {})[2] == "Contradicted"
