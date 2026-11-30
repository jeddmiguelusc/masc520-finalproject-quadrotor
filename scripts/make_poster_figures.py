"""Poster variants of F3-F6 for on-screen reading (Topia poster session). Presentation only.

    .venv/bin/python scripts/make_poster_figures.py     # results/test_*.json -> results/figures/poster/P*.png + .pdf

Same frozen inputs and the same plotting helpers/colours as scripts/make_figures.py; only the layout changes:
larger type, fewer panels per figure, no figure titles (the poster carries the captions). No number is
computed here that make_figures.py does not already plot.

  P3  force RMSE vs speed bin, B_s models only (trained on |v| <= 5 m/s)          = F3 panel (b)
  P4  fastest test flight: Fx, Fz and |v|, M3ens mean ±2σ vs force target       = F4 without Fy
  P5  rollout median position error vs horizon: translational (all starts) and full mode (|v0| > 5 m/s)
      for oracle, P0b, M2, M3, M3act, M3ens                                     = 2 of F5's 4 panels
  P6  force RMSE vs predicted σ per speed bin, M3ens and M3ens_Bs               = F6 force row
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures as mf  # noqa: E402  (sets Agg backend + base rcParams)
from make_figures import BASE_LS, COLOR, GRID, SLOTS, TEXT, TEXT2  # noqa: E402

plt = mf.plt
REPO = mf.REPO
plt.rcParams.update({"font.size": 15, "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14,
                     "legend.fontsize": 14, "lines.linewidth": 2.6, "lines.markersize": 7,
                     "savefig.dpi": 250, "grid.linewidth": 0.8})


def save(fig, out: Path, name: str, made: dict):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png")
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)
    made[name] = str(out / f"{name}.png")


def bin_axis(ax, labels, n_flights=None):
    ax.set_xticks(range(len(labels)))
    txt = [lab.replace("-inf", "+").replace("inf", "") for lab in labels]
    if n_flights:
        txt = [f"{t}\n{n} flight{'s' if n != 1 else ''}" for t, n in zip(txt, n_flights)]
    ax.set_xticklabels(txt)
    ax.set_xlabel("speed bin |v| [m/s]")


def band(ax, x, c, color, label, ls="-"):
    c = np.array(c)
    ax.plot(x, c[:, 0], color=color, ls=ls, marker="o", label=label)
    ax.fill_between(x, c[:, 1], c[:, 2], color=color, alpha=0.16, lw=0)


def p3(models, out, made):
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    bins = nfl = None
    for lab in ["P0b", "B1", "B2", "M1_Bs", "M2_Bs", "M3ens_Bs"]:
        base = lab in BASE_LS
        src = models["baselines"].get(f"{lab}|B_s") if base else models["labels"].get(lab)
        if src is None:
            continue
        bs = src["by_speed_ci"]
        bins = list(bs)
        nfl = [bs[b]["n_flights"] for b in bins]
        band(ax, range(len(bins)), [bs[b]["F"] for b in bins], COLOR[lab], lab, BASE_LS.get(lab, "-"))
    bin_axis(ax, bins, nfl)
    ax.axvspan(-0.5, 1.5, color=GRID, alpha=0.7, lw=0)
    ax.text(0.5, 0.5, "training\nspeeds", ha="center", va="center", color=TEXT2, transform=ax.get_xaxis_transform())
    ax.set_ylabel("force RMSE [N]")
    ax.legend(loc="upper left", bbox_to_anchor=(0.34, 1.0), ncol=2)
    save(fig, out, "P3_extrapolation", made)


def p4(ts, out, made):
    lab = str(ts["labels"][0])
    t, Y, mu, sg, sp = ts["t_s"], ts["Y"], ts[f"{lab}/mean"], ts[f"{lab}/sigma"], ts["speed"]
    i = int(np.argmax(sp))
    w = (t >= t[i] - 3.0) & (t <= t[i] + 3.0)
    fig, axs = plt.subplots(3, 1, figsize=(8.6, 7.2), sharex=True, gridspec_kw={"height_ratios": [1, 1, 0.65]})
    for ax, (k, name) in zip(axs, ((0, "Fx"), (2, "Fz"))):
        ax.fill_between(t[w], mu[w, k] - 2 * sg[w, k], mu[w, k] + 2 * sg[w, k], color=COLOR[lab], alpha=0.32, lw=0,
                        label=f"{lab} ±2σ")
        ax.plot(t[w], Y[w, k], color=TEXT, lw=1.4, label="force target (m·acc)")
        ax.plot(t[w], mu[w, k], color=COLOR[lab], lw=2.0, label=f"{lab} mean")
        ax.set_ylabel(f"{name} [N]")
    axs[0].legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
    axs[2].plot(t[w], sp[w], color=TEXT2, lw=2.0)
    axs[2].axhline(5, color=TEXT2, ls="--", lw=1.2)
    axs[2].set_ylabel("|v| [m/s]")
    axs[2].set_xlabel("time [s]")
    save(fig, out, "P4_fastest_flight", made)


def p5(ro, out, made):
    fig, axs = plt.subplots(1, 2, figsize=(13.0, 5.4))
    labs = ["oracle", "P0b", "M2", "M3", "M3act", "M3ens"]
    for ax, (mode, sub, title) in zip(axs, [("translational", "all", "translational mode, all starts"),
                                            ("full", "gt5", "full 6-DOF mode, |v0| > 5 m/s")]):
        r = ro[mode]
        hz = r["horizons_s"]
        for lab in labs:
            s = r["label_summary"].get(lab)
            if s is None or f"{sub}|{hz[0]:g}" not in s:
                continue
            c = np.array([s[f"{sub}|{h:g}"]["median"] for h in hz]) * 100
            ax.plot(hz, c[:, 0], color=COLOR[lab], ls="--" if lab in ("oracle", "P0b") else "-", marker="o", label=lab)
            ax.fill_between(hz, c[:, 1], c[:, 2], color=COLOR[lab], alpha=0.14, lw=0)
        ax.set_xticks(hz)
        ax.set_xlabel("horizon [s]")
        ax.set_ylabel("median position error [cm]")
        ax.set_title(title, loc="left")
    axs[0].legend(ncol=2, loc="upper left")
    save(fig, out, "P5_rollouts", made)


def p6(unc, out, made):
    fig, axs = plt.subplots(1, 2, figsize=(13.0, 5.2))
    for ax, lab in zip(axs, ("M3ens", "M3ens_Bs")):
        e = unc["ensembles"][lab]["eval"][unc["eval"]]["F"]
        bs = e["by_speed"]
        bins = list(bs)
        x = range(len(bins))
        ax.plot(x, [bs[b]["rmse"] for b in bins], color=SLOTS[0], marker="o", label="actual RMSE")
        ax.plot(x, [bs[b]["sigma_rms"] for b in bins], color=SLOTS[1], marker="s", ls="--", label="predicted σ (rms)")
        nf = [bs[b].get("n_flights") for b in bins] if all("n_flights" in bs[b] for b in bins) else None
        bin_axis(ax, bins, nf)
        ax.set_ylim(bottom=0)
        ax.set_ylabel("force [N]")
        if lab.endswith("_Bs"):
            ax.axvspan(-0.5, 1.5, color=GRID, alpha=0.7, lw=0)
        sub = "gt5" if lab.endswith("_Bs") else "all"
        cov = e["subsets"][sub]["coverage"]["90"][0]
        ax.set_title(f"{lab}: 90% coverage {'>5 m/s' if sub == 'gt5' else 'all'} = {cov:.3f}", loc="left")
        ax.legend(loc="upper left")
    save(fig, out, "P6_uncertainty", made)


def main() -> dict:
    d = REPO / "results"
    out = d / "figures" / "poster"
    models = json.loads((d / "test_models.json").read_text())
    unc = json.loads((d / "test_uncertainty.json").read_text())
    ro = {m: json.loads((d / f"test_rollout_{m}.json").read_text()) for m in ("translational", "full")}
    ts = dict(np.load(d / "test_timeseries.npz", allow_pickle=False))
    made = {}
    p3(models, out, made)
    p4(ts, out, made)
    p5(ro, out, made)
    p6(unc, out, made)
    for k, v in made.items():
        print(f"{k}: {Path(v).relative_to(REPO)}")
    return made


if __name__ == "__main__":
    main()
