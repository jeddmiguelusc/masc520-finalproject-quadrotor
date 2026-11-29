"""CP7: poster / report figures F2-F7 from the test outputs (no data, no models).

    .venv/bin/python scripts/make_figures.py             # results/test_*.json -> results/figures/F*.png + .pdf
    .venv/bin/python scripts/make_figures.py --dry-run   # cache/dryrun_val/ -> cache/dryrun_val/figures/

  F2  max speed per flight (A train / val / test), 5 m/s line            results/flight_summary.csv, data/splits.json
  F3  force RMSE vs speed bin, CI bands: (a) split A models, (b) B_s models (extrapolation, H1)
  F4  predicted vs true force on the fastest test flight, ensemble ±2σ band
  F5  rollout median position error vs horizon, both modes, all starts and |v0| > 5 (H2, H5), oracle floor
  F6  RMSE and predicted σ per speed bin, M3ens and M3ens_Bs (H4)
  F7  RMSE heatmap trajectory type x speed bin, M3ens (thin cells = 1 flight, hatched)
Every plotted number is read from the JSON / npz files written by scripts/evaluate_test.py.
Colours: one fixed colour per model across all figures (categorical palette, fixed order); baselines
grey; the oracle dark grey dashed.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
COLOR = {"M1": SLOTS[0], "M2": SLOTS[1], "M3": SLOTS[2], "M3ens": SLOTS[3], "M3act": SLOTS[4], "M2roll": SLOTS[5],
         "M4": SLOTS[6], "M3tuned": SLOTS[7], "M3ens_tuned": SLOTS[7],
         "M1_Bs": SLOTS[0], "M2_Bs": SLOTS[1], "M3ens_Bs": SLOTS[3],
         "P0b": "#9c9c9c", "B1": "#666666", "B2": "#383838", "oracle": "#383838"}
BASE_LS = {"P0b": "--", "B1": "--", "B2": "-."}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "lines.linewidth": 2, "savefig.dpi": 200, "savefig.bbox": "tight",
                     "figure.constrained_layout.use": True})


def save(fig, out: Path, name: str, made: dict):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png")
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)
    made[name.split("_")[0]] = str(out / f"{name}.png")


def bin_axis(ax, labels, n_flights=None):
    ax.set_xticks(range(len(labels)))
    txt = [lab.replace("-inf", "+").replace("inf", "") for lab in labels]
    if n_flights:
        txt = [f"{t}\n{n} flight{'s' if n != 1 else ''}" for t, n in zip(txt, n_flights)]
    ax.set_xticklabels(txt, fontsize=8.5 if n_flights else None)
    ax.set_xlabel("speed bin |v| [m/s]")


# ---------------------------------------------------------------- figures
def f2(out, made, ev):
    rows = list(csv.DictReader((REPO / "results" / "flight_summary.csv").open()))
    sp = json.loads((REPO / "data" / "splits.json").read_text())
    part = {}
    for p in ("train", "val", "test"):
        for s in sp["A"][p]:
            part[s.split("_seg_")[0]] = p
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    bins = np.arange(0, 19, 1.0)
    data = [[float(r["max_speed"]) for r in rows if part.get(r["flight_id"]) == p] for p in ("train", "val", "test")]
    ax.hist(data, bins=bins, stacked=True, color=SLOTS[:3], edgecolor="white", linewidth=1.0,
            label=[f"A/{p} ({len(d)} flight{'s' if len(d) != 1 else ''})" for p, d in zip(("train", "val", "test"), data)])
    ax.axvline(5.0, color=TEXT, lw=1.2, ls="--")
    ax.text(5.15, 0.97, "5 m/s (B_s limit)", color=TEXT, fontsize=9, va="top", transform=ax.get_xaxis_transform())
    ax.set_xlabel("max speed of the flight [m/s]"); ax.set_ylabel("flights")
    ax.legend(loc="upper right"); ax.grid(axis="x", visible=False)
    ax.set_title("F2  Flights by max speed", loc="left", fontsize=11, color=TEXT)
    save(fig, out, "F2_flight_speeds", made)


def _band(ax, x, c, color, label, ls="-"):
    c = np.array(c)
    ax.plot(x, c[:, 0], color=color, ls=ls, marker="o", ms=4, label=label)
    ax.fill_between(x, c[:, 1], c[:, 2], color=color, alpha=0.18, lw=0)


def f3(models, out, made, ev):
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    panels = [("A", ["P0b", "B1", "B2", "M1", "M2", "M3", "M3ens"], "(a) trained on A/train"),
              ("B_s", ["P0b", "B1", "B2", "M1_Bs", "M2_Bs", "M3ens_Bs"], "(b) trained on |v| ≤ 5 m/s only (B_s)")]
    for ax, (split, labs, title) in zip(axs, panels):
        bins, nfl = None, None
        for lab in labs:
            base = lab in BASE_LS
            src = models["baselines"].get(f"{lab}|{split}") if base else models["labels"].get(lab)
            if src is None:
                continue
            bs = src["by_speed_ci"]
            bins = list(bs)
            nfl = [bs[b]["n_flights"] for b in bins]
            _band(ax, range(len(bins)), [bs[b]["F"] for b in bins], COLOR[lab],
                  lab + (" (B_s)" if split == "B_s" and base else ""), BASE_LS.get(lab, "-"))
        if bins:
            bin_axis(ax, bins, nfl)
            if split == "B_s":
                ax.axvspan(-0.5, 1.5, color=GRID, alpha=0.6, lw=0)
                ax.text(0.5, 0.97, "training speeds", ha="center", va="top", color=TEXT2, fontsize=9,
                        transform=ax.get_xaxis_transform())
        ax.set_ylabel("force RMSE F [N]"); ax.set_title(title, loc="left", fontsize=10, color=TEXT)
        ax.legend(fontsize=8.5, loc="upper center" if split == "B_s" else "upper left")
    fig.suptitle(f"F3  Force error vs speed on {ev} (mean over seeds; band = 95% flight-bootstrap CI, none for a "
                 f"1-flight bin; B2 = ridge on 50 ms vel/rate history only)", x=0.01, ha="left", fontsize=11, color=TEXT)
    save(fig, out, "F3_force_rmse_vs_speed", made)


def f4(ts, out, made, ev):
    lab = str(ts["labels"][0])
    t, Y, mu, sg, sp = ts["t_s"], ts["Y"], ts[f"{lab}/mean"], ts[f"{lab}/sigma"], ts["speed"]
    i = int(np.argmax(sp))
    w = (t >= t[i] - 3.0) & (t <= t[i] + 3.0)
    fig, axs = plt.subplots(4, 1, figsize=(8, 7), sharex=True, gridspec_kw={"height_ratios": [1, 1, 1, 0.7]})
    for k, (ax, name) in enumerate(zip(axs, ("Fx", "Fy", "Fz"))):
        ax.fill_between(t[w], mu[w, k] - 2 * sg[w, k], mu[w, k] + 2 * sg[w, k], color=COLOR[lab], alpha=0.3, lw=0,
                        label=f"{lab} ±2σ (per component)")
        ax.plot(t[w], Y[w, k], color=TEXT, lw=1.0, label="force target (m·acc, from logged data)")
        ax.plot(t[w], mu[w, k], color=COLOR[lab], lw=1.4, label=f"{lab} mean")
        ax.set_ylabel(f"{name} [N]")
    axs[0].legend(ncol=3, fontsize=8.5, loc="upper left", bbox_to_anchor=(0, 1.35))
    axs[3].plot(t[w], sp[w], color=TEXT2, lw=1.4); axs[3].axhline(5, color=TEXT2, ls="--", lw=1)
    axs[3].set_ylabel("|v| [m/s]"); axs[3].set_xlabel("time in piece [s]")
    fig.suptitle(f"F4  Fastest {ev.split('_')[1]} flight {ts['flight']} ({sp.max():.1f} m/s), up to ±3 s around peak speed",
                 x=0.01, ha="left", fontsize=11, color=TEXT)
    save(fig, out, "F4_timeseries_fastest_flight", made)


def f5(ro, out, made, ev):
    modes = [m for m in ("translational", "full") if m in ro]
    fig, axs = plt.subplots(2, len(modes), figsize=(5.2 * len(modes), 7), squeeze=False)
    labs = ["oracle", "P0b", "M1", "M2", "M3", "M3ens", "M3act", "M2roll"]
    for j, mode in enumerate(modes):
        r = ro[mode]
        hz = r["horizons_s"]
        for i, sub in enumerate(("all", "gt5")):
            ax = axs[i, j]
            for lab in labs:
                s = r["label_summary"].get(lab)
                if s is None or f"{sub}|{hz[0]:g}" not in s:
                    continue
                c = np.array([s[f"{sub}|{h:g}"]["median"] for h in hz]) * 100
                ls = "--" if lab in ("oracle", "P0b") else "-"
                ax.plot(hz, c[:, 0], color=COLOR[lab], ls=ls, marker="o", ms=4, label=lab)
                ax.fill_between(hz, c[:, 1], c[:, 2], color=COLOR[lab], alpha=0.15, lw=0)
            ax.set_xticks(hz); ax.set_xlabel("horizon [s]"); ax.set_ylabel("median position error [cm]")
            ax.set_title(f"{mode} mode, {'all starts' if sub == 'all' else '|v0| > 5 m/s'}", loc="left", fontsize=10)
    axs[0, 0].legend(fontsize=8.5, ncol=2)
    fig.suptitle(f"F5  Rollout error vs horizon on {ev}: median over starts (mean over seeds), 95% flight-bootstrap CI, "
                 f"RK4.\nTranslational mode replays recorded attitude/rates; oracle = recorded force/torque targets "
                 f"(a recorded-input reference)", x=0.01, ha="left", fontsize=10.5, color=TEXT)
    save(fig, out, "F5_rollout_vs_horizon", made)


def f6(unc, out, made, ev):
    ens = [e for e in ("M3ens", "M3ens_Bs") if e in unc["ensembles"]]
    fig, axs = plt.subplots(2, len(ens), figsize=(5.4 * len(ens), 6.4), squeeze=False)
    for j, lab in enumerate(ens):
        e = unc["ensembles"][lab]["eval"][unc["eval"]]
        for i, g in enumerate(("F", "M")):
            ax = axs[i, j]
            bs = e[g]["by_speed"]
            bins = list(bs)
            x = range(len(bins))
            ax.plot(x, [bs[b]["rmse"] for b in bins], color=SLOTS[0], marker="o", ms=4, label="actual RMSE")
            ax.plot(x, [bs[b]["sigma_rms"] for b in bins], color=SLOTS[1], marker="s", ms=4, ls="--", label="predicted σ (rms)")
            bin_axis(ax, bins, [bs[b].get("n_flights") for b in bins] if all("n_flights" in bs[b] for b in bins) else None)
            ax.set_ylim(bottom=0)
            if lab.endswith("_Bs"):
                ax.axvspan(-0.5, 1.5, color=GRID, alpha=0.6, lw=0)
            unit = "N" if g == "F" else "N·m"
            ax.set_ylabel(f"{g} [{unit}]")
            cov = e[g]["subsets"]["gt5" if lab.endswith("_Bs") else "all"]["coverage"]["90"][0]
            ax.set_title(f"{lab}, {g}: 90% coverage {'>5 m/s' if lab.endswith('_Bs') else 'all'} = {cov:.3f}",
                         loc="left", fontsize=10)
            ax.legend(fontsize=8.5, loc="best")
    fig.suptitle(f"F6  Predicted uncertainty vs actual error per speed bin on {ev} (grey = B_s training speeds)",
                 x=0.01, ha="left", fontsize=11, color=TEXT)
    save(fig, out, "F6_sigma_vs_error_by_speed", made)


def f7(models, out, made, ev, lab="M3ens"):
    cells = models["error_cells"].get(lab) or next(iter(models["error_cells"].values()))
    cells = cells["fine"]
    types = sorted({c["type"] for c in cells})
    bins = []
    for c in cells:
        if c["bin"] not in bins:
            bins.append(c["bin"])
    order = {b: i for i, b in enumerate(["0-2", "2-5", "5-8", "8-11", "11-14", ">14", "14-inf"])}
    bins.sort(key=lambda b: order.get(b, 99))
    Z = np.full((len(types), len(bins)), np.nan)
    thin = np.zeros_like(Z, bool)
    for c in cells:
        Z[types.index(c["type"]), bins.index(c["bin"])] = c["F"]
        thin[types.index(c["type"]), bins.index(c["bin"])] = c["thin"]
    fig, ax = plt.subplots(figsize=(1.1 * len(bins) + 3, 0.45 * len(types) + 1.6))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue", ["#cce3fd", "#6aabf1", "#1b64be", "#0e3d7e"]).with_extremes(bad="#ffffff")
    im = ax.imshow(np.ma.masked_invalid(Z), cmap=cmap, aspect="auto")
    for (a, b), v in np.ndenumerate(Z):
        if np.isfinite(v):
            dark = v > np.nanpercentile(Z, 60)
            ax.text(b, a, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if dark else TEXT)
            if thin[a, b]:
                ax.add_patch(plt.Rectangle((b - 0.5, a - 0.5), 1, 1, fill=False, hatch="///", ec="#9c9c9c", lw=0))
    ax.set_xticks(range(len(bins))); ax.set_xticklabels(bins); ax.set_yticks(range(len(types))); ax.set_yticklabels(types)
    ax.set_xlabel("speed bin |v| [m/s]"); ax.grid(False)
    fig.colorbar(im, ax=ax, label="force RMSE F [N]", shrink=0.9)
    ax.set_title(f"F7  {lab} force error by trajectory type x speed on {ev} (hatched: 1 flight)", loc="left", fontsize=11)
    save(fig, out, "F7_error_heatmap", made)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    d, pre = (REPO / "cache" / "dryrun_val", "dryrun_") if a.dry_run else (REPO / "results", "test_")
    out = d / "figures" if a.dry_run else REPO / "results" / "figures"
    models = json.loads((d / f"{pre}models.json").read_text())
    unc = json.loads((d / f"{pre}uncertainty.json").read_text())
    ro = {m: json.loads((d / f"{pre}rollout_{m}.json").read_text()) for m in ("translational", "full")
          if (d / f"{pre}rollout_{m}.json").exists()}
    ts = dict(np.load(d / f"{pre}timeseries.npz", allow_pickle=False))
    ev = models["eval"]
    made = {}
    f2(out, made, ev)
    f3(models, out, made, ev)
    f4(ts, out, made, ev)
    f5(ro, out, made, ev)
    f6(unc, out, made, ev)
    f7(models, out, made, ev)
    for k, v in made.items():
        print(f"{k}: {Path(v).relative_to(REPO)}")
    return made


if __name__ == "__main__":
    main()
