"""Poster tables T1-T7 for on-screen reading (Topia poster session). Presentation only.

    .venv/bin/python scripts/make_poster_tables.py
        results/main_table.md + results/splits_summary.json
        -> results/figures/poster/T*.png + .pdf
        -> results/figures/poster/poster_tables_and_figures.pdf  (every table + P3, P4, F2, one per page)

No number is computed here. Every value is copied as a string from results/main_table.md (itself generated
from the frozen results/test_*.json by scripts/make_main_table.py) or read from results/splits_summary.json.
The only processing is selecting rows/columns, dropping a CI where the poster shows the point value, and
counting seeds whose 95% CI excludes 0 (from the per-seed CIs printed in main_table.md table 5).

  T1  Split A flights and samples                      (data + splits)
  T2  Model labels and what they are                   (method; text only)
  T3  Hypotheses scoreboard                            (main_table.md table 5)
  T4  A/test one-step RMSE, all scored samples         (main_table.md table 1)
  T5  Trained on |v| <= 5 m/s, scored on > 5 m/s       (main_table.md table 2)
  T6  Full 6-DOF rollouts at 0.5 s                     (main_table.md table 3b)
  T7  Ensemble uncertainty                             (main_table.md table 4)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
OUT = RES / "figures" / "poster"

TEXT, TEXT2, RULE = "#191919", "#666666", "#9a9a9a"
ZEBRA, HILITE = "#f4f4f4", "#fdf1dc"
# Table text is FS pt when the PNG/PDF is placed at its native size (pixels / DPI inches).
FS = 24.0
K = FS / 15.0  # layout constants below were tuned at 15 pt
FS_HEAD, FS_TITLE, FS_NOTE = FS, 16.5 * K, 12.5 * K
ROW_H, PAD_X, MARGIN = 0.44 * K, 0.22 * K, 0.25  # inches
DPI = 250


# ---------------------------------------------------------------------------------------------- parsing
def parse_main_table(path: Path) -> dict[str, list[list[str]]]:
    """Section number ('1', '2', '3a', '3b', '4', '5') -> list of table rows (header first), cells stripped."""
    sections: dict[str, list[list[str]]] = {}
    cur = None
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^## (\w+)\.", line)
        if m:
            cur = m.group(1)
            sections[cur] = []
            continue
        if cur and line.startswith("|") and not re.match(r"^\|[-| ]+\|$", line):
            sections[cur].append([c.strip() for c in line.strip().strip("|").split("|")])
    return sections


def rows_by(table: list[list[str]], key_col: int = 0) -> dict[str, dict[str, str]]:
    head = table[0]
    return {r[key_col]: dict(zip(head, r)) for r in table[1:]}


def point(cell: str) -> str:
    """'0.492 [0.352, 0.656]' -> '0.492' (the value as printed, CI dropped)."""
    return cell.split(" [")[0].strip()


def seeds_below_zero(evidence: str) -> tuple[int, int]:
    """Count per-seed CIs entirely below 0 in a main_table.md evidence string (first metric only)."""
    first = evidence.split(" · ")[0]
    cis = re.findall(r"s\d [^\[]*\[([-+0-9.]+), ([-+0-9.]+)\]", first)
    return sum(float(hi) < 0 for _, hi in cis), len(cis)


# ---------------------------------------------------------------------------------------------- drawing
def _measure(fig, s: str, size: float, bold: bool) -> float:
    t = fig.text(0, 0, s, fontsize=size, fontweight="bold" if bold else "normal")
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    t.remove()
    return w


def draw_table(header, rows, *, title=None, note=None, align=None, bold=(), hilite=(), max_w=None, label=None):
    """rows: list of lists of str; a cell starting with '**' and ending with '**' is drawn bold.
    bold: row indices drawn bold; hilite: row indices with a light highlight. Returns the figure."""
    ncol = len(header)
    align = align or (["left"] + ["right"] * (ncol - 1))
    probe = plt.figure(dpi=DPI)

    def clean(c):
        return c[2:-2] if c.startswith("**") and c.endswith("**") else c

    widths = []
    for j in range(ncol):
        cells = [_measure(probe, h, FS_HEAD, True) for h in header[j].split("\n")]
        cells += [_measure(probe, clean(r[j]), FS, True) for r in rows]
        widths.append(max(cells) + 2 * PAD_X)
    title_w = _measure(probe, title, FS_TITLE, True) if title else 0.0
    if title_w > sum(widths):  # never clip the title: spread the extra width over the value columns
        extra = (title_w - sum(widths)) / max(1, ncol - 1)
        widths = [widths[0]] + [w + extra for w in widths[1:]] if ncol > 1 else [title_w]

    table_w = sum(widths)
    head_lines = max(len(h.split("\n")) for h in header)
    head_h = ROW_H * (0.85 + 0.55 * (head_lines - 1))
    note_lines = []
    for para in (note or []):  # wrap notes to the measured table width
        line = ""
        for word in para.split():
            trial = f"{line} {word}".strip()
            if line and _measure(probe, trial, FS_NOTE, False) > table_w:
                note_lines.append(line)
                line = word
            else:
                line = trial
        note_lines.append(line)
    plt.close(probe)
    title_h = 0.55 * K if title else 0.0
    label_h = 0.75 if label else 0.0
    note_h = 0.12 * K + 0.27 * K * len(note_lines) if note_lines else 0.0
    W = table_w + 2 * MARGIN
    H = label_h + title_h + head_h + ROW_H * len(rows) + note_h + 2 * MARGIN

    fig = plt.figure(figsize=(W, H), dpi=DPI)
    y = H - MARGIN  # inches from bottom

    def put(x, yy, s, **kw):
        fig.text(x / W, yy / H, s, color=kw.pop("color", TEXT), **kw)

    if label:
        put(MARGIN, y - 0.25, label, fontsize=12, color=TEXT2, va="center", style="italic")
        y -= label_h
    if title:
        put(MARGIN, y - 0.25 * K, title, fontsize=FS_TITLE, fontweight="bold", va="center")
        y -= title_h

    xs = [MARGIN]
    for w in widths[:-1]:
        xs.append(xs[-1] + w)

    def cell_x(j):
        return xs[j] + PAD_X if align[j] == "left" else xs[j] + widths[j] - PAD_X

    for j, h in enumerate(header):
        put(cell_x(j), y - head_h / 2, h, fontsize=FS_HEAD, fontweight="bold", ha=align[j], va="center",
            linespacing=1.15)
    y -= head_h
    fig.add_artist(plt.Line2D([MARGIN / W, (MARGIN + table_w) / W], [y / H, y / H], color=TEXT, lw=1.4))

    for i, r in enumerate(rows):
        bg = HILITE if i in hilite else (ZEBRA if i % 2 else None)
        if bg:
            fig.add_artist(plt.Rectangle((MARGIN / W, (y - ROW_H) / H), table_w / W, ROW_H / H,
                                         color=bg, lw=0, zorder=0))
        for j, c in enumerate(r):
            b = i in bold or (c.startswith("**") and c.endswith("**"))
            put(cell_x(j), y - ROW_H / 2, clean(c), fontsize=FS, fontweight="bold" if b else "normal",
                ha=align[j], va="center")
        y -= ROW_H
    fig.add_artist(plt.Line2D([MARGIN / W, (MARGIN + table_w) / W], [y / H, y / H], color=RULE, lw=1.0))

    y -= 0.12 * K
    for line in note_lines:
        put(MARGIN, y - 0.135 * K, line, fontsize=FS_NOTE, color=TEXT2, va="center")
        y -= 0.27 * K
    return fig


# ---------------------------------------------------------------------------------------------- tables
def build(sec: dict, splits: dict) -> dict[str, dict]:
    t1, t2, t3b = (rows_by(sec[k]) for k in ("1", "2", "3b"))
    tabs: dict[str, dict] = {}

    # T1 split A
    a = splits["splits"]["A"]
    tabs["T1_split_A"] = dict(
        header=["Split A (whole flights)", "Flights", "Samples"],
        rows=[["train", str(a["train"]["n_flights"]), f'{a["train"]["n_samples_kept"]:,}'],
              ["val (model choice)", str(a["val"]["n_flights"]), f'{a["val"]["n_samples_kept"]:,}'],
              ["test", str(a["test"]["n_flights"]), f'{a["test"]["n_samples_kept"]:,}']],
        label="T1 · Data + splits (results/splits_summary.json)")

    # T2 models (text only)
    tabs["T2_models"] = dict(
        header=["Model", "What it is"],
        rows=[["P0b", "physics prior alone"],
              ["B1", "linear (ridge) regression on the current time step"],
              ["B2", "ridge regression on 50 ms of motion history only, no motor inputs"],
              ["M1", "neural network alone (MLP), no physics"],
              ["M2", "P0b + MLP correction"],
              ["M3", "P0b + TCN correction over a 50 ms window"],
              ["M3ens", "3 copies of M3, each predicting a value and an error bar (σ)"],
              ["M3act", "M3, but the window holds motor history only"],
              ["M2roll", "M2 fine-tuned on 20-step simulated rollouts"],
              ["_Bs", "same model, trained only on samples ≤ 5 m/s"]],
        align=["left", "left"], label="T2 · Method (labels as in configs/final_models.yaml)")

    # T3 scoreboard
    prim = {r[0]: r for r in sec["5"][1:] if "**primary**" in r[1]}
    verdict = {h: r[3].strip("*") for h, r in prim.items()}

    def seeds(h):
        k, n = seeds_below_zero(prim[h][2])
        return f"{k}/{n} seeds"

    h3_val = point(prim["H3"][2].replace("3-seed mean ", ""))
    h4b_cov = re.search(r"90% coverage \(gt5\) ([0-9.]+) \[[^\]]+\] \(< 0\.85\)", prim["H4b"][2]).group(1)
    def short(v):
        return v.replace("Partly supported", "Partly")

    tabs["T3_scoreboard"] = dict(
        header=["Hypothesis", "Verdict"],
        rows=[["H1  Physics prior helps at unseen speeds", f'{short(verdict["H1"])} ({seeds("H1")})'],
              ["H2a  History helps", f'{verdict["H2a"]} (one-step)'],
              ["H2b  Motor-only history helps", f'{short(verdict["H2b"])} ({seeds("H2b")}, one-step)'],
              ["H3  Within 25% of NeuroBEM's 0.335 N", f'{verdict["H3"]} ({h3_val} N)'],
              ["H4a  Error bars honest, all speeds", verdict["H4a"]],
              ["H4b  Same, trained ≤ 5 m/s", f'**{short(verdict["H4b"])}: force coverage {h4b_cov} < 0.85**'],
              ["H5  Rollout training helps rollouts", verdict["H5"]]],
        align=["left", "left"],
        note=["Supported = all 3 seeds' CIs favour the claim; Partly = some do, none against."],
        label="T3 · Hypotheses (results/main_table.md table 5)")

    # T4 one-step
    names = [("P0b", "P0b (physics only)"), ("B1", "B1 (ridge)"),
             ("B2", "B2 (ridge, motion history)"), ("M1", "M1 (network only)"),
             ("M2", "M2 (physics + MLP)"), ("M3act", "M3act (TCN, motor history)"),
             ("M3", "M3 (physics + TCN)"), ("M3ens", "M3ens (3 × M3)")]
    rows = []
    for k, lab in names:
        r = t1[k]
        full = k in ("M3", "M3ens")
        rows.append([lab, r["F all"] if full else point(r["F all"]), point(r["M all"]), point(r["F >5 m/s"])])
    nb = t1["NeuroBEM (paper, own test set)"]
    rows.append(["NeuroBEM (paper)*", nb["F all"], nb["M all"], "n/a"])
    tabs["T4_one_step"] = dict(
        title="A/test one-step RMSE, all scored samples",
        header=["Model", "Force [N]", "Torque\n[N·m]", "Force\n> 5 m/s [N]"],
        rows=rows, bold=(6, 7),
        note=["Single models = mean of 3 seeds; [95% flight-bootstrap CI].",
              "*External reference on the paper's own test set, not a head-to-head comparison."],
        label="T4 · Result 1 (results/main_table.md table 1)")

    # T5 extrapolation
    names = [("P0b (B_s)", "P0b (physics only)"), ("B1 (B_s)", "B1 (ridge, current step)"),
             ("B2 (B_s)", "B2 (ridge, motion history)"), ("M1_Bs", "M1_Bs (network only)"),
             ("M2_Bs", "M2_Bs (physics + MLP)"), ("M3ens_Bs", "M3ens_Bs (TCN ensemble)")]
    rows = [[lab, t2[k]["F >5 m/s"], point(t2[k]["M >5 m/s"])] for k, lab in names]
    tabs["T5_extrapolation"] = dict(
        title="Trained on |v| ≤ 5 m/s, scored on A/test samples > 5 m/s",
        header=["Model", "Force [N]", "Torque [N·m]"],
        rows=rows, bold=(2,),
        note=[f'For scale, trained on all speeds, the same models above 5 m/s: M1 {point(t1["M1"]["F >5 m/s"])}, '
              f'M2 {point(t1["M2"]["F >5 m/s"])}, M3ens {point(t1["M3ens"]["F >5 m/s"])} N. '
              "[95% flight-bootstrap CI]."],
        label="T5 · Result 2 (results/main_table.md table 2)")

    # T6 rollouts, full mode
    names = ["oracle", "P0b", "M2", "M3", "M3act", "M3ens", "M2roll"]
    rows = [[k, point(t3b[k]["0.5 s all"]), point(t3b[k]["0.5 s >5"]),
             t3b[k]["failed at 0.5 s (seed × start evaluations)"]] for k in names]
    tabs["T6_rollouts_full"] = dict(
        title="Full 6-DOF rollouts, median position error at 0.5 s [cm]",
        header=["Model", "All starts", "Starts > 5 m/s", "Failed"],
        rows=rows, hilite=(2, 3, 4),
        note=["Rollout = the model's own predictions fed forward for 0.5 s (RK4), 2,000 starts (777 above 5 m/s), "
              "median. Full mode simulates position and rotation; translational mode (not shown) replays recorded "
              "attitude and rates. Oracle = recorded force and torque integrated: a reference, not a lower bound. "
              "Failed = beyond 10 m; 6,000 = 3 seeds × 2,000 starts."],
        label="T6 · Result 3 (results/main_table.md table 3b)")

    # T7 uncertainty
    u = {(d["Ensemble"], d["Subset"]): d for d in (dict(zip(sec["4"][0], x)) for x in sec["4"][1:])}
    a_all, b_all, b_gt5 = u[("M3ens", "all")], u[("M3ens_Bs", "all")], u[("M3ens_Bs", "gt5")]
    tabs["T7_uncertainty"] = dict(
        title="Ensemble uncertainty on A/test",
        header=["", "M3ens\n(all speeds)", "M3ens_Bs\n(≤ 5 m/s)"],
        rows=[["Scored on", "all samples", "samples > 5 m/s"],
              ["Force 90% coverage", a_all["F 90% cov"], f'**{b_gt5["F 90% cov"]}**'],
              ["σ ratio > 5 / ≤ 5 m/s", a_all["F σ ratio >5/≤5"], b_all["F σ ratio >5/≤5"]],
              ["Error ÷ predicted σ", a_all["F RMSE / σ_rms"], b_gt5["F RMSE / σ_rms"]],
              ["Torque 90% coverage", point(a_all["M 90% cov"]), point(b_gt5["M 90% cov"])]],
        note=["Coverage = share of true values inside the 90% error bars (target 0.90, pass ≥ 0.85). "
              "σ ratio = mean predicted σ above vs below 5 m/s, on all test samples. "
              "Error ÷ predicted σ ≈ 1 means honest error bars."],
        label="T7 · Result 4 (results/main_table.md table 4)")
    return tabs


def figure_page(png: Path, label: str):
    img = plt.imread(png)
    h, w = img.shape[:2]
    W = 11.0
    H = W * h / w + 0.75
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    fig.text(0.25 / W, 1 - 0.37 / H, label, fontsize=12, color=TEXT2, style="italic", va="center")
    ax = fig.add_axes([0, 0, 1, (H - 0.75) / H])
    ax.imshow(img)
    ax.axis("off")
    return fig


def main():
    sec = parse_main_table(RES / "main_table.md")
    splits = json.loads((RES / "splits_summary.json").read_text(encoding="utf-8"))
    tabs = build(sec, splits)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, spec in tabs.items():
        spec = dict(spec)
        spec.pop("label")
        fig = draw_table(**spec)
        fig.savefig(OUT / f"{name}.png", dpi=DPI)
        fig.savefig(OUT / f"{name}.pdf")
        plt.close(fig)

    figs = [("P3_extrapolation.png", "P3 · Result 2 figure (results/figures/poster)"),
            ("P4_fastest_flight.png", "P4 · Result 1 figure (results/figures/poster)"),
            ("../F2_flight_speeds.png", "F2 · Data figure, optional (results/figures)")]
    combined = OUT / "poster_tables_and_figures.pdf"
    with PdfPages(combined) as pdf:
        for name, spec in tabs.items():
            fig = draw_table(**spec)
            pdf.savefig(fig)
            plt.close(fig)
        for f, lab in figs:
            if (OUT / f).exists():
                fig = figure_page(OUT / f, lab)
                pdf.savefig(fig)
                plt.close(fig)
    print("wrote", ", ".join(f"{n}.png/.pdf" for n in tabs), "and", combined.relative_to(REPO))


if __name__ == "__main__":
    main()
