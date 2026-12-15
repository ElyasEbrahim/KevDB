"""Phase 22 figures for the README (PNG) and the report (PDF). Reads out/database/p22/results.json (p22_rehearsal with P22_REHEARSAL=1)
only; calls no model. Written after the formal run, as protocol/p22.txt requires.

    python experiments/database/p22_figures.py      experiments/database/report/figures/p22_*.en.{png,pdf}
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from p16_figures import BLUE, FIG, GRAY, GRID, INK, MUTED, ORANGE, SECONDARY, clean, save, style
from p17_figures import AQUA
from paths import OUT

REHEARSAL = os.environ.get("P22_REHEARSAL") == "1"
RESULTS = OUT / ("p22_rehearsal" if REHEARSAL else "p22") / "results.json"
SUFFIX = "_rehearsal" if REHEARSAL else ""
MODELS = {"jev": "Jev", "kev-0.8b": "Kev-0.8B", "pplx-decider-v1.2": "pplx-decider", "pplx-decider-flash-v1.2": "pplx-flash",
          "elephant-1": "elephant-1"}
QUERY = {(16, "Q3b"): "box-office weight", (16, "Q4a"): "genre join", (16, "Q4b-1"): "reuse, σ = 1*", (16, "Q4b-2"): "reuse, σ = 2*",
         (16, "Q4b-2t"): "reuse, top critics*", (17, "A1"): "citation-weighted", (17, "A2"): "per citing year",
         (19, "R1"): "vote-weighted", (19, "R2"): "per review year", (20, "A1"): "vote-weighted", (20, "A2"): "per review year"}
JOIN = {16: "Movie reviews", 17: "arXiv × citations", 19: "Amazon × votes", 20: "DecideBench × votes"}
IGNORE = (("U", "uniform", GRAY), ("C", "model confidence", ORANGE), ("G", "group key only", BLUE))
BIN_X = (0.25, 0.7, 1.4, 3.2, 7.0, 14.0, 32.0)  # where each bin's mean is drawn: below 0.5, 0.5-1, 1-2, 2-5, 5-10, 10-20, 20 and more


def rows_a(res: dict) -> list[dict]:
    keep = [a for a in res["A"] if not a["control"] and not (a["phase"] == 17 and a["group"] == "S2")]
    order = {16: 3, 17: 0, 19: 1, 20: 2}
    return sorted(keep, key=lambda a: (order[a["phase"]], a["query"], list(MODELS).index(a["cheap"])))


def label_a(a: dict) -> str:
    return f"{JOIN[a['phase']]}, {QUERY[(a['phase'], a['query'])]} · {MODELS[a['cheap']]}"


def dot(ax, x, y, colour, ok, marker="o", size=34, z=3):
    ax.scatter(x, y, s=size, marker=marker, color=colour if ok else "white", edgecolor="white" if ok else colour,
               linewidth=0.8 if ok else 1.5, zorder=z)


def fig_baseline(res: dict) -> None:
    """Labels each design needs for the weighted draw's error at the primary budget (QU = 1)."""
    rows = rows_a(res)
    fig, ax = plt.subplots(figsize=(7.4, 0.24 * len(rows) + 1.4))
    ax.axvline(1.0, color=SECONDARY, linewidth=1.0, zorder=1)
    ax.axvline(1.5, color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
    ys = np.arange(len(rows))[::-1] + 1.0
    for a, y in zip(rows, ys):
        rho, ok = a["rho_vs_QU"], a["coverage_ok"]
        vals = [rho[d] for d in ("U", "C", "G", "QC", "PPS")]
        ax.plot([min(vals + [1.0]), max(vals)], [y, y], color=GRID, linewidth=1.0, zorder=1)
        for (d, _, colour), dy in zip(IGNORE, (0.18, 0.0, -0.18)):
            dot(ax, rho[d], y + dy, colour, ok[d])
        dot(ax, rho["PPS"], y, AQUA, ok["PPS"], marker="s", size=30)
        dot(ax, rho["QC"], y, INK, ok["QC"], marker="D", size=30, z=4)
        if not ok["QU"]:  # the reference itself misses the coverage line
            dot(ax, 1.0, y, SECONDARY, False, size=30, z=5)
    ax.set_xscale("log")
    ticks = [0.5, 1, 1.5, 2, 3, 5, 10, 15]
    ax.set_xticks(ticks, [f"{t:g}×" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(0.45, 16)
    ax.set_yticks(ys, [label_a(a) for a in rows], fontsize=7.5)
    ax.set_ylim(0.4, len(rows) + 0.6)
    ax.set_xlabel("Labels needed for the weighted draw's error, relative to the weighted draw (log scale)")
    handles = [Line2D([], [], linestyle="", marker="o", markersize=6, markerfacecolor=c, markeredgecolor="white", label=lab)
               for _, lab, c in IGNORE]
    handles += [Line2D([], [], linestyle="", marker="D", markersize=5.5, markerfacecolor=INK, markeredgecolor="white",
                       label="weight × uncertainty"),
                Line2D([], [], linestyle="", marker="s", markersize=5.5, markerfacecolor=AQUA, markeredgecolor="white",
                       label="weighted draw, labels only"),
                Line2D([], [], linestyle="", marker="o", markersize=6, markerfacecolor="white", markeredgecolor=SECONDARY,
                       markeredgewidth=1.5, label="misses the coverage line")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=3, frameon=False, fontsize=7.5)
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    clean(ax)
    save(fig, f"p22_baseline{SUFFIX}")


def fig_lambda(res: dict) -> None:
    """T's coverage by lambda_err and by lambda_half (pooled bins), with pgdocket's cells."""
    B = res["B"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=True)
    for ax, axis, title in zip(axes, ("lambda_err", "lambda_half"),
                               ("Expected labelled rows where the model is wrong", "… among those carrying half the variance")):
        ax.axhline(0.93, color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
        table = B[f"pooled_{axis}"]
        xs = [x for x, r in zip(BIN_X, table) if r["n"]]
        ax.plot(xs, [r["mean"] for r in table if r["n"]], color=INK, linewidth=1.8, marker="o", markersize=4, zorder=3)
        if axis == "lambda_err":
            e = B["E_by_lambda_err"]
            ax.plot([x for x, r in zip(BIN_X, e) if r["n"]], [r["mean"] for r in e if r["n"]], color=BLUE, linewidth=1.8, marker="o",
                    markersize=4, zorder=3)
        pg = B["pgdocket"]
        for design, colour in (("uniform", SECONDARY), ("active", ORANGE), ("robust", AQUA)):
            pts = [x for x in pg if x["design"] == design]
            ax.scatter([max(x[axis], 0.02) for x in pts], [x["coverage"]["T"] for x in pts], s=16, color=colour, edgecolor="white",
                       linewidth=0.5, zorder=4, alpha=0.9)
        ax.set_xscale("log")
        ax.set_xticks([0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50], ["0.05", "0.1", "0.5", "1", "2", "5", "10", "20", "50"], fontsize=7.5)
        ax.minorticks_off()
        ax.set_xlim(0.015, 80)
        ax.set_ylim(0.55, 1.0)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        clean(ax)
    axes[0].set_yticks([0.6, 0.7, 0.8, 0.9, 0.93, 1.0], ["60%", "70%", "80%", "90%", "93%", "100%"])
    axes[0].set_ylabel("Coverage of the 95% interval")
    fig.supxlabel("Expected number of labelled rows (log scale)", fontsize=9, color=SECONDARY)
    handles = [Line2D([], [], color=INK, linewidth=1.8, marker="o", markersize=4, label="phase 16's interval, KevDB's outputs (mean)"),
               Line2D([], [], color=BLUE, linewidth=1.8, marker="o", markersize=4, label="exact count where it applies (phases 20–21)")]
    handles += [Line2D([], [], linestyle="", marker="o", markersize=4.5, markerfacecolor=c, markeredgecolor="white",
                       label=f"pgdocket's #18, {d} design") for d, c in (("uniform", SECONDARY), ("active", ORANGE), ("robust", AQUA))]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.8))
    save(fig, f"p22_lambda{SUFFIX}")


def fig_breakeven(res: dict) -> None:
    """Labels each design needs to beat the answer counted without labels (Jev's yes answers)."""
    rows = [a for a in res["A"] if not a["control"] and a["cheap"] == "jev" and a["group"] in ("A", "J") and a["phase"] in (17, 19, 20)]
    order = {17: 0, 19: 1, 20: 2}
    rows.sort(key=lambda a: (order[a["phase"]], a["query"]))
    designs = (("U", "uniform", GRAY, "o"), ("C", "model confidence", ORANGE, "o"), ("G", "group key only", BLUE, "o"),
               ("PPS", "weighted draw, labels only", AQUA, "s"), ("QU", "weighted draw", SECONDARY, "o"), ("QC", "weight × uncertainty", INK, "D"))
    fig, ax = plt.subplots(figsize=(7.4, 0.36 * len(rows) + 1.2))
    ys = np.arange(len(rows))[::-1] + 1.0
    for a, y in zip(rows, ys):
        vals = [max(a["break_even"][d]["yes"], 1.0) for d, *_ in designs]
        ax.plot([min(vals), max(vals)], [y, y], color=GRID, linewidth=1.0, zorder=1)
        for (d, _, colour, marker), v in zip(designs, vals):
            ax.scatter(v, y, s=34 if marker == "o" else 30, marker=marker, color=colour, edgecolor="white", linewidth=0.8, zorder=3)
    ax.set_xscale("log")
    ticks = [1, 10, 100, 1000, 10000]
    ax.set_xticks(ticks, ["1 or fewer", "10", "100", "1,000", "10,000"])
    ax.minorticks_off()
    ax.set_xlim(0.7, 12000)
    ax.set_yticks(ys, [f"{JOIN[a['phase']]}, {QUERY[(a['phase'], a['query'])]}" for a in rows], fontsize=8)
    ax.set_ylim(0.4, len(rows) + 0.6)
    ax.set_xlabel("Labels needed to beat Jev's answers counted without labels (log scale)")
    handles = [Line2D([], [], linestyle="", marker=m, markersize=6 if m == "o" else 5.5, markerfacecolor=c, markeredgecolor="white",
                      label=lab) for _, lab, c, m in designs]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, frameon=False, fontsize=7.5)
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    clean(ax)
    save(fig, f"p22_breakeven{SUFFIX}")


def main() -> int:
    style()
    FIG.mkdir(parents=True, exist_ok=True)
    res = json.loads(RESULTS.read_text())
    fig_baseline(res)
    fig_lambda(res)
    fig_breakeven(res)
    print(f"figures written to {FIG} (p22_*{SUFFIX}.en.*)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
