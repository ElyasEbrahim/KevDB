"""Phase 17 figures for the README (PNG) and the report (PDF). Reads out/database/p17 and the papers' citation counts only; calls no
model.

    python experiments/database/p17_figures.py      experiments/database/report/figures/p17_*.en.{png,pdf}
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import p17_data as D  # first, as in p17_run
from p16_figures import BLUE, FIG, GRAY, GRID, INK, MUTED, ORANGE, SECONDARY, clean, save, style

AQUA = "#1baf7a"  # categorical slot 3; with blue and orange it passes the palette validator on all pairs (below 3:1 contrast: values are labelled)
DESIGNS = (("U", "uniform sample", GRAY), ("C", "model confidence", ORANGE), ("G", "group key only", BLUE),
           ("QU", "citation count only", AQUA))
# (part, query, label, y): the three groups of rows sit apart
ROWS = (("A", "A1", "Jev · citation-weighted topic shares", 8.0), ("A", "A2", "Jev · the same per citing year", 7.0),
        ("A", "A3", "Jev · share of papers, no citations (control)", 6.0), ("S1", "A1", "Kev-0.8B · citation-weighted shares", 4.6),
        ("S1", "A2", "Kev-0.8B · per citing year", 3.6), ("S2", "A1", "arXiv record only · citation-weighted shares", 2.2),
        ("S2", "A2", "arXiv record only · per citing year", 1.2))
TOPICS = ("vision (cs.CV)", "language (cs.CL)", "machine learning (cs.LG)", "robotics (cs.RO)", "security (cs.CR)")
STRATA = ("0", "1–4", "5–19", "20–99", "100+")


def fig_reuse(results: dict) -> None:
    """Labels each design needs to reach the query-aware design's loss at 1,000 labels, as a multiple of 1,000; hollow: misses the
    coverage line at 1,000 labels."""
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    ax.axvline(1.0, color=SECONDARY, linewidth=1.0, zorder=1)
    ax.axvline(1.5, color=MUTED, linewidth=0.8, zorder=1)
    for part, query, _, yi in ROWS:
        r = results["A"][part][query]
        values = [r["rho"][d] for d, *_ in DESIGNS]
        ax.plot([min(values + [1.0]), max(values)], [yi, yi], color=GRID, linewidth=1.0, zorder=1)
        for (d, _, colour), v in zip(DESIGNS, values):
            ok = r["coverage_ok"][d]
            ax.scatter(v, yi, s=38, color=colour if ok else "white", edgecolor="white" if ok else colour, linewidth=0.8 if ok else 1.5,
                       zorder=3)
        if query == "A3":
            ax.text(1.62, yi, f"no design gains: {min(values):.2f}–{max(values):.2f}×", va="center", fontsize=7.5, color=SECONDARY)
            continue
        valid = [v for (d, *_), v in zip(DESIGNS[:3], values[:3]) if r["coverage_ok"][d]]
        if valid:  # a design whose intervals miss the coverage line gets its hollow mark, not a multiple
            ax.text(min(valid) * 1.04, yi + 0.32, f"{min(valid):.1f}×", fontsize=7.5, color=INK, ha="left")
        ax.text(0.95, yi, f"{values[3]:.2f}×", fontsize=7, color=SECONDARY, ha="right", va="center")
    ax.set_xscale("log")
    ticks = [1, 1.5, 2, 3, 5, 10, 15]
    ax.set_xticks(ticks, [f"{t:g}×" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(0.75, 17)
    ax.set_yticks([yi for *_, yi in ROWS], [label for _, _, label, _ in ROWS])
    ax.set_ylim(0.2, 8.6)
    ax.text(0.97, 0.45, "query-aware design", ha="right", va="center", color=SECONDARY, fontsize=7.5)
    ax.text(1.55, 0.45, "pass mark", ha="left", va="center", color=MUTED, fontsize=7.5)
    ax.set_xlabel("Labels needed for the same error, relative to the query-aware design (log scale)")
    handles = [Line2D([], [], linestyle="", marker="o", markersize=6.5, markerfacecolor=c, markeredgecolor="white", label=label)
               for _, label, c in DESIGNS]
    handles.append(Line2D([], [], linestyle="", marker="o", markersize=6.5, markerfacecolor="white", markeredgecolor=MUTED,
                          markeredgewidth=1.5, label="misses the coverage line"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.38, -0.17), ncol=5, frameon=False, fontsize=7.5,
              handletextpad=0.1, columnspacing=1.0)
    valid = [r["rho"][d] for part, query, _, _ in ROWS if query != "A3" for r in [results["A"][part][query]]
             for d in ("U", "C", "G") if r["coverage_ok"][d]]
    ax.set_title(f"Where their intervals hold, designs that ignore citations need {min(valid):.1f}–{max(valid):.1f}× the labels\n"
                 "of choosing papers by their citations, and the citation count alone does it", loc="left", fontsize=10, color=INK)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    clean(ax, keep=("bottom",))
    save(fig, "p17_reuse")


def fig_errors(results: dict) -> None:
    """Left: share of papers Jev gets wrong, by citation count. Right: error of each topic's share of citations when Jev's yes answers
    are counted."""
    pap = D.papers()
    n = np.bincount(D.strata(pap.cites["merged"].sum(axis=1)), minlength=len(STRATA))
    by = results["errors_and_reuse"]["jev"]["by_stratum"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"wspace": 0.95, "width_ratios": [1, 1.05]})
    x = np.arange(len(STRATA))
    for key, label, colour in (("any", "any of the five topics", BLUE), ("cs.LG", "machine learning (cs.LG)", ORANGE)):
        v = 100 * np.array(by[key])
        a.plot(x, v, color=colour, linewidth=1.8, marker="o", markersize=6, markeredgecolor="white", markeredgewidth=1.0,
               solid_capstyle="round", label=label, zorder=3)
        a.text(x[0], v[0] - 1.6, f"{v[0]:.0f}%", ha="center", va="top", fontsize=7.5, color=SECONDARY)
        a.text(x[-1] + 0.12, v[-1], f"{v[-1]:.0f}%", ha="left", va="center", fontsize=7.5, color=INK)
    a.set_xticks(x, [f"{s}\n{c:,}" for s, c in zip(STRATA, n)])
    a.set_xlim(-0.6, len(STRATA) - 0.4)
    a.set_ylim(0, 42)
    a.set_yticks([0, 10, 20, 30, 40], ["0", "10", "20", "30", "40%"])
    a.set_xlabel("Citations in 2021–2025 (and papers)")
    a.set_ylabel("Papers Jev gets wrong")
    a.set_title("Jev is wrong more often\non the most-cited papers", loc="left", fontsize=9.5, color=INK)
    a.legend(loc="lower right", bbox_to_anchor=(1.03, -0.01), frameon=False, fontsize=7.5, ncol=1, handlelength=1.6)
    a.yaxis.grid(True, color=GRID, linewidth=0.6)
    a.set_axisbelow(True)
    clean(a)
    err = 100 * np.array(results["propagation"]["jev"]["A1"]["yes/no"]["error"])
    truth = 100 * np.array(results["A1_truth"])
    rmse = 100 * np.array(results["A1_qc_rmse"])
    y = np.arange(len(TOPICS))[::-1] + 1
    for yi, label, e, t in zip(y, TOPICS, err, truth):
        lg = "cs.LG" in label
        b.barh(yi, e, height=0.34, color=ORANGE if lg else GRAY, linewidth=0)
        b.text(e + 0.5, yi, f"{e:+.1f}" + (f"  ({t + e:.0f}% instead of {t:.0f}%)" if lg else ""), va="center", fontsize=7.5, color=INK)
    b.axvline(0, color=GRAY, linewidth=0.8)
    b.text(0, 0.05, f"With 1,000 papers labelled, chosen by citations,\nthe typical error is {rmse.min():.1f}–{rmse.max():.1f} points.",
           ha="left", va="center", fontsize=7.5, color=SECONDARY)
    b.set_yticks(y, TOPICS)
    b.set_ylim(-0.6, len(TOPICS) + 0.5)
    b.set_xlim(0, 36)
    b.set_xticks([0, 10, 20])
    b.set_xlabel("Error of the topic's share of citations, points")
    b.set_title("Counted alone, Jev's answers overstate\nmachine learning's share of citations", loc="left", fontsize=9.5, color=INK)
    b.xaxis.grid(True, color=GRID, linewidth=0.6)
    b.set_axisbelow(True)
    clean(b, keep=("bottom",))
    save(fig, "p17_errors")


def fig_sequential(results: dict) -> None:
    """Reviews labelled by the sequential designs, and by the best fixed-budget design for the same error."""
    queries = (("B1", "share per movie, ±10 points\n(172 movies)"), ("B2", "fresh or not at 60%\n(172 movies)"),
               ("B3", "share per publication, ±10 points\n(1,492 publications)"))
    series = (("SEQ", "label until met, with Jev's predictions", BLUE), ("SEQ0", "label until met, labels only", ORANGE),
              ("fixed", "fixed budget, best design, for the same error", GRAY))
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    total = 15388
    ax.axvline(total, color=MUTED, linewidth=0.8, zorder=1)
    ax.text(total - 150, 2.62, "all 15,388 reviews", ha="right", va="center", fontsize=7.5, color=MUTED)
    h = 0.24
    for qi, (query, _) in enumerate(queries):
        r = results["B"][query]
        fixed = ("QP", "G", "D") if r["rule"] == "verdict" else tuple(d for d, ok in r["fixed_meets_line"].items() if ok)
        best = min(fixed, key=lambda d: r["rho"][d])
        values = {"SEQ": r["SEQ"]["labels_mean"], "SEQ0": r["SEQ0"]["labels_mean"], "fixed": r["rho"][best] * r["SEQ"]["labels_mean"]}
        yc = len(queries) - 1 - qi
        for si, (key, label, colour) in enumerate(series):
            yi = yc + (1 - si) * (h + 0.04)
            ax.barh(yi, values[key], height=h, color=colour, linewidth=0, label=label if qi == 0 else None)
            beyond = key == "fixed" and r["rule"] == "verdict"
            ax.text(values[key] + 150, yi, f"{values[key]:,.0f}" + ("*" if beyond else ""), va="center", fontsize=7.5, color=INK)
    ax.set_yticks([len(queries) - 1 - qi for qi in range(len(queries))], [label for _, label in queries])
    ax.set_ylim(-0.55, 2.8)
    ax.set_xlim(0, 17500)
    ax.set_xticks([0, 5000, 10000, 15000], ["0", "5,000", "10,000", "15,000"])
    ax.set_xlabel("Reviews labelled (mean over 2,000 draws)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.17), ncol=3, frameon=False, fontsize=7.5, handlelength=1.0, columnspacing=1.2)
    ax.set_title("Labelling each movie until its 60% verdict is settled needs a third of the labels;\n"
                 "for a ±10-point share a fixed budget needs fewer", loc="left", fontsize=10, color=INK)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    clean(ax, keep=("bottom",))
    save(fig, "p17_sequential")


def main() -> None:
    style()
    results = json.loads((D.RESULTS / "results.json").read_text())
    cell = json.loads((D.RESULTS / "cells" / "A" / "jev.merged" / "A1" / "QC.B1000.json").read_text())
    results["A1_truth"], results["A1_qc_rmse"] = cell["by_truth"]["human"]["truth"], cell["by_truth"]["human"]["rmse"]
    FIG.mkdir(parents=True, exist_ok=True)
    fig_reuse(results)
    fig_errors(results)
    fig_sequential(results)
    print("\n".join(str(p) for p in sorted(FIG.glob("p17_*.en.png"))))


if __name__ == "__main__":
    sys.exit(main())
