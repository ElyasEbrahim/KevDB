"""Phase 20 figures for the README (PNG) and the report (PDF). Reads out/database/p20/results.json (p20_rehearsal with P20_REHEARSAL=1)
only; calls no model.

    python experiments/database/p20_figures.py      experiments/database/report/figures/p20_*.en.{png,pdf}
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import p20_data as D
from p16_figures import BLUE, FIG, GRAY, GRID, INK, MUTED, ORANGE, SECONDARY, clean, save, style
from p17_figures import AQUA

RED = "#c4314b"
DESIGNS = (("U", "uniform sample", GRAY), ("C", "model confidence", ORANGE), ("G", "group key only", BLUE))
CHEAP = (("pplx-decider-v1.2", "pplx-decider"), ("pplx-decider-flash-v1.2", "pplx-flash"), ("elephant-1", "elephant-1"), ("jev", "Jev"),
         ("kev-0.8b", "Kev-0.8B"))
TIERS = (("vehicles_s", "Vehicles S"), ("vehicles_m", "Vehicles M"), ("movies_s", "Movies S"), ("products_s", "Products S"))
SUFFIX = "_rehearsal" if D.REHEARSAL else ""


def fig_reuse(res: dict) -> None:
    """Part A: labels each design needs for the query-aware design's error at 200 labels."""
    rows = [(cheap, q, f"{label} · {'vote-weighted share' if q == 'A1' else 'per review year'}") for cheap, label in CHEAP for q in ("A1", "A2")]
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.axvline(1.0, color=SECONDARY, linewidth=1.0, zorder=1)
    ax.axvline(1.5, color=MUTED, linewidth=0.8, zorder=1)
    top = 1.0
    ys = np.arange(len(rows))[::-1] + 1.0
    for (cheap, q, _), yi in zip(rows, ys):
        r = res["A"][cheap][q]
        values = [r["rho"][d] for d, *_ in DESIGNS] + [r["rho"]["QU"]]
        top = max(top, max(values))
        ax.plot([min(values + [1.0]), max(values)], [yi, yi], color=GRID, linewidth=1.0, zorder=1)
        for (d, colour), v, dy in zip([(d, c) for d, _, c in DESIGNS] + [("QU", AQUA)], values, (0.2, 0.0, -0.2, 0.0)):
            ok = r["coverage_ok"][d]
            ax.scatter(v, yi + dy, s=36, color=colour if ok else "white", edgecolor="white" if ok else colour, linewidth=0.8 if ok else 1.5, zorder=3)
        qc_ok = r["coverage_ok"]["QC"]
        ax.scatter(1.0, yi, s=36, marker="D", color=INK if qc_ok else "white", edgecolor="white" if qc_ok else INK, linewidth=0.8 if qc_ok else 1.5,
                   zorder=4)
    ax.set_xscale("log")
    ticks = [t for t in (1, 1.5, 2, 3, 5, 10) if t <= top * 1.3]
    ax.set_xticks(ticks, [f"{t:g}×" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(0.8, max(3, top * 1.3))
    ax.set_yticks(ys, [label for *_, label in rows])
    ax.set_ylim(0.4, len(rows) + 0.6)
    ax.set_xlabel("Labels needed for the same error, relative to the query-aware design (log scale; 10× = every review)")
    handles = [Line2D([], [], linestyle="", marker="D", markersize=6, markerfacecolor=INK, markeredgecolor="white", label="query-aware (votes × uncertainty)")]
    handles += [Line2D([], [], linestyle="", marker="o", markersize=6.5, markerfacecolor=c, markeredgecolor="white", label=label) for _, label, c in DESIGNS]
    handles.append(Line2D([], [], linestyle="", marker="o", markersize=6.5, markerfacecolor=AQUA, markeredgecolor="white", label="vote count only"))
    handles.append(Line2D([], [], linestyle="", marker="o", markersize=6.5, markerfacecolor="white", markeredgecolor=MUTED, markeredgewidth=1.5,
                          label="hollow: misses the coverage line"))
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=7.5)
    clean(ax)
    save(fig, f"p20_reuse{SUFFIX}")


def fig_validity(res: dict) -> None:
    """Parts B1 and B2: share of (query, decision model) pairs whose intervals meet the coverage line at B*, per design and DecideSQL."""
    marks = [("U", GRAY, "o"), ("C", ORANGE, "o"), ("G", BLUE, "o"), ("S", AQUA, "o"), ("QC", INK, "D"), ("MB", RED, "s")]
    rows = [(part, tier, f"{name} · {'counts per group (T6)' if part == 'B1' else 'share per root'}") for part in ("B1", "B2") for tier, name in TIERS]
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    ys = np.arange(len(rows))[::-1] + 1.0
    offsets = dict(zip([d for d, *_ in marks], (0.24, 0.12, 0.0, -0.12, 0.0, -0.24)))
    for (part, tier, _), yi in zip(rows, ys):
        ax.plot([0, 1], [yi, yi], color=GRID, linewidth=0.8, zorder=1)
        for d, colour, m in marks:
            ok, n = 0, 0
            for cheap in D.DMS:
                for q, r in res[part][tier][cheap].items():
                    if q.startswith("_"):
                        continue
                    n += 1
                    ok += r["mb_valid"] if d == "MB" else bool(r["coverage_ok"][d])
            ax.scatter(ok / n, yi + offsets[d], s=40, color=colour, marker=m, edgecolor="white", linewidth=0.6, zorder=3)
    ax.set_yticks(ys, [label for *_, label in rows])
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(0.4, len(rows) + 0.6)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Share of queries (× 3 decision models) whose 95% intervals meet the coverage line at B*")
    labels = {"U": "uniform", "C": "confidence", "G": "group key", "S": "the study's sample", "QC": "query-aware", "MB": "DecideSQL (model-based)"}
    handles = [Line2D([], [], linestyle="", marker=m, markersize=6.5, markerfacecolor=c, markeredgecolor="white", label=labels[d]) for d, c, m in marks]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=7.5)
    clean(ax)
    save(fig, f"p20_validity{SUFFIX}")


def fig_by_count(res: dict) -> None:
    """Coverage at B* by the group's true number of positives, B1 and B2 pooled over tiers and decision models."""
    bins = ("0", "1-3", "4-10", ">10")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
    for ax, part in zip(axes, ("B1", "B2")):
        for d, colour, m, label in (("U", GRAY, "o", "uniform"), ("QC", INK, "D", "query-aware"), ("MB", RED, "s", "DecideSQL")):
            vals = []
            for b in bins:
                num = den = 0.0
                for tier, _ in TIERS:
                    for cheap in D.DMS:
                        mean, n = res[part][tier][cheap]["_summary"]["coverage_by_count"][d][b]
                        if n:
                            num += mean * n
                            den += n
                vals.append(num / den if den else np.nan)
            ax.plot(range(len(bins)), vals, color=colour, marker=m, markersize=5, linewidth=1.4, label=label)
        ax.axhline(0.95, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)))
        ax.set_xticks(range(len(bins)), bins)
        ax.set_xlabel("True positives in the group")
        ax.set_title("counts per group (T6)" if part == "B1" else "share per root", fontsize=9, color=SECONDARY)
        clean(ax)
    axes[0].set_ylabel("Coverage of the 95% interval")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[1].legend(frameon=False, fontsize=7.5, loc="lower left")
    save(fig, f"p20_bycount{SUFFIX}")


def fig_labellers(res: dict) -> None:
    """Part C: per domain and labeller, the share of queries covering the human answers among those covering the labeller's own."""
    tiers = [("vehicles_s", "Vehicles"), ("movies_s", "Movies"), ("products_s", "Products")]
    labs = sorted({lab for t, _ in tiers for lab in res["C"].get(t, {})}, key=lambda s: (not s.startswith("ref"), s))
    fig, ax = plt.subplots(figsize=(7.4, 0.28 * len(labs) + 1.2))
    for j, (t, name) in enumerate(tiers):
        for i, lab in enumerate(labs):
            e = res["C"].get(t, {}).get(lab)
            if e is None:
                continue
            top = e["top"]
            share = top["share"]
            colour = GRAY if share is None else (BLUE if share >= 0.9 else RED)
            ax.scatter(j, i, s=60 if share is None else 40 + 120 * share, color=colour, edgecolor="white", linewidth=0.5)
            text = "n/a" if share is None else f"{top['both_on_valid']}/{top['valid_own']}"
            ax.text(j + 0.13, i, text, va="center", fontsize=7, color=SECONDARY)
    ax.set_xticks(range(len(tiers)), [n for _, n in tiers])
    ax.set_yticks(range(len(labs)), [lab.replace("~", " · ").replace("ref · ", "text reference · ") for lab in labs], fontsize=7.5)
    ax.set_xlim(-0.5, len(tiers) - 0.2)
    ax.invert_yaxis()
    ax.set_title("Queries whose intervals, built on LLM labels, also cover the human answers (of those covering the LLM's own)",
                 fontsize=8.5, color=SECONDARY)
    clean(ax, keep=())
    save(fig, f"p20_labellers{SUFFIX}")


def main() -> None:
    style()
    FIG.mkdir(parents=True, exist_ok=True)
    res = json.loads((D.RESULTS / "results.json").read_text())
    fig_reuse(res)
    fig_validity(res)
    fig_by_count(res)
    fig_labellers(res)
    print(f"figures written to {FIG} (p20_*{SUFFIX}.en.*)")


if __name__ == "__main__":
    sys.exit(main())
