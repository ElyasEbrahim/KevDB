"""Phase 24 figure for the README (PNG) and the report (PDF). Reads out/database/p24/results.json (p24_rehearsal with --rehearsal) only;
calls no model. Written after the analysis.

    python experiments/database/p24_figures.py      experiments/database/report/figures/p24_robustness.en.{png,pdf}
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from p16_figures import BLUE, FIG, GRID, INK, MUTED, ORANGE, SECONDARY, clean, save, style
from paths import OUT

REHEARSAL = "--rehearsal" in sys.argv
RESULTS = OUT / ("p24_rehearsal" if REHEARSAL else "p24") / "results.json"
SUFFIX = "_rehearsal" if REHEARSAL else ""
KS = (("k0", "all"), ("k1", "top 1\nout"), ("k10", "top 10\nout"), ("k1pct", "top 1%\nout"))
# The designs that ignore the weight; uniform in the darker gray (the light one is under 3:1 on white), each with its own marker
DESIGNS = (("U", "uniform", MUTED, "o", -0.2), ("C", "model confidence", ORANGE, "^", 0.0), ("G", "group key only", BLUE, "s", 0.2))
PANELS = (("p19", "R1", "Amazon × votes\nshare per category"), ("p19", "R2", "Amazon × votes\nshare per review year"),
          ("p20A", "A1", "DecideBench × votes\nvote-weighted share"))


def main() -> int:
    style()
    FIG.mkdir(parents=True, exist_ok=True)
    readings = json.loads(RESULTS.read_text())["B"]["readings"]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.1), sharey=True)
    for ax, (source, query, title) in zip(axes, PANELS):
        ax.axhline(1.0, color=SECONDARY, linewidth=1.0, zorder=1)
        models = readings[source]
        for d, _, colour, marker, dx in DESIGNS:
            medians = []
            for x, (k, _) in enumerate(KS):
                vals = []
                for by_query in models.values():
                    r = by_query[query][k]
                    ok = r["coverage_ok"][d]
                    vals.append(r["rho_vs_QU"][d])
                    ax.scatter(x + dx, vals[-1], s=30, marker=marker, color=colour if ok else "white",
                               edgecolor="white" if ok else colour, linewidth=0.6 if ok else 1.3, zorder=3)
                medians.append(float(np.median(vals)))
            ax.plot(np.arange(len(KS)) + dx, medians, color=colour, linewidth=1.2, alpha=0.75, zorder=2)
        ax.set_yscale("log")
        ticks = [1, 1.5, 2, 3, 5, 10]
        ax.set_yticks(ticks, [f"{t:g}×" for t in ticks])
        ax.minorticks_off()
        ax.set_ylim(0.85, 12.5)
        ax.set_xticks(range(len(KS)), [label for _, label in KS], fontsize=7.5)
        ax.set_xlim(-0.5, len(KS) - 0.5)
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        clean(ax)
    axes[0].set_ylabel("Labels needed, relative to the weighted draw")
    axes[0].text(len(KS) - 0.55, 1.04, "weighted draw", fontsize=7, color=SECONDARY, ha="right", va="bottom")
    fig.supxlabel("Most-voted reviews of each category left out", fontsize=8.5, color=SECONDARY)
    handles = [Line2D([], [], linestyle="", marker=m, markersize=7, markerfacecolor=c, markeredgecolor="white", label=lab)
               for _, lab, c, m, _ in DESIGNS]
    handles.append(Line2D([], [], linestyle="", marker="o", markersize=7, markerfacecolor="white", markeredgecolor=SECONDARY,
                          markeredgewidth=1.3, label="misses the coverage line"))
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, f"p24_robustness{SUFFIX}")
    print(f"figure written to {FIG} (p24_robustness{SUFFIX}.en.*)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
