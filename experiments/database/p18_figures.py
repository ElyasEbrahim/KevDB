"""Phase 18 figure for the README (PNG) and the report (PDF). Reads out/database/p18 and phase 17's part B cells; calls no model.

    python experiments/database/p18_figures.py      experiments/database/report/figures/p18_sequential.en.{png,pdf}
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import p17_report as P17
from p16_figures import BLUE, FIG, GRAY, GRID, INK, MUTED, ORANGE, SECONDARY, clean, save, style
from paths import OUT

QUERIES = (("B1", "share per movie, ±10 points\n(172 movies)"), ("B2", "fresh or not at 60%\n(172 movies)"),
           ("B3", "share per publication, ±10 points\n(1,492 publications)"))
SERIES = (("SEQ0", "phase 17's bound, labels only", GRAY), ("BET0", "betting, labels only", ORANGE),
          ("BETX", "betting, labels and Jev's probabilities", BLUE), ("fixed", "fixed budget, best design, same error", INK))


def main() -> None:
    style()
    res = json.loads((OUT / "p18" / "results.json").read_text())
    old = P17.load()
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    h = 0.19
    total = 15388
    ax.axvline(total, color=MUTED, linewidth=0.8, zorder=1)
    ax.text(total - 150, 2.62, "all 15,388 reviews", ha="right", va="center", fontsize=7.5, color=MUTED)
    for qi, (query, _) in enumerate(QUERIES):
        r = res[query]
        rho = r["redo"]["rho"]
        verdict_query = query == "B2"
        compare = ("QP", "G", "D") if verdict_query else tuple(rho)
        best = min((d for d in compare if d in rho), key=lambda d: rho[d])
        values = {"SEQ0": old[f"Bseq/{query}/SEQ0"]["labels_mean"], "BET0": r["labels"]["BET0"], "BETX": r["labels"]["BETX"],
                  "fixed": rho[best] * r["labels"]["BETX"]}
        yc = len(QUERIES) - 1 - qi
        for si, (key, label, colour) in enumerate(SERIES):
            yi = yc + (1.5 - si) * (h + 0.02)
            ax.barh(yi, values[key], height=h, color=colour, linewidth=0, label=label if qi == 0 else None)
            note = "*" if key == "fixed" and verdict_query else ""
            ax.text(values[key] + 150, yi, f"{values[key]:,.0f}{note}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks([len(QUERIES) - 1 - qi for qi in range(len(QUERIES))], [label for _, label in QUERIES])
    ax.set_ylim(-0.6, 2.8)
    ax.set_xlim(0, 17500)
    ax.set_xticks([0, 5000, 10000, 15000], ["0", "5,000", "10,000", "15,000"])
    ax.set_xlabel("Reviews labelled (mean over 2,000 draws)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.17), ncol=2, frameon=False, fontsize=7.5, handlelength=1.0, columnspacing=1.2)
    ax.set_title("Betting confidence sequences need 6–21% fewer labels, and Jev's probabilities save another 12%\n"
                 "on per-movie estimates; for the 60% verdict a fixed budget needs 5 times the labels", loc="left", fontsize=10, color=INK)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    clean(ax, keep=("bottom",))
    save(fig, "p18_sequential")
    print(FIG / "p18_sequential.en.png")


if __name__ == "__main__":
    sys.exit(main())
