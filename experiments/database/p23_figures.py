"""Phase 23 figure for the README (PNG) and the report (PDF). Reads out/database/p23/results.json (p23_rehearsal with --rehearsal) only;
calls no model. Written after the analysis.

    python experiments/database/p23_figures.py      experiments/database/report/figures/p23_audit.en.{png,pdf}
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from p16_figures import BLUE, FIG, GRAY, INK, ORANGE, clean, save, style
from paths import OUT

REHEARSAL = "--rehearsal" in sys.argv
RESULTS = OUT / ("p23_rehearsal" if REHEARSAL else "p23") / "results.json"
SUFFIX = "_rehearsal" if REHEARSAL else ""
PARTS = (("label", "the text reads as the critic scored it: Jev erred", ORANGE, "white"),
         ("Jev", "the text reads as Jev answered", BLUE, "white"),
         ("cant", "the text does not say", GRAY, INK))


def main() -> int:
    style()
    FIG.mkdir(parents=True, exist_ok=True)
    res = json.loads(RESULTS.read_text())
    d = res["disagreements"]
    rows = (("Jev confident (all 119)", {k: d[k]["s_C"] for k, *_ in PARTS}),
            ("Jev less sure (131 of 1,243)", {k: d[k]["s_U"] for k, *_ in PARTS}),
            ("All 1,362 disagreements", {k: d[k]["estimate"] for k, *_ in PARTS}))
    fig, ax = plt.subplots(figsize=(7.4, 2.5))
    for y, (name, share) in zip((2, 1, 0), rows):
        left = 0.0
        for key, _, colour, ink in PARTS:
            w = share[key]
            ax.barh(y, w, left=left, height=0.62, color=colour, edgecolor="white", linewidth=2)
            if w >= 0.06:
                ax.text(left + w / 2, y, f"{w:.0%}", ha="center", va="center", fontsize=9, color=ink)
            left += w
    ax.set_yticks((2, 1, 0), [name for name, _ in rows])
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Share of the disagreements, as one reader read the review text alone")
    handles = [Patch(facecolor=c, edgecolor="none", label=label) for _, label, c, _ in PARTS]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=2, frameon=False, fontsize=8)
    clean(ax)
    save(fig, f"p23_audit{SUFFIX}")
    print(f"figure written to {FIG} (p23_audit{SUFFIX}.en.*)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
