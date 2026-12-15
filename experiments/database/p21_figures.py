"""Phase 21 figures for the README (PNG) and the report (PDF). Reads out/database/p21/results.json (p21_rehearsal with
P20_REHEARSAL=1) only; calls no model. Written after the formal run, as protocol/p21.txt requires.

    python experiments/database/p21_figures.py      experiments/database/report/figures/p21_*.en.{png,pdf}
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import p20_data as D
from p16_figures import BAND, BLUE, FIG, GRID, INK, MUTED, SECONDARY, clean, save, style
from p17_figures import AQUA
from paths import OUT

RESULTS = OUT / ("p21_rehearsal" if D.REHEARSAL else "p21") / "results.json"
SUFFIX = "_rehearsal" if D.REHEARSAL else ""
MIN_OUTPUTS = 20  # as p21_report.py: a reading needs at least 20 outputs
TIERS = (("vehicles_s", "Vehicles S"), ("vehicles_m", "Vehicles M"), ("movies_s", "Movies S"), ("products_s", "Products S"))
DESIGNS = (("U", "Uniform sample"), ("QC", "Query-aware design"))
RULES = (("T", "T  phase 16's interval"), ("D", "D  sure bound"), ("F", "F  variance floor"), ("W", "W  Wilson"),
         ("E", "E  exact count"), ("B", "B  betting"))
# Label placement per design and rule: (dx, dy) in points, horizontal alignment.
OFFSETS = {
    "U": {"T": (7, 0, "left"), "D": (7, 0, "left"), "W": (7, 0, "left"), "E": (-7, 0, "right"), "B": (0, 9, "center"),
          "F": (7, -8, "left")},
    "QC": {"T": (7, -6, "left"), "D": (7, 6, "left"), "W": (7, 0, "left"), "E": (0, 9, "center"), "F": (0, -10, "center")},
}


def budgets(res: dict, rule: str, design: str, tier: str) -> list[tuple[int, dict]]:
    tiers = res["verdicts"][f"{rule}/{design}"]["tiers"]
    return sorted(((int(b), x) for b, x in tiers[tier]["budgets"].items()), key=lambda bx: bx[0])


def worst(res: dict, rule: str, design: str) -> tuple[float, float]:
    """Lowest 10th percentile of coverage on rare-label outputs, and largest width ratio, over every tier and budget."""
    cov, wid = [], []
    for tier, _ in TIERS:
        for _, x in budgets(res, rule, design, tier):
            if x["rare_n"] >= MIN_OUTPUTS and x.get("rare_p10") is not None:
                cov.append(x["rare_p10"])
            if x.get("ratio") is not None:
                wid.append(x["ratio"])
    return min(cov), max(wid)


def percent_axis(ax, lo: float) -> None:
    ticks = [t / 10 for t in range(int(lo * 10), 11)]
    ax.set_yticks(ticks, [f"{t:.0%}" for t in ticks])


def fig_rules(res: dict) -> None:
    """Each rule at its worst: rare-label coverage (worst tenth) against width on well-sampled outputs, U and QC."""
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5), sharey=True)
    for ax, (design, title) in zip(axes, DESIGNS):
        ax.add_patch(Rectangle((0.95, 0.90), 0.15, 0.12, facecolor=BAND, edgecolor="none", zorder=0))
        ax.text(0.957, 0.905, "valid, at most\n10% wider", fontsize=7, color=SECONDARY, va="bottom", ha="left")
        ax.axhline(0.90, color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
        ax.axvline(1.10, color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
        for rule, label in RULES:
            if f"{rule}/{design}" not in res["verdicts"]:
                continue
            cov, wid = worst(res, rule, design)
            colour = BLUE if rule == "E" else SECONDARY
            ax.scatter(wid, cov, s=46, color=colour, edgecolor="white", linewidth=1.0, zorder=3)
            dx, dy, ha = OFFSETS[design][rule]
            ax.annotate(label, (wid, cov), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=8,
                        color=INK)
        ax.set_xlim(0.95, 1.52)
        ax.set_ylim(0.40, 1.02)
        ticks = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
        ax.set_xticks(ticks, [f"{t:.1f}×" for t in ticks])
        percent_axis(ax, 0.4)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Width on well-sampled groups, largest ratio to T")
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        clean(ax)
    axes[0].set_ylabel("Coverage of rare-label groups,\nworst tenth (lowest)")
    fig.tight_layout(w_pad=2.0)
    save(fig, f"p21_rules{SUFFIX}")


def fig_budget(res: dict) -> None:
    """Rare-label coverage (worst tenth) by budget: T falls as labels grow, E stays near 99%."""
    lines = (("T", "T  phase 16's interval", SECONDARY), ("W", "W  Wilson", AQUA), ("E", "E  exact count", BLUE))
    fig, axes = plt.subplots(2, 4, figsize=(7.4, 4.0), sharey=True)
    for i, (design, dlabel) in enumerate(DESIGNS):
        for j, (tier, tlabel) in enumerate(TIERS):
            ax = axes[i, j]
            ax.axhline(0.90, color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
            for rule, _, colour in lines:
                pts = [(b, x["rare_p10"]) for b, x in budgets(res, rule, design, tier)
                       if x["rare_n"] >= MIN_OUTPUTS and x.get("rare_p10") is not None]
                if pts:
                    ax.plot([b for b, _ in pts], [c for _, c in pts], color=colour, linewidth=1.8, marker="o", markersize=3.4,
                            markeredgecolor="white", markeredgewidth=0.6, zorder=3)
            ax.set_xscale("log")
            ax.minorticks_off()
            ax.set_ylim(0.40, 1.02)
            percent_axis(ax, 0.4)
            ax.grid(axis="y", color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            xt = [b for b, _ in budgets(res, "T", design, tier)]
            show = [xt[0], xt[len(xt) // 2], xt[-1]]
            ax.set_xticks(show, [f"{b:,}" for b in show], fontsize=7)
            if i == 0:
                ax.set_title(tlabel, fontsize=9, color=INK, loc="left")
            if j == 0:
                ax.set_ylabel(dlabel, fontsize=9, color=INK)
            clean(ax)
    fig.supxlabel("Labels (log scale; the largest budget is 20% of the tier)", fontsize=9, color=SECONDARY)
    fig.supylabel("Coverage of rare-label groups, worst tenth", fontsize=9, color=SECONDARY)
    handles = [Line2D([], [], color=c, linewidth=1.8, marker="o", markersize=3.4, label=label) for _, label, c in lines]
    handles.append(Line2D([], [], color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)), label="coverage line (worst tenth 90%)"))
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0.02, 0.0, 1.0, 0.95))
    save(fig, f"p21_budget{SUFFIX}")


def fig_price(res: dict) -> None:
    """E's upper end of the rarer label's share when none of its rows is labelled: U against QC, per tier and budget."""
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.4), sharey=True)
    for ax, (tier, tlabel) in zip(axes, TIERS):
        pts = sorted((int(k.split("/")[1]), v["E"]) for k, v in res["price"].items() if k.split("/")[0] == tier and "E" in v)
        xs = [b for b, _ in pts]
        for key, colour in (("U", SECONDARY), ("QC", BLUE)):
            ax.plot(xs, [e[key] for _, e in pts], color=colour, linewidth=1.8, marker="o", markersize=3.4,
                    markeredgecolor="white", markeredgewidth=0.6, zorder=3)
        ax.set_xscale("log")
        ax.minorticks_off()
        show = [xs[0], xs[-1]]
        ax.set_xticks(show, [f"{b:,}" for b in show], fontsize=7)
        ax.set_ylim(0.0, 1.02)
        ticks = [0, 0.25, 0.5, 0.75, 1.0]
        ax.set_yticks(ticks, [f"{t:.0%}" for t in ticks])
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_title(tlabel, fontsize=9, color=INK, loc="left")
        clean(ax)
    axes[0].set_ylabel("Upper end of the rare\nlabel's share, none labelled")
    fig.supxlabel("Labels (log scale)", fontsize=9, color=SECONDARY)
    handles = [Line2D([], [], color=SECONDARY, linewidth=1.8, marker="o", markersize=3.4, label="uniform sample"),
               Line2D([], [], color=BLUE, linewidth=1.8, marker="o", markersize=3.4, label="query-aware design")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    save(fig, f"p21_price{SUFFIX}")


def main() -> int:
    style()
    FIG.mkdir(parents=True, exist_ok=True)
    res = json.loads(RESULTS.read_text())
    fig_rules(res)
    fig_budget(res)
    fig_price(res)
    print(f"figures written to {FIG} (p21_*{SUFFIX}.en.*)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
