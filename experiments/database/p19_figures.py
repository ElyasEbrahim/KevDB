"""Phase 19 figures for the README (PNG) and the report (PDF). Reads out/database/p19 and the reviews' vote counts only; calls no model.

    python experiments/database/p19_figures.py      experiments/database/report/figures/p19_*.en.{png,pdf}
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import p19_data as D
from p16_figures import BLUE, FIG, GRAY, GRID, INK, MUTED, ORANGE, SECONDARY, clean, save, style
from p17_figures import AQUA

DESIGNS = (("U", "uniform sample", GRAY), ("C", "model confidence", ORANGE), ("G", "group key only", BLUE), ("QU", "vote count only", AQUA))
ROWS = (("J", "R1", "Jev · vote-weighted share per category", 6.0), ("J", "R2", "Jev · the same per review year", 5.0),
        ("J", "R3", "Jev · share of reviews, no votes (control)", 4.0), ("S1", "R1", "Kev-0.8B · vote-weighted share per category", 2.6),
        ("S1", "R2", "Kev-0.8B · per review year", 1.6))
STRATA = ("1", "2–4", "5–19", "20–99", "100+")
CATS = ("Digital Music", "Gift Cards", "Magazines", "Subscription Boxes")


def fig_reuse(res: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.axvline(1.0, color=SECONDARY, linewidth=1.0, zorder=1)
    ax.axvline(1.5, color=MUTED, linewidth=0.8, zorder=1)
    top = 1.0
    for part, query, _, yi in ROWS:
        r = res["readings"][part][query]
        values = [r["rho"][d] for d, *_ in DESIGNS]
        top = max(top, max(values))
        ax.plot([min(values + [1.0]), max(values)], [yi, yi], color=GRID, linewidth=1.0, zorder=1)
        for (d, _, colour), v in zip(DESIGNS, values):
            ok = r["coverage_ok"][d]
            ax.scatter(v, yi, s=38, color=colour if ok else "white", edgecolor="white" if ok else colour, linewidth=0.8 if ok else 1.5, zorder=3)
        if max(values) < 1.5:
            ax.text(1.62, yi, f"no design gains: {min(values):.2f}–{max(values):.2f}×", va="center", fontsize=7.5, color=SECONDARY)
            continue
        best = min(values[:3])
        ax.text(best, yi + 0.32, f"{best:.1f}×", fontsize=7.5, color=INK, ha="center")
        ax.text(values[3], yi + 0.32, f"{values[3]:.2f}×", fontsize=7.5, color=INK, ha="center")
    ax.set_xscale("log")
    ticks = [t for t in (1, 1.5, 2, 3, 5, 10, 15, 20, 30) if t <= top * 1.3]
    ax.set_xticks(ticks, [f"{t:g}×" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(0.75, max(3, top * 1.4))
    ax.set_yticks([yi for *_, yi in ROWS], [label for _, _, label, _ in ROWS])
    ax.set_ylim(0.6, 6.6)
    ax.text(0.97, 0.8, "query-aware design", ha="right", va="center", color=SECONDARY, fontsize=7.5)
    ax.text(1.55, 0.8, "pass mark", ha="left", va="center", color=MUTED, fontsize=7.5)
    ax.set_xlabel("Labels needed for the same error, relative to the query-aware design (log scale)")
    handles = [Line2D([], [], linestyle="", marker="o", markersize=6.5, markerfacecolor=c, markeredgecolor="white", label=label) for _, label, c in DESIGNS]
    handles.append(Line2D([], [], linestyle="", marker="o", markersize=6.5, markerfacecolor="white", markeredgecolor=MUTED, markeredgewidth=1.5,
                          label="misses the coverage line"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.38, -0.17), ncol=5, frameon=False, fontsize=7.5, handletextpad=0.1, columnspacing=1.0)
    j1, j2 = res["readings"]["J"]["R1"], res["readings"]["J"]["R2"]
    lo = min(min(r["rho"][d] for d in ("U", "C", "G")) for r in (j1, j2))
    hi = max(max(r["rho"][d] for d in ("U", "C", "G")) for r in (j1, j2))
    q = [res["readings"][part][query]["rho"]["QU"] for part in ("J", "S1") for query in ("R1", "R2")]
    ax.set_title(f"On reviews weighted by helpful votes, designs that ignore the votes miss the coverage line\n"
                 f"and would need {lo:.1f}–{hi:.1f}× the labels; the vote count alone gets within {min(q):.1f}–{max(q):.1f}×",
                 loc="left", fontsize=10, color=INK)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    clean(ax, keep=("bottom",))
    save(fig, "p19_reuse")


def fig_errors(res: dict) -> None:
    rev = D.reviews()
    n = np.bincount(D.strata(rev.votes), minlength=len(STRATA))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"wspace": 0.95, "width_ratios": [1, 1.05]})
    x = np.arange(len(STRATA))
    for cheap, label, colour in (("jev", "Jev", BLUE), ("kev-0.8b", "Kev-0.8B", ORANGE)):
        v = 100 * np.array(res["errors_and_reuse"][cheap]["by_stratum"])
        a.plot(x, v, color=colour, linewidth=1.8, marker="o", markersize=6, markeredgecolor="white", markeredgewidth=1.0, label=label, zorder=3)
        a.text(x[-1] + 0.12, v[-1], f"{v[-1]:.0f}%", ha="left", va="center", fontsize=7.5, color=INK)
        if cheap == "jev":
            a.text(x[0], v[0] + 0.5, f"{v[0]:.0f}%", ha="center", va="bottom", fontsize=7.5, color=INK)
    a.set_xticks(x, [f"{s}\n{c:,}" for s, c in zip(STRATA, n)])
    a.set_xlim(-0.6, len(STRATA) - 0.4)
    top = max(100 * max(res["errors_and_reuse"][c]["by_stratum"]) for c in D.CHEAP)
    a.set_ylim(0, max(10, np.ceil(top / 10) * 10))
    a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    a.set_xlabel("Helpful votes (and reviews)")
    a.set_ylabel("Reviews the model gets wrong")
    jp, kp = (res["errors_and_reuse"][c]["p"] for c in D.CHEAP)
    a.set_title(f"Errors do not change with helpful votes\n(permutation p = {jp:.2f} Jev, {kp:.2f} Kev-0.8B)", loc="left", fontsize=9.5, color=INK)
    a.legend(loc="lower right", frameon=False, fontsize=7.5)
    a.yaxis.grid(True, color=GRID, linewidth=0.6)
    a.set_axisbelow(True)
    clean(a)
    prop = res["propagation"]["jev"]["R1"]["yes/no"]
    err, truth = 100 * np.array(prop["error"]), 100 * np.array(prop["truth"])
    y = np.arange(len(CATS))[::-1]
    for yi, label, e, t in zip(y, CATS, err, truth):
        b.barh(yi, e, height=0.34, color=BLUE if abs(e) >= 1 else GRAY, linewidth=0)
        b.text(max(e, 0) + 0.3, yi, f"{e:+.1f}".replace("-", "−") + f" ({t + e:.0f}% for {t:.0f}%)", va="center", ha="left", fontsize=7.5, color=INK)
    b.axvline(0, color=GRAY, linewidth=0.8)
    b.set_yticks(y, CATS)
    b.set_xlim(min(err.min(), 0) - 1.5, max(err.max(), 0) + 8.5)
    b.set_xlabel("Error of the vote-weighted share of 4–5 star reviews, points")
    b.set_title("Counted alone, Jev's answers understate\nthe share of 4–5 star reviews", loc="left", fontsize=9.5, color=INK)
    clean(b, keep=("bottom",))
    save(fig, "p19_errors")


def main() -> None:
    style()
    res = json.loads((D.RESULTS / "results.json").read_text())
    FIG.mkdir(parents=True, exist_ok=True)
    fig_reuse(res)
    fig_errors(res)
    print("\n".join(str(p) for p in sorted(FIG.glob("p19_*.en.png"))))


if __name__ == "__main__":
    sys.exit(main())
