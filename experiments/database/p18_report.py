"""Phase 18 analysis, part B: the readings of experiments/database/protocol/p18.txt. Reads phase 18's cells and phase 17's part B cells
(SEQ, SEQ0 and the fixed designs); calls no model.

    python experiments/database/p18_report.py      out/database/p18/report.txt and results.json (p18_rehearsal with P18_REHEARSAL=1)
"""

from __future__ import annotations

import json
import os
import sys

if os.environ.get("P18_REHEARSAL") == "1":
    os.environ["P17_REHEARSAL"] = "1"

import numpy as np

import p16_report as P16
import p17_methods as M17
import p17_report as P17
import p17_run as R17
import p18_run as R

SEED = 20261113
HELPS, PAYS = 1.10, 1.5
lines: list[str] = []


def say(text: str = "") -> None:
    lines.append(text)


def covered(c: dict) -> bool:
    return c["coverage_mean"] >= P16.LINE_MEAN and c["coverage_p10"] >= P16.LINE_P10


def paired_ratio(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> list[float]:
    """95% bootstrap interval of mean(a) / mean(b) over the same replications."""
    idx = rng.integers(0, len(a), size=(2000, len(a)))
    r = a[idx].mean(axis=1) / b[idx].mean(axis=1)
    return [float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))]


def main() -> None:
    rng = np.random.default_rng(SEED)
    cells = {json.loads(p.read_text())["name"]: json.loads(p.read_text()) for p in (R.RESULTS / "cells").rglob("*.json")}
    old = P17.load()
    results: dict = {"rehearsal": R.REHEARSAL}
    say(f"Phase 18 part B {'REHEARSAL (simulated labels)' if R.REHEARSAL else 'formal run'}: {len(cells)} cells")
    for query, (key, rule) in R17.B_SEQ.items():
        bet0, bet, betx = (cells[f"{query}/{d}"] for d in ("BET0", "BET", "BETX"))
        seq, seq0 = old[f"Bseq/{query}/SEQ"], old[f"Bseq/{query}/SEQ0"]
        what = "verdict at 60%" if rule == "verdict" else "half-width <= .10"
        say(f"\n== {query} ({key}, {what}) ==")
        rows = (("SEQ (phase 17, EB, Jev)", seq), ("SEQ0 (phase 17, EB, labels)", seq0), ("BET0 (betting, labels)", bet0),
                ("BET (betting, Jev)", bet), ("BETX (both, alpha/2 each)", betx))
        for name, c in rows:
            extra = f", wrong movies {c['wrong_mean']:.3f}" if rule == "verdict" else f", loss {c['loss_mean']:.3f}"
            say(f"  {name:28s} labels {c['labels_mean']:8.0f}, coverage {c['coverage_mean']:.3f} / p10 {c['coverage_p10']:.3f}{extra}")
        a0, ax, ab = (np.asarray(c["labels_per_rep"], float) for c in (bet0, betx, bet))
        ratio = bet0["labels_mean"] / betx["labels_mean"]
        ok = covered(betx) and (rule != "verdict" or betx["wrong_mean"] <= bet0["wrong_mean"] + 0.05)
        verdict = "the model helps" if ok and ratio >= HELPS else ("the model hurts" if ratio <= 1 / HELPS else "no difference")
        ci = paired_ratio(a0, ax, rng)
        say(f"  primary: BET0 needs {ratio:.3f}x BETX's labels (paired 95% interval {ci[0]:.3f}-{ci[1]:.3f}): {verdict}")
        r_bet = bet0["labels_mean"] / bet["labels_mean"]
        r_eb = seq0["labels_mean"] / bet0["labels_mean"]
        say(f"  secondary: BET0 needs {r_bet:.3f}x BET's labels (paired {paired_ratio(a0, ab, rng)[0]:.3f}-{paired_ratio(a0, ab, rng)[1]:.3f}); "
            f"SEQ0 needs {r_eb:.3f}x BET0's labels (betting against empirical Bernstein, labels only)")
        # phase 17's reading redone with BETX
        source = "Q2" if key == "movie" else "Q2b"
        cv = P17.curves(old, "B", source)
        metric = (lambda c: c["q5"]["wrong_mean"] + 0.1) if rule == "verdict" else (lambda c: c["by_truth"]["human"]["loss_mean"])
        target = betx["wrong_mean"] + 0.1 if rule == "verdict" else betx["loss_mean"]
        primary_budget = 2000 if source == "Q2" else 4000
        rho, meets = {}, {}
        for d, by in cv.items():
            grid = sorted(by)
            rho[d] = M17.labels_needed(grid, [metric(by[b]) for b in grid], target, betx["N"]) / betx["labels_mean"]
            meets[d] = P16.covered(by[primary_budget])
        compare = [d for d in (("QP", "G", "D") if rule == "verdict" else cv) if meets.get(d)]
        if rule == "verdict":
            best = min(compare, key=lambda d: rho[d]) if compare else None
            redo = "pays off" if covered(betx) and best and rho[best] >= PAYS else "does not pay off"
        else:
            redo = "pays off" if covered(betx) and compare and min(rho[d] for d in compare) >= PAYS else "does not pay off"
        say(f"  phase 17's reading with BETX: {redo}; fixed designs need " + ", ".join(f"{d} {v:.2f}x" for d, v in rho.items()) + " BETX's labels")
        results[query] = {"labels": {name.split()[0]: c["labels_mean"] for name, c in rows},
                          "coverage": {name.split()[0]: [c["coverage_mean"], c["coverage_p10"]] for name, c in rows},
                          "wrong": {name.split()[0]: c.get("wrong_mean") for name, c in rows},
                          "primary": {"ratio": ratio, "interval": ci, "verdict": verdict, "betx_meets_line": ok},
                          "bet_vs_bet0": r_bet, "seq0_vs_bet0": r_eb, "redo": {"verdict": redo, "rho": rho}}
    R.RESULTS.mkdir(parents=True, exist_ok=True)
    (R.RESULTS / "report.txt").write_text("\n".join(lines) + "\n")
    (R.RESULTS / "results.json").write_text(json.dumps(results, indent=1, default=float) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
