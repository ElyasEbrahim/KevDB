"""Post hoc, after phase 17 (recorded in experiments/database/protocol/p17.txt): phase 16's queries with the rule kevdb.allocation
follows since phase 17, which labels for certain the rows the water-filling caps. Runs phase 16's code, data and random numbers
with only the mixture replaced by kevdb.allocation.mixture, for the query-aware design QC at every budget of the primary queries,
and reads every other design from phase 16's frozen cells. Labels needed use phase 17's rule (beyond the largest budget the loss
falls with the finite population, so no design needs more labels than rows). Replays cached answers only; calls no model; free.

    python experiments/database/p17_posthoc.py [--workers 14]     out/database/p17/posthoc/report.txt and results.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import p16_methods as M
import p16_report as P16
import p16_run as R16
import p17_methods as M17
from kevdb import allocation
from paths import OUT

RESULTS = OUT / "p17" / "posthoc"
QUERIES = (("D1", "Q1"), ("D1", "Q2"), ("D1", "Q3a"), ("D1", "Q3b"), ("D1", "Q4a"), ("D1", "Q4b-1"), ("D1", "Q4b-2"),
           ("D1", "Q4b-2t"), ("D2", "Q6"))
FROZEN = ("U", "C", "G", "QC", "QP", "abae")


def certain_capped() -> None:
    """Phase 16's mixture replaced by the module's: the rows the water-filling caps keep pi = 1."""
    M.mixture = allocation.mixture


def cells() -> list:
    return [R16.Cell("primary", pop, "jev", q, "QC", b) for pop, q in QUERIES for b in R16.budgets_of(q, pop)[0]]


def path_of(cell) -> object:
    return RESULTS / "cells" / (cell.name + ".json")


def work(cell, reps: int) -> tuple[str, float]:
    result = R16.run_cell(cell, reps)
    target = path_of(cell)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(result))
    os.replace(tmp, target)
    return cell.name, result["seconds"]


def certain_rows(pop: str, query: str, budget: int) -> int:
    """Rows the module's rule labels for certain at this budget (inclusion probabilities use no label)."""
    p, qs = R16.population(pop, "jev")
    q = qs[query]
    ctx = M.Context(p.y, p.p, p.fold, p.bins, q.cells, q.A, q.h, q.AG, q.hG, q.relative)
    return int((M.static_pi(ctx, "QC", budget) >= 1).sum())


def report() -> None:
    frozen = P16.load()
    new = {}
    for path in (RESULTS / "cells").rglob("*.json"):
        r = json.loads(path.read_text())
        new[(r["cell"]["pop"], r["cell"]["query"], r["cell"]["budget"])] = r
    lines, results = [], {}
    say = lines.append
    say("Post hoc, after phase 17: phase 16's queries with kevdb.allocation's rule (capped rows labelled for certain); labels needed")
    say("with phase 17's rule. QC* = the query-aware design with that rule; every other design is phase 16's frozen cell.\n")
    for pop, query in QUERIES:
        cv = P16.curves(frozen, "primary", pop, "jev", query)
        grid, B = R16.budgets_of(query, pop)
        N = R16.SIZES[pop]
        star = {b: new[(pop, query, b)] for b in grid}
        loss = lambda r: r["by_truth"]["human"]["loss_mean"]  # noqa: E731

        def need(curve: dict, target: float) -> float:
            g = sorted(curve)
            return M17.labels_needed(g, [loss(curve[b]) for b in g], target, N) / B

        vs_star = {d: need(cv[d], loss(star[B])) for d in FROZEN if d in cv}
        vs_qp = {d: need(cv[d], loss(cv["QP"][B])) for d in FROZEN if d in cv}
        vs_qp["QC*"] = need(star, loss(cv["QP"][B]))
        new_cov, old_cov = star[B]["by_truth"]["human"], cv["QC"][B]["by_truth"]["human"]
        results[query] = {"budget": B, "rows": N, "certain_rows": certain_rows(pop, query, B), "vs_qc_star": vs_star,
                          "phase16_vs_qp_rule17": vs_qp, "loss": {"QC*": loss(star[B]), "QC": loss(cv["QC"][B])},
                          "coverage": {"QC*": [new_cov["coverage_mean"], new_cov["coverage_p10"]],
                                       "QC": [old_cov["coverage_mean"], old_cov["coverage_p10"]]},
                          "meets_line": P16.covered(star[B])}
        r = results[query]
        say(f"{query} at {B} labels ({r['certain_rows']} rows labelled for certain): QC* loss {r['loss']['QC*']:.3f} (QC {r['loss']['QC']:.3f}), "
            f"coverage {new_cov['coverage_mean']:.3f} / p10 {new_cov['coverage_p10']:.3f} (QC {old_cov['coverage_mean']:.3f} / "
            f"{old_cov['coverage_p10']:.3f}), line {'met' if r['meets_line'] else 'MISSED'}")
        say("  labels needed for QC*'s error, relative to QC*: " + ", ".join(f"{d} {v:.2f}x" for d, v in vs_star.items()))
        say("  phase 16's reading (relative to QP) with phase 17's rule: " + ", ".join(f"{d} {v:.2f}x" for d, v in vs_qp.items()))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "report.txt").write_text("\n".join(lines) + "\n")
    (RESULTS / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--reps", type=int, default=R16.REPS)
    args = ap.parse_args()
    certain_capped()
    pending = [c for c in cells() if not path_of(c).exists()]
    stamp = lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())  # noqa: E731
    print(f"{stamp()} post hoc: {len(cells())} cells, {len(pending)} to run, {args.reps} replications -> {RESULTS}", flush=True)
    if args.workers <= 1:
        for c in pending:
            name, seconds = work(c, args.reps)
            print(f"{stamp()} {name} {seconds}s", flush=True)
    else:
        with ProcessPoolExecutor(args.workers, initializer=certain_capped) as pool:
            for future in as_completed([pool.submit(work, c, args.reps) for c in pending]):
                name, seconds = future.result()
                print(f"{stamp()} {name} {seconds}s", flush=True)
    report()


if __name__ == "__main__":
    sys.exit(main())
