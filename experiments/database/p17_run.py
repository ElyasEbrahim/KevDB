"""Phase 17 run: every cell of experiments/database/protocol/p17.txt, 2,000 replications each. Replays the collected answers and calls no
model; free. One JSON summary per cell; finished cells are skipped, so an interrupted run resumes.

    python experiments/database/p17_run.py [--workers 14] [--reps 2000] [--parts A,S1,S2,B,Bseq] [--only GLOB] [--list]
    P17_REHEARSAL=1 python experiments/database/p17_run.py      the same on simulated labels, into out/database/p17_rehearsal

Parts: A (Jev, merged citations: A1-A3), S1 (Kev-0.8B), S2 (Jev, arXiv record only), B (phase 16's fixed designs on Q2 and Q2b with
phase 16's code and random numbers, extended budgets), Bseq (the sequential designs SEQ and SEQ0 on B1-B3).
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass

import numpy as np

import p17_data as D  # first: in a rehearsal it switches phase 16's data to simulated labels before p16 is imported
import p16_data
import p16_methods as M
import p16_run as R16
import p17_methods as M17

REPS = 2000
DESIGNS = ("U", "C", "G", "QU", "QC")
PARTS = {"A": ("jev", "merged", ("A1", "A2", "A3")), "S1": ("kev-0.8b", "merged", ("A1", "A2", "A3")), "S2": ("jev", "arxiv", ("A1", "A2"))}
B_FIXED = {"Q2": (("U", "C", "QP", "G", "D"), (500, 1000, 2000, 4000, 8000, 12000)), "Q2b": (("U", "C", "QP", "G"), (2000, 4000, 8000, 12000))}
B_SEQ = {"B1": ("movie", "width"), "B2": ("movie", "verdict"), "B3": ("publication", "width")}
CHUNK = 250  # replications per block in the sequential cells


@dataclass(frozen=True)
class Cell:
    part: str
    query: str
    design: str
    budget: int = 0
    cheap: str = "jev"
    table: str = "merged"

    @property
    def name(self) -> str:
        if self.part == "B":
            return f"B/{self.query}/{self.design}.B{self.budget}"
        if self.part == "Bseq":
            return f"Bseq/{self.query}/{self.design}"
        return f"{self.part}/{self.cheap}.{self.table}/{self.query}/{self.design}.B{self.budget}"


def cells() -> list[Cell]:
    out = []
    for part, (cheap, table, queries) in PARTS.items():
        out += [Cell(part, q, d, b, cheap, table) for q in queries for d in DESIGNS for b in D.BUDGETS]
    for q, (designs, budgets) in B_FIXED.items():
        out += [Cell("B", q, d, b) for d in designs for b in budgets]
    out += [Cell("Bseq", q, d) for q in B_SEQ for d in ("SEQ", "SEQ0")]
    return out


class _Shape:
    """What p16_run.Accumulator reads from a query."""

    def __init__(self, K: int, h: np.ndarray):
        self.K, self.h = K, h


def context(cheap: str, table: str, query: str) -> tuple[D.Query, M.Context]:
    pap = D.papers()
    q = D.queries(pap, table)[query]
    y, p = q.tiled(pap.y), q.tiled(pap.p[cheap])
    bins = np.searchsorted(p16_data.EDGES, p, side="right").astype(np.int64)
    return q, M.Context(y, p, pap.fold[q.rows], bins, q.cells, q.A, q.h, q.AG, q.hG)


def run_a(cell: Cell, reps: int) -> dict:
    q, ctx = context(cell.cheap, cell.table, cell.query)
    acc = R16.Accumulator(_Shape(q.K, q.h), {"human": q.truth(D.papers().y)}, q5=False)
    pi_static = None if cell.design == "G" else M17.static_pi(ctx, cell.design, cell.budget)
    for r in range(reps):
        U1, U2 = M17.uniforms(q.stream, r, ctx.N)
        theta, V, df, certain, xi = M17.draw(ctx, cell.design, cell.budget, U1, U2, pi_static)
        acc.add(theta, V, df, certain, int(xi.sum()), ctx.labelled(xi) >= 2)
    return {"outputs": q.outputs, "h": q.h.tolist(), "N": ctx.N, **acc.summary()}


def run_b_seq(cell: Cell, reps: int) -> dict:
    pop, movie, pub = D.movies()
    key, rule = B_SEQ[cell.query]
    codes = movie if key == "movie" else pub
    y, p = pop.y[:, 0], pop.p[:, 0]
    groups = [np.flatnonzero(codes == k) for k in range(codes.max() + 1)]
    truth = np.array([y[g].mean() for g in groups])
    K = len(groups)
    labels, loss, wrong = np.zeros(reps), np.zeros(reps), np.zeros(reps)
    cover, half, early = np.zeros(K), np.zeros(K), np.zeros(K)
    for r0 in range(0, reps, CHUNK):
        R = min(CHUNK, reps - r0)
        U = np.stack([M17.uniforms(D.INDEX["D1"], r, pop.N)[0] for r in range(r0, r0 + R)])
        sq = np.zeros(R)
        for k, g in enumerate(groups):
            order = np.argsort(U[:, g], axis=1)
            used, lo, hi, verdict = M17.sequential(y[g], None if cell.design == "SEQ0" else p[g], order, rule)
            labels[r0:r0 + R] += used
            cover[k] += ((lo <= truth[k] + 1e-12) & (truth[k] <= hi + 1e-12)).sum()
            half[k] += ((hi - lo) / 2).sum()
            early[k] += (used < len(g)).sum()
            sq += (((lo + hi) / 2 - truth[k]) / 0.10) ** 2
            if rule == "verdict":
                wrong[r0:r0 + R] += ((truth[k] >= 0.65) & ~verdict) | ((truth[k] < 0.55) & verdict)
        loss[r0:r0 + R] = sq / K
    cov = cover / reps
    out = {"outputs": K, "N": pop.N, "reps": reps, "labels_mean": float(labels.mean()), "labels_se": float(labels.std(ddof=1) / np.sqrt(reps)),
           "coverage": cov.tolist(), "coverage_mean": float(cov.mean()), "coverage_p10": float(np.quantile(cov, 0.10)),
           "halfwidth": (half / reps).tolist(), "stopped_early": (early / reps).tolist(), "sizes": [len(g) for g in groups],
           "truth": truth.tolist(), "loss_mean": float(loss.mean()), "loss_se": float(loss.std(ddof=1) / np.sqrt(reps))}
    if rule == "verdict":
        out["wrong_mean"] = float(wrong.mean())
    return out


def run_cell(cell: Cell, reps: int) -> dict:
    started = time.perf_counter()
    if cell.part == "B":
        out = R16.run_cell(R16.Cell("primary", "D1", "jev", cell.query, cell.design, cell.budget), reps)
        out["p16_cell"] = out.pop("cell")
    elif cell.part == "Bseq":
        out = run_b_seq(cell, reps)
    else:
        out = run_a(cell, reps)
    out.update({"cell": asdict(cell), "name": cell.name, "seconds": round(time.perf_counter() - started, 1)})
    return out


def path_of(cell: Cell):
    return D.RESULTS / "cells" / (cell.name + ".json")


def work(cell: Cell, reps: int) -> tuple[str, float]:
    result = run_cell(cell, reps)
    target = path_of(cell)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(result))
    os.replace(tmp, target)
    return cell.name, result["seconds"]


def cost(cell: Cell) -> float:
    """Rough relative cost, to start the heaviest cells first."""
    if cell.part == "Bseq":
        return 1e9
    if cell.part == "B":
        return 15388 * (3 if cell.design in ("QP", "G", "D") else 1)
    return (25 if cell.query == "A2" else 5) * 2e4 * (3 if cell.design == "G" else 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--parts", default="A,S1,S2,B,Bseq")
    ap.add_argument("--only", default="*")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    parts = set(args.parts.split(","))
    todo = [c for c in cells() if c.part in parts and fnmatch.fnmatch(c.name, args.only)]
    if args.list:
        for c in todo:
            print(c.name)
        print(len(todo), "cells")
        return
    pending = sorted((c for c in todo if not path_of(c).exists()), key=cost, reverse=True)
    stamp = lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())  # noqa: E731
    print(f"{stamp()} {'rehearsal (simulated labels)' if D.REHEARSAL else 'formal run'}: {len(todo)} cells, {len(todo) - len(pending)} "
          f"already done, {len(pending)} to run, {args.reps} replications, {args.workers} workers -> {D.RESULTS}", flush=True)
    started, done = time.perf_counter(), 0
    if args.workers <= 1:
        for c in pending:
            name, seconds = work(c, args.reps)
            done += 1
            print(f"{stamp()} {done}/{len(pending)} {name} {seconds}s", flush=True)
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            futures = {pool.submit(work, c, args.reps): c for c in pending}
            for future in as_completed(futures):
                name, seconds = future.result()
                done += 1
                print(f"{stamp()} {done}/{len(pending)} {name} {seconds}s", flush=True)
    print(f"{stamp()} all {len(todo)} cells done in {time.perf_counter() - started:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
