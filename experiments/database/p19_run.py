"""Phase 19 run: every cell of experiments/database/protocol/p19.txt (cheap model x query x design x budget), 2,000 replications each.
Replays the collected answers and calls no model; free. One JSON summary per cell; finished cells are skipped, so an interrupted run resumes.

    python experiments/database/p19_run.py [--workers 14] [--reps 2000] [--only GLOB] [--list]
    P19_REHEARSAL=1 python experiments/database/p19_run.py      the same on simulated labels, into out/database/p19_rehearsal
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

import p19_data as D
import p16_data
import p16_methods as M
import p16_run as R16
import p17_methods as M17

REPS = 2000
DESIGNS = ("U", "C", "G", "QU", "QC")
PARTS = {"J": ("jev", ("R1", "R2", "R3")), "S1": ("kev-0.8b", ("R1", "R2", "R3"))}


def uniforms(population: int, replication: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """U1, U2 of replication r: the first two arrays of Generator(PCG64(SeedSequence([20261113, population, r])))."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([D.SEED, population, replication])))
    return rng.random(n), rng.random(n)


@dataclass(frozen=True)
class Cell:
    part: str
    query: str
    design: str
    budget: int

    @property
    def cheap(self) -> str:
        return PARTS[self.part][0]

    @property
    def name(self) -> str:
        return f"{self.part}/{self.cheap}/{self.query}/{self.design}.B{self.budget}"


def cells() -> list[Cell]:
    return [Cell(part, q, d, b) for part, (_, queries) in PARTS.items() for q in queries for d in DESIGNS for b in D.BUDGETS]


class _Shape:
    """What p16_run.Accumulator reads from a query."""

    def __init__(self, K: int, h: np.ndarray):
        self.K, self.h = K, h


def context(cheap: str, query: str) -> tuple[D.Query, M.Context]:
    rev = D.reviews()
    q = D.queries(rev)[query]
    y, p = rev.y[:, None], rev.p[cheap][:, None]
    bins = np.searchsorted(p16_data.EDGES, p, side="right").astype(np.int64)
    return q, M.Context(y, p, rev.fold, bins, q.cells, q.A, q.h, q.AG, q.hG)


def run_cell(cell: Cell, reps: int) -> dict:
    started = time.perf_counter()
    q, ctx = context(cell.cheap, cell.query)
    acc = R16.Accumulator(_Shape(q.K, q.h), {"human": q.truth(D.reviews().y)}, q5=False)
    pi_static = None if cell.design == "G" else M17.static_pi(ctx, cell.design, cell.budget)
    for r in range(reps):
        U1, U2 = uniforms(q.stream, r, ctx.N)
        theta, V, df, certain, xi = M17.draw(ctx, cell.design, cell.budget, U1, U2, pi_static)
        acc.add(theta, V, df, certain, int(xi.sum()), ctx.labelled(xi) >= 2)
    out = {"cell": asdict(cell), "name": cell.name, "outputs": q.outputs, "h": q.h.tolist(), "N": ctx.N, **acc.summary()}
    out["seconds"] = round(time.perf_counter() - started, 1)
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--only", default="*")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    todo = [c for c in cells() if fnmatch.fnmatch(c.name, args.only)]
    if args.list:
        print("\n".join(c.name for c in todo), f"\n{len(todo)} cells")
        return
    # the heaviest cells first: the two-stage design, then the larger budgets
    pending = sorted((c for c in todo if not path_of(c).exists()), key=lambda c: (c.design == "G", c.budget), reverse=True)
    stamp = lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())  # noqa: E731
    workers = args.workers
    if workers > 1:
        try:
            os.sysconf("SC_SEM_NSEMS_MAX")  # a sandbox may refuse the semaphores a process pool needs
        except (PermissionError, OSError, ValueError):
            workers = 1
    print(f"{stamp()} {'rehearsal (simulated labels)' if D.REHEARSAL else 'formal run'}: {len(todo)} cells, {len(todo) - len(pending)} "
          f"already done, {len(pending)} to run, {args.reps} replications, {workers} workers -> {D.RESULTS}", flush=True)
    started, done = time.perf_counter(), 0
    if workers <= 1:
        for c in pending:
            name, seconds = work(c, args.reps)
            done += 1
            print(f"{stamp()} {done}/{len(pending)} {name} {seconds}s", flush=True)
    else:
        with ProcessPoolExecutor(workers) as pool:
            for future in as_completed([pool.submit(work, c, args.reps) for c in pending]):
                name, seconds = future.result()
                done += 1
                print(f"{stamp()} {done}/{len(pending)} {name} {seconds}s", flush=True)
    print(f"{stamp()} all {len(todo)} cells done in {time.perf_counter() - started:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
