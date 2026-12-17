"""Phase 24 run: part B's cells of experiments/database/protocol/p24.txt (the two vote joins with the k most-voted reviews of each category
left out). Replays the collected answers and calls no model; free. One JSON summary per cell; finished cells are skipped, so an interrupted
run resumes.

    python experiments/database/p24_run.py [--workers 14] [--reps 2000] [--ks k1,k10,k1pct] [--only GLOB] [--list]
    P24_REHEARSAL=1 python experiments/database/p24_run.py      the same on simulated labels (phases 16-22's), into out/database/p24_rehearsal

Cells: phase 19 (Jev, Kev-0.8B x R1, R2, R3) and phase 20 part A (five models x A1, A2, A3), designs U, C, G, QU, QC (the frozen ones) and
PPS (phase 22's), each phase's budget grid, at k1, k10 and k1pct. With --ks k0 (nothing removed) the same code reproduces the frozen cells.
"""

from __future__ import annotations

import os

REHEARSAL = os.environ.get("P24_REHEARSAL") == "1"
if REHEARSAL:  # before any earlier phase's module is imported: they read these when imported
    for _flag in ("P16_REHEARSAL", "P17_REHEARSAL", "P19_REHEARSAL", "P20_REHEARSAL", "P22_REHEARSAL"):
        os.environ[_flag] = "1"

import argparse  # noqa: E402
import fnmatch  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from dataclasses import asdict, dataclass  # noqa: E402
from functools import lru_cache  # noqa: E402

import numpy as np  # noqa: E402

import p16_data  # noqa: E402
import p16_methods as M  # noqa: E402
import p16_run as R16  # noqa: E402
import p17_methods as M17  # noqa: E402
import p19_data as D19  # noqa: E402
import p19_run as R19  # noqa: E402
import p20_run as R20  # noqa: E402
import p22_methods as M22  # noqa: E402
import p24_methods as M24  # noqa: E402
from paths import OUT  # noqa: E402

RESULTS = OUT / ("p24_rehearsal" if REHEARSAL else "p24")
REPS = 2000
DESIGNS = ("U", "C", "G", "QU", "QC", "PPS")
SOURCES = {"p19": (D19.CHEAP, ("R1", "R2", "R3"), D19.BUDGETS, D19.PRIMARY),
           "p20A": (R20.CHEAP_A, ("A1", "A2", "A3"), R20.BUDGETS_A, R20.PRIMARY_A)}
PART19 = {"jev": "J", "kev-0.8b": "S1"}  # phase 19's parts, by model


@dataclass(frozen=True)
class Cell:
    source: str  # p19 or p20A
    k: str  # k0, k1, k10, k1pct
    cheap: str
    query: str
    design: str
    budget: int

    @property
    def name(self) -> str:
        model = self.cheap if self.source == "p19" else R20.D.SHORT[self.cheap]
        return f"{self.source}/{self.k}/{model}/{self.query}/{self.design}.B{self.budget}"


def cells(ks=M24.KS) -> list[Cell]:
    return [Cell(s, k, cheap, q, d, b) for k in ks for s, (models, queries, grid, _) in SOURCES.items() for cheap in models
            for q in queries for d in DESIGNS for b in grid]


# ---------------------------------------------------------------- the reduced data

@lru_cache(maxsize=4)
def p19_data(k: str):
    """Phase 19's reviews without the k most-voted of each category: (reviews, removed mask over the full data)."""
    rev = D19.reviews()
    gone = M24.removed(rev.votes, rev.category, k)
    keep = ~gone
    sub = D19.Reviews(rev.keys[keep], rev.y[keep], {s: v[keep] for s, v in rev.p.items()}, rev.votes[keep], rev.category[keep],
                      rev.year_group[keep])
    sub.years = rev.years[keep]
    if np.bincount(sub.year_group, minlength=rev.year_group.max() + 1).min() == 0 or len(np.unique(sub.category)) != len(D19.CATEGORIES):
        raise SystemExit(f"{k}: a group of phase 19 empties")
    return sub, gone


@lru_cache(maxsize=4)
def p20_data(k: str):
    """Phase 20 part A's reviews without the k most-voted (one category): (population, removed mask over the full data)."""
    pop = R20.population_a()
    gone = M24.removed(pop.votes, np.zeros(pop.N, np.int64), k)
    keep = ~gone
    sub = R20.PopulationA(pop.item_id[keep], pop.y[keep], {m: v[keep] for m, v in pop.p.items()}, pop.votes[keep], pop.years[keep],
                          pop.group[keep], pop.names, pop.fold[keep])
    if np.bincount(sub.group, minlength=len(pop.names)).min() == 0:
        raise SystemExit(f"{k}: a year group of phase 20 part A empties")
    return sub, gone


def context(source: str, k: str, cheap: str, query: str):
    """(ctx, query, the human truth, uniforms(r) -> (U1, U2), rows removed), as p19_run.context and p20_run.run_a build them."""
    if source == "p19":
        sub, gone = p19_data(k)
        q = D19.queries(sub)[query]
        y, p = sub.y[:, None], sub.p[cheap][:, None]
        fold = sub.fold
        uniforms = lambda r, n: R19.uniforms(q.stream, r, n)  # noqa: E731
    else:
        sub, gone = p20_data(k)
        q = R20.queries_a(sub)[query]
        y, p = sub.y[:, None], sub.p[cheap][:, None]
        fold = sub.fold
        uniforms = lambda r, n: R20.uniforms(R20.INDEX["A"], r, n)  # noqa: E731
    bins = np.searchsorted(p16_data.EDGES, p, side="right").astype(np.int64)
    ctx = M.Context(y, p, fold, bins, q.cells, q.A, q.h, q.AG, q.hG)
    return ctx, q, q.truth(sub.y), (lambda r: uniforms(r, ctx.N)), int(gone.sum())


# ---------------------------------------------------------------- one cell

def run_cell(cell: Cell, reps: int) -> dict:
    started = time.perf_counter()
    ctx, q, truth, uniforms, gone = context(cell.source, cell.k, cell.cheap, cell.query)
    acc = R16.Accumulator(R19._Shape(q.K, q.h), {"human": truth}, q5=False)
    extra = {}
    if cell.design == "PPS":
        pi = M22.pps_pi(ctx, cell.budget)
        for r in range(reps):
            U1, _ = uniforms(r)
            theta, V, df, certain, xi = M22.pps_draw(ctx, pi, U1)
            acc.add(theta, V, df, certain, int(xi.sum()), ctx.labelled(xi) >= 2)
        extra = {"certain_rows": int((pi >= 1).sum()), "zero_rows": int((pi <= 0).sum())}
    else:
        pi_static = None if cell.design == "G" else M17.static_pi(ctx, cell.design, cell.budget)
        for r in range(reps):
            U1, U2 = uniforms(r)
            theta, V, df, certain, xi = M17.draw(ctx, cell.design, cell.budget, U1, U2, pi_static)
            acc.add(theta, V, df, certain, int(xi.sum()), ctx.labelled(xi) >= 2)
        if pi_static is not None:
            extra = {"certain_rows": int((pi_static >= 1).sum())}
    out = {"cell": asdict(cell), "name": cell.name, "outputs": list(q.outputs), "h": np.asarray(q.h).tolist(), "N": ctx.N, "removed": gone,
           **extra, **acc.summary()}
    out["seconds"] = round(time.perf_counter() - started, 1)
    return out


def path_of(cell: Cell):
    return RESULTS / "cells" / (cell.name + ".json")


def work(cell: Cell, reps: int) -> tuple[str, float]:
    result = run_cell(cell, reps)
    target = path_of(cell)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(result))
    os.replace(tmp, target)
    return cell.name, result["seconds"]


def cost(cell: Cell) -> float:
    """Rough relative cost, to start the heaviest cells first: phase 19's two-stage design, then the larger budgets."""
    return (20 if cell.source == "p19" else 2) * (5 if cell.design == "G" else 1) * (1 + cell.budget / 4000)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--ks", default=",".join(M24.KS))
    ap.add_argument("--only", default="*")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    todo = [c for c in cells(tuple(args.ks.split(","))) if fnmatch.fnmatch(c.name, args.only)]
    if args.list:
        print("\n".join(c.name for c in todo), f"\n{len(todo)} cells")
        return
    pending = sorted((c for c in todo if not path_of(c).exists()), key=cost, reverse=True)
    stamp = lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())  # noqa: E731
    workers = args.workers
    if workers > 1:
        try:
            os.sysconf("SC_SEM_NSEMS_MAX")  # a sandbox may refuse the semaphores a process pool needs
        except (PermissionError, OSError, ValueError):
            workers = 1
    print(f"{stamp()} {'rehearsal (simulated labels)' if REHEARSAL else 'formal run'}: {len(todo)} cells, {len(todo) - len(pending)} "
          f"already done, {len(pending)} to run, {args.reps} replications, {workers} workers -> {RESULTS}", flush=True)
    started, done = time.perf_counter(), 0
    if workers > 1:
        try:
            with ProcessPoolExecutor(workers) as pool:
                for future in as_completed([pool.submit(work, c, args.reps) for c in pending]):
                    name, seconds = future.result()
                    done += 1
                    print(f"{stamp()} {done}/{len(pending)} {name} {seconds}s", flush=True)
        except PermissionError as e:  # a sandbox that refuses the pool's semaphores: the rest in one process
            print(f"{stamp()} process pool refused ({e}); running in one process", flush=True)
            workers = 1
            pending = [c for c in pending if not path_of(c).exists()]
    if workers <= 1:
        for c in pending:
            name, seconds = work(c, args.reps)
            done += 1
            print(f"{stamp()} {done}/{len(pending)} {name} {seconds}s", flush=True)
    print(f"{stamp()} all {len(todo)} cells done in {time.perf_counter() - started:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
