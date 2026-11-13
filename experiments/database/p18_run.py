"""Phase 18 run, part B: the betting confidence sequences of experiments/database/protocol/p18.txt on phase 17's queries B1-B3 (movie
reviews, Jev's probabilities, human labels), 2,000 replications each, with phase 17's random orders (paired with its SEQ and SEQ0).
Replays cached answers only and calls no model; free. One JSON summary per cell; finished cells are skipped.

    python experiments/database/p18_run.py [--workers 9] [--reps 2000] [--list]
    P18_REHEARSAL=1 python experiments/database/p18_run.py      the same on simulated labels, into out/database/p18_rehearsal
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass

if os.environ.get("P18_REHEARSAL") == "1":
    os.environ["P17_REHEARSAL"] = "1"  # before p17_data is imported: phase 16's movie labels are then simulated too

import numpy as np

import p17_data as D17
import p17_methods as M17
import p17_run as R17
import p18_methods as M
from paths import OUT

REHEARSAL = os.environ.get("P18_REHEARSAL") == "1"
RESULTS = OUT / ("p18_rehearsal" if REHEARSAL else "p18")
REPS = 2000
CHUNK = 250
KINDS = {"BET0": ("y",), "BET": ("r",), "BETX": ("y", "r")}


@dataclass(frozen=True)
class Cell:
    query: str  # B1, B2, B3
    design: str  # BET0, BET, BETX

    @property
    def name(self) -> str:
        return f"{self.query}/{self.design}"


def cells() -> list[Cell]:
    return [Cell(q, d) for q in R17.B_SEQ for d in KINDS]


def run_cell(cell: Cell, reps: int) -> dict:
    """As p17_run.run_b_seq, with the betting confidence sequences."""
    started = time.perf_counter()
    pop, movie, pub = D17.movies()
    key, rule = R17.B_SEQ[cell.query]
    codes = movie if key == "movie" else pub
    y, p = pop.y[:, 0], pop.p[:, 0]
    groups = [np.flatnonzero(codes == k) for k in range(codes.max() + 1)]
    truth = np.array([y[g].mean() for g in groups])
    K = len(groups)
    labels, loss, wrong = np.zeros(reps), np.zeros(reps), np.zeros(reps)
    cover, half, early = np.zeros(K), np.zeros(K), np.zeros(K)
    for r0 in range(0, reps, CHUNK):
        R = min(CHUNK, reps - r0)
        U = np.stack([M17.uniforms(D17.INDEX["D1"], r, pop.N)[0] for r in range(r0, r0 + R)])
        sq = np.zeros(R)
        for k, g in enumerate(groups):
            order = np.argsort(U[:, g], axis=1)
            used, lo, hi, verdict = M.betting(y[g], p[g], order, rule, kinds=KINDS[cell.design])
            labels[r0:r0 + R] += used
            cover[k] += ((lo <= truth[k] + 1e-12) & (truth[k] <= hi + 1e-12)).sum()
            half[k] += ((hi - lo) / 2).sum()
            early[k] += (used < len(g)).sum()
            sq += (((lo + hi) / 2 - truth[k]) / 0.10) ** 2
            if rule == "verdict":
                wrong[r0:r0 + R] += ((truth[k] >= 0.65) & ~verdict) | ((truth[k] < 0.55) & verdict)
        loss[r0:r0 + R] = sq / K
    cov = cover / reps
    out = {"cell": asdict(cell), "name": cell.name, "outputs": K, "N": pop.N, "reps": reps,
           "labels_mean": float(labels.mean()), "labels_se": float(labels.std(ddof=1) / np.sqrt(reps)),
           "coverage": cov.tolist(), "coverage_mean": float(cov.mean()), "coverage_p10": float(np.quantile(cov, 0.10)),
           "halfwidth": (half / reps).tolist(), "stopped_early": (early / reps).tolist(), "sizes": [len(g) for g in groups],
           "loss_mean": float(loss.mean()), "loss_se": float(loss.std(ddof=1) / np.sqrt(reps)),
           "labels_per_rep": labels.tolist()}
    if rule == "verdict":
        out["wrong_mean"] = float(wrong.mean())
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    todo = cells()
    if args.list:
        print("\n".join(c.name for c in todo), f"\n{len(todo)} cells")
        return
    pending = [c for c in todo if not path_of(c).exists()]
    stamp = lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())  # noqa: E731
    print(f"{stamp()} {'rehearsal (simulated labels)' if REHEARSAL else 'formal run'}: {len(todo)} cells, {len(pending)} to run, "
          f"{args.reps} replications, {args.workers} workers -> {RESULTS}", flush=True)
    started = time.perf_counter()
    workers = args.workers
    if workers > 1:
        try:
            os.sysconf("SC_SEM_NSEMS_MAX")  # a sandbox may refuse the semaphores a process pool needs
        except (PermissionError, OSError, ValueError):
            workers = 1
    if workers <= 1:
        for c in pending:
            name, seconds = work(c, args.reps)
            print(f"{stamp()} {name} {seconds}s", flush=True)
    else:
        with ProcessPoolExecutor(workers) as pool:
            for future in as_completed([pool.submit(work, c, args.reps) for c in pending]):
                name, seconds = future.result()
                print(f"{stamp()} {name} {seconds}s", flush=True)
    print(f"{stamp()} all {len(todo)} cells done in {time.perf_counter() - started:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
