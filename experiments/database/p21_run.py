"""Phase 21 run: phase 20's B1, B2 and part A cells replayed with every interval rule of experiments/database/protocol/p21.txt. Calls no
model; free. One JSON summary per cell; finished cells are skipped, so an interrupted run resumes.

    python experiments/database/p21_run.py [--workers 14] [--only GLOB] [--list] [--reps N]
    P20_REHEARSAL=1 python experiments/database/p21_run.py --reps 200    the same on phase 20's simulated labels, into out/database/p21_rehearsal

Every cell redraws phase 20's draws (its random numbers, designs and estimate, unchanged), computes T exactly as phase 20 did and checks its
summary against phase 20's own cell (a cell that differs fails, and the run stops), then computes the other rules on the same draws.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict

import numpy as np

import p16_data
import p16_methods as M
import p16_run as R16
import p17_methods as M17
import p20_data as D
import p20_methods as M20
import p20_run as R20
import p21_methods as M21
from paths import OUT

RESULTS = OUT / ("p21_rehearsal" if D.REHEARSAL else "p21")
REPS = 2000
RULES_B = ("T", "D", "F", "W", "W4", "FW", "E", "Estar", "B")
RULES_A = ("T", "D", "F", "W", "W4", "FW")
EQUAL_PI = ("U", "S")
CHUNK = 100
TOL = 1e-12
HYPER = M21.HypergeomCache()  # one per process


def cells() -> list:
    return [c for c in R20.cells() if c.part in ("A", "B1", "B2")]


def path_of(cell):
    return RESULTS / "cells" / (cell.name + ".json")


def rules_of(cell) -> tuple:
    if cell.part == "A":
        return RULES_A
    return tuple(r for r in RULES_B if (r != "B" or cell.design == "U") and (r != "Estar" or cell.design in EQUAL_PI))


class RuleAcc:
    """Per rule and output: draws covering the truth, mean and standard deviation of the half-width, and the mean upper end of the rarer
    label's share over the draws without a labelled row of it."""

    def __init__(self, K: int):
        self.cover = np.zeros(K, np.int64)
        self.hw, self.hw2 = np.zeros(K), np.zeros(K)
        self.rare_up, self.rare_n = np.zeros(K), np.zeros(K, np.int64)
        self.n = 0

    def add(self, lo, hi, truth, rare_pos=None, rare_none=None):
        empty = lo > hi + 1e-12
        half = np.where(empty, 0.0, (hi - lo) / 2)
        self.cover += ~empty & (lo <= truth + 1e-12) & (truth <= hi + 1e-12)
        self.hw += half
        self.hw2 += half * half
        if rare_none is not None:
            use = rare_none & ~empty
            self.rare_up += np.where(use, np.where(rare_pos, hi, 1.0 - lo), 0.0)
            self.rare_n += use
        self.n += 1

    def summary(self) -> dict:
        n = max(self.n, 1)
        mean = self.hw / n
        sd = np.sqrt(np.maximum(self.hw2 / n - mean**2, 0.0))
        out = {"cover": self.cover.tolist(), "halfwidth": np.round(mean, 9).tolist(), "halfwidth_sd": np.round(sd, 9).tolist()}
        if self.rare_n.any():
            up = np.divide(self.rare_up, self.rare_n, out=np.zeros_like(self.rare_up), where=self.rare_n > 0)
            out["rare_upper"] = [round(float(u), 9) if k else None for u, k in zip(up, self.rare_n)]
            out["rare_draws"] = self.rare_n.tolist()
        return out


def check_against_phase20(cell, summary: dict, having_T: dict | None) -> None:
    """T's summary must be phase 20's: coverage and mean half-width per output, mean loss, mean labels, and the HAVING memberships."""
    ref = json.loads(R20.path_of(cell).read_text())
    a, b = summary["by_truth"]["human"], ref["by_truth"]["human"]
    bad = []
    if summary["reps"] != ref["reps"]:
        bad.append(f"reps {summary['reps']} != {ref['reps']}")
    if not np.allclose(a["coverage"], b["coverage"], rtol=0, atol=TOL):
        bad.append("coverage")
    if not np.allclose(summary["halfwidth"], ref["halfwidth"], rtol=TOL, atol=TOL):
        bad.append("halfwidth")
    if not np.isclose(a["loss_mean"], b["loss_mean"], rtol=TOL, atol=TOL):
        bad.append("loss")
    if not np.isclose(summary["labels_mean"], ref["labels_mean"], rtol=0, atol=TOL):
        bad.append("labels")
    if having_T is not None:
        for qid, h in having_T.items():
            r = ref["having"][qid]
            if not (np.isclose(h["decided_mean"], r["decided_mean"], rtol=0, atol=TOL) and np.isclose(h["wrong_mean"], r["wrong_mean"], rtol=0,
                                                                                                       atol=TOL)):
                bad.append(f"having {qid}")
    if bad:
        raise RuntimeError(f"{cell.name}: T differs from phase 20's cell ({', '.join(bad)})")


def b_chunk(keep: list, shape: M21.Shape, y: np.ndarray, p: np.ndarray) -> tuple:
    """B for a chunk of draws of a U cell: T where at least SWITCH rows of each label are labelled, phase 18's sequence elsewhere."""
    lo = np.stack([k["T"][0] for k in keep])
    hi = np.stack([k["T"][1] for k in keep])
    trig = np.stack([k["trig"] for k in keep])
    m = np.stack([k["m"] for k in keep])
    pos = np.stack([k["pos"] for k in keep])
    U1 = np.stack([k["U1"] for k in keep])
    for k in np.flatnonzero(trig.any(axis=0)):
        rr = np.flatnonzero(trig[:, k])
        rows = shape.rows(k)
        order = np.argsort(U1[np.ix_(rr, rows)], axis=1, kind="stable")
        ys, ps, mk = y[rows][order], p[rows][order], m[rr, k]
        seen = np.where(mk > 0, np.cumsum(ys, axis=1)[np.arange(len(rr)), np.maximum(mk, 1) - 1], 0.0)
        if not np.array_equal(seen, pos[rr, k]):
            raise RuntimeError("the labelled rows are not the first ones in increasing U1")
        clo, chi = M21.betting_counts(ys, ps, mk, float(p[rows].mean()))
        lo[rr, k], hi[rr, k] = clo / len(rows), chi / len(rows)
    return lo, hi


def run_b(cell, reps: int) -> dict:
    domain, t = R20.split(cell.tier)
    tt = D.tier(domain, t)
    q = R20.query_b(cell.tier, cell.query)
    y = tt.gold[q.atom]
    p = tt.p[(cell.cheap, q.atom)]
    truth = np.asarray(q.A.T @ y).ravel()
    if q.relative:
        h_loss = np.maximum(0.01, 0.25 * truth)
        h_design = np.maximum(0.01, 0.25 * np.asarray(q.A.T @ p).ravel())
    else:
        h_loss = h_design = np.full(q.K, 0.10)
    bins = np.searchsorted(p16_data.EDGES, p, side="right").astype(np.int64)
    ctx = M.Context(y[:, None], p[:, None], R20.tier_fold(cell.tier), bins[:, None], q.cells, q.A, h_design, q.A, np.full(q.K, q.hG))
    acc = R16.Accumulator(R20._Shape(q.K, h_loss), {"human": truth}, q5=q.q5)
    shape = M21.Shape(ctx)
    rules = rules_of(cell)
    racc = {r: RuleAcc(q.K) for r in rules}
    having = {r: R20.Having(q, truth) for r in rules} if q.having else None
    pi_static, strata = None, None
    if cell.design == "S":
        pi_static, strata = M20.s_pi(p, cell.budget), M20.s_strata(p)
    elif cell.design != "G":
        pi_static = M20.static_pi_light(ctx, cell.design, cell.budget)
    n = shape.n
    nk = n.astype(np.int64)
    M_pos = np.rint(truth * n)
    rare_pos = M_pos <= n - M_pos  # the rarer label: positives on a tie
    pi_sum = np.zeros(ctx.N)
    switched = np.zeros(q.K)
    for start in range(0, reps, CHUNK):
        keep = [] if "B" in rules else None
        for r in range(start, min(start + CHUNK, reps)):
            U1, U2 = R20.uniforms(R20.INDEX[cell.tier], r, ctx.N)
            d = M21.draw_b(ctx, cell.design, cell.budget, U1, U2, pi_static, strata)
            theta, V, df, certain, xi, pi = d["theta"], d["V"], d["df"], d["certain"], d["xi"], d["pi"]
            acc.add(theta, V, df, certain, int(xi.sum()), ctx.labelled(xi) >= 2)
            pi_sum += pi
            m, pos, neg = M21.counts(ctx, xi, y)
            rare_none = np.where(rare_pos, pos, neg) == 0
            T = M.interval(theta, V, df, certain)
            Vt = M21.anticipated_variance(shape, d["yhat"], pi)
            n_kish, p_lab = M21.kish(ctx, xi, pi), M21.labelled_share(ctx, xi, pi, y)
            iv = {"T": T, "D": M21.rule_D(T, M21.sure_bound(ctx, xi, y), m), "F": M21.rule_F(theta, V, df, certain, Vt),
                  "W": M21.rule_W(theta, V, df, certain, pos, neg, n_kish, p_lab),
                  "W4": M21.rule_W(theta, V, df, certain, pos, neg, n_kish, p_lab, "ac"),
                  "FW": M21.rule_W(theta, V, df, certain, pos, neg, n_kish, p_lab, V_size=np.maximum(V, Vt))}
            s = np.minimum(pos, neg).astype(np.int64)
            trig = s < M21.SWITCH
            chosen = pos <= neg  # the label with fewer labelled rows: positives on a tie
            switched += trig
            E_lo, E_hi = T[0].copy(), T[1].copy()
            outs = np.flatnonzero(trig)
            if outs.size:
                if cell.design in EQUAL_PI:
                    clo, chi = HYPER(nk[outs], m[outs].astype(np.int64), s[outs])
                elif cell.design == "G":
                    clo, chi = M21.exact_unequal(shape, outs, chosen, xi, y, d["pi2"], known=d["xi1"])
                else:
                    clo, chi = M21.exact_unequal(shape, outs, chosen, xi, y, pi)
                E_lo[outs], E_hi[outs] = M21.count_to_share(clo, chi, n[outs], chosen[outs])
            iv["E"] = (E_lo, E_hi)
            if "Estar" in rules:
                clo, chi = HYPER(nk, m.astype(np.int64), s)
                iv["Estar"] = M21.count_to_share(clo, chi, n, chosen)
            for name, (lo, hi) in iv.items():
                racc[name].add(lo, hi, truth, rare_pos, rare_none)
                if having:
                    having[name].add(lo, hi)
            if keep is not None:
                keep.append({"T": T, "trig": trig, "m": m.astype(np.int64), "pos": pos, "rare_none": rare_none, "U1": U1})
        if keep:
            lo, hi = b_chunk(keep, shape, y, p)
            for i, k in enumerate(keep):
                racc["B"].add(lo[i], hi[i], truth, rare_pos, k["rare_none"])
                if having:
                    having["B"].add(lo[i], hi[i])
    summary = acc.summary()
    check_against_phase20(cell, summary, having["T"].summary() if having else None)
    pibar = pi_sum / reps
    rare_row = np.where(rare_pos[shape.col], y[shape.row] == 1, y[shape.row] == 0)
    lam = np.bincount(shape.col, weights=np.where(rare_row, pibar[shape.row], 0.0), minlength=q.K)
    mu = np.bincount(shape.col, weights=pibar[shape.row], minlength=q.K)
    out = {"outputs": q.outputs, "N": ctx.N, "reps": reps, "sizes": nk.tolist(), "truth": truth.tolist(), "h": h_loss.tolist(),
           "rare_is_positive": rare_pos.tolist(), "rare_count": np.minimum(M_pos, n - M_pos).astype(np.int64).tolist(),
           "lambda": np.round(lam, 6).tolist(), "mu": np.round(mu, 6).tolist(), "switched": np.round(switched / reps, 6).tolist(),
           "T": summary, "rules": {r: racc[r].summary() for r in rules}}
    if having:
        out["having"] = {r: having[r].summary() for r in rules}
    return out


def run_a(cell, reps: int) -> dict:
    pop = R20.population_a()
    q = R20.queries_a(pop)[cell.query]
    y, p = pop.y, pop.p[cell.cheap]
    bins = np.searchsorted(p16_data.EDGES, p[:, None], side="right").astype(np.int64)
    ctx = M.Context(y[:, None], p[:, None], pop.fold, bins, q.cells, q.A, q.h, q.AG, q.hG)
    truth = q.truth(pop.y)
    acc = R16.Accumulator(R20._Shape(q.K, q.h), {"human": truth}, q5=False)
    shape = M21.Shape(ctx)
    racc = {r: RuleAcc(q.K) for r in RULES_A}
    pi_static = None if cell.design == "G" else M17.static_pi(ctx, cell.design, cell.budget)
    for r in range(reps):
        U1, U2 = R20.uniforms(R20.INDEX["A"], r, ctx.N)
        d = M21.draw_a(ctx, cell.design, cell.budget, U1, U2, pi_static)
        theta, V, df, certain, xi, pi = d["theta"], d["V"], d["df"], d["certain"], d["xi"], d["pi"]
        acc.add(theta, V, df, certain, int(xi.sum()), ctx.labelled(xi) >= 2)
        m, pos, neg = M21.counts(ctx, xi, y)
        T = M.interval(theta, V, df, certain)
        Vt = M21.anticipated_variance(shape, d["yhat"], pi)
        n_kish, p_lab = M21.kish(ctx, xi, pi), M21.labelled_share(ctx, xi, pi, y)
        iv = {"T": T, "D": M21.rule_D(T, M21.sure_bound(ctx, xi, y), m), "F": M21.rule_F(theta, V, df, certain, Vt),
              "W": M21.rule_W(theta, V, df, certain, pos, neg, n_kish, p_lab),
              "W4": M21.rule_W(theta, V, df, certain, pos, neg, n_kish, p_lab, "ac"),
              "FW": M21.rule_W(theta, V, df, certain, pos, neg, n_kish, p_lab, V_size=np.maximum(V, Vt))}
        for name, (lo, hi) in iv.items():
            racc[name].add(lo, hi, truth)
    summary = acc.summary()
    check_against_phase20(cell, summary, None)
    return {"outputs": q.outputs, "N": ctx.N, "reps": reps, "truth": truth.tolist(), "h": q.h.tolist(), "T": summary,
            "rules": {r: racc[r].summary() for r in RULES_A}}


def run_cell(cell, reps: int) -> dict:
    started = time.perf_counter()
    out = {"cell": asdict(cell), "name": cell.name, **(run_a(cell, reps) if cell.part == "A" else run_b(cell, reps))}
    out["seconds"] = round(time.perf_counter() - started, 1)
    return out


def work(cell, reps: int) -> tuple[str, float]:
    result = run_cell(cell, reps)
    target = path_of(cell)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(result))
    os.replace(tmp, target)
    return cell.name, result["seconds"]


def cost(cell) -> float:
    """Rough relative cost, to start the heaviest cells first."""
    if cell.part == "A":
        return 1.0
    domain, t = R20.split(cell.tier)
    n = D.tier(domain, t).N
    return n * (3 if cell.design in ("G", "S") else 1) * (3 if cell.design in ("C", "G", "QC") else 1) * (2 if cell.design == "U" else 1)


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
    pending = sorted((c for c in todo if not path_of(c).exists()), key=cost, reverse=True)
    stamp = lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())  # noqa: E731
    workers = args.workers
    if workers > 1:
        try:
            os.sysconf("SC_SEM_NSEMS_MAX")  # a sandbox may refuse the semaphores a process pool needs
        except (PermissionError, OSError, ValueError):
            workers = 1
    print(f"{stamp()} {'rehearsal (simulated labels)' if D.REHEARSAL else 'formal run'}: {len(todo)} cells, {len(todo) - len(pending)} "
          f"already done, {len(pending)} to run, {args.reps} draws each, {workers} workers -> {RESULTS}", flush=True)
    started, done = time.perf_counter(), 0
    if workers <= 1:
        for c in pending:
            name, seconds = work(c, args.reps)
            done += 1
            print(f"{stamp()} {done}/{len(pending)} {name} {seconds}s", flush=True)
    else:
        with ProcessPoolExecutor(workers) as pool:
            futures = [pool.submit(work, c, args.reps) for c in pending]
            for future in as_completed(futures):
                name, seconds = future.result()
                done += 1
                print(f"{stamp()} {done}/{len(pending)} {name} {seconds}s", flush=True)
    print(f"{stamp()} all {len(todo)} cells done in {time.perf_counter() - started:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
