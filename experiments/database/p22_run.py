"""Phase 22 run: the units of experiments/database/protocol/p22.txt. Replays earlier phases' answers and pgdocket's stored answers; calls
no model; free. One JSON per unit; finished units are skipped, so an interrupted run resumes.

    python experiments/database/p22_run.py [--workers 14] [--reps 2000] [--parts A,B,P] [--only GLOB] [--list]
    P22_REHEARSAL=1 python experiments/database/p22_run.py      the same on simulated labels (every earlier phase's, and pgdocket's labels
                                                                  drawn from its model), into out/database/p22_rehearsal

Units: A (the PPS cells), B (per query and cheap model of the earlier phases: lambda_err, lambda_half and mu per output, design and budget,
beside each frozen cell's coverage), P (pgdocket's 45 cells with T and E).
"""

from __future__ import annotations

import os

REHEARSAL = os.environ.get("P22_REHEARSAL") == "1"
if REHEARSAL:  # before any earlier phase's data module is imported: they read these when imported
    for _flag in ("P16_REHEARSAL", "P17_REHEARSAL", "P19_REHEARSAL", "P20_REHEARSAL"):
        os.environ[_flag] = "1"

import argparse  # noqa: E402
import fnmatch  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from dataclasses import asdict, dataclass  # noqa: E402

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402

import p17_data as D17  # noqa: E402
import p16_data as D16  # noqa: E402
import p19_data as D19  # noqa: E402
import p20_data as D20  # noqa: E402
import p16_methods as M  # noqa: E402
import p16_run as R16  # noqa: E402
import p17_methods as M17  # noqa: E402
import p17_run as R17  # noqa: E402
import p19_run as R19  # noqa: E402
import p20_methods as M20  # noqa: E402
import p20_run as R20  # noqa: E402
import p21_methods as M21  # noqa: E402
import p21_run as R21  # noqa: E402
import p22_methods as M22  # noqa: E402
from paths import OUT  # noqa: E402

RESULTS = OUT / ("p22_rehearsal" if REHEARSAL else "p22")
PGDOCKET = OUT / "p22" / "pgdocket.k8s.npz"  # written at the inventory from pgdocket's own loader; the rehearsal simulates its labels
REPS = 2000
G_REPS = 200  # G's chances averaged over the first 200 replications (p22.txt)
P16_A = ("Q3a", "Q3b", "Q4a", "Q4b-1", "Q4b-2", "Q4b-2t")
P16_B = tuple(("D1", q) for q in ("Q1", "Q2", "Q3a", "Q3b", "Q4a", "Q4b-1", "Q4b-2", "Q4b-2t"))
P17_PARTS = {"A": ("jev", "merged", ("A1", "A2", "A3")), "S1": ("kev-0.8b", "merged", ("A1", "A2", "A3")), "S2": ("jev", "arxiv", ("A1", "A2"))}
P19_PARTS = {"J": ("jev", ("R1", "R2", "R3")), "S1": ("kev-0.8b", ("R1", "R2", "R3"))}
DESIGNS = ("U", "C", "G", "QU", "QC")
DESIGNS_B = ("U", "C", "G", "QC", "S")


@dataclass(frozen=True)
class Unit:
    part: str  # A, B or P
    phase: int  # 16, 17, 19, 20 (A and B); 0 for pgdocket
    group: str  # phase 16: population; 17: part; 19: part; 20: A, B1 or B2; P: design
    cheap: str
    query: str  # P: the answer
    budget: int = 0  # A and P
    tier: str = ""  # phase 20 B

    @property
    def name(self) -> str:
        if self.part == "P":
            return f"P/{self.query}/{self.group}.B{self.budget}"
        tier = f"{self.tier}/" if self.tier else ""
        b = f".B{self.budget}" if self.part == "A" else ""
        return f"{self.part}/p{self.phase}/{self.group}/{tier}{self.cheap}/{self.query}{b}"


def units() -> list[Unit]:
    out = []
    for q in P16_A:
        out += [Unit("A", 16, "D1", "jev", q, b) for b in R16.budgets_of(q, "D1")[0]]
    for part, (cheap, _, queries) in P17_PARTS.items():
        out += [Unit("A", 17, part, cheap, q, b) for q in queries for b in D17.BUDGETS]
    for part, (cheap, queries) in P19_PARTS.items():
        out += [Unit("A", 19, part, cheap, q, b) for q in queries for b in D19.BUDGETS]
    for cheap in R20.CHEAP_A:
        out += [Unit("A", 20, "A", cheap, q, b) for q in ("A1", "A2", "A3") for b in R20.BUDGETS_A]
    out += [Unit("B", 16, pop, "jev", q) for pop, q in P16_B] + [Unit("B", 16, "D2", "jev", "Q6")]
    out += [Unit("B", 17, part, cheap, q) for part, (cheap, _, queries) in P17_PARTS.items() for q in queries]
    out += [Unit("B", 19, part, cheap, q) for part, (cheap, queries) in P19_PARTS.items() for q in queries]
    out += [Unit("B", 20, "A", cheap, q) for cheap in R20.CHEAP_A for q in ("A1", "A2", "A3")]
    seen = set()
    for c in R21.cells():
        if c.part in ("B1", "B2") and (c.part, c.tier, c.cheap, c.query) not in seen:
            seen.add((c.part, c.tier, c.cheap, c.query))
            out.append(Unit("B", 20, c.part, c.cheap, c.query, tier=c.tier))
    out += [Unit("P", 0, d, "jev", a, b) for a in M22.PG_ANSWERS for d in M22.PG_DESIGNS for b in M22.PG_BUDGETS]
    return out


# ---------------------------------------------------------------- contexts of the earlier phases (as their run scripts build them)

def context(unit: Unit):
    """(ctx, truth, h for the loss, shape for the Accumulator, uniforms(r) -> (U1, U2), the frozen cells' path for (design, budget), the
    budgets of the grid, the model's answers counted without labels: (yes answers, probabilities), the outputs' names)."""
    if unit.phase == 16:
        pop, qs = R16.population(unit.group, unit.cheap)
        q = qs[unit.query]
        ctx = M.Context(pop.y, pop.p, pop.fold, pop.bins, q.cells, q.A, q.h, q.AG, q.hG, q.relative)
        frozen = lambda d, b: R16.path_of(R16.Cell("primary", unit.group, unit.cheap, unit.query, d, b))  # noqa: E731
        free = (q.truth((pop.p >= 0.5).astype(float)), q.truth(pop.p))
        return (ctx, q.truth(pop.y), q.h, q, lambda r: M.uniforms(pop.index, r, pop.N), frozen, R16.budgets_of(unit.query, unit.group)[0],
                free, list(q.outputs))
    if unit.phase == 17:
        cheap, table, _ = P17_PARTS[unit.group]
        q, ctx = R17.context(cheap, table, unit.query)
        pap = D17.papers()
        frozen = lambda d, b: R17.path_of(R17.Cell(unit.group, unit.query, d, b, cheap, table))  # noqa: E731
        free = (q.truth((pap.p[cheap] >= 0.5).astype(float)), q.truth(pap.p[cheap]))
        return (ctx, q.truth(pap.y), q.h, R17._Shape(q.K, q.h), lambda r: M17.uniforms(q.stream, r, ctx.N), frozen, D17.BUDGETS, free,
                list(q.outputs))
    if unit.phase == 19:
        cheap = P19_PARTS[unit.group][0]
        q, ctx = R19.context(cheap, unit.query)
        rev = D19.reviews()
        frozen = lambda d, b: R19.path_of(R19.Cell(unit.group, unit.query, d, b))  # noqa: E731
        free = (q.truth((rev.p[cheap] >= 0.5).astype(float)), q.truth(rev.p[cheap]))
        return (ctx, q.truth(rev.y), q.h, R19._Shape(q.K, q.h), lambda r: R19.uniforms(q.stream, r, ctx.N), frozen, D19.BUDGETS, free,
                list(q.outputs))
    if unit.phase == 20 and unit.group == "A":
        pop = R20.population_a()
        q = R20.queries_a(pop)[unit.query]
        y, p = pop.y[:, None], pop.p[unit.cheap][:, None]
        bins = np.searchsorted(D16.EDGES, p, side="right").astype(np.int64)
        ctx = M.Context(y, p, pop.fold, bins, q.cells, q.A, q.h, q.AG, q.hG)
        frozen = lambda d, b: R20.path_of(R20.Cell("A", "products_s", unit.cheap, unit.query, d, b))  # noqa: E731
        free = (q.truth((pop.p[unit.cheap] >= 0.5).astype(float)), q.truth(pop.p[unit.cheap]))
        return (ctx, q.truth(pop.y), q.h, R20._Shape(q.K, q.h), lambda r: R20.uniforms(R20.INDEX["A"], r, ctx.N), frozen, R20.BUDGETS_A,
                free, list(q.outputs))
    raise ValueError(unit)


def context_b20(unit: Unit):
    """Phase 20's B1 and B2 contexts, as p20_run.run_b and p21_run.run_b build them (human labels)."""
    domain, t = R20.split(unit.tier)
    tt = D20.tier(domain, t)
    q = R20.query_b(unit.tier, unit.query)
    y = tt.gold[q.atom]
    p = tt.p[(unit.cheap, q.atom)]
    truth = np.asarray(q.A.T @ y).ravel()
    h_design = np.maximum(0.01, 0.25 * np.asarray(q.A.T @ p).ravel()) if q.relative else np.full(q.K, 0.10)
    bins = np.searchsorted(D16.EDGES, p, side="right").astype(np.int64)
    ctx = M.Context(y[:, None], p[:, None], R20.tier_fold(unit.tier), bins[:, None], q.cells, q.A, h_design, q.A, np.full(q.K, q.hG))
    return ctx, p, truth


# ---------------------------------------------------------------- A: PPS cells

def run_a(unit: Unit, reps: int) -> dict:
    ctx, truth, h, shape, uniforms, _, _, _, outputs = context(unit)
    acc = R16.Accumulator(shape, {"human": truth}, q5=False)
    pi = M22.pps_pi(ctx, unit.budget)
    for r in range(reps):
        U1, _ = uniforms(r)
        theta, V, df, certain, xi = M22.pps_draw(ctx, pi, U1)
        acc.add(theta, V, df, certain, int(xi.sum()), ctx.labelled(xi) >= 2)
    return {"outputs": outputs, "h": np.asarray(h).tolist(), "N": ctx.N,
            "certain_rows": int((pi >= 1).sum()), "zero_rows": int((pi <= 0).sum()), **acc.summary()}


# ---------------------------------------------------------------- B: expected labelled rows where the model is wrong

def _pibar_g(ctx, budget: int, uniforms, phase: int, light: bool = False) -> np.ndarray:
    """G's mean chances over the first G_REPS replications, with the G function the frozen cells used."""
    total = np.zeros(ctx.N)
    for r in range(G_REPS):
        U1, U2 = uniforms(r)
        if phase == 16:
            _, pi, _ = M.two_stage(ctx, "G", budget, U1, U2)
        elif light:
            _, pi, _ = M20.two_stage_G_light(ctx, budget, U1, U2)
        else:
            _, pi, _ = M17.two_stage_G(ctx, budget, U1, U2)
        total += pi
    return total / G_REPS


def _record(design: str, budget: int, lam: np.ndarray, cover_T, cover_E=None) -> dict:
    rec = {"design": design, "budget": int(budget), "M_err": lam[:, 0].astype(int).tolist(), "lambda_err": np.round(lam[:, 1], 6).tolist(),
           "lambda_half": np.round(lam[:, 2], 6).tolist(), "mu": np.round(lam[:, 3], 6).tolist(), "cover_T": list(map(float, cover_T))}
    if cover_E is not None:
        rec["cover_E"] = list(map(float, cover_E))
    return rec


def run_b(unit: Unit, reps: int) -> dict:
    if unit.phase == 20 and unit.group in ("B1", "B2"):
        ctx, p, truth = context_b20(unit)
        wrong = ctx.y != (ctx.p >= 0.5)
        uniforms = lambda r: R20.uniforms(R20.INDEX[unit.tier], r, ctx.N)  # noqa: E731
        records = []
        for c in (c for c in R21.cells() if (c.part, c.tier, c.cheap, c.query) == (unit.group, unit.tier, unit.cheap, unit.query)):
            if c.design == "S":
                pibar = M20.s_pi(p, c.budget)
            elif c.design == "G":
                pibar = _pibar_g(ctx, c.budget, uniforms, 20, light=True)
            else:
                pibar = M20.static_pi_light(ctx, c.design, c.budget)
            frozen = json.loads(R20.path_of(c).read_text())
            p21 = json.loads(R21.path_of(c).read_text())
            cover_E = np.asarray(p21["rules"]["E"]["cover"], float) / p21["reps"]
            records.append(_record(c.design, c.budget, M22.output_lambdas(ctx.A, wrong, pibar), frozen["by_truth"]["human"]["coverage"],
                                   cover_E))
        return {"K": ctx.K, "N": ctx.N, "records": records}
    ctx, truth, h, shape, uniforms, frozen_of, grid, _, _ = context(unit)
    wrong = ctx.y != (ctx.p >= 0.5)
    records = []
    for d in DESIGNS:
        for b in grid:
            path = frozen_of(d, b)
            if not path.exists():
                continue
            if d == "G":
                pibar = _pibar_g(ctx, b, uniforms, unit.phase)
            elif unit.phase == 16:
                pibar = M.static_pi(ctx, d, b)
            else:
                pibar = M17.static_pi(ctx, d, b)
            frozen = json.loads(path.read_text())
            records.append(_record(d, b, M22.output_lambdas(ctx.A, wrong, pibar), frozen["by_truth"]["human"]["coverage"]))
    return {"K": ctx.K, "N": ctx.N, "records": records}


# ---------------------------------------------------------------- P: pgdocket's #18 with KevDB's estimate

def pgdocket_arrays() -> dict:
    z = np.load(PGDOCKET, allow_pickle=True)
    out = {k: z[k] for k in z.files}
    if REHEARSAL:
        out["label"] = M22.pg_simulated_labels(out["P"], list(out["names"]))
    return out


def run_p(unit: Unit, reps: int) -> dict:
    z = pgdocket_arrays()
    names = list(z["names"])
    c = names.index(unit.query)
    answer = M22.PG_ANSWERS.index(unit.query) + 1
    N = len(z["label"])
    y = (z["label"] == unit.query).astype(float)
    f = (z["pred"] == unit.query).astype(float)
    p = np.clip(z["P"][:, c].astype(float), 0, 1)
    A = sp.csr_matrix(np.full((N, 1), 1.0 / N))
    bins = np.searchsorted(D16.EDGES, p, side="right").astype(np.int64)
    ctx = M.Context(y[:, None], p[:, None], M22.pg_folds(N), bins[:, None], np.zeros(N, np.int64), A, np.array([0.10]), A, np.array([0.10]))
    shape = M21.Shape(ctx)
    hyper = M21.HypergeomCache()
    pi = M22.pg_pi(unit.group, unit.budget, z["score"].astype(float))
    truth = y.mean()
    cover = {"T": 0, "E": 0, "own": 0}
    half = {"T": 0.0, "E": 0.0, "own": 0.0}
    switched = 0
    for r in range(reps):
        U1 = M22.pg_uniforms(answer, r, N)
        rep = M22.pg_replication(ctx, shape, pi, U1, unit.group == "uniform", hyper)
        own = M22.pg_own_interval(y, f, rep["xi"], pi)
        for name, (lo, hi) in (("T", (rep["T"][0][0], rep["T"][1][0])), ("E", (rep["E"][0][0], rep["E"][1][0])), ("own", own)):
            cover[name] += bool(lo <= truth + 1e-12 and truth <= hi + 1e-12)
            half[name] += (hi - lo) / 2
        switched += rep["switched"]
    lam = M22.output_lambdas(A, (y != f)[:, None], pi)[0]
    return {"N": N, "reps": reps, "truth": truth, "true_count": int(y.sum()), "model_count": int(f.sum()), "wrong": int((y != f).sum()),
            "M_err": int(lam[0]), "lambda_err": float(lam[1]), "lambda_half": float(lam[2]), "mu": float(lam[3]),
            "coverage": {k: v / reps for k, v in cover.items()}, "halfwidth": {k: v / reps for k, v in half.items()},
            "switched": switched / reps}


# ---------------------------------------------------------------- the run

def run_unit(unit: Unit, reps: int) -> dict:
    started = time.perf_counter()
    out = {"A": run_a, "B": run_b, "P": run_p}[unit.part](unit, reps)
    out.update({"unit": asdict(unit), "name": unit.name, "seconds": round(time.perf_counter() - started, 1)})
    return out


def path_of(unit: Unit):
    return RESULTS / "units" / (unit.name + ".json")


def work(unit: Unit, reps: int) -> tuple[str, float]:
    result = run_unit(unit, reps)
    target = path_of(unit)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(result))
    os.replace(tmp, target)
    return unit.name, result["seconds"]


def cost(unit: Unit) -> float:
    """Rough relative cost, to start the heaviest units first."""
    if unit.part == "B":
        return 1e9 if unit.tier == "vehicles_m" else 1e8
    if unit.part == "P":
        return 5e6
    return 1e6 * (25 if unit.query in ("A2", "R2") else 5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--parts", default="A,B,P")
    ap.add_argument("--only", default="*")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    parts = set(args.parts.split(","))
    todo = [u for u in units() if u.part in parts and fnmatch.fnmatch(u.name, args.only)]
    if args.list:
        for u in todo:
            print(u.name)
        print(len(todo), "units")
        return
    pending = sorted((u for u in todo if not path_of(u).exists()), key=cost, reverse=True)
    stamp = lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())  # noqa: E731
    print(f"{stamp()} {'rehearsal (simulated labels)' if REHEARSAL else 'formal run'}: {len(todo)} units, {len(todo) - len(pending)} already "
          f"done, {len(pending)} to run, {args.reps} replications, {args.workers} workers -> {RESULTS}", flush=True)
    started, done = time.perf_counter(), 0
    workers = args.workers
    if workers > 1:
        try:
            with ProcessPoolExecutor(workers) as pool:
                futures = {pool.submit(work, u, args.reps): u for u in pending}
                for future in as_completed(futures):
                    name, seconds = future.result()
                    done += 1
                    print(f"{stamp()} {done}/{len(pending)} {name} {seconds}s", flush=True)
        except PermissionError as e:  # a sandbox that refuses the pool's semaphores: the rest in one process
            print(f"{stamp()} process pool refused ({e}); running in one process", flush=True)
            workers = 1
            pending = [u for u in pending if not path_of(u).exists()]
    if workers <= 1:
        for u in pending:
            name, seconds = work(u, args.reps)
            done += 1
            print(f"{stamp()} {done}/{len(pending)} {name} {seconds}s", flush=True)
    print(f"{stamp()} all {len(todo)} units done in {time.perf_counter() - started:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
