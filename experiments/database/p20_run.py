"""Phase 20 run: every cell of experiments/database/protocol/p20.txt. Replays DecideBench's recorded decisions and the collected answers;
calls no model; free. One JSON summary per cell; finished cells are skipped, so an interrupted run resumes.

    python experiments/database/p20_run.py [--workers 14] [--only GLOB] [--list] [--reps N]
    P20_REHEARSAL=1 python experiments/database/p20_run.py      the same on simulated labels, into out/database/p20_rehearsal

Cells: part / tier / cheap model / query / design[.labeller] .B budget, for parts A (third real join), B1 (T6 counts per group), B2 (share
per root; its Vehicles queries also read the T7 instances per vehicle, its Movies query the 60% verdict), B4 (betting sequences per movie)
and C (LLM labels). B1's per-make Vehicles instances also read the T7 instances per make.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd
import scipy.sparse as sp

import p20_data as D
import p20_methods as M20
import p16_data
import p16_methods as M
import p16_run as R16
import p17_methods as M17
import p18_methods as M18

INDEX = {"A": 1, "vehicles_s": 2, "vehicles_m": 3, "movies_s": 4, "products_s": 5}
CHEAP_A = ("pplx-decider-v1.2", "pplx-decider-flash-v1.2", "elephant-1", "jev", "kev-0.8b")
DESIGNS_A = ("U", "C", "G", "QU", "QC")
BUDGETS_A, PRIMARY_A = (50, 100, 200, 400, 800, 1600), 200
DESIGNS_B = ("U", "C", "G", "QC", "S")
FRACTIONS = (0.0025, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20)
B1_STAR, B2_FRACTION, C_TOP = 200, 0.05, 0.20
REPS = 2000
REPS_TIER: dict = {}  # every tier runs REPS (the rehearsal measured Vehicles M at about a minute for its heaviest cell)
B1_SKIP = {"M6.05", "M6.06", "M6.07", "M6.08"}  # the complements of M6.01-M6.04 (negative = not positive)
YEAR_MIN = 140
BET_KINDS = {"BET0": ("y",), "BETX": ("y", "r")}
BET_CHUNK = 250
COVER_LLM = 0.98


def uniforms(index: int, replication: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """U1, U2 of replication r: the first two arrays of Generator(PCG64(SeedSequence([20261211, index, r])))."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([D.SEED, index, replication])))
    return rng.random(n), rng.random(n)


def budgets(N: int) -> tuple:
    """round(f N) (halves up) for the fractions, and 200 (the study's labels per atom), which replaces a grid point within 10% of it."""
    grid = [int(np.floor(f * N + 0.5)) for f in FRACTIONS]
    close = [b for b in grid if abs(b - B1_STAR) <= 0.1 * B1_STAR]
    grid = [b for b in grid if b not in close] + [B1_STAR]
    return tuple(sorted(set(grid)))


def b2_star(N: int) -> int:
    return int(np.floor(B2_FRACTION * N + 0.5))


def folds(domain: str, item_ids) -> np.ndarray:
    """Parity of the first hex digit of sha256("p20|<domain>|<item_id>"): fixed and independent of every label."""
    return np.array([int(hashlib.sha256(f"p20|{domain}|{i}".encode()).hexdigest()[0], 16) % 2 for i in item_ids], dtype=np.int64)


class _Shape:
    """What p16_run.Accumulator reads from a query."""

    def __init__(self, K: int, h: np.ndarray):
        self.K, self.h = K, h


def _grouped(codes: np.ndarray, weights: np.ndarray) -> sp.csr_matrix:
    totals = np.bincount(codes, weights=weights)
    return sp.csr_matrix((weights / totals[codes], (np.arange(len(codes)), codes)), shape=(len(codes), totals.size))


# ---------------------------------------------------------------- part A: product reviews weighted by their helpful votes

@dataclass
class QueryA:
    name: str
    A: sp.csr_matrix
    AG: sp.csr_matrix
    cells: np.ndarray
    outputs: list
    h: np.ndarray = None
    hG: np.ndarray = None

    def __post_init__(self):
        self.h = np.full(self.K, 0.01)
        self.hG = np.full(self.K, 0.01)

    @property
    def K(self) -> int:
        return self.A.shape[1]

    def truth(self, y: np.ndarray) -> np.ndarray:
        return np.asarray(self.A.T @ y).ravel()


def year_groups(years: np.ndarray) -> tuple[np.ndarray, list]:
    """Consecutive years pooled from the earliest until a group has at least YEAR_MIN reviews; a last group under YEAR_MIN joins the one
    before. Returns each review's group code and the groups' names."""
    counts = pd.Series(years).value_counts().sort_index()
    groups, current = [], []
    for year, n in counts.items():
        current.append(year)
        if sum(counts[y] for y in current) >= YEAR_MIN:
            groups.append(current)
            current = []
    if current:
        if groups:
            groups[-1] = groups[-1] + current
        else:
            groups.append(current)
    code = {y: g for g, ys in enumerate(groups) for y in ys}
    names = [f"{ys[0]}-{ys[-1]}" if len(ys) > 1 else str(ys[0]) for ys in groups]
    return np.array([code[y] for y in years], dtype=np.int64), names


@dataclass
class PopulationA:
    item_id: np.ndarray
    y: np.ndarray
    p: dict
    votes: np.ndarray
    years: np.ndarray
    group: np.ndarray
    names: list
    fold: np.ndarray

    @property
    def N(self) -> int:
        return len(self.item_id)


@lru_cache(maxsize=1)
def population_a() -> PopulationA:
    t = D.tier("products", "s")
    keep = t.items.helpful_votes.to_numpy() >= 1
    ids = t.items.item_id.to_numpy()[keep]
    p = {m: t.p[(m, "positive")][keep] for m in D.DMS}
    for source in ("jev", "kev-0.8b"):
        got = {r["item_id"]: r["p"] for r in map(json.loads, open(D.ANSWERS / f"answers.{source}.jsonl")) if "p" in r}
        missing = [i for i in ids if int(i) not in got]
        if missing:
            raise SystemExit(f"{source}: {len(missing)} of part A's reviews have no answer")
        p[source] = np.clip(np.array([got[int(i)] for i in ids], float), 0, 1)
    years = t.items.year.to_numpy()[keep]
    group, names = year_groups(years)
    return PopulationA(ids, t.gold["positive"][keep], p, t.items.helpful_votes.to_numpy(float)[keep], years, group, names,
                       folds("products", ids))


def queries_a(pop: PopulationA) -> dict:
    N, ones = pop.N, np.ones(pop.N)
    one = sp.csr_matrix(np.full((N, 1), 1.0 / N))
    zero = np.zeros(N, np.int64)
    return {"A1": QueryA("A1", _grouped(zero, pop.votes), one, zero, ["all"]),
            "A2": QueryA("A2", _grouped(pop.group, pop.votes), _grouped(pop.group, ones), pop.group, pop.names),
            "A3": QueryA("A3", one, one, zero, ["all"])}


# ---------------------------------------------------------------- part B and C: DecideBench's queries

@dataclass
class QueryB:
    name: str
    part: str  # B1 or B2
    atom: str
    A: sp.csr_matrix  # (N, K) a_ik = 1/n_k on group k's lineage
    rows: np.ndarray  # lineage events: row of the tier
    group: np.ndarray  # lineage events: group code
    outputs: list
    n: np.ndarray  # events per group
    cells: np.ndarray  # G's group key per row
    hG: float
    relative: bool  # B1: h_k = max(.01, .25 share); B2: h = .10
    star: int
    having: list = field(default_factory=list)  # [(T7 qid, k)] read at this query's groups
    q5: bool = False  # Movies' per-movie query: the 60% verdict

    @property
    def K(self) -> int:
        return self.A.shape[1]


def _a_matrix(rows: np.ndarray, group: np.ndarray, N: int, G: int) -> sp.csr_matrix:
    n = np.bincount(group, minlength=G).astype(float)
    return sp.csr_matrix((1.0 / n[group], (rows, group)), shape=(N, G))


def _same_partition(rows_a, group_a, rows_b, group_b) -> bool:
    if len(rows_a) != len(rows_b):
        return False
    a = pd.DataFrame({"row": rows_a, "g": group_a}).sort_values("row").reset_index(drop=True)
    b = pd.DataFrame({"row": rows_b, "g": group_b}).sort_values("row").reset_index(drop=True)
    if not (a.row.to_numpy() == b.row.to_numpy()).all():
        return False
    return len(pd.DataFrame({"a": a.g, "b": b.g}).drop_duplicates()) == a.g.nunique() == b.g.nunique()


def tier_names() -> list:
    return [f"{d}_{t}" for d, t in D.TIERS]


def split(tier: str) -> tuple[str, str]:
    domain, t = tier.rsplit("_", 1)
    return domain, t


def b1_instances(tier: str) -> list:
    domain, t = split(tier)
    return [m["qid"] for m in D.instance_meta() if m["domain"] == domain and m["tier"] == t and m["template"] == "T6" and m["qid"] not in B1_SKIP]


def b2_queries(tier: str) -> list:
    return [f"root-{a}" for a in D.ATOMS[split(tier)[0]]]


def t7_for(tier: str) -> dict:
    """The T7 instances of Vehicles, by (unit, atom): [(qid, k)]."""
    domain, t = split(tier)
    out: dict = {}
    if domain != "vehicles":
        return out
    for m in D.instance_meta():
        if m["domain"] == domain and m["tier"] == t and m["template"] == "T7":
            unit = "vehicle" if m["description"].startswith("vehicles") else "make"
            out.setdefault((unit, m["atom"]), []).append((m["qid"], int(m["k"])))
    return out


@lru_cache(maxsize=8)
def tier_fold(tier: str) -> np.ndarray:
    domain, t = split(tier)
    return folds(domain, D.tier(domain, t).items.item_id.to_numpy())


@lru_cache(maxsize=64)
def query_b(tier: str, name: str) -> QueryB:
    domain, t = split(tier)
    tt = D.tier(domain, t)
    N = tt.N
    if name.startswith("root-"):
        atom = name.split("-", 1)[1]
        group, keys = pd.factorize(tt.items.root)
        rows = np.arange(N)
        q = QueryB(name, "B2", atom, _a_matrix(rows, group, N, len(keys)), rows, group.astype(np.int64), [str(k) for k in keys],
                   np.bincount(group, minlength=len(keys)), group.astype(np.int64), 0.10, False, b2_star(N), q5=domain == "movies")
        for qid, k in t7_for(tier).get(("vehicle", atom), []):
            lin = D.load_lineage(t, qid)
            if not _same_partition(lin.row, lin.group, rows, group):
                raise SystemExit(f"{qid}: its groups are not the vehicles of {name}")
            q.having.append((qid, k))
        return q
    lin = D.load_lineage(t, name)
    meta = lin.meta
    if meta["neg"]:
        raise SystemExit(f"{name}: negated instances are not run")
    A = _a_matrix(lin.row, lin.group, N, lin.G)
    multi = len(lin.row) != len(np.unique(lin.row))
    if multi:  # M6.01, M6.02: a review is in each genre of its movie; G's cells use the movie's genre set
        cells = pd.factorize(tt.items.genres.fillna(""))[0].astype(np.int64)
    else:
        cells = np.full(N, lin.G, np.int64)
        cells[lin.row] = lin.group
        cells = pd.factorize(cells)[0].astype(np.int64)
    q = QueryB(name, "B1", meta["atom"], A, lin.row, lin.group, [str(k) for k in lin.keys], np.bincount(lin.group, minlength=lin.G), cells,
               0.01, True, B1_STAR)
    if meta["description"].endswith("per make"):  # V6.01, V6.04, V6.07, V6.10: every complaint, by make
        for qid, k in t7_for(tier).get(("make", meta["atom"]), []):
            other = D.load_lineage(t, qid)
            if not _same_partition(other.row, other.group, lin.row, lin.group):
                raise SystemExit(f"{qid}: its groups are not the makes of {name}")
            q.having.append((qid, k))
    return q


def labellers(tier: str) -> list:
    """Part C's labellers on a tier: the text reference (strict, lenient) and every LLM variant answering >= 98% of the texts on every
    atom of the domain."""
    domain, t = split(tier)
    tt = D.tier(domain, t)
    out = ["ref~strict", "ref~lenient"]
    names = sorted({n for (n, a) in tt.llm})
    for n in names:
        if all((n, a) in tt.llm and (tt.llm[(n, a)] >= 0).mean() >= COVER_LLM for a in D.ATOMS[domain]):
            out.append(n.replace("/", "~"))
    return out


def labeller_values(tier: str, labeller: str, atom: str) -> np.ndarray:
    domain, t = split(tier)
    tt = D.tier(domain, t)
    if labeller.startswith("ref~"):
        return tt.ref[(labeller.split("~")[1], atom)].astype(float)
    a = tt.llm[(labeller.replace("~", "/"), atom)]
    return (a == 1).astype(float)  # a missing answer counts as no


# ---------------------------------------------------------------- cells

@dataclass(frozen=True)
class Cell:
    part: str  # A, B1, B2, B4, C
    tier: str
    cheap: str
    query: str
    design: str
    budget: int
    labeller: str = ""

    @property
    def name(self) -> str:
        lab = f".{self.labeller}" if self.labeller else ""
        return f"{self.part}/{self.tier}/{D.SHORT[self.cheap]}/{self.query}/{self.design}{lab}.B{self.budget}"


def cells() -> list:
    out = []
    for cheap in CHEAP_A:
        for q in ("A1", "A2", "A3"):
            out += [Cell("A", "products_s", cheap, q, d, b) for d in DESIGNS_A for b in BUDGETS_A]
    for tier in tier_names():
        domain, t = split(tier)
        grid = budgets(D.tier(domain, t).N)
        for cheap in D.DMS:
            for q in b1_instances(tier):
                out += [Cell("B1", tier, cheap, q, d, b) for d in DESIGNS_B for b in grid]
            for q in b2_queries(tier):
                out += [Cell("B2", tier, cheap, q, d, b) for d in DESIGNS_B for b in grid]
        if domain == "movies":
            out += [Cell("B4", tier, cheap, "root-positive", d, 0) for cheap in D.DMS for d in BET_KINDS]
        if t == "s":
            N = D.tier(domain, t).N
            top = int(np.floor(C_TOP * N + 0.5))
            for lab in labellers(tier):
                for q in b1_instances(tier):
                    out += [Cell("C", tier, "pplx-decider-v1.2", q, d, b, lab) for d in ("U", "QC") for b in (B1_STAR, top)]
                for q in b2_queries(tier):
                    out += [Cell("C", tier, "pplx-decider-v1.2", q, d, b, lab) for d in ("U", "QC") for b in (b2_star(N), top)]
    return out


def reps_of(cell: Cell, reps: int | None) -> int:
    if reps is not None:
        return reps
    return REPS_TIER.get(cell.tier, REPS) if cell.part in ("B1", "B2") else REPS


class Having:
    """B3: memberships (count >= k) read at a query's groups in every replication."""

    def __init__(self, q: QueryB, truth_share: np.ndarray):
        self.q = q
        self.count = np.rint(truth_share * q.n).astype(np.int64)
        self.stats = {qid: {"k": k, "groups": int(q.K), "true_members": int((self.count >= k).sum()),
                            "decided": 0.0, "wrong": 0.0, "decided_sq": 0.0} for qid, k in q.having}
        self.reps = 0

    def add(self, lo: np.ndarray, hi: np.ndarray, late_values: np.ndarray | None = None) -> None:
        self.reps += 1
        for qid, k in self.q.having:
            member, decided = M20.decide_by_interval(lo, hi, self.q.n, k)
            truth = self.count >= k
            s = self.stats[qid]
            d = decided.mean()
            s["decided"] += d
            s["decided_sq"] += d * d
            s["wrong"] += (decided & (member != truth)).mean()
            if late_values is not None:
                late = M20.tail_at_least(late_values[self.q.rows], self.q.group, self.q.K, k) > 0.5
                s["late_wrong"] = s.get("late_wrong", 0.0) + (late != truth).mean()

    def summary(self) -> dict:
        out = {}
        for qid, s in self.stats.items():
            n = max(1, self.reps)
            r = {"k": s["k"], "groups": s["groups"], "true_members": s["true_members"], "decided_mean": s["decided"] / n,
                 "wrong_mean": s["wrong"] / n, "wrong_among_decided": s["wrong"] / s["decided"] if s["decided"] > 0 else None}
            if "late_wrong" in s:
                r["late_wrong_mean"] = s["late_wrong"] / n
            out[qid] = r
        return out


def run_a(cell: Cell, reps: int) -> dict:
    pop = population_a()
    q = queries_a(pop)[cell.query]
    y, p = pop.y[:, None], pop.p[cell.cheap][:, None]
    bins = np.searchsorted(p16_data.EDGES, p, side="right").astype(np.int64)
    ctx = M.Context(y, p, pop.fold, bins, q.cells, q.A, q.h, q.AG, q.hG)
    acc = R16.Accumulator(_Shape(q.K, q.h), {"human": q.truth(pop.y)}, q5=False)
    pi_static = None if cell.design == "G" else M17.static_pi(ctx, cell.design, cell.budget)
    for r in range(reps):
        U1, U2 = uniforms(INDEX["A"], r, ctx.N)
        theta, V, df, certain, xi = M17.draw(ctx, cell.design, cell.budget, U1, U2, pi_static)
        acc.add(theta, V, df, certain, int(xi.sum()), ctx.labelled(xi) >= 2)
    return {"outputs": q.outputs, "h": q.h.tolist(), "N": ctx.N, **acc.summary()}


def run_b(cell: Cell, reps: int) -> dict:
    domain, t = split(cell.tier)
    tt = D.tier(domain, t)
    q = query_b(cell.tier, cell.query)
    y_h = tt.gold[q.atom]
    y = labeller_values(cell.tier, cell.labeller, q.atom) if cell.part == "C" else y_h
    p = tt.p[(cell.cheap, q.atom)]
    truth_h = np.asarray(q.A.T @ y_h).ravel()
    if q.relative:
        h_loss = np.maximum(0.01, 0.25 * truth_h)
        h_design = np.maximum(0.01, 0.25 * np.asarray(q.A.T @ p).ravel())
    else:
        h_loss = h_design = np.full(q.K, 0.10)
    bins = np.searchsorted(p16_data.EDGES, p, side="right").astype(np.int64)
    ctx = M.Context(y[:, None], p[:, None], tier_fold(cell.tier), bins[:, None], q.cells, q.A, h_design, q.A, np.full(q.K, q.hG))
    truths = {"human": truth_h}
    if cell.part == "C":
        truths["labeller"] = np.asarray(q.A.T @ y).ravel()
    acc = R16.Accumulator(_Shape(q.K, h_loss), truths, q5=q.q5 and cell.part != "C")
    with_mb = cell.design == "S" and cell.part != "C"
    mb = R16.Accumulator(_Shape(q.K, h_loss), truths, q5=q.q5) if with_mb else None
    having = Having(q, truth_h) if q.having and cell.part != "C" else None
    having_mb = Having(q, truth_h) if having and with_mb else None
    pi_static, strata = None, None
    if cell.design == "S":
        pi_static, strata = M20.s_pi(p, cell.budget), M20.s_strata(p)
    elif cell.design != "G":
        pi_static = M20.static_pi_light(ctx, cell.design, cell.budget)
    scale = (M20.Z_MB / M.Z95) ** 2
    df_mb = np.full(q.K, 1e12)
    for r in range(reps):
        U1, U2 = uniforms(INDEX[cell.tier], r, ctx.N)
        theta, V, df, certain, xi, pi = M20.draw_light(ctx, cell.design, cell.budget, U1, U2, pi_static, strata)
        acc.add(theta, V, df, certain, int(xi.sum()), ctx.labelled(xi) >= 2)
        if having:
            having.add(*M.interval(theta, V, df, certain))
        if mb:
            theta_m, V_m, v = M20.mb_answer(ctx, xi, pi)
            mb.add(theta_m, V_m * scale, df_mb, certain, int(xi.sum()), ctx.labelled(xi) >= 2)
            if having_mb:
                having_mb.add(*M.interval(theta_m, V_m * scale, df_mb, certain), late_values=v)
    out = {"outputs": q.outputs, "h": h_loss.tolist(), "N": ctx.N, "sizes": q.n.tolist(), **acc.summary()}
    if mb:
        out["mb"] = mb.summary()
    if having:
        out["having"] = having.summary()
    if having_mb:
        out["having_mb"] = having_mb.summary()
    return out


def run_bet(cell: Cell, reps: int) -> dict:
    """B4: phase 18's betting sequences per movie, as p18_run.run_cell, on Movies S with a decision model's probabilities."""
    domain, t = split(cell.tier)
    tt = D.tier(domain, t)
    y, p = tt.gold["positive"], tt.p[(cell.cheap, "positive")]
    codes = pd.factorize(tt.items.root)[0]
    groups = [np.flatnonzero(codes == k) for k in range(codes.max() + 1)]
    truth = np.array([y[g].mean() for g in groups])
    K, N = len(groups), tt.N
    labels, loss, wrong = np.zeros(reps), np.zeros(reps), np.zeros(reps)
    cover, half, early = np.zeros(K), np.zeros(K), np.zeros(K)
    for r0 in range(0, reps, BET_CHUNK):
        R = min(BET_CHUNK, reps - r0)
        U = np.stack([uniforms(INDEX[cell.tier], r, N)[0] for r in range(r0, r0 + R)])
        sq = np.zeros(R)
        for k, g in enumerate(groups):
            order = np.argsort(U[:, g], axis=1)
            used, lo, hi, verdict = M18.betting(y[g], p[g], order, "verdict", kinds=BET_KINDS[cell.design])
            labels[r0:r0 + R] += used
            cover[k] += ((lo <= truth[k] + 1e-12) & (truth[k] <= hi + 1e-12)).sum()
            half[k] += ((hi - lo) / 2).sum()
            early[k] += (used < len(g)).sum()
            sq += (((lo + hi) / 2 - truth[k]) / 0.10) ** 2
            wrong[r0:r0 + R] += ((truth[k] >= 0.65) & ~verdict) | ((truth[k] < 0.55) & verdict)
        loss[r0:r0 + R] = sq / K
    cov = cover / reps
    return {"outputs": K, "N": N, "reps": reps, "labels_mean": float(labels.mean()), "labels_se": float(labels.std(ddof=1) / np.sqrt(reps)),
            "coverage": cov.tolist(), "coverage_mean": float(cov.mean()), "coverage_p10": float(np.quantile(cov, 0.10)),
            "halfwidth": (half / reps).tolist(), "stopped_early": (early / reps).tolist(), "sizes": [len(g) for g in groups],
            "loss_mean": float(loss.mean()), "loss_se": float(loss.std(ddof=1) / np.sqrt(reps)), "wrong_mean": float(wrong.mean()),
            "labels_per_rep": labels.tolist()}


def run_cell(cell: Cell, reps: int) -> dict:
    started = time.perf_counter()
    fn = {"A": run_a, "B1": run_b, "B2": run_b, "C": run_b, "B4": run_bet}[cell.part]
    out = {"cell": asdict(cell), "name": cell.name, **fn(cell, reps)}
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


def cost(cell: Cell) -> float:
    """Rough relative cost, to start the heaviest cells first."""
    if cell.part == "A":
        return 1.0
    domain, t = split(cell.tier)
    n = D.tier(domain, t).N
    return n * (3 if cell.design in ("G", "S") else 1) * (4 if cell.part == "B4" else 1) * reps_of(cell, None) / REPS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--reps", type=int, default=None)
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
          f"already done, {len(pending)} to run, {workers} workers -> {D.RESULTS}", flush=True)
    started, done = time.perf_counter(), 0
    if workers <= 1:
        for c in pending:
            name, seconds = work(c, reps_of(c, args.reps))
            done += 1
            print(f"{stamp()} {done}/{len(pending)} {name} {seconds}s", flush=True)
    else:
        with ProcessPoolExecutor(workers) as pool:
            futures = [pool.submit(work, c, reps_of(c, args.reps)) for c in pending]
            for future in as_completed(futures):
                name, seconds = future.result()
                done += 1
                print(f"{stamp()} {done}/{len(pending)} {name} {seconds}s", flush=True)
    print(f"{stamp()} all {len(todo)} cells done in {time.perf_counter() - started:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
