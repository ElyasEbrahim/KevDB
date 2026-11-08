"""Phase 17 data (experiments/database/protocol/p17.txt): the arXiv papers of part A with their labels, citations and the cheap models'
answers, and the queries A1-A3. Part B reuses phase 16's movie reviews through p16_data unchanged.

With P17_REHEARSAL=1 the labels are simulated from Jev's answers (simulate) and phase 16's movie labels from p16_data.simulate; results go to
out/database/p17_rehearsal. Nothing here compares a model's answers with the labels.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

REHEARSAL = os.environ.get("P17_REHEARSAL") == "1"
if REHEARSAL:
    os.environ["P16_REHEARSAL"] = "1"  # part B: phase 16's movie labels simulated too

import p16_data  # noqa: E402
from p17_collect import OUT as ANSWERS, TOPICS  # noqa: E402
from paths import DATA, OUT  # noqa: E402

RESULTS = OUT / ("p17_rehearsal" if REHEARSAL else "p17")
SEED = 20261101
YEARS = (2021, 2022, 2023, 2024, 2025)
CHEAP = ("jev", "kev-0.8b")
TABLES = ("merged", "arxiv")  # the citation table: merged records (primary) or the arXiv record only (S2)
BUDGETS, PRIMARY = (100, 200, 500, 1000, 2000, 4000, 8000, 16000), 1000  # up to 16,000 so that labels needed is read on the grid
H = 0.01
STRATA = (0, 1, 5, 20, 100)  # citation strata c = 0, 1-4, 5-19, 20-99, >= 100
INDEX = {"P+": 1, "P": 2, "D1": 3}  # streams of random numbers (p17.txt)


@dataclass
class Papers:
    keys: np.ndarray  # (N,) arXiv ids, sorted
    y: np.ndarray  # (N, 5) human labels: primary category == topic
    p: dict  # cheap model -> (N, 5) P(yes)
    cites: dict  # table -> (N, 5) citations per year 2021..2025
    primary: np.ndarray  # (N,) primary category

    @property
    def N(self) -> int:
        return len(self.keys)

    @property
    def fold(self) -> np.ndarray:
        return folds(self.keys)


def folds(keys) -> np.ndarray:
    """Parity of the first hex digit of sha256("p17|arxiv|<id>"): fixed and independent of every label."""
    return np.array([int(hashlib.sha256(f"p17|arxiv|{k}".encode()).hexdigest()[0], 16) % 2 for k in keys], dtype=np.int64)


def _answers(source: str) -> dict:
    path = ANSWERS / f"answers.{source}.jsonl"
    return {r["id"]: r["p"] for r in map(json.loads, path.open()) if "p" in r}


_PAPERS: list = []


def papers() -> Papers:
    """P: cs.* primary category, found in OpenAlex, not sharing a record, answered by both cheap models (p17.txt "DATA")."""
    if _PAPERS:
        return _PAPERS[0]
    cites = {c["id"]: c for c in map(json.loads, open(DATA / "p17" / "citations.jsonl"))}
    meta = {p["id"]: p for p in map(json.loads, open(DATA / "p17" / "papers.jsonl"))}
    answers = {s: _answers(s) for s in CHEAP}
    keys = sorted(i for i in meta if cites[i]["found"] and not cites[i]["shared_record"] and all(i in answers[s] for s in CHEAP))
    primary = np.array([meta[i]["primary"] for i in keys])
    y = np.stack([(primary == t).astype(float) for t in TOPICS], axis=1)
    p = {s: np.clip(np.array([answers[s][i] for i in keys], float), 0.0, 1.0) for s in CHEAP}
    tables = {"merged": "by_year", "arxiv": "by_year_arxiv_record"}
    c = {t: np.array([[cites[i][f][str(yr)] for yr in YEARS] for i in keys], float) for t, f in tables.items()}
    out = Papers(np.array(keys), y, p, c, primary)
    _PAPERS.append(simulate(out) if REHEARSAL else out)
    return _PAPERS[0]


def simulate(pap: Papers) -> Papers:
    """Rehearsal only: one primary category per paper drawn from Jev's probabilities with a planted topic effect and a planted dependence
    on citations (cited papers lean towards cs.LG). Nothing here reads a real label; y is overwritten before any use."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 99]))
    p = np.clip(pap.p["jev"], 0.01, 0.99)
    c = np.log1p(pap.cites["merged"].sum(axis=1))
    logit = 1.3 * np.log(p / (1 - p)) + rng.normal(0, 0.6, p.shape) + np.array([0.3, 0.0, -0.4, 0.2, 0.0])
    logit[:, 2] += 0.15 * (c - c.mean())
    w = np.exp(logit)
    w = np.column_stack([w, np.full(len(p), 1.5)])  # the other cs categories
    w /= w.sum(axis=1, keepdims=True)
    pick = (rng.random(len(p))[:, None] > np.cumsum(w, axis=1)).sum(axis=1)
    y = np.zeros_like(p)
    y[pick < len(TOPICS), pick[pick < len(TOPICS)]] = 1.0
    primary = np.where(pick < len(TOPICS), np.array(TOPICS + ("other",))[pick], "other")
    return Papers(pap.keys, y, pap.p, pap.cites, primary)


@dataclass
class Query:
    """What p16_methods.Context needs, for one query on one subpopulation. Output k reads label column col[k]."""

    name: str
    rows: np.ndarray  # indices into Papers
    col: np.ndarray  # (K,) topic of each output
    A: sp.csr_matrix  # (n, K) influence
    AG: sp.csr_matrix  # (n, K) group-key-only influence (design G)
    cells: np.ndarray  # (n,) group key of G's cells
    outputs: list
    stream: int
    h: np.ndarray = field(default=None)
    hG: np.ndarray = field(default=None)
    budgets: tuple = BUDGETS
    primary: int = PRIMARY

    def __post_init__(self):
        self.h = np.full(self.K, H) if self.h is None else self.h
        self.hG = np.full(self.K, H) if self.hG is None else self.hG

    @property
    def K(self) -> int:
        return self.A.shape[1]

    def tiled(self, Z: np.ndarray) -> np.ndarray:
        """(N, 5) per topic -> (n, K): column k is output k's topic."""
        return Z[self.rows][:, self.col]

    def truth(self, y: np.ndarray) -> np.ndarray:
        return np.asarray(self.A.multiply(self.tiled(y)).sum(axis=0)).ravel()


def _dense(weights: np.ndarray) -> sp.csr_matrix:
    return sp.csr_matrix(weights)


def queries(pap: Papers, table: str = "merged") -> dict:
    c = pap.cites[table]
    total = c.sum(axis=1)
    out = {}
    T = len(TOPICS)
    # A1: citation-weighted topic shares over P+
    plus = np.flatnonzero(total >= 1)
    n = len(plus)
    a = total[plus] / total[plus].sum()
    out["A1"] = Query("A1", plus, np.arange(T), _dense(np.repeat(a[:, None], T, axis=1)), _dense(np.full((n, T), 1.0 / n)),
                      np.zeros(n, np.int64), list(TOPICS), INDEX["P+"])
    # A2: per citing year and topic over P+ (a paper feeds every year it was cited in)
    cy = c[plus]
    a2 = cy / cy.sum(axis=0, keepdims=True)
    cited = (cy >= 1).astype(float)
    g2 = cited / cited.sum(axis=0, keepdims=True)
    col = np.tile(np.arange(T), len(YEARS))
    year = np.repeat(np.arange(len(YEARS)), T)
    years_set = (cited * (2 ** np.arange(len(YEARS)))).sum(axis=1).astype(np.int64)
    out["A2"] = Query("A2", plus, col, _dense(a2[:, year]), _dense(g2[:, year]), np.unique(years_set, return_inverse=True)[1].astype(np.int64),
                      [f"{YEARS[y]} {TOPICS[t]}" for y, t in zip(year, col)], INDEX["P+"])
    # A3: unweighted topic shares over P (the control)
    N = pap.N
    one = _dense(np.full((N, T), 1.0 / N))
    out["A3"] = Query("A3", np.arange(N), np.arange(T), one, one, np.zeros(N, np.int64), list(TOPICS), INDEX["P"])
    return out


def strata(counts: np.ndarray) -> np.ndarray:
    """Citation stratum of each paper: 0 for c = 0, 1 for 1-4, 2 for 5-19, 3 for 20-99, 4 for >= 100."""
    return np.searchsorted(np.array(STRATA[1:]), counts, side="right")


def movies():
    """Part B: phase 16's D1 with Jev's answers (simulated labels in a rehearsal) and its per-movie and per-publication codes."""
    pop = p16_data.d1(None, "jev")
    return pop, p16_data._codes(pop.cols["movie"]), p16_data._codes(pop.cols["publication"])
