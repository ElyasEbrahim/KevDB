"""Phase 19 data (experiments/database/protocol/p19.txt): 20,000 Amazon reviews with at least one helpful vote, their star ratings (the
human label: 4 or 5 stars), the cheap models' answers, and the queries R1-R3. Helpful votes play the role of phase 17's citations: a
query over the votes table counts each review once per vote.

    python experiments/database/p19_data.py build      writes data/p19/reviews.jsonl from the four raw files (p19_fetch.sh)

With P19_REHEARSAL=1 the labels are simulated from Jev's answers (simulate); results go to out/database/p19_rehearsal. Nothing here compares a
model's answers with the labels.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from paths import DATA, OUT

REHEARSAL = os.environ.get("P19_REHEARSAL") == "1"
RAW = DATA / "p19" / "raw"
REVIEWS = DATA / "p19" / "reviews.jsonl"
ANSWERS = OUT / "p19"
RESULTS = OUT / ("p19_rehearsal" if REHEARSAL else "p19")
CATEGORIES = ("Digital_Music", "Gift_Cards", "Magazine_Subscriptions", "Subscription_Boxes")
SAMPLE = 20000
CHEAP = ("jev", "kev-0.8b")
SEED = 20261113
BUDGETS, PRIMARY = (100, 200, 500, 1000, 2000, 4000, 8000, 16000), 1000
H = 0.01
STRATA = (1, 2, 5, 20, 100)  # helpful votes 1, 2-4, 5-19, 20-99, >= 100
FIRST_YEAR = 2008  # years before are pooled into one output


def year_of(timestamp_ms: int) -> int:
    return int(timestamp_ms // 1000 // 31557600 + 1970)


def build() -> None:
    """Reviews with >= 1 helpful vote and a title or text, de-duplicated on category | parent_asin | user_id | timestamp, then the 20,000
    with the smallest sha256("p19|" + key)."""
    rows, seen = [], set()
    for category in CATEGORIES:
        for line in open(RAW / f"{category}.jsonl"):
            r = json.loads(line)
            if r["helpful_vote"] < 1 or not (r["title"].strip() or r["text"].strip()):
                continue
            key = f"{category}|{r['parent_asin']}|{r['user_id']}|{r['timestamp']}"
            if key in seen:
                continue
            seen.add(key)
            rows.append((hashlib.sha256(f"p19|{key}".encode()).hexdigest(), key, category, r))
    rows.sort()
    with open(REVIEWS, "w") as f:
        for _, key, category, r in sorted(rows[:SAMPLE], key=lambda t: t[1]):
            f.write(json.dumps({"key": key, "category": category, "year": year_of(r["timestamp"]), "votes": int(r["helpful_vote"]),
                                "title": r["title"], "text": r["text"], "rating": float(r["rating"])}) + "\n")
    print(f"{len(rows)} eligible reviews; wrote the {min(SAMPLE, len(rows))} with the smallest hash to {REVIEWS}")


@dataclass
class Reviews:
    keys: np.ndarray
    y: np.ndarray  # (N,) 1 if 4 or 5 stars
    p: dict  # cheap model -> (N,) P(yes)
    votes: np.ndarray
    category: np.ndarray  # (N,) codes into CATEGORIES
    year_group: np.ndarray  # (N,) codes: 0 = before FIRST_YEAR, then one per year

    @property
    def N(self) -> int:
        return len(self.keys)

    @property
    def fold(self) -> np.ndarray:
        return folds(self.keys)


def folds(keys) -> np.ndarray:
    """Parity of the first hex digit of sha256("p19|amazon|<key>"): fixed and independent of every label."""
    return np.array([int(hashlib.sha256(f"p19|amazon|{k}".encode()).hexdigest()[0], 16) % 2 for k in keys], dtype=np.int64)


def year_names(year_group: np.ndarray, years: np.ndarray) -> list:
    out = []
    for g in range(year_group.max() + 1):
        ys = years[year_group == g]
        out.append(f"{ys.min()}-{FIRST_YEAR - 1}" if g == 0 else str(ys.min()))
    return out


_CACHE: list = []


def reviews() -> Reviews:
    if _CACHE:
        return _CACHE[0]
    rows = [json.loads(line) for line in open(REVIEWS)]
    answers = {s: {r["key"]: r["p"] for r in map(json.loads, open(ANSWERS / f"answers.{s}.jsonl")) if "p" in r} for s in CHEAP}
    rows = [r for r in rows if all(r["key"] in answers[s] for s in CHEAP)]
    keys = np.array([r["key"] for r in rows])
    years = np.array([r["year"] for r in rows])
    yg = np.where(years < FIRST_YEAR, 0, years - FIRST_YEAR + 1)
    out = Reviews(keys, np.array([float(r["rating"] >= 4) for r in rows]), {s: np.clip(np.array([answers[s][k] for k in keys], float), 0, 1) for s in CHEAP},
                  np.array([r["votes"] for r in rows], float), np.array([CATEGORIES.index(r["category"]) for r in rows]),
                  np.unique(yg, return_inverse=True)[1].astype(np.int64))
    out.years = years
    _CACHE.append(simulate(out) if REHEARSAL else out)
    return _CACHE[0]


def simulate(rev: Reviews) -> Reviews:
    """Rehearsal only: labels drawn from Jev's probabilities with a planted category effect and a planted dependence on the votes (much-voted
    reviews lean negative). Nothing here reads a real label; y is overwritten before any use."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 99]))
    p = np.clip(rev.p["jev"], 0.01, 0.99)
    v = np.log1p(rev.votes)
    logit = 1.3 * np.log(p / (1 - p)) + 0.4 + rng.normal(0, 0.6, len(p)) + np.array([0.3, -0.2, 0.0, -0.4])[rev.category] - 0.25 * (v - v.mean())
    out = Reviews(rev.keys, (rng.random(len(p)) < 1 / (1 + np.exp(-logit))).astype(float), rev.p, rev.votes, rev.category, rev.year_group)
    out.years = rev.years
    return out


@dataclass
class Query:
    """What p16_methods.Context needs, for one query; one label column, so every output reads column 0."""

    name: str
    A: sp.csr_matrix  # (N, K)
    AG: sp.csr_matrix
    cells: np.ndarray  # group key of G's cells
    outputs: list
    stream: int
    h: np.ndarray = None
    hG: np.ndarray = None

    def __post_init__(self):
        self.h = np.full(self.K, H) if self.h is None else self.h
        self.hG = np.full(self.K, H) if self.hG is None else self.hG

    @property
    def K(self) -> int:
        return self.A.shape[1]

    def truth(self, y: np.ndarray) -> np.ndarray:
        return np.asarray(self.A.T @ y).ravel()


def _grouped(codes: np.ndarray, weights: np.ndarray) -> sp.csr_matrix:
    """Row i -> its group, with influence weight_i / (sum of the weights in the group)."""
    totals = np.bincount(codes, weights=weights)
    return sp.csr_matrix((weights / totals[codes], (np.arange(len(codes)), codes)), shape=(len(codes), totals.size))


def queries(rev: Reviews) -> dict:
    N = rev.N
    ones = np.ones(N)
    one = sp.csr_matrix(np.full((N, 1), 1.0 / N))
    return {
        # R1: vote-weighted share of 4-5 star reviews per category
        "R1": Query("R1", _grouped(rev.category, rev.votes), _grouped(rev.category, ones), rev.category, list(CATEGORIES), 1),
        # R2: the same per review year (years before FIRST_YEAR pooled)
        "R2": Query("R2", _grouped(rev.year_group, rev.votes), _grouped(rev.year_group, ones), rev.year_group,
                    year_names(rev.year_group, rev.years), 1),
        # R3: unweighted share over all reviews (the control: every review weighs the same)
        "R3": Query("R3", one, one, np.zeros(N, np.int64), ["all"], 1),
    }


def strata(votes: np.ndarray) -> np.ndarray:
    """Vote stratum: 0 for 1 vote, 1 for 2-4, 2 for 5-19, 3 for 20-99, 4 for >= 100."""
    return np.searchsorted(np.array(STRATA[1:]), votes, side="right")


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        build()
    else:
        sys.exit(__doc__)
