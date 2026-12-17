"""Phase 24 (experiments/database/protocol/p24.txt): how much the paper's numbers rest on a few reviews, a lenient coverage line and
simulation noise, and a second reader for phase 23. Pure functions of arrays: no data files, no model calls.

Part A: Kish's effective number of rows of an output's weights and the shares its largest rows carry. Part B: which rows leaving out the
k most-voted reviews of each category removes. Part E: Cohen's kappa, Landis and Koch's bands, phase 23's shares and the bootstrap within
strata.
"""

from __future__ import annotations

import numpy as np

SEED = 20261216  # the freeze date (p24.txt)
PHASE = 24
PAPER_LINE = (0.93, 0.90)  # mean coverage over the outputs, 10th percentile over the outputs
STRICT_LINE = (0.94, 0.92)
KS = ("k1", "k10", "k1pct")  # part B; k0 (nothing removed) only reproduces the frozen cells
TOP = 0.01
READINGS = ("positive", "negative", "cant")
N_STRATA = {"C": 119, "U": 1243, "A": 14026}  # phase 23's strata in phase 16's 15,388 reviews
DRAW = {"C": 40, "U": 44, "A": 16}  # part E: 100 of phase 23's 300 items (119, 131, 50)


def rng_of(*stream: int) -> np.random.Generator:
    """Generator(PCG64(SeedSequence([20261216, 24, *stream])))."""
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, PHASE, *stream])))


# ---------------------------------------------------------------- A: how concentrated the weights are

def n_eff(a: np.ndarray) -> float:
    """Kish's effective number of rows, (sum a)^2 / sum a^2, over the rows with a > 0."""
    a = np.asarray(a, float)
    a = a[a > 0]
    return float(a.sum() ** 2 / (a * a).sum()) if a.size else 0.0


def top_count(n: int, frac: float = TOP) -> int:
    """The top 1% of n rows: max(1, floor(.01 n + .5))."""
    return max(1, int(np.floor(frac * n + 0.5)))


def top_share(a: np.ndarray, count: int | None = None) -> float:
    """The share of sum a carried by the `count` largest values (the top 1% of the rows with a > 0 by default)."""
    a = np.asarray(a, float)
    a = a[a > 0]
    if not a.size:
        return 0.0
    n = top_count(a.size) if count is None else count
    return float(np.sort(a)[::-1][:n].sum() / a.sum())


def column_measures(a: np.ndarray, pi: np.ndarray | None = None) -> dict:
    """Part A's label-free measures of one output's weights a (N,), and of QU's certain rows if pi is given."""
    a = np.asarray(a, float)
    rows = a > 0
    total = a[rows].sum()
    out = {"rows": int(rows.sum()), "n_eff": n_eff(a), "largest": float(a.max() / total) if total > 0 else 0.0,
           "top1pct_rows": top_count(int(rows.sum())), "top1pct": top_share(a)}
    if pi is not None:
        certain = rows & (pi >= 1)
        out.update(certain_rows=int(certain.sum()), certain_share=float(a[certain].sum() / total) if total > 0 else 0.0)
    return out


# ---------------------------------------------------------------- B: leave the most-voted reviews out

def k_of(name: str, n: int) -> int:
    """k for a category of n reviews: k0 0, k1 1, k10 10, k1pct the top 1%."""
    if name == "k1pct":
        return top_count(n)
    return {"k0": 0, "k1": 1, "k10": 10}[name]


def removed(votes: np.ndarray, category: np.ndarray, name: str) -> np.ndarray:
    """Rows removed: in each category the k rows with the most votes, ties broken by row order (the earlier row goes first)."""
    votes, category = np.asarray(votes, float), np.asarray(category)
    out = np.zeros(len(votes), bool)
    for c in np.unique(category):
        rows = np.flatnonzero(category == c)
        k = min(k_of(name, len(rows)), len(rows))
        if k:
            order = rows[np.lexsort((rows, -votes[rows]))]
            out[order[:k]] = True
    return out


# ---------------------------------------------------------------- E: two readers

def table(r1, r2, cats=READINGS) -> np.ndarray:
    """The 3 x 3 table of two readers' answers (rows: reader 1)."""
    t = np.zeros((len(cats), len(cats)), np.int64)
    index = {c: i for i, c in enumerate(cats)}
    for a, b in zip(r1, r2):
        t[index[a], index[b]] += 1
    return t


def kappa(t: np.ndarray) -> float:
    """Cohen's kappa of a square table: (p_o - p_e) / (1 - p_e); nan if p_e = 1."""
    t = np.asarray(t, float)
    n = t.sum()
    if n <= 0:
        return float("nan")
    po = np.trace(t) / n
    pe = float((t.sum(axis=1) * t.sum(axis=0)).sum() / n**2)
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def band(k: float) -> str:
    """Landis and Koch's bands, as p24.txt reads them: at most .40 fair or worse; .41-.60 moderate; .61-.80 substantial; above .80 almost
    perfect."""
    if not np.isfinite(k):
        return "not defined"
    if k <= 0.40:
        return "fair or worse"
    if k <= 0.60:
        return "moderate"
    if k <= 0.80:
        return "substantial"
    return "almost perfect"


def side(stratum: str, label: int, reading: str) -> str:
    """Phase 23's reading of one item: on a disagreement "label", "Jev" or "cant"; on an agreement "both", "neither" or "cant"."""
    if reading == "cant":
        return "cant"
    r = 1 if reading == "positive" else 0
    if stratum == "A":
        return "both" if r == label else "neither"
    return "label" if r == label else "Jev"


def combined(sides_C: list, sides_U: list, name: str) -> float:
    """Phase 23's share over the 1,362 disagreements: (119 s_C + 1,243 s_U) / 1,362."""
    sC = np.mean([s == name for s in sides_C]) if sides_C else float("nan")
    sU = np.mean([s == name for s in sides_U]) if sides_U else float("nan")
    return float((N_STRATA["C"] * sC + N_STRATA["U"] * sU) / (N_STRATA["C"] + N_STRATA["U"]))


def bootstrap_indices(strata: np.ndarray, rng: np.random.Generator, draws: int) -> np.ndarray:
    """(draws, n) item indices resampled with replacement within each stratum (each stratum keeps its size)."""
    strata = np.asarray(strata)
    out = np.empty((draws, len(strata)), np.int64)
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        out[:, idx] = idx[rng.integers(0, len(idx), size=(draws, len(idx)))]
    return out


def summary(x: np.ndarray) -> dict:
    """Monte Carlo summary of resampled values: standard deviation and the 2.5th and 97.5th percentiles."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not x.size:
        return {"se": None, "lo": None, "hi": None}
    return {"se": float(x.std(ddof=1)) if x.size > 1 else 0.0, "lo": float(np.quantile(x, 0.025)), "hi": float(np.quantile(x, 0.975))}
