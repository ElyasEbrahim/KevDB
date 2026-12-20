"""Reliable aggregates from a cheap model plus a few human labels, spent on the rows the query's answer depends on.

A cheap model has answered every row with a probability p; a person labels some rows. The labels correct the model's answers,
so each estimate is unbiased against the human labels whatever the model's bias, and comes with a 95% interval. Which rows
get a label decides how many labels are needed. A row is chosen with a probability proportional to its influence on the
query's outputs (its weight divided by its group's total, summed over the groups it counts in) times the model's
uncertainty sqrt(p(1 - p)). A row whose chance would reach one this way is labelled for certain, and a fifth of the rest
of the budget is spread uniformly over the other rows, so that no row's chance is negligible, even where the model is
confidently wrong.

Measured on phase 16's 15,388 movie reviews (re-measured with this rule after phase 17, post hoc): for per-group shares,
uniform or confidence-only sampling needs 4.6 to 5.9 times its labels for the same error, and up to 18 times when a join
repeats rows heavily; on phase 17's citation-weighted shares of 17,797 arXiv papers, 10 to 12 times. Spending part of the
budget on a human pilot to locate the errors did not do better than the model's uncertainty, so there is no pilot stage.
See experiments/database/README.md, "Phase 16" and "Phase 17", and docs/allocation.md.

The interval is phase 16's Student's t interval, except on an output whose rows count equally (an unweighted count or share)
with fewer than five labelled rows of its rarer label. There the t interval can miss far more often than 5% (in phase 21,
under this design, it covered the worst tenth of such groups as little as 54% of the time), so the interval is phase 21's
exact interval for that label's count: the hypergeometric one when every row of the output had the same inclusion
probability, otherwise the worst case over which unlabelled rows carry the label. It met phase 16's coverage line on such
groups under all five designs phase 21 tried (worst tenth at least 98.3% under this one). On a weighted output (a share whose
rows carry unequal weights) no exact interval exists, and phase 21 found the t interval under-covers there too (DecideBench's
vote-weighted shares per review year); there the interval is phase 21's variance floor: the t interval with the variance never
below what it would be if each unlabelled row's label were a coin with the model's corrected probability. It repaired those
shares with four of five models, at 1.3 to 1.8 times the t interval's width (1.1 to 2.6 times where the t interval already
held). See experiments/database/README.md, "Phase 21".

    plan = allocation.plan(con, "reviews", key="id", p="p", group="movie", budget=2000)
    plan.rows()                       # the rows to label: key, p, inclusion_probability (a pyarrow table)
    plan.estimate({key: label, ...})  # per group: estimate, low, high, labelled, rows, interval (a pyarrow table)

Outputs are shares: sum(weight x label) / sum(weight) over the rows of each group (weight 1 unless `weight` is given).
`group` may be a list column, so that a row counts in several groups, as when a join repeats it.
Only the rows the plan chose may be labelled and used; every one of them must be labelled.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Mapping

import duckdb
import numpy as np
import pyarrow as pa

MIX = 0.2  # share of the budget spread uniformly over the rows that are not labelled for certain
SWITCH = 5  # the exact count interval replaces the t interval where fewer than SWITCH labelled rows carry the rarer label
FLOOR = True  # weighted outputs get phase 21's variance floor, V = max(V, Vt); False gives them the t interval
BUCKETS = (16, 128, 1024, 8192, 1 << 20)  # outputs batched by their number of unlabelled rows, for the Poisson-binomial bound
CELLS = 1 << 21  # at most this many padded entries per batch


def folds(keys: list, salt: str = "kevdb:") -> np.ndarray:
    """Each row's fold for the cross-fitted correction: parity of the first hex digit of sha256(salt + key)."""
    return np.array([int(hashlib.sha256(f"{salt}{k}".encode()).hexdigest()[0], 16) % 2 for k in keys], dtype=np.int64)


def water_fill(u: np.ndarray, target: float) -> np.ndarray:
    """pi_i = min(1, lam u_i) with sum pi = target; rows with u_i = 0 get 0."""
    u = np.asarray(u, float)
    pi = np.zeros_like(u)
    positive = u > 0
    if target <= 0 or not positive.any():
        return pi
    if target >= positive.sum():
        pi[positive] = 1.0
        return pi
    capped = np.zeros_like(positive)
    while True:
        free = positive & ~capped
        lam = (target - capped.sum()) / u[free].sum()
        now = positive & (lam * u >= 1.0)
        if (now == capped).all():
            break
        capped = now
    pi[capped] = 1.0
    pi[free] = lam * u[free]
    return pi


def mixture(filled: np.ndarray, target: float) -> np.ndarray:
    """(1 - MIX) filled + MIX target / n, except that the rows the water-filling capped keep pi = 1 and the uniform part goes to
    the others. Phase 17 of experiments/database: with heavy-tailed weights, mixing every row kept the most influential ones
    below certainty and the 95% intervals covered too rarely."""
    cap = filled >= 1.0
    if not cap.any():
        return (1 - MIX) * filled + MIX * target / len(filled)
    out = np.ones_like(filled)
    rest = ~cap
    if rest.any():
        out[rest] = (1 - MIX) * filled[rest] + MIX * (target - cap.sum()) / rest.sum()
    return out


def _line(p: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """Weighted least squares y = alpha + beta p; fewer than 10 rows or no spread in p gives the identity."""
    if len(p) < 10:
        return 0.0, 1.0
    pm, ym = np.average(p, weights=w), np.average(y, weights=w)
    sxx = np.sum(w * (p - pm) ** 2)
    if sxx <= 1e-12:
        return 0.0, 1.0
    beta = np.sum(w * (p - pm) * (y - ym)) / sxx
    return float(ym - beta * pm), float(beta)


def interval(theta: np.ndarray, V: np.ndarray, df: np.ndarray, certain: np.ndarray, level: float = 0.95):
    """theta +- t sqrt(V), t the Student's t quantile with df degrees of freedom, clipped to [0, 1]. V = 0 gives the point only if
    every row of the output was labelled (`certain`); otherwise V = 0, or V > 0 with df < 1, gives [0, 1]."""
    from scipy.stats import t as student_t

    df = np.asarray(df, float)
    q = np.where(df >= 1, student_t.ppf(1 - (1 - level) / 2, np.maximum(df, 1)), np.inf)
    with np.errstate(invalid="ignore"):
        half = np.where(V > 0, q * np.sqrt(V), np.where(certain, 0.0, np.inf))
    return np.clip(theta - half, 0, 1), np.clip(theta + half, 0, 1)


# ---------------------------------------------------------------- exact count intervals (phase 21's rule E)
# Ported from experiments/database/p21_methods.py, which stays the reference: tests/test_allocation.py checks that they agree.

def _last_true(pred, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Per item: the largest M in [lo, hi] with pred(items, M) true, for pred true up to some M and false after; lo - 1 where
    pred(lo) is false. pred(items, M) is evaluated on the index array items only."""
    lo, hi = np.asarray(lo, np.int64), np.asarray(hi, np.int64)
    items = np.arange(len(lo))
    out = np.empty(len(lo), np.int64)
    if not len(lo):
        return out
    top = pred(items, hi)
    out[top] = hi[top]
    work = ~top
    if work.any():
        w = items[work]
        bottom = pred(w, lo[w])
        out[w[~bottom]] = lo[w[~bottom]] - 1
        work[w[~bottom]] = False
    L, H = lo.copy(), hi.copy()  # pred(L) true, pred(H) false on work
    while True:
        w = np.flatnonzero(work & (H - L > 1))
        if not w.size:
            break
        mid = (L[w] + H[w]) // 2
        ok = pred(w, mid)
        L[w[ok]] = mid[ok]
        H[w[~ok]] = mid[~ok]
    out[work] = L[work]
    return out


def _first_true(pred, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Per item: the smallest M in [lo, hi] with pred(items, M) true, for pred false up to some M and true after; hi + 1 where
    pred(hi) is false."""
    lo, hi = np.asarray(lo, np.int64), np.asarray(hi, np.int64)
    items = np.arange(len(lo))
    out = np.empty(len(lo), np.int64)
    if not len(lo):
        return out
    bottom = pred(items, lo)
    out[bottom] = lo[bottom]
    work = ~bottom
    if work.any():
        w = items[work]
        top = pred(w, hi[w])
        out[w[~top]] = hi[w[~top]] + 1
        work[w[~top]] = False
    L, H = lo.copy(), hi.copy()  # pred(L) false, pred(H) true on work
    while True:
        w = np.flatnonzero(work & (H - L > 1))
        if not w.size:
            break
        mid = (L[w] + H[w]) // 2
        ok = pred(w, mid)
        H[w[ok]] = mid[ok]
        L[w[~ok]] = mid[~ok]
    out[work] = H[work]
    return out


def hypergeom_counts(n, m, s, alpha: float = 0.05):
    """The counts M in [s, s + n - m] with P(S <= s | M) > alpha/2 and P(S >= s | M) > alpha/2, S hypergeometric (population n,
    M rows with the label, m drawn without replacement): the Clopper-Pearson form. Vectorised; returns (lo, hi), lo > hi when no
    count is kept."""
    from scipy.stats import hypergeom

    n, m, s = (np.asarray(v, np.int64) for v in (n, m, s))
    a = alpha / 2

    def up(i, M_):  # decreasing in M
        return hypergeom.cdf(s[i], n[i], M_, m[i]) > a

    def down(i, M_):  # increasing in M
        return hypergeom.sf(s[i] - 1, n[i], M_, m[i]) > a

    return _first_true(down, s, s + n - m), _last_true(up, s, s + n - m)


def _sum_below(p0: np.ndarray, u: np.ndarray, t: np.ndarray) -> np.ndarray:
    """P(S0 + S_k <= t) for k = 0..L (columns), per item (rows): S0 the number drawn among the probabilities p0 (K, w), S_k among
    the first k of u (K, L), independent draws; t (K,) at most w (negative t gives 0). Elementary symmetric sums of the odds over
    prefixes."""
    K, L = u.shape
    width = p0.shape[1]
    tmax = int(max(t.max(initial=-1), 0))
    # distribution of S0 over 0..width
    d0 = np.zeros((K, width + 1))
    d0[:, 0] = 1.0
    for c in range(width):
        pc = p0[:, c:c + 1]
        d0 = d0 * (1 - pc) + np.concatenate([np.zeros((K, 1)), d0[:, :-1]], axis=1) * pc
    odds = u / (1 - np.minimum(u, 1 - 1e-15))
    logprod = np.concatenate([np.zeros((K, 1)), np.cumsum(np.log1p(-np.minimum(u, 1 - 1e-15)), axis=1)], axis=1)  # (K, L + 1)
    e = [np.ones((K, L + 1))]
    for j in range(1, tmax + 1):
        prev = e[-1]
        cur = np.zeros((K, L + 1))
        cur[:, 1:] = np.cumsum(odds * prev[:, :-1], axis=1)
        e.append(cur)
    # P(S_k <= j) for j = 0..tmax
    cum = np.cumsum(np.stack(e, axis=2), axis=2)  # (K, L + 1, tmax + 1)
    below = np.exp(logprod)[:, :, None] * cum
    out = np.zeros((K, L + 1))
    for a in range(width + 1):
        j = t - a  # P(S_k <= t - a)
        ok = j >= 0
        if not ok.any():
            continue
        jj = np.clip(j, 0, tmax)
        term = np.take_along_axis(below, jj[:, None, None].repeat(L + 1, axis=1), axis=2)[:, :, 0]
        out += np.where(ok[:, None], d0[:, a:a + 1] * term, 0.0)
    return np.minimum(out, 1.0)


def pb_counts(p0: np.ndarray, s: np.ndarray, u_asc: np.ndarray, u_len: np.ndarray, alpha: float = 0.05):
    """The worst-case Poisson-binomial counts, per item. p0 (K, SWITCH - 1): the inclusion probabilities of the label's s labelled
    rows (padded with 0); u_asc (K, L): the unlabelled rows' probabilities sorted ascending (u_len of them, padded with 0 on the
    right). The upper end is s plus the largest k <= u_len with P(S <= s) > alpha/2 when the unseen rows of the label are the k
    unlabelled rows with the smallest probabilities; the lower end s plus the smallest k <= u_len with P(S >= s) > alpha/2 when they
    are the k with the largest. Returns (lo, hi), lo > hi when no count is kept."""
    a = alpha / 2
    K, L = u_asc.shape
    cols = np.arange(L + 1)[None, :]
    valid = cols <= u_len[:, None]
    up = _sum_below(p0, u_asc, s)  # P(S <= s) after k smallest, non-increasing in k
    k_hi = (valid & (up > a)).sum(axis=1) - 1
    # descending prefixes: the u_len real entries reversed, then the padding
    idx = u_len[:, None] - 1 - np.arange(L)[None, :]
    u_desc = np.where(idx >= 0, np.take_along_axis(u_asc, np.clip(idx, 0, max(L - 1, 0)), axis=1), 0.0) if L else u_asc
    below = _sum_below(p0, u_desc, s - 1)  # P(S <= s - 1) after k largest
    reach = np.where(s[:, None] > 0, 1.0 - below, 1.0)  # P(S >= s), non-decreasing in k
    k_lo = (valid & ~(reach > a)).sum(axis=1)  # the first k with P(S >= s) > a; u_len + 1 if none
    return s + k_lo, s + k_hi


def exact_unequal(row: np.ndarray, col: np.ndarray, K: int, outs: np.ndarray, chosen_pos: np.ndarray, xi: np.ndarray, y: np.ndarray,
                  prob: np.ndarray, known: np.ndarray | None = None, alpha: float = 0.05):
    """The worst-case Poisson-binomial count interval of the chosen label (positives where chosen_pos, per output) for the outputs outs,
    each with fewer than SWITCH labelled rows of that label. row, col: the (row, output) memberships, each row at most once per output;
    prob: the probability with which each row was drawn; known: rows whose labels are given whatever the draw (labelled for certain),
    counted outside it. Returns (lo, hi) counts per output in outs."""
    outs = np.asarray(outs, np.int64)
    if not len(outs):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    where = np.full(K, -1, np.int64)
    where[outs] = np.arange(len(outs))
    c = where[col]
    keep = c >= 0
    c, r = c[keep], row[keep]
    lab = np.where(chosen_pos[outs][c], y[r] == 1, y[r] == 0)
    x = xi[r]
    kn = known[r] if known is not None else np.zeros(len(r), bool)
    Kt = len(outs)
    s1 = np.bincount(c, weights=(kn & lab).astype(float), minlength=Kt).astype(np.int64)
    # the label's rows drawn outside the known set: fewer than SWITCH per output
    m0 = x & lab & ~kn
    c0, p0v = c[m0], prob[r[m0]]
    order = np.argsort(c0, kind="stable")
    c0, p0v = c0[order], p0v[order]
    start = np.searchsorted(c0, np.arange(Kt))
    rank = np.arange(len(c0)) - start[c0]
    if len(rank) and rank.max() >= SWITCH - 1:
        raise ValueError(f"more than {SWITCH - 1} labelled rows of the chosen label")
    p0 = np.zeros((Kt, SWITCH - 1))
    p0[c0, rank] = p0v
    s2 = np.bincount(c0, minlength=Kt).astype(np.int64)
    # the unlabelled rows, sorted by probability within each output
    mu = ~x & ~kn
    cu, pu = c[mu], prob[r[mu]]
    order = np.lexsort((pu, cu))
    cu, pu = cu[order], pu[order]
    u_len = np.bincount(cu, minlength=Kt).astype(np.int64)
    ustart = np.concatenate([[0], np.cumsum(u_len)[:-1]])
    lo = np.empty(Kt, np.int64)
    hi = np.empty(Kt, np.int64)
    done = np.zeros(Kt, bool)
    for size in BUCKETS + (int(u_len.max()),):  # the last pass takes the outputs larger than every bucket
        todo = np.flatnonzero(~done & (u_len <= size))
        if not todo.size:
            continue
        done[todo] = True
        for b in np.array_split(todo, -(-len(todo) * (int(u_len[todo].max()) + 1) // CELLS)):  # the padding does not change the bound
            L = int(u_len[b].max())
            u = np.zeros((len(b), L))
            if L:
                rows_b = np.repeat(np.arange(len(b)), u_len[b])
                cols_b = np.arange(int(u_len[b].sum())) - np.repeat(np.concatenate([[0], np.cumsum(u_len[b])[:-1]]), u_len[b])
                u[rows_b, cols_b] = pu[np.repeat(ustart[b], u_len[b]) + cols_b]
            lo[b], hi[b] = pb_counts(p0[b], s2[b], u, u_len[b], alpha)
    return s1 + lo, s1 + hi


def count_to_share(lo: np.ndarray, hi: np.ndarray, n: np.ndarray, chosen_pos: np.ndarray):
    """A count interval of the chosen label to an interval for the share of label 1."""
    return np.where(chosen_pos, lo / n, (n - hi) / n), np.where(chosen_pos, hi / n, (n - lo) / n)


@dataclass
class Plan:
    """Which rows to label, with each row's inclusion probability, and how to turn their labels into estimates."""

    keys: list
    p: np.ndarray  # the cheap model's probability per row
    outputs: list  # the groups (or ["all"])
    member_row: np.ndarray  # one entry per (row, output) membership
    member_output: np.ndarray
    influence: np.ndarray  # weight / total weight of the output, per membership
    pi: np.ndarray  # inclusion probability per row
    chosen: np.ndarray  # rows to label
    fold: np.ndarray
    _index: dict = field(default_factory=dict, repr=False)

    def _sum(self, z: np.ndarray, squared: bool = False) -> np.ndarray:
        a = self.influence**2 if squared else self.influence
        return np.bincount(self.member_output, weights=a * z[self.member_row], minlength=len(self.outputs))

    def _count(self, mask: np.ndarray) -> np.ndarray:
        return np.bincount(self.member_output, weights=mask[self.member_row].astype(float), minlength=len(self.outputs))

    def rows(self) -> pa.Table:
        """The rows to label, with the model's probability and the row's inclusion probability."""
        at = np.flatnonzero(self.chosen)
        return pa.table({"key": [self.keys[i] for i in at], "p": self.p[at], "inclusion_probability": self.pi[at]})

    def _memberships(self):
        """The distinct (output, row) pairs with positive influence (a row listed twice in a group counts once, with its influences
        summed), as (col, row, a), and per output the number of such rows n and whether its rows count equally (equal)."""
        N, K = len(self.keys), len(self.outputs)
        pairs, at = np.unique(self.member_output * N + self.member_row, return_inverse=True)
        a = np.bincount(at, weights=self.influence)  # per (output, row): the row's influence on the output
        keep = a > 0
        col, row, a = pairs[keep] // N, pairs[keep] % N, a[keep]
        n = np.bincount(col, minlength=K)
        amin, amax = np.full(K, np.inf), np.zeros(K)
        np.minimum.at(amin, col, a)
        np.maximum.at(amax, col, a)
        return col, row, a, n, amax - amin <= 1e-12 * amax

    def _floor(self, yhat: np.ndarray):
        """Phase 21's rule F: per output, whether its rows carry unequal weights (weighted), and the variance floor
        Vt = sum over its rows of a^2 (1 - pi)/pi q (1 - q), q = yhat clipped to [1/(n + 1), n/(n + 1)]
        (experiments/database/p21_methods.anticipated_variance)."""
        col, row, a, n, equal = self._memberships()
        K = len(self.outputs)
        qlo = 1.0 / (n[col] + 1)
        q = np.clip(yhat[row], qlo, 1 - qlo)
        pr = self.pi[row]
        w = np.divide(1 - pr, pr, out=np.zeros_like(pr), where=pr > 0)
        Vt = np.bincount(col, weights=a**2 * w * q * (1 - q), minlength=K)
        return (n > 0) & ~equal, Vt

    def _exact(self, y: np.ndarray, alpha: float):
        """Phase 21's rule E: per output, whether the exact count interval replaces the t interval, and its ends as shares.

        It applies to an output whose rows count equally (rows of weight 0 count in no output; a row listed twice in a group counts
        twice) and whose labelled rows are 0 or 1, where fewer than SWITCH labelled rows carry the rarer observed label (positives on
        a tie). The interval is for that label's count, divided by the output's rows: the hypergeometric one when every row of the
        output had the same inclusion probability, otherwise the worst-case Poisson-binomial bound, with the rows labelled for
        certain counted as known."""
        K = len(self.outputs)
        col, row, a, n, equal = self._memberships()
        x, yr = self.chosen[row], y[row]
        odd = np.bincount(col, weights=(x & (yr != 0) & (yr != 1)).astype(float), minlength=K) > 0
        m = np.bincount(col, weights=x.astype(float), minlength=K).astype(np.int64)
        pos = np.bincount(col, weights=(x & (yr == 1)).astype(float), minlength=K).astype(np.int64)
        neg = m - pos
        s = np.minimum(pos, neg)
        fires = (n > 0) & equal & ~odd & (s < SWITCH)
        chosen_pos = pos <= neg
        pmin, pmax = np.full(K, np.inf), np.full(K, -np.inf)
        np.minimum.at(pmin, col, self.pi[row])
        np.maximum.at(pmax, col, self.pi[row])
        lo, hi = np.zeros(K, np.int64), np.zeros(K, np.int64)
        equal = fires & (pmin == pmax)
        if equal.any():
            lo[equal], hi[equal] = hypergeom_counts(n[equal], m[equal], s[equal], alpha)
        unequal = np.flatnonzero(fires & ~equal)
        if unequal.size:
            lo[unequal], hi[unequal] = exact_unequal(row, col, K, unequal, chosen_pos, self.chosen, y, self.pi,
                                                     self.chosen & (self.pi >= 1), alpha)
        low, high = count_to_share(lo, hi, np.maximum(n, 1), chosen_pos)
        return fires, low, high

    def estimate(self, labels: Mapping[Any, Any], level: float = 0.95) -> pa.Table:
        """labels: key -> 0/1 for every chosen row (other keys are ignored). One row per output: estimate, low, high, labelled, rows,
        interval.

        interval says which interval the output got: "t", phase 16's Student's t interval around the estimate; "exact", phase
        21's exact interval for the count of its rarer label, where fewer than SWITCH labelled rows carry that label and the
        output's rows count equally (an unweighted count or share); or "floor", on an output whose rows carry unequal weights,
        phase 21's variance floor: the t interval with the variance raised to at least Vt (see _floor), never narrower than
        the t interval. The exact interval does not use the model, so the estimate may
        lie outside it; it is empty (low > high) when no count is consistent with the labels at this level, which can happen only
        under unequal inclusion probabilities, and in at most 1 - level of draws, since it is then a miss."""
        chosen = np.flatnonzero(self.chosen)
        missing = [self.keys[i] for i in chosen if self.keys[i] not in labels]
        if missing:
            raise KeyError(f"{len(missing)} chosen rows have no label, e.g. {missing[:3]}; label every chosen row")
        y = np.zeros(len(self.keys))
        y[chosen] = [float(labels[self.keys[i]]) for i in chosen]
        x = self.chosen
        yhat = np.empty(len(self.keys))
        for j in (0, 1):  # cross-fitting: a row's calibration line uses only the labels of the other fold
            train = x & (self.fold == 1 - j)
            alpha, beta = _line(self.p[train], y[train], 1.0 / self.pi[train])
            rows = self.fold == j
            yhat[rows] = alpha + beta * self.p[rows]
        res = y - yhat
        theta = self._sum(yhat + np.where(x, res / self.pi, 0.0))
        V = self._sum(np.where(x, res**2 * (1 - self.pi) / self.pi**2, 0.0), squared=True)
        df = self._count(x & (self.pi < 1)) - 1
        weighted, Vt = self._floor(yhat)
        weighted &= FLOOR
        low, high = interval(theta, np.where(weighted, np.maximum(V, Vt), V), df, self._count(~x) == 0, level)
        exact, exact_low, exact_high = self._exact(y, round(1 - level, 12))  # 1 - 0.95 is 0.050000000000000044 unrounded
        low, high = np.where(exact, exact_low, low), np.where(exact, exact_high, high)
        return pa.table({"output": [str(o) for o in self.outputs], "estimate": theta, "low": low, "high": high,
                         "labelled": self._count(x).astype(np.int64), "rows": self._count(np.ones_like(x)).astype(np.int64),
                         "interval": np.where(exact, "exact", np.where(weighted, "floor", "t")).tolist()})


def plan(con: duckdb.DuckDBPyConnection, table: str, *, key: str, p: str, budget: float, group: str | None = None,
         weight: str | None = None, h: float | Mapping[Any, float] | None = None, seed: int = 0,
         uniforms: np.ndarray | None = None, salt: str = "kevdb:") -> Plan:
    """Choose about `budget` rows of `table` to label.

    table   a table or view, or a parenthesised query
    key     a unique key per row; p the cheap model's probability (a column, or a SQL function call such as kev_noul(...))
    group   optional: the GROUP BY column, or a list column when a row counts in several groups (as through a join)
    weight  optional: a non-negative weight per row (a measure, or the number of output rows a join makes of the row)
    h       optional: the 95% half-width each output should reach, to favour some outputs; equal for all by default
    These arguments are SQL expressions evaluated on `table` and inserted as written: do not pass untrusted text.
    Rows whose weight is 0 or whose group is NULL count in no output but keep the uniform fifth of the budget; leave them
    out of `table` if they are not part of the query. `uniforms` replaces the random draw (one number in [0, 1) per row)."""
    columns = [f"{key} AS k", f"{p} AS p", f"{group} AS g" if group else "NULL AS g", f"{weight} AS w" if weight else "1.0 AS w"]
    fetched = con.execute(f"SELECT {', '.join(columns)} FROM {table}").fetchall()
    keys = [r[0] for r in fetched]
    if len(set(keys)) != len(keys):
        raise ValueError("key is not unique")
    if any(r[1] is None for r in fetched):
        raise ValueError("p is NULL for some rows: the cheap model must answer every row")
    probs = np.array([r[1] for r in fetched], float)
    w = np.array([r[3] for r in fetched], float)
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("weight must be a non-negative number on every row")
    member_row, names = [], []
    for i, (_, _, g, _) in enumerate(fetched):
        for member in (g if isinstance(g, list) else [g]) if group else ["all"]:
            if member is not None:
                member_row.append(i)
                names.append(member)
    outputs = sorted(set(names), key=lambda v: (str(type(v)), v))
    index = {o: k for k, o in enumerate(outputs)}
    member_row = np.array(member_row, np.int64)
    member_output = np.array([index[n] for n in names], np.int64)
    totals = np.bincount(member_output, weights=w[member_row], minlength=len(outputs))
    influence = np.divide(w[member_row], totals[member_output], out=np.zeros(len(member_row)), where=totals[member_output] > 0)
    if h is None:
        hk = np.ones(len(outputs))
    elif isinstance(h, Mapping):
        hk = np.array([float(h[o]) for o in outputs])
    else:
        hk = np.full(len(outputs), float(h))
    N = len(keys)
    reach = np.sqrt(np.bincount(member_row, weights=influence**2 / hk[member_output] ** 2, minlength=N))
    score = reach * np.sqrt(probs * (1 - probs))
    fold = folds(keys, salt)
    pi = np.empty(N)
    for j in (0, 1):  # each fold carries its share of the budget
        rows = fold == j
        target = budget * rows.sum() / N
        pi[rows] = mixture(water_fill(score[rows], target), target)
    u = np.random.default_rng(seed).random(N) if uniforms is None else np.asarray(uniforms, float)
    return Plan(keys, probs, outputs, member_row, member_output, influence, pi, u < pi, fold)
