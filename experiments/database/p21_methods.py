"""Phase 21 interval rules (experiments/database/protocol/p21.txt). Pure functions of arrays: no data files, no model calls.

Phase 16's estimate theta_k and variance V_k (p16_methods.common) do not change; each rule only turns one draw into an interval for each
output's share. Output k has rows L_k (n_k of them, influence a_ik), labelled rows (x_i = 1), inclusion probabilities pi_i and cross-fitted
predictions yhat_i.

    T    phase 16's interval (p16_methods.interval), unchanged
    D    the sure bound [sum a x y, sum a x y + sum a (1 - x)] where fewer than 5 rows are labelled; elsewhere T intersected with it
    F    T with V = max(V, Vt), Vt = sum a^2 (1 - pi)/pi q (1 - q), q = yhat clipped to [1/(n_k + 1), n_k/(n_k + 1)]
    W    Wilson's interval for p = theta with n* = p(1 - p)/V (z/t_df)^2 (Dean and Pagano); where the output has no labelled row of one
         label, V = 0 or p is 0 or 1, for the labelled rows' own share with Kish's effective size of those rows; W4 its Agresti-Coull
         form; FW W with V = max(V, Vt)
    E    T, except where fewer than 5 rows of the rarer observed label are labelled: the exact count interval (hypergeometric under equal
         pi, worst-case Poisson-binomial under unequal pi, the same given the pilot under G); E* on every output (equal pi only)
    B    T, except there: phase 18's betting sequence read after the labelled rows, in increasing U1 (uniform design only)

An empty interval (lo > hi) is a miss. The draw functions mirror phase 20's (p20_methods.draw_light, p17_methods.draw) and return what the
rules need besides: yhat, and G's pilot and second-stage probabilities; tests/test_p21.py checks that they return phase 20's numbers.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import hypergeom
from scipy.stats import t as student_t

import p16_methods as M
import p17_methods as M17
import p18_methods as M18
import p20_methods as M20

ALPHA = 0.05
Z = M.Z95
SWITCH = 5  # E and B replace T where fewer than SWITCH rows of the rarer observed label are labelled
SMALL = 5  # D gives the sure bound where fewer than SMALL rows of the output are labelled
BUCKETS = (16, 128, 1024, 8192, 1 << 20)  # sizes of the padded batches of the Poisson-binomial bound


# ---------------------------------------------------------------- draws: phase 20's, returning what the rules need besides

def two_stage_G(ctx, budget: float, U1: np.ndarray, U2: np.ndarray):
    """p20_methods.two_stage_G_light, unchanged, returning also the pilot's labelled set and the second stage's probabilities."""
    if ctx.C != 1:
        raise ValueError("one label column only")
    pi1 = M.PILOT * budget / ctx.N
    xi1 = U1 < pi1
    pi2 = np.empty(ctx.N)
    coef = {}
    wG = np.asarray(ctx.AG.multiply(ctx.AG) @ (1.0 / ctx.hG**2)).ravel()
    for j in (0, 1):
        train = ctx.folds[1 - j] & xi1
        coef[j] = M.calibrate(ctx.p[train], ctx.y[train], np.ones(train.sum()))
        rows = ctx.folds[j]
        s2 = M.shrunk_s2(ctx, train, *coef[j], rows)
        u = np.sqrt(wG[rows] * s2[:, 0])
        Nj = rows.sum()
        target = (budget * Nj / ctx.N - Nj * pi1) / (1 - pi1)
        pi2[rows] = M17.mixture(M.water_fill(u, target), target)
    xi = xi1 | (U2 < pi2)
    pi = 1 - (1 - pi1) * (1 - pi2)
    return xi, pi, M.fitted(ctx, coef), xi1, pi2


def draw_b(ctx, design: str, budget: float, U1: np.ndarray, U2: np.ndarray, pi_static=None, strata=None) -> dict:
    """p20_methods.draw_light for parts B1 and B2: theta, V, df, certain, xi, pi as phase 20, plus yhat (and xi1, pi2 under G)."""
    out = {}
    if design == "G":
        xi, pi, yhat, xi1, pi2 = two_stage_G(ctx, budget, U1, U2)
        out.update(xi1=xi1, pi2=pi2)
    elif design == "S":
        strata = M20.s_strata(ctx.p[:, 0]) if strata is None else strata
        pi = M20.s_pi(ctx.p[:, 0], budget) if pi_static is None else pi_static
        xi, pi, yhat = M20.s_stage(ctx, M20.s_draw(strata, budget, U1), pi)
    else:
        if pi_static is None:
            pi_static = M20.static_pi_light(ctx, design, budget)
        xi, pi, yhat = M.single_stage(ctx, pi_static, U1)
    theta, V = M.common(ctx, xi, pi, yhat)
    out.update(theta=theta, V=V, df=ctx.labelled(xi & (pi < 1)) - 1, certain=ctx.labelled(~xi) == 0, xi=xi, pi=pi, yhat=yhat[:, 0])
    return out


def draw_a(ctx, design: str, budget: float, U1: np.ndarray, U2: np.ndarray, pi_static=None) -> dict:
    """p17_methods.draw for part A: theta, V, df, certain, xi as phase 20, plus pi and yhat."""
    if design == "G":
        xi, pi, yhat = M17.two_stage_G(ctx, budget, U1, U2)
    else:
        xi, pi, yhat = M.single_stage(ctx, M17.static_pi(ctx, design, budget) if pi_static is None else pi_static, U1)
    theta, V = M.common(ctx, xi, pi, yhat)
    return dict(theta=theta, V=V, df=ctx.labelled(xi & (pi < 1)) - 1, certain=ctx.labelled(~xi) == 0, xi=xi, pi=pi, yhat=yhat[:, 0])


# ---------------------------------------------------------------- the outputs of a query

class Shape:
    """Memberships of a query's outputs (row, output, influence), the rows per output n_k, and each output's rows."""

    def __init__(self, ctx):
        coo = ctx.A.tocoo()
        self.row, self.col, self.a = coo.row.astype(np.int64), coo.col.astype(np.int64), coo.data.astype(np.float64)
        self.K = ctx.K
        self.n = np.bincount(self.col, minlength=self.K).astype(np.float64)
        self.qlo = 1.0 / (self.n[self.col] + 1)
        csc = ctx.A.tocsc()
        self._ptr, self._idx = csc.indptr, csc.indices

    def rows(self, k: int) -> np.ndarray:
        return self._idx[self._ptr[k]:self._ptr[k + 1]]


def counts(ctx, xi: np.ndarray, y: np.ndarray):
    """Per output: labelled rows, labelled rows with label 1, labelled rows with label 0."""
    x = xi.astype(np.float64)
    m = ctx.support @ x
    pos = ctx.support @ (x * y)
    return m, pos, m - pos


def sure_bound(ctx, xi: np.ndarray, y: np.ndarray):
    """[sum a x y, sum a x y + sum a (1 - x)] per output: it holds whatever the unlabelled rows are."""
    x = xi.astype(np.float64)
    lo = ctx.AT @ (x * y)
    return lo, lo + ctx.AT @ (1.0 - x)


# ---------------------------------------------------------------- D, F, W

def rule_D(T: tuple, sure: tuple, m: np.ndarray):
    """The sure bound where fewer than SMALL rows of the output are labelled; elsewhere T intersected with it."""
    small = m < SMALL
    return np.where(small, sure[0], np.maximum(T[0], sure[0])), np.where(small, sure[1], np.minimum(T[1], sure[1]))


def anticipated_variance(shape: Shape, yhat: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """Vt_k = sum over the output's rows of a_ik^2 (1 - pi_i)/pi_i q_ik (1 - q_ik), q_ik = yhat_i clipped to [1/(n_k + 1), n_k/(n_k + 1)]."""
    q = np.clip(yhat[shape.row], shape.qlo, 1 - shape.qlo)
    pr = pi[shape.row]
    w = np.divide(1 - pr, pr, out=np.zeros_like(pr), where=pr > 0)
    return np.bincount(shape.col, weights=shape.a**2 * w * q * (1 - q), minlength=shape.K)


def rule_F(theta, V, df, certain, Vt):
    return M.interval(theta, np.maximum(V, Vt), df, certain)


def kish(ctx, xi: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """Kish's effective size of each output's labelled rows: (sum a/pi)^2 / sum (a/pi)^2."""
    w = np.where(xi, 1.0 / np.maximum(pi, 1e-300), 0.0)
    s1 = ctx.AT @ w
    s2 = ctx.A2T @ (w * w)
    return np.divide(s1 * s1, s2, out=np.zeros_like(s1), where=s2 > 0)


def labelled_share(ctx, xi: np.ndarray, pi: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The labelled rows' own share of label 1, weighted by a/pi (Hajek): 0 where no labelled row has label 1, 1 where none has label 0."""
    w = np.where(xi, 1.0 / np.maximum(pi, 1e-300), 0.0)
    s1 = ctx.AT @ w
    return np.divide(ctx.AT @ (w * y), s1, out=np.full(len(s1), 0.5), where=s1 > 0)


def effective_size(theta, V, df, pos, neg, n_kish):
    """n* = p(1 - p)/V x (z/t_df)^2 (Dean and Pagano's factor) where pos > 0, neg > 0, V > 0 and 0 < p < 1; Kish's size otherwise. Returns
    (n*, whether the first branch applies)."""
    p = np.clip(theta, 0.0, 1.0)
    q = student_t.ppf(0.975, np.maximum(df, 1.0))
    ok = (pos > 0) & (neg > 0) & (V > 0) & (p > 0) & (p < 1)
    n_var = p * (1 - p) / np.where(ok, V, 1.0) * (Z / q) ** 2
    return np.where(ok, n_var, n_kish), ok


def score_interval(theta, n, form: str = "wilson"):
    """Wilson's interval (Franco et al. 2019, eq. 5) or its Agresti-Coull form (eq. 6) for p = theta clipped to [0, 1], X = p n; [0, 1] where
    n <= 0."""
    p = np.clip(theta, 0.0, 1.0)
    z2 = Z * Z
    good = n > 0
    nn = np.where(good, n, 1.0)
    centre = (p * nn + z2 / 2) / (nn + z2)
    if form == "wilson":
        half = Z * np.sqrt(nn) / (nn + z2) * np.sqrt(p * (1 - p) + z2 / (4 * nn))
    elif form == "ac":
        half = Z * np.sqrt(centre * (1 - centre) / (nn + z2))
    else:
        raise ValueError(form)
    return np.clip(np.where(good, centre - half, 0.0), 0, 1), np.clip(np.where(good, centre + half, 1.0), 0, 1)


def rule_W(theta, V, df, certain, pos, neg, n_kish, p_lab, form: str = "wilson", V_size=None):
    """W (form "wilson"), W4 (form "ac"); FW passes V_size = max(V, Vt) for the effective size. Where Kish's size is used, the share fed to
    the score interval is the labelled rows' own share p_lab (labelled_share), as Wilson's on a sample of those rows (settled in the
    rehearsal; p21.txt). The point where V = 0 and every row is labelled, [0, 1] where df < 1, as phase 16's interval."""
    n, ok = effective_size(theta, V if V_size is None else V_size, df, pos, neg, n_kish)
    lo, hi = score_interval(np.where(ok, theta, p_lab), n, form)
    point = certain & (V <= 0)
    undefined = (df < 1) & ~point
    p = np.clip(theta, 0.0, 1.0)
    return np.where(point, p, np.where(undefined, 0.0, lo)), np.where(point, p, np.where(undefined, 1.0, hi))


# ---------------------------------------------------------------- E: exact count intervals

def _last_true(pred, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Per item: the largest M in [lo, hi] with pred(items, M) true, for pred true up to some M and false after; lo - 1 where pred(lo) is
    false. pred(items, M) is evaluated on the index array items only."""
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
    """Per item: the smallest M in [lo, hi] with pred(items, M) true, for pred false up to some M and true after; hi + 1 where pred(hi) is
    false."""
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


def hypergeom_counts(n, m, s, alpha: float = ALPHA):
    """The counts M in [s, s + n - m] with P(S <= s | M) > alpha/2 and P(S >= s | M) > alpha/2, S hypergeometric (population n, M rows with
    the label, m drawn without replacement): the Clopper-Pearson form. Vectorised; returns (lo, hi), lo > hi when no count is kept."""
    n, m, s = (np.asarray(v, np.int64) for v in (n, m, s))
    a = alpha / 2
    up = lambda i, M_: hypergeom.cdf(s[i], n[i], M_, m[i]) > a  # noqa: E731  decreasing in M
    down = lambda i, M_: hypergeom.sf(s[i] - 1, n[i], M_, m[i]) > a  # noqa: E731  increasing in M
    return _first_true(down, s, s + n - m), _last_true(up, s, s + n - m)


class HypergeomCache:
    """hypergeom_counts with a cache over (n, m, s): the same triples recur across draws."""

    def __init__(self, alpha: float = ALPHA):
        self.alpha, self.store = alpha, {}

    def __call__(self, n, m, s):
        n, m, s = (np.asarray(v, np.int64) for v in (n, m, s))
        key = (n << 42) | (m << 21) | s
        uniq, inv = np.unique(key, return_inverse=True)
        missing = [u for u in uniq.tolist() if u not in self.store]
        if missing:
            u = np.array(missing, np.int64)
            lo, hi = hypergeom_counts(u >> 42, (u >> 21) & ((1 << 21) - 1), u & ((1 << 21) - 1), self.alpha)
            self.store.update(zip(missing, zip(lo.tolist(), hi.tolist())))
        pairs = np.array([self.store[u] for u in uniq.tolist()], np.int64).reshape(-1, 2)
        return pairs[inv, 0], pairs[inv, 1]


def _sum_below(p0: np.ndarray, u: np.ndarray, t: np.ndarray) -> np.ndarray:
    """P(S0 + S_k <= t) for k = 0..L (columns), per item (rows): S0 the number drawn among the probabilities p0 (K, 4), S_k among the first
    k of u (K, L), independent draws; t (K,) at most 4 (negative t gives 0). Elementary symmetric sums of the odds over prefixes."""
    K, L = u.shape
    tmax = int(max(t.max(initial=-1), 0))
    # distribution of S0 over 0..4
    d0 = np.zeros((K, 5))
    d0[:, 0] = 1.0
    for c in range(p0.shape[1]):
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
    for a in range(5):
        j = t - a  # P(S_k <= t - a)
        ok = j >= 0
        if not ok.any():
            continue
        jj = np.clip(j, 0, tmax)
        term = np.take_along_axis(below, jj[:, None, None].repeat(L + 1, axis=1), axis=2)[:, :, 0]
        out += np.where(ok[:, None], d0[:, a:a + 1] * term, 0.0)
    return np.minimum(out, 1.0)


def pb_counts(p0: np.ndarray, s: np.ndarray, u_asc: np.ndarray, u_len: np.ndarray, alpha: float = ALPHA):
    """The worst-case Poisson-binomial counts, per item. p0 (K, 4): the inclusion probabilities of the label's s labelled rows (padded with
    0); u_asc (K, L): the unlabelled rows' probabilities sorted ascending (u_len of them, padded with 0 on the right). The upper end is s plus
    the largest k <= u_len with P(S <= s) > alpha/2 when the unseen rows of the label are the k unlabelled rows with the smallest
    probabilities; the lower end s plus the smallest k <= u_len with P(S >= s) > alpha/2 when they are the k with the largest. Returns
    (lo, hi), lo > hi when no count is kept."""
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


def exact_unequal(shape: Shape, outs: np.ndarray, chosen_pos: np.ndarray, xi: np.ndarray, y: np.ndarray, prob: np.ndarray,
                  known: np.ndarray | None = None, alpha: float = ALPHA):
    """The worst-case Poisson-binomial count interval of the chosen label (positives where chosen_pos) for the outputs outs (each with
    fewer than 5 labelled rows of that label). prob: the probability with which each row was drawn; known: rows whose labels are given
    (G's pilot), counted outside the draw. Returns (lo, hi) counts per output in outs."""
    outs = np.asarray(outs, np.int64)
    if not len(outs):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    where = np.full(shape.K, -1, np.int64)
    where[outs] = np.arange(len(outs))
    c = where[shape.col]
    keep = c >= 0
    c, r = c[keep], shape.row[keep]
    lab = np.where(chosen_pos[outs][c], y[r] == 1, y[r] == 0)
    x = xi[r]
    kn = known[r] if known is not None else np.zeros(len(r), bool)
    Kt = len(outs)
    s1 = np.bincount(c, weights=(kn & lab).astype(float), minlength=Kt).astype(np.int64)
    # the label's rows drawn outside the known set: at most 4 per output
    m0 = x & lab & ~kn
    c0, p0v = c[m0], prob[r[m0]]
    order = np.argsort(c0, kind="stable")
    c0, p0v = c0[order], p0v[order]
    start = np.searchsorted(c0, np.arange(Kt))
    rank = np.arange(len(c0)) - start[c0]
    if len(rank) and rank.max() >= 4:
        raise ValueError("more than 4 labelled rows of the chosen label")
    p0 = np.zeros((Kt, 4))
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
    for size in BUCKETS:
        b = np.flatnonzero(~done & (u_len <= size))
        if not b.size:
            continue
        done[b] = True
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


# ---------------------------------------------------------------- B: phase 18's betting sequences read after the labelled rows

def crossed(ys: np.ndarray, ps: np.ndarray, m: np.ndarray, k: np.ndarray, n: int, p_mean: float, side: int, kinds=("y", "r"),
            alpha: float = ALPHA) -> np.ndarray:
    """Per ordering (rows of ys and ps, R x n, rows in labelling order): whether phase 18's capital (p18_methods.betting, unchanged) for "the
    output holds k rows with label 1" crosses log(2/a), a = alpha/len(kinds), within the first m steps, on one side: +1 the bets that the
    mean is above the candidate (they reject counts that are too small), -1 the bets that it is below (they reject counts that are too
    large). Each side's capital is monotone in k."""
    R = len(k)
    a = alpha / len(kinds)
    log_reject = np.log(2.0 / a)
    xs, mus = [], []
    for kind in kinds:
        if kind == "y":
            xs.append(ys)
            mus.append(k / n)
        elif kind == "r":
            xs.append((ys - ps + 1) / 2)
            mus.append((k / n - p_mean + 1) / 2)
        else:
            raise ValueError(kind)
    hit = np.zeros(R, bool)
    cap = [np.zeros(R) for _ in kinds]
    S = [np.zeros(R) for _ in kinds]
    Q = [np.zeros(R) for _ in kinds]
    for t in range(1, int(m.max(initial=0)) + 1):
        active = t <= m
        for j in range(len(kinds)):
            x_t = xs[j][:, t - 1]
            c = np.clip((n * mus[j] - S[j]) / (n - t + 1), 1e-9, 1 - 1e-9)
            lam = np.sqrt(2 * log_reject / ((0.25 + Q[j]) * np.log1p(t)))
            d = x_t - c
            if side > 0:
                cap[j] += np.log1p(np.minimum(lam, M18.KAPPA / c) * d)
            else:
                cap[j] += np.log1p(-np.minimum(lam, M18.KAPPA / (1 - c)) * d)
            S[j] = S[j] + x_t
            Q[j] = Q[j] + (x_t - (0.5 + S[j]) / (t + 1)) ** 2
            hit |= active & (cap[j] >= log_reject)
    return hit


def betting_counts(ys: np.ndarray, ps: np.ndarray, m: np.ndarray, p_mean: float, kinds=("y", "r"), alpha: float = ALPHA):
    """The counts kept by phase 18's betting sequences after m (R,) labelled rows, for R orderings of one output's n rows (ys, ps: R x n, rows
    in labelling order): an interval [lo, hi] (lo > hi when none is kept), the ends found by bisection on each side's capital, within
    [S_m, S_m + n - m] (the counts the labels seen allow). Every row labelled gives the exact count, as phase 18."""
    R, n = ys.shape
    m = np.asarray(m, np.int64)
    seen = np.where(m > 0, np.cumsum(ys, axis=1)[np.arange(R), np.maximum(m, 1) - 1], 0.0).astype(np.int64) if n else np.zeros(R, np.int64)
    lo_b, hi_b = seen, seen + (n - m)

    def below_ok(i, k):  # not rejected by the bets that the mean is below the candidate: true for small k
        return ~crossed(ys[i], ps[i], m[i], k.astype(float), n, p_mean, -1, kinds, alpha)

    def above_ok(i, k):  # not rejected by the bets that the mean is above the candidate: true for large k
        return ~crossed(ys[i], ps[i], m[i], k.astype(float), n, p_mean, +1, kinds, alpha)

    hi = _last_true(below_ok, lo_b, hi_b)
    lo = _first_true(above_ok, lo_b, hi_b)
    full = m >= n
    return np.where(full, seen, lo), np.where(full, seen, hi)


def betting_counts_grid(ys: np.ndarray, ps: np.ndarray, m: np.ndarray, p_mean: float, kinds=("y", "r"), alpha: float = ALPHA):
    """The same on the full grid of counts 0..n (for the tests)."""
    R, n = ys.shape
    lo, hi = np.empty(R, np.int64), np.empty(R, np.int64)
    for r in range(R):
        k = np.arange(n + 1, dtype=float)
        rr = np.zeros(n + 1, np.int64) + r
        mm = np.full(n + 1, m[r])
        ok = ~crossed(ys[rr], ps[rr], mm, k, n, p_mean, -1, kinds, alpha) & ~crossed(ys[rr], ps[rr], mm, k, n, p_mean, +1, kinds, alpha)
        seen = int(ys[r, :m[r]].sum())
        ok &= (k >= seen) & (k <= seen + n - m[r])
        if m[r] >= n:
            lo[r] = hi[r] = seen
        elif ok.any():
            lo[r], hi[r] = np.flatnonzero(ok)[0], np.flatnonzero(ok)[-1]
        else:
            lo[r], hi[r] = 1, 0
    return lo, hi
