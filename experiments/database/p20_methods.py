"""Phase 20 methods (experiments/database/protocol/p20.txt) beyond phases 16-18's, which are imported unchanged. Pure functions of arrays: no
data files, no model calls.

    S      the study's calibration sample used as a design: budget // 5 texts drawn without replacement from each of five fifths of the tier
           ordered by the model's probability (decide-sql's calibration.stratified_sample), pi = draws / size of the fifth
    MB     DecideSQL's model-based answer: a Platt map fit on S's labels (decide-sql's calibration.platt, ported), labelled texts at their
           labels, counts sum(v) with intervals sum(v) +- 1.96 sqrt(sum over unlabelled q (1 - q)) (DecideSQL's p_count and p_var)
    late   DecideSQL's late rule for HAVING: member iff P(count >= k) > .5 with independent decisions (decide-sql's lineage.pb_tail), here by
           an exact tree of truncated convolutions over each group's events
    having membership decided by an interval for a group's share: member if n lo > k - 1, not a member if n hi < k, otherwise undecided

    python experiments/database/p20_methods.py check DECIDE_SQL_SRC     compares the ports with decide-sql's own functions on simulated
                                                                         inputs (imports its calibration and lineage modules only)
"""

from __future__ import annotations

import sys

import numpy as np

EPS = 1e-4  # decide-sql's util.EPS: logit is clipped at [EPS, 1 - EPS]
Z_MB = 1.96  # DecideSQL's interval: p_count +- 1.96 sqrt(p_var)


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z) -> np.ndarray:
    return 1 / (1 + np.exp(-np.asarray(z, float)))


def platt(p, y, w=None, iters: int = 100) -> tuple[float, float]:
    """decide-sql's calibration.platt, unchanged: (a, b) of q = sigmoid(a logit(p) + b) minimising sum_i w_i logloss_i + a^2/2 by Newton's
    method with a backtracking line search. Raises ValueError when the labels have one class only."""
    x = logit(p)
    y = np.asarray(y, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    if len(y) == 0 or y.min() == y.max():
        raise ValueError("the labels have one class only; label at least one yes and one no")

    def f(a, b):
        z = a * x + b
        return float(np.dot(w, np.logaddexp(0, z) - y * z) + 0.5 * a * a)

    a, b = 0.0, float(np.log((np.dot(w, y) + 0.5) / (np.dot(w, 1 - y) + 0.5)))
    fa = f(a, b)
    for _ in range(iters):
        q = sigmoid(a * x + b)
        r = w * (q - y)
        g = np.array([np.dot(r, x) + a, r.sum()])
        s = w * q * (1 - q)
        H = np.array([[np.dot(s, x * x) + 1.0, np.dot(s, x)], [np.dot(s, x), s.sum() + 1e-9]])
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = g / (np.abs(np.diag(H)) + 1.0)
        t = 1.0
        while t > 1e-8:
            na, nb = a - t * step[0], b - t * step[1]
            fn = f(na, nb)
            if fn <= fa - 1e-4 * t * float(np.dot(g, step)):
                break
            t *= 0.5
        if t <= 1e-8:
            break
        a, b, conv = na, nb, abs(fa - fn) < 1e-12 * max(1.0, abs(fa))
        fa = fn
        if conv or np.abs(t * step).max() < 1e-10:
            break
    return float(a), float(b)


def calibrated(p: np.ndarray, xi: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """MB's q for every text: the Platt map fit on the labelled texts (weights w); with one class only, the labels' weighted mean (the
    study's metrics.fit_map); with no label, p unchanged."""
    if not xi.any():
        return p.copy()
    ys, ws = y[xi], w[xi]
    if ys.min() == ys.max():
        return np.full(len(p), float(np.average(ys, weights=ws)))
    a, b = platt(p[xi], ys, ws)
    return sigmoid(a * logit(p) + b)


def s_strata(p: np.ndarray) -> list:
    """decide-sql's calibration.stratified_sample strata: the texts ordered by p (stable), split into five near-equal fifths."""
    return np.array_split(np.argsort(p, kind="stable"), 5)


def s_per(budget: float) -> int:
    """Draws per fifth, as decide-sql: max(1, n // 5)."""
    return max(1, int(budget) // 5)


def s_pi(p: np.ndarray, budget: float) -> np.ndarray:
    """S's inclusion probabilities: per = budget // 5 texts from each fifth, pi_i = min(1, per / size of i's fifth). The fifths are of equal
    size, so pi is (almost) the same for every text: S differs from U by its fixed number of draws per fifth, not by pi."""
    pi = np.empty(len(p))
    per = s_per(budget)
    for part in s_strata(p):
        pi[part] = min(1.0, per / max(1, len(part)))
    return pi


def s_draw(strata: list, budget: float, U1: np.ndarray) -> np.ndarray:
    """S's labelled set: in each fifth, the per = budget // 5 texts with the smallest U1 (a simple random sample of fixed size, as the
    study's rng.choice without replacement)."""
    xi = np.zeros(len(U1), bool)
    per = s_per(budget)
    for part in strata:
        if per >= len(part):
            xi[part] = True
        else:
            xi[part[np.argpartition(U1[part], per)[:per]]] = True
    return xi


def s_stage(ctx, xi: np.ndarray, pi: np.ndarray):
    """p16_methods.single_stage for a labelled set drawn outside it: cross-fitted calibration on the labelled rows of the other fold,
    weighted by 1/pi."""
    import p16_methods as M

    coef = {}
    for j in (0, 1):
        train = ctx.folds[1 - j] & xi
        coef[j] = M.calibrate(ctx.p[train], ctx.y[train], 1.0 / pi[train])
    return xi, pi, M.fitted(ctx, coef)


def mb_answer(ctx, xi: np.ndarray, pi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """DecideSQL's answer on a p16_methods.Context with one label column: per output the share sum_i a_ik v_i (v = y if labelled, q
    otherwise) and the variance sum_i a_ik^2 q_i (1 - q_i) over unlabelled texts. Returns theta, V, and every text's v."""
    p, y = ctx.p[:, 0], ctx.y[:, 0]
    q = calibrated(p, xi, y, 1.0 / np.maximum(pi, 1e-12))
    v = np.where(xi, y, q)
    theta = ctx.apply(v[:, None])
    V = ctx.apply(np.where(xi, 0.0, q * (1 - q))[:, None], squared=True)
    return theta, V, v


def tail_at_least(values: np.ndarray, group: np.ndarray, G: int, k: int) -> np.ndarray:
    """P(sum of independent Bernoulli(values) over each group >= k), exact: each event is a distribution over 0..k (k meaning ">= k"),
    and pairs of events of a group are convolved level by level until one distribution per group is left (about log2 of the largest
    group's size levels). k <= 0 gives 1. Equal to decide-sql's lineage.pb_tail group by group."""
    out = np.ones(G)
    if k <= 0:
        return out
    order = np.argsort(group, kind="stable")
    g = group[order]
    x = np.clip(values[order], 0.0, 1.0)
    D = np.zeros((len(x), k + 1))
    D[:, 0] = 1 - x
    D[:, 1] = x
    starts = np.searchsorted(g, np.arange(G))
    sizes = np.bincount(g, minlength=G)
    pos = np.arange(len(x)) - starts[g]
    while (sizes > 1).any():
        left = pos % 2 == 0
        has = left & (pos + 1 < sizes[g])
        li = np.flatnonzero(left)
        ri = li + 1
        pair = has[li]
        newD = D[li].copy()
        a, b = D[li[pair]], D[ri[pair]]
        c = np.zeros_like(a)
        for i in range(k + 1):
            for j in range(k + 1):
                c[:, min(i + j, k)] += a[:, i] * b[:, j]
        newD[pair] = c
        D, g, pos = newD, g[li], pos[li] // 2
        sizes = (sizes + 1) // 2
    res = np.zeros(G)
    res[g] = D[:, k]
    out[sizes > 0] = res[sizes > 0]
    out[sizes == 0] = 0.0
    return out


def static_pi_light(ctx, design: str, budget: float) -> np.ndarray:
    """p17_methods.static_pi for one label column, without its dense (N, K) intermediate (B2 on Vehicles M has 80,583 x 3,000):
    QC u_i = sqrt(p_i (1 - p_i) sum_k a_ik^2 / h_k^2), QU u_i = sqrt(sum_k a_ik^2 / h_k^2); U and C are p17's own."""
    import p17_methods as M17

    if design in ("U", "C"):
        return M17.static_pi(ctx, design, budget)
    if ctx.C != 1:
        raise ValueError("one label column only")
    w = np.asarray(ctx.A.multiply(ctx.A) @ (1.0 / ctx.h**2)).ravel()
    v = (ctx.p * (1 - ctx.p))[:, 0] if design == "QC" else 1.0
    return M17._per_fold(ctx, np.sqrt(v * w), budget)


def two_stage_G_light(ctx, budget: float, U1: np.ndarray, U2: np.ndarray):
    """p17_methods.two_stage_G for one label column, without the dense broadcast of the stage-1 residuals over the outputs:
    u_i = sqrt(s2_i sum_k aG_ik^2 / hG_k^2), the same number."""
    import p16_methods as M
    import p17_methods as M17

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
    return xi, pi, M.fitted(ctx, coef)


def draw_light(ctx, design: str, budget: float, U1: np.ndarray, U2: np.ndarray, pi_static: np.ndarray | None = None,
               strata: list | None = None):
    """p17_methods.draw with the light designs above and S: estimate, variance, df, whether every support row is labelled, labelled set,
    inclusion probabilities. S needs its strata (s_strata) and pi (s_pi)."""
    import p16_methods as M

    if design == "G":
        xi, pi, yhat = two_stage_G_light(ctx, budget, U1, U2)
    elif design == "S":
        strata = s_strata(ctx.p[:, 0]) if strata is None else strata
        pi = s_pi(ctx.p[:, 0], budget) if pi_static is None else pi_static
        xi, pi, yhat = s_stage(ctx, s_draw(strata, budget, U1), pi)
    else:
        if pi_static is None:
            pi_static = static_pi_light(ctx, design, budget)
        xi, pi, yhat = M.single_stage(ctx, pi_static, U1)
    theta, V = M.common(ctx, xi, pi, yhat)
    return theta, V, ctx.labelled(xi & (pi < 1)) - 1, ctx.labelled(~xi) == 0, xi, pi


def decide_by_interval(lo: np.ndarray, hi: np.ndarray, n: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Membership of each group (count >= k) decided by an interval [lo, hi] for its share: member if n lo > k - 1, not a member if
    n hi < k (counts are whole numbers). Returns (member, decided)."""
    member = n * lo > k - 1 + 1e-9
    nonmember = n * hi < k - 1e-9
    return member, member | nonmember


# ---------------------------------------------------------------- the ports against decide-sql's own functions

def check(src: str) -> int:
    """Simulated inputs only. Imports decide-sql's calibration and lineage modules without its package __init__ (which would load the
    engine), compares platt, stratified_sample strata, and pb_tail with the ports; returns the number of mismatches."""
    import importlib
    import types

    pkg = types.ModuleType("decide_sql")
    pkg.__path__ = [src]
    sys.modules["decide_sql"] = pkg
    cal = importlib.import_module("decide_sql.calibration")
    lin = importlib.import_module("decide_sql.lineage")
    rng = np.random.default_rng(20261211)
    bad = 0
    for trial in range(200):
        n = int(rng.integers(20, 400))
        p = np.clip(rng.beta(0.4, 0.4, n), 0, 1)
        y = (rng.random(n) < np.clip(0.8 * p + 0.1 * rng.random(n), 0, 1)).astype(float)
        if y.min() == y.max():
            y[0] = 1 - y[0]
        w = rng.uniform(1, 50, n)
        mine, theirs = platt(p, y, w), cal.platt(p, y, w)
        if not np.allclose(mine, theirs, rtol=0, atol=1e-12):
            bad += 1
            print("platt differs", trial, mine, theirs)
        # strata: equal draws from five quantile strata of p; the port's inclusion probabilities follow the same partition
        idx, wt = cal.stratified_sample(p, 50, np.random.default_rng(trial))
        pi = s_pi(p, 50)
        if not np.allclose(1.0 / pi[idx], wt):
            bad += 1
            print("strata differ", trial)
        G = int(rng.integers(1, min(30, n)))
        group = rng.integers(0, G, n)
        group[:G] = np.arange(G)
        for k in (1, 2, 3, 4, 7):
            got = tail_at_least(p, group, G, k)
            ref = np.array([lin.pb_tail(p[group == j].tolist(), k) for j in range(G)])
            if not np.allclose(got, ref, rtol=0, atol=1e-12):
                bad += 1
                print("pb_tail differs", trial, k, np.abs(got - ref).max())
    print(f"ports against decide-sql (200 simulated inputs: platt, strata, pb_tail at k = 1, 2, 3, 4, 7): {bad} mismatches")
    return bad


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "check":
        sys.exit(1 if check(sys.argv[2]) else 0)
    sys.exit(__doc__)
