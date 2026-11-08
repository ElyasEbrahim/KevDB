"""Phase 17 designs (experiments/database/protocol/p17.txt). Pure functions of arrays: no data files, no model calls.

Part A reuses phase 16's estimator, calibration, water-filling, intervals and labels-needed rule (p16_methods, unchanged). Only the designs
are written here: phase 16's code reads row-varying influence only when every output shares one label column, and here each output reads
its own topic's column. One change, settled in the rehearsal: rows the water-filling caps are labelled with certainty (mixture below).
Wherever the water-filling caps no row, these functions give exactly phase 16's designs, on one label column as on several.

Part B: the sequential design, one confidence sequence per output for sampling without replacement (Waudby-Smith and Ramdas, 2020).
"""

from __future__ import annotations

import numpy as np

import p16_methods as M

SEED = 20261101
ALPHA = 0.05


def uniforms(population: int, replication: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """U1, U2 of population d and replication r (p17.txt): the first two arrays of Generator(PCG64(SeedSequence([20261101, d, r])))."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, population, replication])))
    return rng.random(n), rng.random(n)


def _row_sum(A2, Z: np.ndarray) -> np.ndarray:
    """sum_k A2_ik Z_ik for a sparse A2 and a dense Z of the same shape."""
    return np.asarray(A2.multiply(Z).sum(axis=1)).ravel()


def mixture(w: np.ndarray, target: float) -> np.ndarray:
    """Phase 16's mixture .8 w + .2 T/n, except that the rows the water-filling caps keep pi = 1 (labelled with certainty) and the uniform
    fifth is spread over the other rows. Settled in the rehearsal (p17.txt): with phase 16's mixture no paper is ever certain, and the
    most-cited ones, unlabelled one time in five, made QC's intervals too narrow. Without capped rows it is phase 16's mixture."""
    cap = w >= 1.0
    if not cap.any():
        return M.mixture(w, target)
    out = np.ones_like(w)
    rest = ~cap
    if rest.any():
        out[rest] = (1 - M.MIX) * w[rest] + M.MIX * (target - cap.sum()) / rest.sum()
    return out


def _per_fold(ctx: M.Context, u: np.ndarray, budget: float) -> np.ndarray:
    pi = np.empty(ctx.N)
    for rows in ctx.folds:
        target = budget * rows.sum() / ctx.N
        pi[rows] = mixture(M.water_fill(u[rows], target), target)
    return pi


def static_pi(ctx: M.Context, design: str, budget: float) -> np.ndarray:
    """U as phase 16. C: u_i = sqrt(sum_k p_ik (1 - p_ik)) (one column per topic, or the topics repeated, which scales u); QU:
    u_i = sqrt(sum_k a_ik^2 / h_k^2); QC: u_i = sqrt(sum_k a_ik^2 p_ik (1 - p_ik) / h_k^2), p_ik the probability of output k's topic."""
    if design == "U":
        return M.static_pi(ctx, design, budget)
    v = ctx.p * (1 - ctx.p)
    if design == "C":
        return _per_fold(ctx, np.sqrt(v.sum(axis=1)), budget)
    v = v if design == "QC" else np.ones_like(ctx.p)
    return _per_fold(ctx, np.sqrt(_row_sum(ctx.A.multiply(ctx.A), v / ctx.h**2)), budget)


def two_stage_G(ctx: M.Context, budget: float, U1: np.ndarray, U2: np.ndarray, pilot: float = M.PILOT):
    """Phase 16's G, with each output's group-key-only influence ctx.AG and requirement ctx.hG:
    u_i = sqrt(sum_k aG_ik^2 s2_i,c(k) / hG_k^2), s2 the other fold's shrunk stage-1 cell residuals."""
    pi1 = pilot * budget / ctx.N
    xi1 = U1 < pi1
    pi2 = np.empty(ctx.N)
    coef = {}
    AG2 = ctx.AG.multiply(ctx.AG).tocsr()
    for j in (0, 1):
        train = ctx.folds[1 - j] & xi1
        coef[j] = M.calibrate(ctx.p[train], ctx.y[train], np.ones(train.sum()))
        rows = ctx.folds[j]
        s2 = M.shrunk_s2(ctx, train, *coef[j], rows)
        u = np.sqrt(_row_sum(AG2[np.flatnonzero(rows)], np.broadcast_to(s2, (rows.sum(), ctx.K)) / ctx.hG**2))
        Nj = rows.sum()
        target = (budget * Nj / ctx.N - Nj * pi1) / (1 - pi1)
        pi2[rows] = mixture(M.water_fill(u, target), target)
    xi = xi1 | (U2 < pi2)
    pi = 1 - (1 - pi1) * (1 - pi2)
    return xi, pi, M.fitted(ctx, coef)


def labels_needed(budgets, losses, target: float, N: int) -> float:
    """Phase 16's rule (log loss linear in log budget on the grid, slope -1 below it), except beyond the largest budget, where the loss is
    extended with the finite-population factor (1/B - 1/N): labelling every row gives the exact answer, so the result never exceeds N
    (settled in the rehearsal: slope -1 there gave budgets above N)."""
    b, L = np.asarray(budgets, float), np.asarray(losses, float)
    if L[-1] > target and b[-1] < N:
        if L[-1] <= 0:
            return float(b[-1])
        inv = 1.0 / N + (target / L[-1]) * (1.0 / b[-1] - 1.0 / N)
        return float(min(N, 1.0 / inv))
    return M.labels_needed(budgets, losses, target)


def draw(ctx: M.Context, design: str, budget: float, U1: np.ndarray, U2: np.ndarray, pi_static: np.ndarray | None = None):
    """One replication of a design: estimate, variance, df, whether every support row is labelled, labelled set."""
    if design == "G":
        xi, pi, yhat = two_stage_G(ctx, budget, U1, U2)
    else:
        xi, pi, yhat = M.single_stage(ctx, static_pi(ctx, design, budget) if pi_static is None else pi_static, U1)
    theta, V = M.common(ctx, xi, pi, yhat)
    return theta, V, ctx.labelled(xi & (pi < 1)) - 1, ctx.labelled(~xi) == 0, xi


# ---------------------------------------------------------------- part B: labelling each output until its requirement is met

def confidence_sequence(X: np.ndarray, n: int, alpha: float = ALPHA):
    """The predictable plug-in empirical-Bernstein confidence sequence for the mean of a population of n values in [0, 1] sampled
    without replacement (Waudby-Smith and Ramdas, 2020). X: (R, T) the first T draws of R replications in sampling order. Returns
    (lower, upper) after each draw, not yet intersected over time."""
    R, T = X.shape
    i = np.arange(1, T + 1, dtype=float)
    S = np.cumsum(X, axis=1)
    S_prev = np.hstack([np.zeros((R, 1)), S[:, :-1]])
    m = (0.5 + S) / (i + 1)
    m_prev = np.hstack([np.full((R, 1), 0.5), m[:, :-1]])
    s2 = (0.25 + np.cumsum((X - m) ** 2, axis=1)) / (i + 1)
    s2_prev = np.hstack([np.full((R, 1), 0.25), s2[:, :-1]])
    log_a = np.log(2 / alpha)
    lam = np.minimum(0.5, np.sqrt(2 * log_a / (s2_prev * i * np.log1p(i))))
    psi = (-np.log1p(-lam) - lam) / 4
    v = 4 * (X - m_prev) ** 2
    A = np.cumsum(lam * (X + S_prev / (n - i + 1)), axis=1)
    D = np.cumsum(lam * n / (n - i + 1), axis=1)
    half = (log_a + np.cumsum(v * psi, axis=1)) / D
    return A / D - half, A / D + half


def sequential(y: np.ndarray, p: np.ndarray | None, order: np.ndarray, rule: str, h: float = 0.10):
    """One output of n rows over R replications: rows labelled in `order` (R, n) until the rule is met. p None: SEQ0 (no model).
    rule "width": half-width <= h; "verdict": lower >= .55 (verdict >= 60%) or upper < .65 (verdict < 60%).
    Returns labels used (R,), lower and upper at stopping (R,), verdict (R,) (True: >= 60%; only meaningful for "verdict")."""
    R, n = order.shape
    ys = y[order]
    if p is None:
        lo_x, hi_x = confidence_sequence(ys, n)
        lo, hi = lo_x, hi_x
    else:
        lo_x, hi_x = confidence_sequence((ys - p[order] + 1) / 2, n)
        base = p.mean() - 1
        lo, hi = base + 2 * lo_x, base + 2 * hi_x
    t = np.arange(1, n + 1)
    known = np.cumsum(ys, axis=1)
    lo = np.maximum(np.maximum.accumulate(lo, axis=1), known / n)  # the unlabelled rows are each 0 or 1
    hi = np.minimum(np.minimum.accumulate(hi, axis=1), (known + n - t) / n)
    lo, hi = np.clip(lo, 0, 1), np.clip(hi, 0, 1)
    lo[:, -1] = hi[:, -1] = known[:, -1] / n  # every row labelled: the exact share
    if rule == "width":
        met = (hi - lo) / 2 <= h + 1e-12
    else:
        met = (lo >= 0.55) | (hi < 0.65)
    met &= lo <= hi  # an empty intersection is a miss of the sequence, never a met requirement
    met[:, -1] = True
    stop = met.argmax(axis=1)
    rows = np.arange(R)
    lo_s, hi_s = lo[rows, stop], hi[rows, stop]
    up, down = lo_s >= 0.55, hi_s < 0.65
    verdict = np.where(up & down, (lo_s + hi_s) / 2 >= 0.60, up)
    return stop + 1, lo_s, hi_s, verdict
