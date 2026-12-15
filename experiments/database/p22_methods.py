"""Phase 22 (experiments/database/protocol/p22.txt): the weighted draw as the baseline, and where intervals break. Pure functions of
arrays: no data files, no model calls.

PPS: QU's chances without the uniform fifth, estimated from the labels only (phase 16's estimator with yhat = 0: Horvitz-Thompson).
lambda_err and lambda_half: the expected labelled rows on which the model's answer is wrong, all of them and those that carry half of the
estimate's variance. pgdocket: the designs of its #18 (harness/jevbench/frontier.py, active_counts) and one replication of KevDB's estimate
with phase 16's interval (T) and phase 21's exact count (E) on its data.
"""

from __future__ import annotations

import numpy as np

import p16_methods as M
import p21_methods as M21

BINS = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
BIN_NAMES = ("<0.5", "0.5-1", "1-2", "2-5", "5-10", "10-20", ">=20")
MIN_OUTPUTS = 20  # a bin is read only with at least 20 outputs
MIN_MU = 2.0  # an output is assessable with at least two expected labelled rows
LINE = 0.93  # mean coverage of phase 16's coverage line
PG_SEED = 20261214
PG_ANSWERS = ("node", "api-machinery", "scheduling", "storage", "auth")
PG_BUDGETS = (50, 100, 150)
PG_DESIGNS = ("uniform", "active", "robust")
PG_FLOOR = 0.02  # #18's floor on the active design's score


# ---------------------------------------------------------------- A: the classical weighted draw

def qu_weight(ctx) -> np.ndarray:
    """QU's u_i = sqrt(sum_k a_ik^2 / h_k^2): p16_methods.Context.wQ, p17_methods.static_pi and p20_methods.static_pi_light alike."""
    return np.sqrt(np.asarray(ctx.A.multiply(ctx.A) @ (1.0 / ctx.h**2)).ravel())


def pps_pi(ctx, budget: float) -> np.ndarray:
    """PPS's chances: QU's u_i water-filled per fold to budget x the fold's share, as QU, with no uniform fifth. Rows the water-filling caps
    have pi = 1 (labelled for certain); rows of weight 0 have pi = 0 and are never drawn."""
    u = qu_weight(ctx)
    pi = np.empty(ctx.N)
    for rows in ctx.folds:
        pi[rows] = M.water_fill(u[rows], budget * rows.sum() / ctx.N)
    return pi


def pps_draw(ctx, pi: np.ndarray, U1: np.ndarray):
    """One replication of PPS: estimate, variance, df, whether every support row is labelled, labelled set. The labels only: phase 16's
    estimator with yhat = 0, theta_k = sum_i a_ik x_i y_i / pi_i and V_k = sum_i a_ik^2 x_i y_i^2 (1 - pi_i) / pi_i^2."""
    xi = U1 < pi
    with np.errstate(divide="ignore", invalid="ignore"):
        theta, V = M.common(ctx, xi, pi, np.zeros_like(ctx.p))
    return theta, V, ctx.labelled(xi & (pi < 1)) - 1, ctx.labelled(~xi) == 0, xi


def label_free_loss(truth: np.ndarray, answer: np.ndarray, h: np.ndarray) -> float:
    """The cells' loss for an answer without labels: mean over outputs of ((answer - truth) / h_k)^2."""
    return float(np.mean(((np.asarray(answer, float) - np.asarray(truth, float)) / np.asarray(h, float)) ** 2))


# ---------------------------------------------------------------- B: expected labelled rows where the model is wrong

def output_lambdas(A, wrong: np.ndarray, pibar: np.ndarray) -> np.ndarray:
    """Per output k: (M_err, lambda_err, lambda_half, mu). A: (N, K) influence; wrong: (N, C) bool, the label differs from the model's
    yes/no answer (column k if C = K, else column 0); pibar: (N,) mean inclusion chances.
    lambda_err = sum of pibar over the output's wrong rows; mu = sum of pibar over its rows; lambda_half = sum of pibar over the fewest wrong
    rows whose v_i = a_ik^2 (1 - pibar_i) / pibar_i reach half of the wrong rows' total v, largest v first (rows with pibar = 1 have v = 0;
    a wrong row that can never be drawn has v = inf and comes first). With no variance left (every wrong row certain) lambda_half =
    lambda_err."""
    csc = A.tocsc()
    K = csc.shape[1]
    per_column = wrong.shape[1] > 1
    out = np.zeros((K, 4))
    for k in range(K):
        lo, hi = csc.indptr[k], csc.indptr[k + 1]
        rows, a = csc.indices[lo:hi], csc.data[lo:hi]
        keep = a > 0
        rows, a = rows[keep], a[keep]
        pr = pibar[rows]
        w = wrong[rows, k if per_column else 0]
        pw, aw = pr[w], a[w]
        lam = float(pw.sum())
        if not w.any():
            out[k] = (0, 0.0, 0.0, pr.sum())
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.where(pw >= 1.0, 0.0, np.where(pw > 0, aw**2 * (1.0 - pw) / pw, np.inf))
        order = np.argsort(-v, kind="stable")
        vs, ps = v[order], pw[order]
        if np.isinf(vs[0]):
            half = float(ps[np.isinf(vs)].sum())
        elif vs.sum() <= 0:
            half = lam
        else:
            j = int(np.searchsorted(np.cumsum(vs), 0.5 * vs.sum(), side="left"))
            half = float(ps[: j + 1].sum())
        out[k] = (w.sum(), lam, half, pr.sum())
    return out


def bin_index(values) -> np.ndarray:
    """0 below 0.5, 1 for 0.5-1, 2 for 1-2, 3 for 2-5, 4 for 5-10, 5 for 10-20, 6 from 20 (each bin includes its lower edge)."""
    return np.searchsorted(np.asarray(BINS), np.asarray(values, float), side="right")


def bin_table(values, cover) -> list[dict]:
    """Per bin: number of outputs, mean coverage, 10th percentile of coverage (None below MIN_OUTPUTS for the readings, reported anyway)."""
    b = bin_index(values)
    cover = np.asarray(cover, float)
    rows = []
    for i, name in enumerate(BIN_NAMES):
        c = cover[b == i]
        rows.append({"bin": name, "n": int(c.size), "mean": float(c.mean()) if c.size else None,
                     "p10": float(np.quantile(c, 0.10)) if c.size else None, "read": bool(c.size >= MIN_OUTPUTS)})
    return rows


# ---------------------------------------------------------------- B: pgdocket's #18 replayed with KevDB's estimate

def pg_uniforms(answer: int, replication: int, n: int) -> np.ndarray:
    """U1 of pgdocket's answer (index 1-5) and replication r: the first array of Generator(PCG64(SeedSequence([20261214, answer, r])))."""
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([PG_SEED, answer, replication]))).random(n)


def pg_folds(n: int) -> np.ndarray:
    """Two folds: the first array of Generator(PCG64(SeedSequence([20261214, 0]))) < .5."""
    return (np.random.Generator(np.random.PCG64(np.random.SeedSequence([PG_SEED, 0]))).random(n) < 0.5).astype(np.int64)


def pg_simulated_labels(P: np.ndarray, names: list) -> np.ndarray:
    """Rehearsal only: each row's label drawn from its model's probabilities (Generator(PCG64(SeedSequence([20261214, 9]))))."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([PG_SEED, 9])))
    Q = np.clip(P, 0, None)
    Q = Q / Q.sum(axis=1, keepdims=True)
    u = rng.random(len(Q))
    idx = np.minimum((Q.cumsum(axis=1) < u[:, None]).sum(axis=1), Q.shape[1] - 1)
    return np.asarray(names, dtype=object)[idx]


def pg_pi(design: str, budget: float, score: np.ndarray) -> np.ndarray:
    """#18's designs: uniform pi = b/N; active pi = min(1, b u / sum u), u = 1 - top score + .02; robust .5 uniform + .5 active."""
    N = len(score)
    uniform = np.full(N, budget / N)
    u = 1.0 - score + PG_FLOOR
    active = np.minimum(1.0, budget * u / u.sum())
    return {"uniform": uniform, "active": active, "robust": 0.5 * uniform + 0.5 * active}[design]


def pg_own_interval(y: np.ndarray, f: np.ndarray, xi: np.ndarray, pi: np.ndarray) -> tuple[float, float]:
    """#18's own interval: the Horvitz-Thompson difference estimator with f the model's yes/no answer and a normal interval."""
    N = len(y)
    r = (y - f) * xi / pi
    est = f.mean() + r.mean()
    var = (((y - f) ** 2) * xi * (1 - pi) / pi**2).sum() / N**2
    h = 1.96 * np.sqrt(var)
    return est - h, est + h


def pg_replication(ctx, shape, pi: np.ndarray, U1: np.ndarray, equal_pi: bool, hyper) -> dict:
    """One replication on pgdocket's data (one output): KevDB's estimate (phase 16's cross-fitted calibration and estimator) with T, and E
    where s = min(labelled rows of label 1, of label 0) < 5: the hypergeometric count interval under equal chances, the worst-case
    Poisson-binomial one otherwise (phase 21)."""
    xi, pi_, yhat = M.single_stage(ctx, pi, U1)
    theta, V = M.common(ctx, xi, pi_, yhat)
    df = ctx.labelled(xi & (pi_ < 1)) - 1
    certain = ctx.labelled(~xi) == 0
    T = M.interval(theta, V, df, certain)
    y = ctx.y[:, 0]
    m, pos, neg = M21.counts(ctx, xi, y)
    s = np.minimum(pos, neg).astype(np.int64)
    chosen = pos <= neg
    E_lo, E_hi = T[0].copy(), T[1].copy()
    outs = np.flatnonzero(s < M21.SWITCH)
    if outs.size:
        n = shape.n
        if equal_pi:
            clo, chi = hyper(n[outs].astype(np.int64), m[outs].astype(np.int64), s[outs])
        else:
            clo, chi = M21.exact_unequal(shape, outs, chosen, xi, y, pi_)
        E_lo[outs], E_hi[outs] = M21.count_to_share(clo, chi, n[outs], chosen[outs])
    return {"T": T, "E": (E_lo, E_hi), "xi": xi, "switched": outs.size > 0}
