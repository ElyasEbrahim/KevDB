"""Phase 18, part B (experiments/database/protocol/p18.txt): labelling each output until its requirement is met, with confidence sequences
built by betting instead of phase 17's empirical-Bernstein bound. Pure functions of arrays: no data files, no model calls.

For an output of n rows with labels y (0/1), the target is the share mu = mean(y). Rows are labelled one at a time in a uniformly random
order without replacement. For every candidate share k/n (k = 0..n) a nonnegative supermartingale (hedged capital with predictable
plug-in bets; Waudby-Smith and Ramdas, NeurIPS 2020 and JRSS-B 2024) bets against "mu = k/n"; a candidate is rejected for good once its
capital reaches 1/alpha, so the remaining candidates cover mu with probability at least 1 - alpha at every step at once (Ville).

    kind "y"   bets on the labels, X = y
    kind "r"   bets on X = (y - p + 1)/2, p the model's probability; the model's sum over the output is known, so mu = k/n fixes the mean
               of X over the rows not yet labelled; X varies less than y when the model is good
    kinds ("y", "r")   both, at alpha/2 each, keeping the candidates neither rejects (the intersection)
"""

from __future__ import annotations

import numpy as np

ALPHA = 0.05
KAPPA = 0.5  # bets are capped so that one draw can at most halve the capital


def betting(y: np.ndarray, p: np.ndarray | None, order: np.ndarray, rule: str, h: float = 0.10, kinds: tuple = ("y",), alpha: float = ALPHA):
    """One output of n rows over R replications, rows labelled in `order` (R, n) until the rule is met. Rules and return values as in
    p17_methods.sequential: "width" stops at half-width <= h, "verdict" at lower >= .55 or upper < .65 (the midpoint against .60 decides
    when both hold); an empty set (the sequence has missed) never counts as met; at t = n the exact share is returned.
    Returns labels used (R,), lower and upper at stopping (R,), verdict (R,) (True: >= 60%)."""
    R, n = order.shape
    a = alpha / len(kinds)
    log_reject = np.log(2.0 / a)  # hedged capital with theta = 1/2: reject when max(K+, K-)/2 >= 1/a
    k = np.arange(n + 1, dtype=float)
    ys = y[order].astype(float)
    xs, mus = [], []
    for kind in kinds:
        if kind == "y":
            xs.append(ys)
            mus.append(k / n)
        elif kind == "r":
            if p is None:
                raise ValueError("kind 'r' needs the model's probabilities")
            p = np.asarray(p, float)
            xs.append((ys - p[order] + 1) / 2)
            mus.append((k / n - p.sum() / n + 1) / 2)
        else:
            raise ValueError(kind)
    used, lo_s, hi_s = np.full(R, n), np.empty(R), np.empty(R)
    idx = np.arange(R)  # replications still labelling; every state array below is kept for these rows only
    rej = np.zeros((R, n + 1), dtype=bool)
    lp = [np.zeros((R, n + 1)) for _ in kinds]
    lm = [np.zeros((R, n + 1)) for _ in kinds]
    S = [np.zeros(R) for _ in kinds]
    Q = [np.zeros(R) for _ in kinds]
    Sy = np.zeros(R)
    for t in range(1, n + 1):
        for j in range(len(kinds)):
            x_t = xs[j][:, t - 1]
            # mean of X over the rows not yet labelled, if mu = k/n
            c = np.clip((n * mus[j][None, :] - S[j][:, None]) / (n - t + 1), 1e-9, 1 - 1e-9)
            # predictable plug-in bet sqrt(2 log(2/a) / (s2 t log(1 + t))), s2 = (1/4 + Q)/t the variance estimate from draws 1..t-1
            lam = np.sqrt(2 * log_reject / ((0.25 + Q[j]) * np.log1p(t)))
            d = x_t[:, None] - c
            lp[j] += np.log1p(np.minimum(lam[:, None], KAPPA / c) * d)
            lm[j] += np.log1p(-np.minimum(lam[:, None], KAPPA / (1 - c)) * d)
            S[j] = S[j] + x_t
            Q[j] = Q[j] + (x_t - (0.5 + S[j]) / (t + 1)) ** 2
            rej |= np.maximum(lp[j], lm[j]) >= log_reject
        Sy = Sy + ys[:, t - 1]
        rej |= (k[None, :] < Sy[:, None]) | (k[None, :] > Sy[:, None] + (n - t))  # impossible given the labels seen
        keep = ~rej
        if t == n:
            lo = hi = Sy / n
            nonempty = np.ones(idx.size, dtype=bool)
        else:
            nonempty = keep.any(axis=1)
            lo = np.argmax(keep, axis=1) / n
            hi = (n - np.argmax(keep[:, ::-1], axis=1)) / n
        met = ((hi - lo) / 2 <= h + 1e-12) if rule == "width" else ((lo >= 0.55) | (hi < 0.65))
        met = (met & nonempty) | (t == n)
        if met.any():
            done = idx[met]
            used[done], lo_s[done], hi_s[done] = t, lo[met], hi[met]
            m = ~met
            if not m.any():
                break
            idx, rej, Sy, ys = idx[m], rej[m], Sy[m], ys[m]
            xs = [x[m] for x in xs]
            lp, lm, S, Q = [v[m] for v in lp], [v[m] for v in lm], [v[m] for v in S], [v[m] for v in Q]
    up, down = lo_s >= 0.55, hi_s < 0.65
    verdict = np.where(up & down, (lo_s + hi_s) / 2 >= 0.60, up)
    return used, lo_s, hi_s, verdict
