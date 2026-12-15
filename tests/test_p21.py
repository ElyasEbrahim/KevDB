"""Easy mistakes in phase 21's interval rules: the draws must be phase 20's, E must cover whatever the labels under equal, unequal and
two-stage inclusion probabilities, its intervals must match brute force, B must be phase 18's sequence read at the labelled rows, and D, F,
W must follow their formulas. Synthetic data only: reads no data file, calls no model."""

import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.stats import hypergeom

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "database"))

import p16_methods as M  # noqa: E402
import p17_methods as M17  # noqa: E402
import p18_methods as M18  # noqa: E402
import p20_methods as M20  # noqa: E402
import p21_methods as M21  # noqa: E402


def context(N=400, K=7, seed=2, p=None, y=None, group=None):
    rng = np.random.default_rng(seed)
    if group is None:
        group = rng.integers(0, K, N)
        group[:K] = np.arange(K)
    n = np.bincount(group, minlength=K)
    A = sp.csr_matrix((1.0 / n[group], (np.arange(N), group)), shape=(N, K))
    p = np.clip(rng.beta(0.5, 0.5, N), 0.001, 0.999) if p is None else p
    y = (rng.random(N) < p).astype(float) if y is None else y
    fold = rng.integers(0, 2, N)
    bins = np.searchsorted(np.array([0.1, 0.3, 0.7, 0.9]), p, side="right")
    h = np.maximum(0.01, 0.25 * np.asarray(A.T @ p).ravel())
    return M.Context(y[:, None], p[:, None], fold, bins[:, None], group, A, h, A, np.full(K, 0.01))


def one_output(pi_like_p, y):
    """A context with a single unweighted output over all rows (p stands in for the model)."""
    N = len(y)
    return context(N=N, K=1, p=np.clip(pi_like_p, 0.001, 0.999), y=y.astype(float), group=np.zeros(N, np.int64))


# ---------------------------------------------------------------- the draws are phase 20's

def test_draws_return_phase_20s_numbers():
    ctx = context()
    rng = np.random.default_rng(3)
    for design in ("U", "C", "QC", "G", "S"):
        for budget in (40, 120):
            U1, U2 = rng.random(ctx.N), rng.random(ctx.N)
            ref = M20.draw_light(ctx, design, budget, U1, U2)
            got = M21.draw_b(ctx, design, budget, U1, U2)
            for key, r in zip(("theta", "V", "df", "certain", "xi", "pi"), ref):
                assert np.array_equal(got[key], r), (design, key)
            if design == "G":
                assert got["xi1"].sum() <= got["xi"].sum() and (got["pi2"] <= 1).all()
                assert np.array_equal(got["pi"], 1 - (1 - M.PILOT * budget / ctx.N) * (1 - got["pi2"]))
    for design in ("U", "C", "QU", "QC", "G"):
        U1, U2 = rng.random(ctx.N), rng.random(ctx.N)
        ref = M17.draw(ctx, design, 120, U1, U2)
        got = M21.draw_a(ctx, design, 120, U1, U2)
        for key, r in zip(("theta", "V", "df", "certain", "xi"), ref):
            assert np.array_equal(got[key], r), (design, key)


# ---------------------------------------------------------------- E: brute force and exactness

def brute_hypergeom(n, m, s, a=0.025):
    kept = [M_ for M_ in range(s, s + n - m + 1) if hypergeom.cdf(s, n, M_, m) > a and hypergeom.sf(s - 1, n, M_, m) > a]
    return (kept[0], kept[-1]) if kept else (1, 0)


def test_hypergeom_counts_match_brute_force():
    cases = [(10, 0, 0), (10, 10, 3), (30, 5, 0), (30, 5, 2), (60, 12, 1), (179, 36, 0), (179, 36, 4), (316, 11, 0), (25, 24, 7)]
    n, m, s = (np.array(v) for v in zip(*cases))
    lo, hi = M21.hypergeom_counts(n, m, s)
    for i, c in enumerate(cases):
        assert (lo[i], hi[i]) == brute_hypergeom(*c), c
    cache = M21.HypergeomCache()
    lo2, hi2 = cache(np.r_[n, n], np.r_[m, m], np.r_[s, s])
    assert np.array_equal(lo2, np.r_[lo, lo]) and np.array_equal(hi2, np.r_[hi, hi])


def pb_le(ps, s):
    d = np.zeros(len(ps) + 1)
    d[0] = 1.0
    for p in ps:
        d[1:] = d[1:] * (1 - p) + d[:-1] * p
        d[0] *= 1 - p
    return d[: s + 1].sum()


def brute_pb(p_lab, p_unl, s, a=0.025):
    """Worst-case Poisson-binomial counts by enumeration of M, unseen rows placed on the smallest (upper end) or largest (lower end) pi."""
    asc = np.sort(p_unl)
    up = [M_ for M_ in range(s, s + len(asc) + 1) if pb_le(np.r_[p_lab, asc[: M_ - s]], s) > a]
    down = [M_ for M_ in range(s, s + len(asc) + 1) if s == 0 or 1 - pb_le(np.r_[p_lab, asc[::-1][: M_ - s]], s - 1) > a]
    return (down[0] if down else s + len(asc) + 1), up[-1]


def test_pb_counts_match_brute_force():
    rng = np.random.default_rng(5)
    for trial in range(60):
        N = int(rng.integers(3, 25))
        pi = rng.choice([0.02, 0.05, 0.1, 0.3, 0.6, 0.9, 1.0], N)
        y = (rng.random(N) < 0.2).astype(float)
        xi = rng.random(N) < pi
        pos = int((xi & (y == 1)).sum())
        if pos >= 5:
            continue
        ctx = one_output(pi, y)
        shape = M21.Shape(ctx)
        lo, hi = M21.exact_unequal(shape, np.array([0]), np.array([True]), xi, y, pi)
        ref = brute_pb(pi[xi & (y == 1)], pi[~xi], pos)
        assert (lo[0], hi[0]) == ref, (trial, pos)


def coverage_of_E(pi, y, reps, rng, two_stage=None):
    """Share of draws in which E's count interval for the positives covers their number, y fixed (adversarial placements)."""
    N, M_true = len(y), int(y.sum())
    ctx = one_output(pi, y)
    shape = M21.Shape(ctx)
    hits = 0
    for _ in range(reps):
        if two_stage is None:
            xi = rng.random(N) < pi
            known, prob = None, pi
        else:
            pi1, pi2 = two_stage
            xi1 = rng.random(N) < pi1
            xi = xi1 | (rng.random(N) < pi2)
            known, prob = xi1, pi2
        pos = int((xi & (y == 1)).sum())
        neg = int(xi.sum()) - pos
        chosen = pos <= neg
        if min(pos, neg) >= 5:
            continue  # E is not used there; the test is about E itself
        if np.allclose(pi, pi[0]) and two_stage is None:
            lo, hi = M21.hypergeom_counts([N], [int(xi.sum())], [min(pos, neg)])
            if not chosen:
                lo, hi = N - hi, N - lo
        else:
            lo, hi = M21.exact_unequal(shape, np.array([0]), np.array([chosen]), xi, y, prob, known)
            if not chosen:
                lo, hi = N - hi, N - lo
        hits += lo[0] <= M_true <= hi[0]
    return hits / reps


@pytest.mark.parametrize("where", ["floor", "uncertain", "none"])
def test_E_covers_whatever_the_labels(where):
    rng = np.random.default_rng(11)
    N = 120
    pi_unequal = np.r_[np.full(100, 0.04), np.full(20, 0.4)]  # QC-like: a uniform floor and the uncertain rows
    y = np.zeros(N)
    if where == "floor":
        y[:6] = 1
    elif where == "uncertain":
        y[100:106] = 1
    reps = 3000
    floor = 0.95 - 3 * np.sqrt(0.95 * 0.05 / reps)
    assert coverage_of_E(np.full(N, 0.1), y, reps, rng) >= floor
    assert coverage_of_E(pi_unequal, y, reps, rng) >= floor
    pi2 = np.r_[np.full(100, 0.03), np.full(20, 0.35)]
    assert coverage_of_E(pi_unequal, y, reps, rng, two_stage=(0.02, pi2)) >= floor


def test_E_under_unequal_pi_pays_for_the_floor():
    """With no positive labelled, the upper end is set by the smallest probability: about 3.69 / pi_min rows."""
    N = 400
    pi = np.r_[np.full(380, 0.01), np.full(20, 0.5)]
    y = np.zeros(N)
    xi = np.zeros(N, bool)
    xi[380:] = True  # the uncertain rows labelled, none positive
    ctx = one_output(pi, y)
    lo, hi = M21.exact_unequal(M21.Shape(ctx), np.array([0]), np.array([True]), xi, y, pi)
    assert lo[0] == 0 and abs(hi[0] - np.log(1 / 0.025) / 0.01) <= 5


# ---------------------------------------------------------------- B: phase 18's sequences read at the labelled rows

def test_betting_counts_are_phase_18s_sequence():
    rng = np.random.default_rng(7)
    n, R = 30, 60
    p = np.clip(rng.beta(0.6, 0.6, n), 0.01, 0.99)
    y = (rng.random(n) < np.clip(p + rng.normal(0, 0.2, n), 0, 1)).astype(float)
    order = np.argsort(rng.random((R, n)), axis=1)
    used, lo_s, hi_s, _ = M18.betting(y, p, order, "width", h=0.2, kinds=("y", "r"))
    lo, hi = M21.betting_counts(y[order], p[order], used, p.mean())
    early = used < n
    assert early.any()
    assert np.allclose(lo[early] / n, lo_s[early]) and np.allclose(hi[early] / n, hi_s[early])


def test_betting_bisection_equals_the_full_grid():
    rng = np.random.default_rng(8)
    for n in (5, 17, 40):
        R = 25
        p = np.clip(rng.beta(0.4, 0.4, n), 0.01, 0.99)
        y = (rng.random(n) < p).astype(float)
        order = np.argsort(rng.random((R, n)), axis=1)
        m = rng.integers(0, n + 1, R)
        m[:2] = (0, n)
        a = M21.betting_counts(y[order], p[order], m, p.mean())
        b = M21.betting_counts_grid(y[order], p[order], m, p.mean())
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
        assert (a[0][0], a[1][0]) == (0, n)  # nothing labelled: every count kept


# ---------------------------------------------------------------- D, F, W

def test_sure_bound_never_misses_and_D():
    ctx = context(N=300, K=9, seed=6)
    rng = np.random.default_rng(9)
    y = ctx.y[:, 0]
    truth = np.asarray(ctx.A.T @ y).ravel()
    for _ in range(50):
        xi = rng.random(ctx.N) < 0.08
        lo, hi = M21.sure_bound(ctx, xi, y)
        assert ((lo <= truth + 1e-12) & (truth <= hi + 1e-12)).all()
        m, pos, neg = M21.counts(ctx, xi, y)
        T = (np.full(ctx.K, 0.2), np.full(ctx.K, 0.5))
        dlo, dhi = M21.rule_D(T, (lo, hi), m)
        small = m < 5
        assert np.array_equal(dlo[small], lo[small]) and np.array_equal(dhi[small], hi[small])
        assert (dlo[~small] >= lo[~small]).all() and (dhi[~small] <= hi[~small]).all()


def test_anticipated_variance_by_hand():
    group = np.array([0, 0, 0, 1, 1])
    ctx = context(N=5, K=2, group=group, p=np.full(5, 0.5), y=np.zeros(5))
    shape = M21.Shape(ctx)
    yhat = np.array([0.0, 0.5, 1.2, 0.1, 0.3])
    pi = np.array([0.5, 0.25, 1.0, 0.5, 0.2])
    Vt = M21.anticipated_variance(shape, yhat, pi)
    q0 = np.clip(yhat[:3], 1 / 4, 3 / 4)
    q1 = np.clip(yhat[3:], 1 / 3, 2 / 3)
    ref0 = sum((1 / 3) ** 2 * (1 - pi[i]) / pi[i] * q0[i] * (1 - q0[i]) for i in range(3))
    ref1 = sum((1 / 2) ** 2 * (1 - pi[3 + i]) / pi[3 + i] * q1[i] * (1 - q1[i]) for i in range(2))
    assert np.allclose(Vt, [ref0, ref1])


def test_wilson_agresti_coull_and_effective_size():
    z2 = M21.Z**2
    lo, hi = M21.score_interval(np.array([0.0]), np.array([10.0]))
    assert lo[0] == 0 and hi[0] == pytest.approx(z2 / (10 + z2))
    lo, hi = M21.score_interval(np.array([0.3]), np.array([50.0]), "ac")
    pt = (15 + z2 / 2) / (50 + z2)
    assert lo[0] == pytest.approx(pt - M21.Z * np.sqrt(pt * (1 - pt) / (50 + z2)))
    ctx = context(N=60, K=3, seed=4)
    xi = np.zeros(ctx.N, bool)
    xi[::4] = True
    k = M21.kish(ctx, xi, np.full(ctx.N, 0.25))
    m, _, _ = M21.counts(ctx, xi, ctx.y[:, 0])
    assert np.allclose(k, m)  # equal weights: the labelled count
    n, ok = M21.effective_size(np.array([0.2, 0.2, 0.0]), np.array([0.001, 0.001, 0.001]), np.array([9.0, 9.0, 9.0]),
                               np.array([0, 3, 2]), np.array([5, 5, 5]), np.array([7.0, 7.0, 7.0]))
    assert n[0] == 7.0 and n[2] == 7.0 and ok.tolist() == [False, True, False]
    assert n[1] == pytest.approx(0.16 / 0.001 * (M21.Z / M.student_t.ppf(0.975, 9)) ** 2)
    share = M21.labelled_share(ctx, xi, np.full(ctx.N, 0.25), ctx.y[:, 0])
    _, pos, _ = M21.counts(ctx, xi, ctx.y[:, 0])
    assert np.allclose(share, pos / m)


def test_rule_W_follows_phase_16s_cases():
    theta = np.array([0.3, 0.3, 0.3])
    V = np.array([0.0, 0.01, 0.01])
    df = np.array([3.0, 0.0, 5.0])
    certain = np.array([True, False, False])
    lo, hi = M21.rule_W(theta, V, df, certain, np.array([2, 2, 2]), np.array([3, 3, 3]), np.array([5.0, 5.0, 5.0]), np.full(3, 0.4))
    assert (lo[0], hi[0]) == (0.3, 0.3) and (lo[1], hi[1]) == (0.0, 1.0) and 0 < lo[2] < 0.3 < hi[2] < 1
    Tlo, Thi = M.interval(theta, V, df, certain)
    assert (Tlo[0], Thi[0]) == (0.3, 0.3) and (Tlo[1], Thi[1]) == (0.0, 1.0)


def test_rule_W_without_a_labelled_positive_reaches_zero():
    """No labelled row has label 1, but the model puts theta above 0: Wilson's interval on the labelled rows (0 of n) starts at 0."""
    theta = np.array([0.08, 0.15])
    lo, hi = M21.rule_W(theta, np.array([1e-4, 1e-4]), np.array([4.0, 4.0]), np.array([False, False]), np.array([0, 0]), np.array([5, 5]),
                        np.array([5.0, 3.0]), np.array([0.0, 0.0]))
    z2 = M21.Z**2
    assert (lo == 0).all() and np.allclose(hi, [z2 / (5 + z2), z2 / (3 + z2)])
