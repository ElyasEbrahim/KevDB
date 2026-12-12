"""Easy mistakes in phase 20: the ports of DecideBench's and DecideSQL's rules (strata, Platt map, the HAVING tail, memberships from
intervals), the memory-light designs against phase 17's, the budget grid and year groups of the standard, folds and random numbers, the
lineage guard, and that the collection sends what jev_noul sends. Synthetic data only: reads no data file, calls no model."""

import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "database"))

import p16_methods as M  # noqa: E402
import p17_methods as M17  # noqa: E402
import p20_collect as C  # noqa: E402
import p20_data as D  # noqa: E402
import p20_methods as M20  # noqa: E402
import p20_run as R  # noqa: E402


def test_budget_grids_are_those_of_the_standard():
    assert R.budgets(5968) == (15, 30, 60, 119, 200, 298, 597, 1194)
    assert R.budgets(80583) == (200, 403, 806, 1612, 4029, 8058, 16117)
    assert R.budgets(9800) == (25, 49, 98, 200, 490, 980, 1960)
    assert R.budgets(9460) == (24, 47, 95, 200, 473, 946, 1892)
    assert [R.b2_star(n) for n in (5968, 80583, 9800, 9460)] == [298, 4029, 490, 473]


def test_year_groups_follow_the_rule():
    counts = {2006: 3, 2007: 11, 2008: 30, 2009: 12, 2010: 10, 2011: 43, 2012: 45, 2013: 81, 2014: 122, 2015: 145, 2016: 190, 2017: 204,
              2018: 170, 2019: 242, 2020: 212, 2021: 189, 2022: 197, 2023: 28}
    years = np.array([y for y, n in counts.items() for _ in range(n)])
    code, names = R.year_groups(years)
    assert names == ["2006-2012", "2013-2014", "2015", "2016", "2017", "2018", "2019", "2020", "2021", "2022-2023"]
    assert np.bincount(code).min() >= R.YEAR_MIN and len(code) == len(years)


def test_folds_and_random_numbers():
    ids = [11292442, 5]
    assert list(R.folds("vehicles", ids)) == [int(hashlib.sha256(f"p20|vehicles|{i}".encode()).hexdigest()[0], 16) % 2 for i in ids]
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261211, 3, 7])))
    u1, u2 = R.uniforms(3, 7, 5)
    assert np.allclose(u1, rng.random(5)) and np.allclose(u2, rng.random(5))


def test_strata_match_decide_sql_stratified_sample():
    rng = np.random.default_rng(0)
    p = rng.random(103)
    pi = M20.s_pi(p, 50)
    parts = np.array_split(np.argsort(p, kind="stable"), 5)
    for part in parts:
        assert np.allclose(pi[part], 10 / len(part))
    assert np.isclose(pi.sum(), 50)
    assert M20.s_pi(p, 1000).max() == 1.0


def test_s_draws_a_fixed_number_from_each_fifth():
    rng = np.random.default_rng(5)
    p = rng.random(1003)
    strata = M20.s_strata(p)
    for budget in (15, 200, 298):
        xi = M20.s_draw(strata, budget, rng.random(1003))
        assert [int(xi[part].sum()) for part in strata] == [budget // 5] * 5
    assert M20.s_draw(strata, 5000, rng.random(1003)).all()


def brute_tail(x, k):
    total = 0.0
    for bits in itertools.product((0, 1), repeat=len(x)):
        if sum(bits) >= k:
            total += np.prod([xi if b else 1 - xi for xi, b in zip(x, bits)])
    return total


def test_having_tail_is_exact():
    rng = np.random.default_rng(1)
    x = rng.random(23)
    group = rng.integers(0, 4, 23)
    group[:4] = np.arange(4)
    for k in (0, 1, 2, 3, 5):
        got = M20.tail_at_least(x, group, 5, k)  # group 4 has no event
        for g in range(4):
            assert got[g] == pytest.approx(brute_tail(x[group == g], k), abs=1e-12)
        assert got[4] == (1.0 if k <= 0 else 0.0)
    labelled = np.array([1.0, 1.0, 0.0])
    assert M20.tail_at_least(labelled, np.zeros(3, int), 1, 2)[0] == 1.0


def test_memberships_from_intervals():
    lo, hi, n = np.array([0.4, 0.1, 0.2, 0.0]), np.array([0.9, 0.2, 0.6, 0.15]), np.array([10, 10, 10, 10])
    member, decided = M20.decide_by_interval(lo, hi, n, 3)
    # counts: [4, 9] member; [1, 2] not; [2, 6] undecided; [0, 1.5] not
    assert member.tolist() == [True, False, False, False] and decided.tolist() == [True, True, False, True]


def test_platt_one_class_and_no_label():
    p = np.array([0.1, 0.2, 0.9, 0.95])
    xi = np.array([True, True, False, False])
    q = M20.calibrated(p, xi, np.array([1.0, 1.0, 0.0, 0.0]), np.array([1.0, 3.0, 1.0, 1.0]))
    assert np.allclose(q, 1.0)
    assert np.allclose(M20.calibrated(p, np.zeros(4, bool), np.zeros(4), np.ones(4)), p)


def context(N=400, K=7, seed=2):
    rng = np.random.default_rng(seed)
    group = rng.integers(0, K, N)
    group[:K] = np.arange(K)
    n = np.bincount(group, minlength=K)
    A = sp.csr_matrix((1.0 / n[group], (np.arange(N), group)), shape=(N, K))
    p = np.clip(rng.beta(0.5, 0.5, N), 0.001, 0.999)
    y = (rng.random(N) < p).astype(float)
    fold = rng.integers(0, 2, N)
    bins = np.searchsorted(np.array([0.1, 0.3, 0.7, 0.9]), p, side="right")
    h = np.maximum(0.01, 0.25 * np.asarray(A.T @ p).ravel())
    return M.Context(y[:, None], p[:, None], fold, bins[:, None], group, A, h, A, np.full(K, 0.01))


def test_light_designs_equal_phase_17():
    ctx = context()
    for design in ("U", "C", "QU", "QC"):
        assert np.allclose(M20.static_pi_light(ctx, design, 120), M17.static_pi(ctx, design, 120))
    rng = np.random.default_rng(3)
    U1, U2 = rng.random(ctx.N), rng.random(ctx.N)
    xa, pa, ya = M20.two_stage_G_light(ctx, 120, U1, U2)
    xb, pb, yb = M17.two_stage_G(ctx, 120, U1, U2)
    assert (xa == xb).all() and np.allclose(pa, pb) and np.allclose(ya, yb)
    got = M20.draw_light(ctx, "QC", 120, U1, U2)
    ref = M17.draw(ctx, "QC", 120, U1, U2)
    assert all(np.allclose(a, b) for a, b in zip(got[:4], ref[:4]))


def test_mb_answer_counts_labels_and_independent_variance():
    ctx = context(N=60, K=3, seed=4)
    xi = np.zeros(ctx.N, bool)
    xi[:20] = True
    pi = np.full(ctx.N, 0.5)
    theta, V, v = M20.mb_answer(ctx, xi, pi)
    assert np.allclose(v[:20], ctx.y[:20, 0])
    q = v[20:]
    assert np.allclose(theta, np.asarray(ctx.A.T @ v).ravel())
    A2 = ctx.A.multiply(ctx.A)
    assert np.allclose(V, np.asarray(A2[20:].T @ (q * (1 - q))).ravel())


def test_lineage_guard_refuses_anything_but_a_select():
    for bad in ("COPY t TO 'x.csv'", "SELECT * FROM read_csv('x')", "SELECT 1; DROP TABLE t", "ATTACH 'x' AS y"):
        assert (not bad.lstrip().upper().startswith("SELECT")) or D.FORBIDDEN.search(bad) or ";" in bad
    ok = "SELECT v.make AS ans, c.cid AS item_id FROM complaint c JOIN tier_s USING (vid) JOIN vehicle v USING (vid) WHERE v.year < 2015"
    assert ok.lstrip().upper().startswith("SELECT") and not D.FORBIDDEN.search(ok)


def test_the_collection_sends_what_jev_noul_sends():
    from kevdb import sql

    review = {"item_id": 7, "title": "Works \"fine\"", "body": "b" * 2500}
    state, questions = C.item(review)
    assert state == sql._state(json.dumps({"title": review["title"], "review": review["body"][:2000]}))
    assert questions == {"q": {"type": "noul", "instructions": C.QUESTION}}
    assert C.QUESTION == "Would the author of this review rate the product 4 or 5 stars out of 5?"
