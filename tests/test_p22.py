"""Phase 22 (experiments/database/protocol/p22.txt): the classical weighted draw, the expected labelled rows where the model is wrong, and
the replay of pgdocket's #18."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "database"))

import p16_methods as M  # noqa: E402
import p17_methods as M17  # noqa: E402
import p22_methods as M22  # noqa: E402

PG_NPZ = ROOT / "out" / "database" / "p22" / "pgdocket.k8s.npz"
PG_RESULTS = Path.home() / "Projects" / "Postgres-Jev" / "results" / "frontier-2026-10" / "results.json"


def weighted_context(N=400, seed=3, zero=20, heavy=True):
    rng = np.random.default_rng(seed)
    w = rng.pareto(1.2, N) + 0.1 if heavy else rng.uniform(0.5, 1.5, N)
    w[:zero] = 0.0  # rows of weight 0 (an uncited paper)
    y = (rng.random(N) < 0.3).astype(float)[:, None]
    p = np.clip(y[:, 0] * 0.6 + rng.random(N) * 0.4, 0, 1)[:, None]
    A = sp.csr_matrix((w / w.sum())[:, None])
    fold = (rng.random(N) < 0.5).astype(np.int64)
    bins = np.zeros((N, 1), np.int64)
    ctx = M.Context(y, p, fold, bins, np.zeros(N, np.int64), A, np.array([0.05]), A, np.array([0.05]))
    return ctx, float((A.T @ y[:, 0])[0])


def test_pps_is_unbiased_and_labels_capped_rows_for_certain():
    ctx, truth = weighted_context()
    pi = M22.pps_pi(ctx, 60)
    assert abs(pi.sum() - 60) < 1e-9 * 60 or pi.sum() <= 60 + 1e-9
    assert (pi[:20] == 0).all() and (pi[20:] > 0).all()
    assert (pi >= 1).any(), "the heavy rows are capped"
    rng = np.random.default_rng(11)
    est = []
    for _ in range(20000):
        theta, V, df, certain, xi = M22.pps_draw(ctx, pi, rng.random(ctx.N))
        assert xi[pi >= 1].all() and not xi[:20].any()
        est.append(theta[0])
    est = np.array(est)
    assert abs(est.mean() - truth) < 4 * est.std() / np.sqrt(len(est))


def test_pps_is_qu_without_the_uniform_fifth():
    ctx, _ = weighted_context(zero=0, seed=5, heavy=False)
    budget = 40  # small enough that no row is capped
    pps = M22.pps_pi(ctx, budget)
    assert (pps < 1).all()
    qu = M17.static_pi(ctx, "QU", budget)
    for rows in ctx.folds:
        target = budget * rows.sum() / ctx.N
        assert np.allclose(qu[rows], (1 - M.MIX) * pps[rows] + M.MIX * target / rows.sum())


def test_output_lambdas_by_hand():
    a = np.array([0.4, 0.3, 0.1, 0.1, 0.05, 0.05])
    A = sp.csr_matrix(np.column_stack([a, a]))
    wrong = np.array([[1, 0], [0, 0], [1, 0], [0, 0], [1, 0], [1, 0]], bool)
    pibar = np.array([0.5, 0.2, 0.1, 1.0, 0.25, 0.05])
    out = M22.output_lambdas(A, wrong, pibar)
    # wrong rows 0, 2, 4, 5: v = .16, .09, .0075, .0475; half of .305 is reached by row 0 alone
    assert out[0, 0] == 4 and np.isclose(out[0, 1], 0.9) and np.isclose(out[0, 2], 0.5) and np.isclose(out[0, 3], pibar.sum())
    assert out[1, 0] == 0 and out[1, 1] == 0 and out[1, 2] == 0  # no wrong row in output 1's column
    certain = M22.output_lambdas(sp.csr_matrix(a[:, None]), wrong[:, :1], np.ones(6))
    assert np.isclose(certain[0, 2], certain[0, 1]) and certain[0, 1] == 4  # every wrong row certain: lambda_half = lambda_err


def test_output_lambdas_two_rows_needed():
    a = np.array([0.25, 0.25, 0.25, 0.25])
    out = M22.output_lambdas(sp.csr_matrix(a[:, None]), np.ones((4, 1), bool), np.array([0.5, 0.5, 0.5, 0.5]))
    # equal v: half of the total needs two rows
    assert np.isclose(out[0, 2], 1.0) and np.isclose(out[0, 1], 2.0)


def test_bins():
    assert M22.bin_index([0.49, 0.5, 0.99, 1.0, 1.99, 2.0, 4.99, 5.0, 10.0, 19.9, 20.0, 1e6]).tolist() == [0, 1, 1, 2, 2, 3, 3, 4, 5, 5, 6, 6]
    table = M22.bin_table([0.1] * 25 + [30.0] * 3, [0.5] * 25 + [1.0] * 3)
    assert table[0]["n"] == 25 and table[0]["read"] and np.isclose(table[0]["mean"], 0.5)
    assert table[6]["n"] == 3 and not table[6]["read"]


def test_label_free_loss():
    assert np.isclose(M22.label_free_loss(np.array([0.5, 0.2]), np.array([0.6, 0.2]), np.array([0.1, 0.1])), 0.5)


def test_pgdocket_designs():
    score = np.linspace(0.3, 1.0, 500)
    for b in M22.PG_BUDGETS:
        u = M22.pg_pi("uniform", b, score)
        a = M22.pg_pi("active", b, score)
        r = M22.pg_pi("robust", b, score)
        assert np.isclose(u.sum(), b) and (a <= 1).all() and np.allclose(r, 0.5 * u + 0.5 * a)
        assert a[-1] < a[0]  # the confident rows get the small chances


@pytest.mark.skipif(not (PG_NPZ.exists() and PG_RESULTS.exists()), reason="pgdocket's arrays (p22_inventory.py) or results not on disk")
def test_pgdocket_own_interval_reproduces_its_uniform_cells():
    """#18's own interval with our random numbers covers as its results file says, within Monte Carlo error (its uniform cells)."""
    z = np.load(PG_NPZ, allow_pickle=True)
    reported = json.loads(PG_RESULTS.read_text())["active_counts"]
    N = len(z["label"])
    for i, c in enumerate(M22.PG_ANSWERS, start=1):
        y, f = (z["label"] == c).astype(float), (z["pred"] == c).astype(float)
        for b in M22.PG_BUDGETS:
            pi = M22.pg_pi("uniform", b, z["score"].astype(float))
            hit = 0
            for r in range(2000):
                lo, hi = M22.pg_own_interval(y, f, M22.pg_uniforms(i, r, N) < pi, pi)
                hit += lo <= y.mean() <= hi
            theirs = reported[c]["by_design"]["uniform"][str(b)]["coverage"]
            se = np.sqrt(2 * max(theirs * (1 - theirs), 1e-4) / 2000)
            assert abs(hit / 2000 - theirs) <= 4 * se, (c, b, hit / 2000, theirs)


@pytest.mark.skipif(not (ROOT / "out" / "database" / "p17_rehearsal" / "results.json").exists(), reason="phase 17's rehearsal not on disk")
def test_rereading_with_qc_reproduces_phase17():
    """p22_report's reading with QC as the reference gives phase 17's frozen multiples (rehearsal cells, in a separate process so that the
    rehearsal switch does not leak into other tests)."""
    code = (
        "import json, p22_run as R, p17_report as P17\n"
        "unit = R.Unit('A', 17, 'A', 'jev', 'A1')\n"
        "ctx, truth, h, _, _, frozen_of, grid, _, _ = R.context(unit)\n"
        "cv = {d: {b: json.loads(frozen_of(d, b).read_text()) for b in grid} for d in R.DESIGNS}\n"
        "read = P17.reading(cv, 'A1', 'QC', R.D17.PRIMARY, ('U', 'C', 'G'), cv['QC'][R.D17.PRIMARY]['N'])\n"
        "ref = json.loads((R.D17.RESULTS / 'results.json').read_text())['A']['A']['A1']['rho']\n"
        "print(all(abs(read['rho'][d] - ref[d]) <= 1e-12 for d in ref))\n"
    )
    env = {**os.environ, "P22_REHEARSAL": "1", "MPLCONFIGDIR": os.environ.get("TMPDIR", "/tmp")}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT / "experiments" / "database", env=env, capture_output=True, text=True,
                         timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().endswith("True")
