"""kevdb.allocation on small synthetic DuckDB tables: budgets, groups that overlap, weights, exactness when every row is labelled,
unbiasedness over many draws, refusals, rows labelled for certain, that it reproduces the designs phases 16 and 17 froze, and
phase 21's exact count interval for rare labels (its numbers, where it applies, its coverage) and its variance floor for weighted
outputs (its numbers, where it applies, that it is never narrower and covers more). Reads no data file, calls no model."""

import sys
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pytest
import scipy.sparse as sp

from kevdb import allocation

ROOT = Path(__file__).resolve().parents[1]


def table(n=300, seed=0):
    """Reviews in groups of uneven size, a biased cheap model, a weight and a list of tags per row."""
    rng = np.random.default_rng(seed)
    group = np.sort(rng.choice(6, n, p=np.array([1, 2, 3, 4, 6, 9]) / 25))
    q = 1 / (1 + np.exp(-(rng.normal(0.4, 1.4, n) + rng.normal(0, 0.7, 6)[group])))
    label = (rng.random(n) < q).astype(int)
    p = np.clip(1 / (1 + np.exp(-(0.8 * np.log(q / (1 - q)) - 0.5 + rng.normal(0, 0.6, n)))), 0.01, 0.99)
    weight = np.round(np.exp(rng.normal(0, 1, n)), 3)
    tags = [["a", "b"][: 1 + i % 2] if g < 3 else ["c"] for i, g in enumerate(group)]
    con = duckdb.connect()
    con.register("incoming", pa.table({"id": [f"r{i}" for i in range(n)], "grp": [f"g{g}" for g in group], "p": p,
                                       "label": label, "weight": weight, "tags": tags}))
    con.execute("CREATE TABLE reviews AS SELECT * FROM incoming")
    return con, {f"r{i}": int(v) for i, v in enumerate(label)}


def truth(con, by=None, weight="1.0"):
    if by is None:
        return {"all": con.execute(f"SELECT sum({weight} * label) / sum({weight}) FROM reviews").fetchall()[0][0]}
    if by == "tags":
        rows = con.execute("SELECT t, sum(label) / count(*) FROM (SELECT unnest(tags) AS t, label FROM reviews) GROUP BY t").fetchall()
    else:
        rows = con.execute(f"SELECT {by}, sum({weight} * label) / sum({weight}) FROM reviews GROUP BY {by}").fetchall()
    return dict(rows)


def test_the_budget_is_met_and_rows_lists_the_chosen_rows():
    con, labels = table()
    plan = allocation.plan(con, "reviews", key="id", p="p", group="grp", budget=60)
    assert plan.pi.sum() == pytest.approx(60) and (plan.pi > 0).all() and (plan.pi <= 1).all()
    rows = plan.rows()
    assert rows.num_rows == plan.chosen.sum() and set(rows.column("key").to_pylist()) <= set(labels)
    assert np.allclose(rows.column("inclusion_probability").to_numpy(), plan.pi[plan.chosen])


@pytest.mark.parametrize("group, weight", [(None, None), ("grp", None), (None, "weight"), ("grp", "weight"), ("tags", None)])
def test_labelling_every_row_gives_the_exact_answer(group, weight):
    con, labels = table()
    plan = allocation.plan(con, "reviews", key="id", p="p", group=group, weight=weight, budget=300)
    assert plan.chosen.all()
    out = plan.estimate(labels)
    expected = truth(con, group, weight or "1.0")
    got = dict(zip(out.column("output").to_pylist(), out.column("estimate").to_pylist()))
    assert got.keys() == {str(k) for k in expected}
    for k, v in expected.items():
        assert got[str(k)] == pytest.approx(v)
    assert np.allclose(out.column("low").to_numpy(), out.column("high").to_numpy())


@pytest.mark.parametrize("group, weight", [("grp", None), (None, "weight"), ("tags", None)])
def test_estimates_are_unbiased_over_many_draws(group, weight):
    con, labels = table()
    expected = truth(con, group, weight or "1.0")
    names = [str(k) for k in sorted(expected, key=str)]
    draws = []
    for seed in range(2000):
        out = allocation.plan(con, "reviews", key="id", p="p", group=group, weight=weight, budget=45, seed=seed).estimate(labels)
        draws.append(dict(zip(out.column("output").to_pylist(), out.column("estimate").to_pylist())))
    for name in names:
        values = np.array([d[name] for d in draws])
        assert abs(values.mean() - expected[name]) <= 4.5 * values.std(ddof=1) / np.sqrt(len(values)) + 1e-9


def test_groups_with_more_influence_get_more_labels():
    con, _ = table()
    plan = allocation.plan(con, "reviews", key="id", p="p", group="grp", budget=60)
    grp = np.array(con.execute("SELECT grp FROM reviews").fetchall())[:, 0]
    per_row = {g: plan.pi[grp == g].mean() for g in np.unique(grp)}
    assert per_row["g0"] > 3 * per_row["g5"]  # the smallest group is labelled far more densely than the largest


def test_refusals():
    con, labels = table()
    plan = allocation.plan(con, "reviews", key="id", p="p", budget=40)
    partial = dict(list({k: labels[k] for k in plan.rows().column("key").to_pylist()}.items())[1:])
    with pytest.raises(KeyError):
        plan.estimate(partial)
    con.execute("CREATE TABLE broken AS SELECT * FROM reviews")
    con.execute("UPDATE broken SET p = NULL WHERE id = 'r3'")
    with pytest.raises(ValueError, match="NULL"):
        allocation.plan(con, "broken", key="id", p="p", budget=40)
    with pytest.raises(ValueError, match="unique"):
        allocation.plan(con, "(SELECT * FROM reviews UNION ALL SELECT * FROM reviews)", key="id", p="p", budget=40)


def test_capped_rows_are_labelled_for_certain_and_the_budget_is_met():
    w = np.array([1.0, 1.0, 0.5, 0.25, 0.25, 0.0])
    out = allocation.mixture(w, w.sum())
    assert (out[:2] == 1).all() and out.sum() == pytest.approx(w.sum())
    assert np.allclose(out[2:], 0.8 * w[2:] + 0.2 * (w.sum() - 2) / 4) and (out[2:] > 0).all()
    assert np.allclose(allocation.mixture(w[2:], 1.0), 0.8 * w[2:] + 0.2 / 4)  # nothing capped: the plain mixture
    con, _ = table()
    plan = allocation.plan(con, "reviews", key="id", p="p", group="grp", budget=60, h=0.10)
    certain = plan.pi >= 1
    assert certain.any() and plan.chosen[certain].all() and plan.pi.sum() == pytest.approx(60) and (plan.pi <= 1).all()


def phase21_exact(codes: np.ndarray, pi: np.ndarray, xi: np.ndarray, y: np.ndarray):
    """Rule E as experiments/database/p21_run.py computes it on unweighted groups (codes 0..K-1): where fewer than five labelled rows
    carry the rarer observed label, that label's count interval as shares, hypergeometric where every row of the group has the same
    inclusion probability, the worst-case Poisson-binomial bound elsewhere (the branch of C and QC). Returns (fires, low, high)."""
    sys.path.insert(0, str(ROOT / "experiments" / "database"))
    import p16_methods as M
    import p21_methods as M21

    N, K = len(codes), int(codes.max()) + 1
    n = np.bincount(codes, minlength=K)
    A = sp.csr_matrix((1.0 / n[codes], (np.arange(N), codes)), shape=(N, K))
    ctx = M.Context(y[:, None], np.full((N, 1), 0.5), np.arange(N) % 2, np.zeros((N, 1), np.int64), codes, A, np.ones(K), A, np.ones(K))
    m, pos, neg = M21.counts(ctx, xi, y)
    s, chosen = np.minimum(pos, neg).astype(np.int64), pos <= neg
    fires = s < M21.SWITCH
    lo, hi = np.zeros(K, np.int64), np.zeros(K, np.int64)
    for k in np.flatnonzero(fires):
        rows = codes == k
        if (pi[rows] == pi[rows][0]).all():
            c = M21.hypergeom_counts([n[k]], [int(m[k])], [s[k]])
        else:
            c = M21.exact_unequal(M21.Shape(ctx), np.array([k]), chosen, xi, y, pi)
        lo[k], hi[k] = c[0][0], c[1][0]
    low, high = M21.count_to_share(lo, hi, n.astype(float), chosen)
    return fires, low, high


def rows_of(n, pi, labels=(), weight=1.0):
    """One group's rows as (inclusion probability, label or None if not labelled, weight); the first len(labels) rows are labelled."""
    pi, weight = np.broadcast_to(pi, n), np.broadcast_to(weight, n)
    return [(float(pi[i]), labels[i] if i < len(labels) else None, float(weight[i])) for i in range(n)]


def hand_plan(groups: dict):
    """A Plan whose inclusion probabilities and draw are set by hand: groups maps a name to its rows (rows_of)."""
    rows = [(name, *r) for name in sorted(groups) for r in groups[name]]
    N, names = len(rows), sorted(groups)
    codes = np.array([names.index(r[0]) for r in rows])
    pi = np.array([r[1] for r in rows])
    xi = np.array([r[2] is not None for r in rows])
    y = np.array([r[2] or 0 for r in rows], float)
    w = np.array([r[3] for r in rows])
    keys = [f"r{i}" for i in range(N)]
    plan = allocation.Plan(keys, np.full(N, 0.5), names, np.arange(N), codes, w / np.bincount(codes, weights=w)[codes], pi, xi,
                           np.arange(N) % 2)
    return plan, {keys[i]: int(y[i]) for i in np.flatnonzero(xi)}, codes, y


def test_the_exact_interval_matches_phase_21_on_small_cases(monkeypatch):
    plan, labels, codes, y = hand_plan({
        "a": rows_of(30, 0.2, [1, 0, 0, 0, 0, 0]),  # equal probabilities: the hypergeometric interval
        "b": rows_of(20, 0.4, [1, 1, 1, 0, 1, 1, 0, 1], weight=3.0),  # negatives the rarer label; equal weights are an unweighted share
        "c": rows_of(12, 0.25),  # nothing labelled: [0, 1]
        "d": rows_of(25, [1.0, 1.0, 0.3, 0.3, 0.05, 0.6, 0.6] + [0.05] * 14 + [0.3] * 3 + [0.6],  # unequal, two labelled for certain
                     [1, 0, 1, 0, 0, 0, 0]),
        "e": rows_of(6, [0.05] * 5 + [0.06], [1, 1, 0, 0, 0]),  # unequal, and a draw so unlikely that no count is kept
        "f": rows_of(30, 0.5, [1, 0] * 8),  # eight labelled rows of each label: the t interval
        "g": rows_of(20, 0.3, [1, 0, 0, 0, 0, 0], weight=np.arange(1.0, 21.0)),  # a rare label in a weighted share: the t interval
    })
    out = plan.estimate(labels)
    assert out.column("output").to_pylist() == list("abcdefg")
    kind = np.array(out.column("interval").to_pylist())
    assert kind.tolist() == ["exact"] * 5 + ["t", "floor"]  # g is weighted: the variance floor
    low, high = out.column("low").to_numpy(), out.column("high").to_numpy()
    fires, lo21, hi21 = phase21_exact(codes, plan.pi, plan.chosen, y)
    exact = kind == "exact"
    assert fires.tolist() == [True] * 5 + [False, True]  # g has a rare label, but phase 21 defines E for unweighted outputs only
    assert np.array_equal(low[exact], lo21[exact]) and np.array_equal(high[exact], hi21[exact])
    assert (low[2], high[2]) == (0.0, 1.0) and low[4] > high[4]  # c: nothing labelled; e: empty, a miss
    with monkeypatch.context() as m:
        m.setattr(allocation, "SWITCH", 0)  # the switch off: the t interval everywhere
        t = plan.estimate(labels)
    assert np.array_equal(low[~exact], t.column("low").to_numpy()[~exact])
    assert np.array_equal(high[~exact], t.column("high").to_numpy()[~exact])
    assert not np.array_equal(low[exact], t.column("low").to_numpy()[exact])


@pytest.mark.parametrize("group, weight", [("grp", None), ("tags", None), (None, None), ("grp", "weight"), (None, "weight")])
def test_where_the_switch_does_not_fire_the_interval_is_unchanged(group, weight, monkeypatch):
    """Against the same plans with the switch off (SWITCH = 0, the t interval everywhere, which the next test checks against phase 16's
    frozen numbers): only the outputs where the switch fires change, and only their ends; weighted shares never change."""
    con, labels = table()
    kinds = []
    for seed in range(10):
        plan = allocation.plan(con, "reviews", key="id", p="p", group=group, weight=weight, budget=100, seed=seed)
        on = plan.estimate(labels)
        with monkeypatch.context() as m:
            m.setattr(allocation, "SWITCH", 0)
            off = plan.estimate(labels)
        assert "exact" not in off.column("interval").to_pylist()
        for name in ("output", "estimate", "labelled", "rows"):
            assert on.column(name).equals(off.column(name))
        t = np.array(on.column("interval").to_pylist()) == "t"
        for name in ("low", "high"):
            assert np.array_equal(on.column(name).to_numpy()[t], off.column(name).to_numpy()[t])
        kinds += on.column("interval").to_pylist()
    if weight:
        assert set(kinds) == {"floor"}  # every output of this table has unequal weights
    if group == "grp" and not weight:
        assert {"t", "exact"} <= set(kinds)  # both kinds occur, so the comparison above is not empty


def rare_table(seed=0):
    """A group of 200 rows with 4 positives that the cheap model rates like its negatives (p about 0.03), beside an ordinary group of
    400 rows."""
    rng = np.random.default_rng(seed)
    label = np.r_[np.ones(4, int), np.zeros(196, int), (rng.random(400) < 0.4).astype(int)]
    p = np.r_[np.clip(rng.normal(0.03, 0.01, 200), 0.005, 0.2),
              np.clip(0.4 + 0.5 * (label[200:] - 0.4) + rng.normal(0, 0.15, 400), 0.02, 0.98)]
    con = duckdb.connect()
    con.register("incoming", pa.table({"id": [f"r{i}" for i in range(600)], "grp": ["rare"] * 200 + ["big"] * 400, "p": p,
                                       "label": label}))
    con.execute("CREATE TABLE reviews AS SELECT * FROM incoming")
    return con, {f"r{i}": int(v) for i, v in enumerate(label)}, 4 / 200


def test_the_exact_interval_covers_a_rare_label_group(monkeypatch):
    """At 60 labels a draw labels about 0.4 of the rare group's 4 positives: the exact interval covers its share at least 95% of
    the time, phase 16's interval (the switch off) below phase 16's coverage line of 93%."""
    con, labels, truth = rare_table()

    def cover():
        hits, kinds = 0, set()
        for seed in range(1000):
            out = allocation.plan(con, "reviews", key="id", p="p", group="grp", budget=60, seed=seed).estimate(labels)
            k = out.column("output").to_pylist().index("rare")
            hits += out.column("low")[k].as_py() - 1e-12 <= truth <= out.column("high")[k].as_py() + 1e-12
            kinds.add(out.column("interval")[k].as_py())
        return hits / 1000, kinds

    coverage, kinds = cover()
    assert kinds == {"exact"} and coverage >= 0.95
    monkeypatch.setattr(allocation, "SWITCH", 0)
    coverage_t, kinds = cover()
    assert kinds == {"t"} and coverage_t < 0.93


@pytest.mark.parametrize("switch", [0, allocation.SWITCH])
def test_where_nothing_is_capped_it_reproduces_the_design_phase_16_froze(switch, monkeypatch):
    """With the switch off (SWITCH = 0), every interval is phase 16's; with it on, phase 16's where the switch does not fire and phase
    21's exact count interval (this design's probabilities differ: the worst-case Poisson-binomial bound) where it does."""
    sys.path.insert(0, str(ROOT / "experiments" / "database"))
    import p16_data as D
    import p16_methods as M

    monkeypatch.setattr(allocation, "SWITCH", switch)
    con, labels = table()
    rows = con.execute("SELECT id, grp, p, label FROM reviews").fetchall()
    keys = [r[0] for r in rows]
    codes = np.unique([r[1] for r in rows], return_inverse=True)[1]
    y, p = np.array([[r[3]] for r in rows], float), np.array([[r[2]] for r in rows], float)
    fold = allocation.folds(keys, "p16|test|")
    assert (fold == D.folds("test", keys)).all()
    A = D._membership(codes)
    h = np.full(A.shape[1], 0.10)
    ctx = M.Context(y, p, fold, np.searchsorted(D.EDGES, p, side="right"), codes, A, h, A, h)
    pi = M.static_pi(ctx, "QC", 40)
    assert pi.max() < 0.8  # at 40 labels the water-filling caps no row, so phase 16's mixture and this module's agree
    for r in range(20):
        U1, _ = M.uniforms(9, r, len(keys))
        xi, pi_, yhat = M.single_stage(ctx, pi, U1)
        theta, V = M.common(ctx, xi, pi_, yhat)
        lo, hi = M.interval(theta, V, ctx.labelled(xi & (pi_ < 1)) - 1, ctx.labelled(~xi) == 0)
        plan = allocation.plan(con, "reviews", key="id", p="p", group="grp", budget=40, h=0.10, uniforms=U1, salt="p16|test|")
        assert np.allclose(plan.pi, pi_) and (plan.chosen == xi).all()
        out = plan.estimate(labels)
        exact = np.array(out.column("interval").to_pylist()) == "exact"
        if switch:
            fires, lo21, hi21 = phase21_exact(codes, pi_, xi, y[:, 0])
            assert np.array_equal(exact, fires)
            lo, hi = np.where(exact, lo21, lo), np.where(exact, hi21, hi)
        else:
            assert not exact.any()
        assert np.allclose(out.column("estimate").to_numpy(), theta)
        assert np.allclose(out.column("low").to_numpy(), lo) and np.allclose(out.column("high").to_numpy(), hi)


def test_it_reproduces_the_design_phase_17_froze(monkeypatch):
    """One output weighted by a heavy-tailed count, like papers weighted by their citations: phase 17's query-aware design,
    in which the rows the water-filling caps are labelled for certain."""
    sys.path.insert(0, str(ROOT / "experiments" / "database"))
    import p16_data as D
    import p16_methods as M
    import p17_methods as M17

    con, labels = table()
    cites = 1 + np.floor(np.exp(2.0 * np.random.default_rng(5).standard_normal(300)))
    con.register("extra", pa.table({"cid": [f"r{i}" for i in range(300)], "cites": cites}))
    con.execute("CREATE TABLE cited AS SELECT r.*, e.cites FROM reviews r JOIN extra e ON r.id = e.cid ORDER BY r.rowid")
    rows = con.execute("SELECT id, p, label, cites FROM cited").fetchall()
    keys = [r[0] for r in rows]
    y, p = np.array([[r[2]] for r in rows], float), np.array([[r[1]] for r in rows], float)
    c = np.array([r[3] for r in rows], float)
    A, h = sp.csr_matrix((c / c.sum())[:, None]), np.array([0.01])
    ctx = M.Context(y, p, allocation.folds(keys, "p17|test|"), np.searchsorted(D.EDGES, p, side="right"),
                    np.zeros(len(keys), np.int64), A, h, A, h)
    import p21_methods as M21

    pi = M17.static_pi(ctx, "QC", 60)
    assert (pi >= 1).sum() >= 3  # the heavy tail is capped: the rule this test is about
    for r in range(20):
        U1, U2 = M17.uniforms(9, r, len(keys))
        theta, V, df, certain, xi = M17.draw(ctx, "QC", 60, U1, U2, pi)
        lo, hi = M.interval(theta, V, df, certain)
        plan = allocation.plan(con, "cited", key="id", p="p", weight="cites", budget=60, h=0.01, uniforms=U1, salt="p17|test|")
        assert np.allclose(plan.pi, pi) and (plan.chosen == xi).all()
        out = plan.estimate(labels)
        assert out.column("interval").to_pylist() == ["floor"]  # a weighted share: phase 21's variance floor
        assert np.allclose(out.column("estimate").to_numpy(), theta)
        d = M21.draw_a(ctx, "QC", 60, U1, U2, pi)  # phase 21's draw: phase 17's numbers, plus yhat
        assert np.allclose(d["theta"], theta) and np.allclose(d["V"], V)
        flo, fhi = M21.rule_F(theta, V, df, certain, M21.anticipated_variance(M21.Shape(ctx), d["yhat"], d["pi"]))
        assert np.allclose(out.column("low").to_numpy(), flo) and np.allclose(out.column("high").to_numpy(), fhi)
        with monkeypatch.context() as m:
            m.setattr(allocation, "FLOOR", False)  # the floor off: phase 17's t interval, as frozen
            t = plan.estimate(labels)
        assert t.column("interval").to_pylist() == ["t"]
        assert np.allclose(t.column("low").to_numpy(), lo) and np.allclose(t.column("high").to_numpy(), hi)


def test_the_floor_matches_phase_21_on_weighted_groups():
    """Per-group shares weighted by a column, as a join weights them: the floor's ends equal phase 21's rule F
    (p21_methods.anticipated_variance and rule_F) on the same draws, and are never inside the t interval."""
    sys.path.insert(0, str(ROOT / "experiments" / "database"))
    import p16_data as D
    import p16_methods as M
    import p17_methods as M17
    import p21_methods as M21

    con, labels = table()
    rows = con.execute("SELECT id, grp, p, label, weight FROM reviews").fetchall()
    keys = [r[0] for r in rows]
    codes = np.unique([r[1] for r in rows], return_inverse=True)[1]
    y, p = np.array([[r[3]] for r in rows], float), np.array([[r[2]] for r in rows], float)
    w = np.array([r[4] for r in rows], float)
    K = codes.max() + 1
    A = sp.csr_matrix((w / np.bincount(codes, weights=w)[codes], (np.arange(len(keys)), codes)), shape=(len(keys), K))
    h = np.full(K, 0.10)
    ctx = M.Context(y, p, allocation.folds(keys, "p21|test|"), np.searchsorted(D.EDGES, p, side="right"), codes, A, h, A, h)
    pi = M17.static_pi(ctx, "QC", 60)  # phase 17's water-filling, which caps rows as this module does
    shape = M21.Shape(ctx)
    for r in range(20):
        U1, U2 = M17.uniforms(9, r, len(keys))
        d = M21.draw_a(ctx, "QC", 60, U1, U2, pi)
        plan = allocation.plan(con, "reviews", key="id", p="p", group="grp", weight="weight", budget=60, h=0.10, uniforms=U1,
                               salt="p21|test|")
        assert np.allclose(plan.pi, d["pi"]) and (plan.chosen == d["xi"]).all()
        out = plan.estimate(labels)
        assert set(out.column("interval").to_pylist()) == {"floor"}
        flo, fhi = M21.rule_F(d["theta"], d["V"], d["df"], d["certain"], M21.anticipated_variance(shape, d["yhat"], d["pi"]))
        tlo, thi = M.interval(d["theta"], d["V"], d["df"], d["certain"])
        low, high = out.column("low").to_numpy(), out.column("high").to_numpy()
        assert np.allclose(low, flo) and np.allclose(high, fhi)
        assert (low <= tlo + 1e-12).all() and (high >= thi - 1e-12).all()


def weighted_rare_table(seed=3):
    """A weighted group of 300 rows with 5 positives that the cheap model rates like its negatives, beside an ordinary group of
    300; weights log-normal."""
    rng = np.random.default_rng(seed)
    label = np.r_[np.ones(5, int), np.zeros(295, int), (rng.random(300) < 0.4).astype(int)]
    p = np.r_[np.clip(rng.normal(0.05, 0.02, 300), 0.005, 0.3),
              np.clip(0.4 + 0.5 * (label[300:] - 0.4) + rng.normal(0, 0.15, 300), 0.02, 0.98)]
    w = np.round(np.exp(rng.normal(0, 1, 600)), 3)
    con = duckdb.connect()
    con.register("incoming", pa.table({"id": [f"r{i}" for i in range(600)], "grp": ["rare"] * 300 + ["big"] * 300, "p": p,
                                       "label": label, "w": w}))
    con.execute("CREATE TABLE reviews AS SELECT * FROM incoming")
    return con, {f"r{i}": int(v) for i, v in enumerate(label)}, float((w[:300] * label[:300]).sum() / w[:300].sum())


def test_the_floor_covers_a_weighted_rare_label_more_often(monkeypatch):
    """At 60 labels the floor covers the weighted rare group's share clearly more often than the t interval, and is never
    narrower. It is not a guarantee: where the model rates the rare label's rows like the others, both stay below 93% here
    (about 88% and 76%), as docs/allocation.md says."""
    con, labels, truth = weighted_rare_table()

    def cover():
        hits, ends = 0, []
        for seed in range(400):
            out = allocation.plan(con, "reviews", key="id", p="p", group="grp", weight="w", budget=60, seed=seed).estimate(labels)
            k = out.column("output").to_pylist().index("rare")
            lo, hi = out.column("low")[k].as_py(), out.column("high")[k].as_py()
            hits += lo - 1e-12 <= truth <= hi + 1e-12
            ends.append((lo, hi))
        return hits / 400, np.array(ends)

    floor, f_ends = cover()
    monkeypatch.setattr(allocation, "FLOOR", False)
    t, t_ends = cover()
    assert floor >= t + 0.05
    assert (f_ends[:, 0] <= t_ends[:, 0] + 1e-12).all() and (f_ends[:, 1] >= t_ends[:, 1] - 1e-12).all()
