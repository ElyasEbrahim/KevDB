"""Easy mistakes in phase 17: that the designs with one label column per output reduce to phase 16's on a single column and coincide where
the standard says they must, that every design's estimate is unbiased on a weighted multi-output query, that the confidence sequence for
sampling without replacement covers at every time and the sequential rules stop where they should, the queries' truths, the parsing of the
fetch and that the collection's requests are those jev_nouls sends. Synthetic tables only: reads no data file, calls no model."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "database"))

import p16_data as D16  # noqa: E402
import p16_methods as M  # noqa: E402
import p17_collect as C  # noqa: E402
import p17_data as D  # noqa: E402
import p17_fetch as F  # noqa: E402
import p17_methods as M17  # noqa: E402


def papers(n=600, seed=0):
    """Papers with one primary category among five topics or another, heavy-tailed yearly citations and a biased cheap model."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(6, n, p=[0.2, 0.1, 0.3, 0.05, 0.05, 0.3])
    y = np.zeros((n, 5))
    y[pick < 5, pick[pick < 5]] = 1.0
    p = np.clip(0.75 * y + 0.1 + rng.normal(0, 0.15, (n, 5)), 0.01, 0.99)
    k = np.floor(np.exp(1.6 * rng.standard_normal(n) + 1.0))
    cites = np.floor(k[:, None] * rng.dirichlet(np.ones(5), n))
    keys = np.array([f"2001.{i:05d}" for i in range(n)])
    primary = np.array(D.TOPICS + ("cs.XX",))[pick]
    return D.Papers(keys, y, {"jev": p, "kev-0.8b": p}, {"merged": cites, "arxiv": np.floor(cites / 2)}, primary)


def context(q: D.Query, pap: D.Papers):
    y, p = q.tiled(pap.y), q.tiled(pap.p["jev"])
    bins = np.searchsorted(D16.EDGES, p, side="right").astype(np.int64)
    return M.Context(y, p, pap.fold[q.rows], bins, q.cells, q.A, q.h, q.AG, q.hG)


def single_column(n=400, seed=0, weighted=True):
    """A phase 16 style context with one label column: a weighted scalar or per-group shares."""
    rng = np.random.default_rng(seed)
    g = np.sort(rng.choice(6, n))
    y = (rng.random(n) < 0.6).astype(float)[:, None]
    p = np.clip(0.6 * y + 0.2 + rng.normal(0, 0.15, (n, 1)), 0.01, 0.99)
    fold = D16.folds("test", [str(i) for i in range(n)])
    bins = np.searchsorted(D16.EDGES, p, side="right")
    if weighted:
        k = 1 + np.floor(np.exp(1.5 * rng.standard_normal(n)))
        A = sp.csr_matrix((k / k.sum())[:, None])
        AG = sp.csr_matrix(np.full((n, 1), 1.0 / n))
    else:
        A = AG = D16._membership(g)
    h = np.full(A.shape[1], 0.05)
    return M.Context(y, p, fold, bins, g, A, h, AG, h)


@pytest.mark.parametrize("weighted, design", [(True, "U"), (True, "C"), (False, "U"), (False, "C"), (False, "QU"), (False, "QC")])
def test_single_stage_designs_reduce_to_phase_16_where_nothing_is_capped(weighted, design):
    ctx = single_column(weighted=weighted)
    pi = M17.static_pi(ctx, design, 80)
    assert (pi < 1).all() and np.allclose(pi, M.static_pi(ctx, design, 80))


def test_capped_rows_are_labelled_with_certainty():
    w = np.array([1.0, 1.0, 0.5, 0.25, 0.25, 0.0])
    out = M17.mixture(w, w.sum())
    assert (out[:2] == 1).all() and out.sum() == pytest.approx(w.sum())
    assert np.allclose(out[2:], 0.8 * w[2:] + 0.2 * (w.sum() - 2) / 4) and (out <= 1).all() and (out[2:] > 0).all()
    assert np.allclose(M17.mixture(w[2:], 1.0), M.mixture(w[2:], 1.0))  # nothing capped: phase 16's mixture
    ctx = single_column(weighted=True)
    pi = M17.static_pi(ctx, "QU", 80)
    k = ctx.A.toarray()[:, 0]
    assert pi.sum() == pytest.approx(80) and (pi[k == k.max()] == 1).all() and (pi <= 1).all()


@pytest.mark.parametrize("weighted", [True, False])
def test_g_reduces_to_phase_16_on_one_column(weighted):
    ctx = single_column(weighted=weighted)
    for r in range(5):
        U1, U2 = M.uniforms(9, r, ctx.N)
        a, b = M17.two_stage_G(ctx, 80, U1, U2), M.two_stage(ctx, "G", 80, U1, U2)
        assert (a[0] == b[0]).all() and np.allclose(a[1], b[1]) and np.allclose(a[2], b[2])


def test_uniform_influence_makes_qc_equal_c_and_qu_equal_u():
    pap = papers()
    ctx = context(D.queries(pap)["A3"], pap)
    assert np.allclose(M17.static_pi(ctx, "QC", 60), M17.static_pi(ctx, "C", 60))
    assert np.allclose(M17.static_pi(ctx, "QU", 60), M17.static_pi(ctx, "U", 60))


@pytest.mark.parametrize("query", ["A1", "A2", "A3"])
@pytest.mark.parametrize("design", ["U", "C", "QU", "QC"])
def test_budgets_are_met(query, design):
    pap = papers()
    ctx = context(D.queries(pap)[query], pap)
    assert M17.static_pi(ctx, design, 120).sum() == pytest.approx(120)


def test_fanout_designs_follow_the_citations():
    pap = papers()
    q = D.queries(pap)["A1"]
    ctx = context(q, pap)
    pi = M17.static_pi(ctx, "QU", 60)
    c = pap.cites["merged"].sum(axis=1)[q.rows]
    for rows in ctx.folds:  # below the cap, .8 lambda_j c + .2 B/N: linear in the citations within each fold
        free = rows & (pi < pi[rows].max() - 1e-9)
        assert free.sum() > 10 and np.corrcoef(pi[free], c[free])[0, 1] > 0.9999
        assert pi[rows][c[rows].argmax()] == pi[rows].max()


@pytest.mark.parametrize("query", ["A1", "A2"])
@pytest.mark.parametrize("design", ["U", "C", "G", "QU", "QC"])
def test_every_design_is_unbiased_on_weighted_outputs(query, design):
    pap = papers(seed=1)
    q = D.queries(pap)[query]
    ctx = context(q, pap)
    truth = q.truth(pap.y)
    pi = None if design == "G" else M17.static_pi(ctx, design, 90)
    est = []
    for r in range(1500):
        U1, U2 = M17.uniforms(7, r, ctx.N)
        est.append(M17.draw(ctx, design, 90, U1, U2, pi)[0])
    est = np.array(est)
    se = est.std(axis=0, ddof=1) / np.sqrt(len(est))
    assert (np.abs(est.mean(axis=0) - truth) <= 4.5 * se + 1e-9).all()


def test_truths_follow_the_standard():
    pap = papers()
    qs = D.queries(pap)
    c = pap.cites["merged"]
    plus = c.sum(axis=1) >= 1
    w = c.sum(axis=1)[plus]
    assert np.allclose(qs["A1"].truth(pap.y), w @ pap.y[plus] / w.sum())
    a2 = qs["A2"].truth(pap.y).reshape(5, 5)
    for yr in range(5):
        assert np.allclose(a2[yr], c[plus, yr] @ pap.y[plus] / c[plus, yr].sum())
    assert np.allclose(qs["A3"].truth(pap.y), pap.y.mean(axis=0))
    assert qs["A2"].outputs[6] == "2022 cs.CL" and qs["A2"].K == 25
    assert list(D.strata(np.array([0, 1, 4, 5, 19, 20, 99, 100, 5000]))) == [0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_the_confidence_sequence_covers_at_every_time():
    rng = np.random.default_rng(3)
    n, R = 60, 2000
    x = np.clip(rng.beta(2, 5, n) + (rng.random(n) < 0.1) * 0.5, 0, 1)
    order = np.argsort(rng.random((R, n)), axis=1)
    lo, hi = M17.confidence_sequence(x[order], n)
    lo, hi = np.maximum.accumulate(lo, axis=1), np.minimum.accumulate(hi, axis=1)
    miss = ((lo > x.mean() + 1e-12) | (hi < x.mean() - 1e-12)).any(axis=1)
    assert miss.mean() <= 0.05
    assert (hi[:, -1] - lo[:, -1] < hi[:, 0] - lo[:, 0]).all()


def test_sequential_rules_stop_where_they_should():
    rng = np.random.default_rng(4)
    n, R = 80, 300
    order = np.argsort(rng.random((R, n)), axis=1)
    y = (rng.random(n) < 0.9).astype(float)
    p = np.clip(0.8 * y + 0.1, 0, 1)
    used, lo, hi, verdict = M17.sequential(y, p, order, "verdict")
    assert (used < n).mean() > 0.9 and verdict[used < n].all() and (lo[used < n] >= 0.55).all()  # far above 60%: decided early, ">= 60%"
    used, lo, hi, _ = M17.sequential(y, p, order, "width", h=0.10)
    assert ((hi - lo) / 2 <= 0.10 + 1e-12).all()
    # an unreachable width: every row labelled and the exact share (an empty intersection, a miss, does not stop it)
    used, lo, hi, _ = M17.sequential(y, None, order, "width", h=0.0)
    assert (used == n).all() and np.allclose(lo, y.mean()) and np.allclose(hi, y.mean())
    y2 = np.r_[np.ones(30), np.zeros(70)]
    order2 = np.argsort(rng.random((R, 100)), axis=1)
    used, lo, hi, verdict = M17.sequential(y2, None, order2, "verdict")
    assert not verdict.any() and (hi < 0.65).all()  # 30%: never ">= 60%"


def test_parsing_of_the_arxiv_feed_and_the_citation_sums():
    feed = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <opensearch:totalResults>1</opensearch:totalResults>
  <entry>
    <id>http://arxiv.org/abs/2001.00001v3</id><updated>2020-03-01T00:00:00Z</updated><published>2020-01-01T00:12:34Z</published>
    <title>A  Title
      over lines</title><summary> An abstract,
      with spaces. </summary>
    <arxiv:primary_category term="cs.CV" scheme="http://arxiv.org/schemas/atom"/>
    <category term="cs.CV" scheme="http://arxiv.org/schemas/atom"/><category term="cs.LG" scheme="http://arxiv.org/schemas/atom"/>
  </entry>
</feed>"""
    total, entries = F.parse_feed(feed.encode())
    assert total == 1 and entries[0]["id"] == "2001.00001" and entries[0]["version"] == "v3" and entries[0]["primary"] == "cs.CV"
    assert entries[0]["title"] == "A Title over lines" and entries[0]["abstract"] == "An abstract, with spaces."
    assert entries[0]["categories"] == ["cs.CV", "cs.LG"]
    works = {"W1": {"counts_by_year": [{"year": 2026, "cited_by_count": 9}, {"year": 2021, "cited_by_count": 2}]},
             "W2": {"counts_by_year": [{"year": 2021, "cited_by_count": 1}, {"year": 2025, "cited_by_count": 4}]}}
    assert F.per_year(works, ["W1", "W2"]) == {"2021": 3, "2022": 0, "2023": 0, "2024": 0, "2025": 4}
    assert F.bare("https://doi.org/10.48550/arXiv.2001.00001") == "10.48550/arxiv.2001.00001"
    assert F.ARXIV_ID.findall("http://arxiv.org/abs/2001.00179 https://doi.org/10.48550/arxiv.2001.00002") == ["2001.00179", "2001.00002"]


def test_the_collection_sends_what_jev_nouls_sends():
    from kevdb import sql

    paper = {"id": "2001.00001", "title": "T", "abstract": "An abstract with \"quotes\" and $x^2$."}
    state, questions = C.item(paper)
    assert state == sql._state(json.dumps({"title": paper["title"], "abstract": paper["abstract"]}))
    assert questions == {f"q{k}": {"type": "noul", "instructions": q} for k, q in enumerate(C.QUESTIONS)}
    assert len(C.QUESTIONS) == len(C.TOPICS) == 5 and all(t in q for t, q in zip(C.TOPICS, C.QUESTIONS))


def test_folds_follow_the_standard():
    import hashlib

    keys = ["2001.00001", "2005.14165"]
    expected = [int(hashlib.sha256(f"p17|arxiv|{k}".encode()).hexdigest()[0], 16) % 2 for k in keys]
    assert list(D.folds(keys)) == expected


def test_labels_needed_follows_phase_16_on_the_grid_and_never_exceeds_the_population():
    grid, losses = [100, 1000, 4000], [10.0, 1.0, 0.25]
    for target in (20.0, 3.0, 0.5, 0.25):  # below the grid (slope -1) and on it: phase 16's rule
        assert M17.labels_needed(grid, losses, target, 17000) == pytest.approx(M.labels_needed(grid, losses, target))
    # beyond the grid the loss falls like 1/B - 1/N: half the loss at 4,000 needs 1/B = 1/N + (1/4000 - 1/N)/2
    N = 17000
    assert M17.labels_needed(grid, losses, 0.125, N) == pytest.approx(1 / (1 / N + (1 / 4000 - 1 / N) / 2))
    assert M17.labels_needed(grid, losses, 1e-9, N) <= N and M17.labels_needed(grid, losses, 0.125, N) < 8000


def test_the_cells_are_those_of_the_standard():
    import p17_run as R

    names = [c.name for c in R.cells()]
    assert len(names) == len(set(names)) and D.BUDGETS == (100, 200, 500, 1000, 2000, 4000, 8000, 16000) and D.PRIMARY == 1000
    assert sum(c.part == "A" for c in R.cells()) == 3 * 5 * 8 and sum(c.part == "S2" for c in R.cells()) == 2 * 5 * 8
    assert sum(c.part == "B" for c in R.cells()) == 5 * 6 + 4 * 4 and sum(c.part == "Bseq" for c in R.cells()) == 6
    assert "A/jev.merged/A2/QC.B1000" in names and "B/Q2/D.B12000" in names and "Bseq/B2/SEQ" in names
