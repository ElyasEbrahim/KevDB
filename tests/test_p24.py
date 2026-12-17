"""Phase 24 (experiments/database/protocol/p24.txt): the effective number of rows, leaving the most-voted reviews out, the strict line, the
Monte Carlo errors, and the second reader. Tests on real data only reproduce frozen results at the paper's line."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "experiments" / "database"
sys.path.insert(0, str(HERE))

import p24_methods as M24  # noqa: E402

OUT = ROOT / "out" / "database"
REAL = os.environ.get("P24_REHEARSAL") != "1" and (OUT / "p22" / "units").exists()


# ---------------------------------------------------------------- pure functions

def test_n_eff_and_top_shares_on_hand_cases():
    assert M24.n_eff(np.array([1.0, 1.0, 1.0, 1.0])) == pytest.approx(4.0)
    assert M24.n_eff(np.array([3.0, 1.0, 0.0])) == pytest.approx(16 / 10)  # zeros are not rows
    assert M24.n_eff(np.array([0.29, 0.16] + [0.55 / 1000] * 1000)) < 9.2
    assert [M24.top_count(n) for n in (1934, 8247, 3882, 5778, 2093, 50)] == [19, 82, 39, 58, 21, 1]
    assert M24.top_share(np.array([5.0, 3.0, 2.0, 0.0])) == pytest.approx(0.5)  # 3 rows: the top 1% is one row
    m = M24.column_measures(np.array([0.5, 0.25, 0.25, 0.0]), np.array([1.0, 0.4, 0.4, 0.0]))
    assert m["rows"] == 3 and m["certain_rows"] == 1 and m["certain_share"] == pytest.approx(0.5) and m["largest"] == pytest.approx(0.5)


def test_removal_breaks_ties_by_row_order_within_each_category():
    votes = np.array([5, 9, 9, 1, 9, 7, 7])
    cat = np.array([0, 0, 0, 0, 0, 1, 1])
    assert np.flatnonzero(M24.removed(votes, cat, "k1")).tolist() == [1, 5]  # the first of the tied rows
    assert np.flatnonzero(M24.removed(votes, cat, "k10")).tolist() == list(range(7))  # k beyond the category: all of it
    assert not M24.removed(votes, cat, "k0").any()
    big = np.arange(300)[::-1].astype(float)
    assert M24.removed(big, np.zeros(300, int), "k1pct").sum() == 3 and M24.removed(big, np.zeros(300, int), "k1pct")[:3].all()


def test_kappa_and_bands_on_hand_tables():
    t = np.array([[20, 5], [10, 15]])
    assert M24.kappa(t) == pytest.approx((0.7 - 0.5) / 0.5)
    t3 = np.array([[10, 2, 1], [3, 8, 2], [1, 1, 2]])  # n = 30: p_o = 20/30; p_e = (13*14 + 13*11 + 4*5) / 900
    assert M24.kappa(t3) == pytest.approx((20 / 30 - 345 / 900) / (1 - 345 / 900))
    assert M24.kappa(M24.table(["positive", "cant"], ["positive", "cant"])) == pytest.approx(1.0)
    assert [M24.band(x) for x in (0.40, 0.41, 0.60, 0.61, 0.80, 0.81)] == ["fair or worse", "moderate", "moderate", "substantial",
                                                                           "substantial", "almost perfect"]


def test_bootstrap_keeps_each_stratum_and_shares_follow_phase_23():
    strata = np.array(["C"] * 4 + ["U"] * 5 + ["A"] * 2)
    idx = M24.bootstrap_indices(strata, M24.rng_of(1), 50)
    assert idx.shape == (50, 11) and (strata[idx] == strata[None, :]).all()
    assert M24.side("C", 1, "positive") == "label" and M24.side("U", 1, "negative") == "Jev" and M24.side("A", 0, "negative") == "both"
    assert M24.combined(["Jev", "label"], ["Jev"], "Jev") == pytest.approx((119 * 0.5 + 1243 * 1.0) / 1362)


# ---------------------------------------------------------------- part E: the draw and the page

def test_draw_takes_40_44_16_and_numbers_them_once():
    import p24_sample as S

    key = ([{"item23": i, "row": i, "key": f"k{i}", "stratum": "C", "label": 1, "p": 0.95, "answer": 0} for i in range(1, 120)]
           + [{"item23": i, "row": i, "key": f"k{i}", "stratum": "U", "label": 0, "p": 0.6, "answer": 1} for i in range(120, 251)]
           + [{"item23": i, "row": i, "key": f"k{i}", "stratum": "A", "label": 1, "p": 0.8, "answer": 1} for i in range(251, 301)])
    items = S.draw(list(reversed(key)))  # the draw sorts by phase 23's item number first
    assert sorted(it["item"] for it in items) == list(range(1, 101))
    assert {s: sum(it["stratum"] == s for it in items) for s in "CUA"} == {"C": 40, "U": 44, "A": 16}
    assert len({it["item23"] for it in items}) == 100
    assert [it["item23"] for it in S.draw(key)] == [it["item23"] for it in items]


def test_page_shows_number_and_text_only_and_uses_its_own_file_and_key():
    import p24_sample as S

    items = [{"item": 1, "item23": 77, "row": 4321, "key": "m-secret|998877", "stratum": "C", "label": 1, "p": 0.97, "answer": 0,
              "review": "A quiet, lovely film."}]
    page = S.page_html(items)
    assert "A quiet, lovely film." in page and '"item": 1' in page
    for leak in ("m-secret", "998877", "4321", '"stratum"', '"label"', '"answer"', "item23"):
        assert leak not in page
    assert "out/database/p24/reader2/labels.csv" in page and "p24-reader2-v1" in page
    assert "p23-audit-v1" not in page and "out/database/p23/labels.csv" not in page


def test_reader_analysis_on_identical_and_on_opposite_readers():
    import p24_reader as RD

    key = [{"item": i, "item23": i, "stratum": s, "label": i % 2, "answer": 1 - i % 2 if s != "A" else i % 2}
           for i, s in enumerate(["C"] * 40 + ["U"] * 44 + ["A"] * 16, start=1)]
    r = [("positive", "negative", "cant")[i % 3] for i in range(100)]
    same = RD.analyse(key, r, r, M24.rng_of(5))
    assert same["point"]["kappa_all"] == pytest.approx(1.0) and same["point"]["diff_Jev"] == 0 and same["point"]["agree_verdicts"] == 1
    flip = {"positive": "negative", "negative": "positive", "cant": "cant"}
    other = RD.analyse(key, r, [flip[x] for x in r], M24.rng_of(5))
    assert other["point"]["kappa_all"] < 0.5 and other["point"]["agree_verdicts"] == 0


# ---------------------------------------------------------------- real data: reproduce frozen results at the paper's line

def _same_summary(new: dict, frozen: dict) -> None:
    new = json.loads(json.dumps(new))
    for key in ("outputs", "h", "N", "reps", "labels_mean", "second_calls_mean", "halfwidth", "has2", "by_truth"):
        assert new[key] == frozen[key], key


@pytest.mark.skipif(not REAL, reason="needs the frozen cells of phases 19, 20 and 22")
def test_part_b_with_nothing_removed_reproduces_the_frozen_cells():
    import p19_run as R19
    import p20_run as R20
    import p22_run as R22
    import p24_run as R

    checks = [(R.Cell("p19", "k0", "jev", "R1", "U", 1000), R19.path_of(R19.Cell("J", "R1", "U", 1000))),
              (R.Cell("p19", "k0", "kev-0.8b", "R2", "QC", 500), R19.path_of(R19.Cell("S1", "R2", "QC", 500))),
              (R.Cell("p19", "k0", "jev", "R1", "G", 200), R19.path_of(R19.Cell("J", "R1", "G", 200))),
              (R.Cell("p19", "k0", "jev", "R1", "PPS", 1000), R22.path_of(R22.Unit("A", 19, "J", "jev", "R1", 1000))),
              (R.Cell("p20A", "k0", "jev", "A1", "QU", 200), R20.path_of(R20.Cell("A", "products_s", "jev", "A1", "QU", 200))),
              (R.Cell("p20A", "k0", "pplx-decider-v1.2", "A2", "G", 400),
               R20.path_of(R20.Cell("A", "products_s", "pplx-decider-v1.2", "A2", "G", 400))),
              (R.Cell("p20A", "k0", "kev-0.8b", "A1", "PPS", 200), R22.path_of(R22.Unit("A", 20, "A", "kev-0.8b", "A1", 200)))]
    for cell, frozen in checks:
        _same_summary(R.run_cell(cell, 2000), json.loads(frozen.read_text()))


@pytest.mark.skipif(not REAL, reason="needs the frozen cells and results of phases 20-22")
def test_paper_line_rereading_reproduces_the_frozen_readings():
    import p24_report as REP

    with REP.line(*M24.PAPER_LINE):
        s = REP.statements()
    p22 = json.loads((OUT / "p22" / "results.json").read_text())
    frozen = {f"{r['group']}/{r['cheap']}/{r['query']}": r for r in p22["A"] if r["phase"] == 17 and not r["control"]}
    assert set(s["S1"]) == set(frozen)
    for k, r in s["S1"].items():
        assert (r["weight"], r["uncertainty"], r["model"]) == (frozen[k]["weight"], frozen[k]["uncertainty"], frozen[k]["model"])
    frozen2 = {f"p{r['phase']}/{r['group']}/{r['cheap']}/{r['query']}": r for r in p22["A"] if r["phase"] in (19, 20) and not r["control"]}
    for k, r in s["S2"].items():
        assert (r["weight"], r["uncertainty"], r["model"]) == (frozen2[k]["weight"], frozen2[k]["uncertainty"], frozen2[k]["model"])
    assert s["S3"]["B1"]["readings"] == 108
    assert s["S3"]["B1"]["valid"] == {"U": 82, "C": 88, "G": 74, "QC": 68, "S": 85, "MB": 10}
    assert s["S3"]["B1"]["verdicts"] == {"does not pay off": 27, "not reliable": 40, "pays off": 41}
    assert s["S3"]["B2"]["valid"]["MB"] == 18 and s["S3"]["B2"]["readings"] == 33
    p21 = json.loads((OUT / "p21" / "results.json").read_text())
    assert {k: v["verdict"] for k, v in s["S4"].items()} == {k: v["verdict"] for k, v in p21["verdicts"].items()}
    assert s["S5"] == p21["A"]["readings"]
    assert s["S6"]["E_repairs"] is False
    assert [round(s["S6"][n]["uniform_mean"], 3) for n in ("own", "T", "E")] == [0.826, 0.892, 0.931]


@pytest.mark.skipif(not REAL, reason="needs phase 20's cells and results")
def test_resampling_reproduces_phase_20s_shares_from_phase_18s_seed():
    code = "import json, p24_report as R; print(json.dumps(R.phase20_shares()))"
    env = {k: v for k, v in os.environ.items() if not k.endswith("_REHEARSAL")}
    got = json.loads(subprocess.run([sys.executable, "-c", code], cwd=HERE, env=env, capture_output=True, text=True, check=True).stdout)
    p20 = json.loads((OUT / "p20" / "results.json").read_text())["A"]
    want = {f"{cheap}/{q}": v["same_verdict"] for cheap, by in p20.items() for q, v in by.items()}
    assert got == want
