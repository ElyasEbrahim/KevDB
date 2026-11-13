"""Easy mistakes in phase 19: the sample (votes, empty reviews, duplicates, hash order), the queries' truths, the folds, the random numbers,
that the requests are what jev_noul sends, and the cells of the standard. Synthetic data only: reads no data file, calls no model."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "database"))

import p19_collect as C  # noqa: E402
import p19_data as D  # noqa: E402


def write_raw(folder: Path) -> None:
    rows = {
        "Digital_Music": [("a", "u1", 1000, 3, "Great", "Loved it", 5.0), ("a", "u1", 1000, 3, "Great", "Loved it", 5.0),  # duplicate
                          ("b", "u2", 2000, 0, "Meh", "No votes", 2.0), ("c", "u3", 3000, 1, "", "", 4.0), ("d", "u4", 4000, 7, "Bad", "Broke", 1.0)],
        "Gift_Cards": [("e", "u5", 1262304000000, 2, "Fine", "ok", 4.0)],
        "Magazine_Subscriptions": [("f", "u6", 1609459200000, 1, "Late", "Never came", 1.0)],
        "Subscription_Boxes": [("g", "u7", 1640995200000, 40, "Fun", "Every month", 5.0)],
    }
    folder.mkdir(parents=True)
    for category, rs in rows.items():
        with open(folder / f"{category}.jsonl", "w") as f:
            for asin, user, ts, votes, title, text, rating in rs:
                f.write(json.dumps({"parent_asin": asin, "user_id": user, "timestamp": ts, "helpful_vote": votes, "title": title, "text": text,
                                    "rating": rating}) + "\n")


def test_the_sample_keeps_voted_non_empty_unique_reviews_in_hash_order(tmp_path, monkeypatch):
    write_raw(tmp_path / "raw")
    monkeypatch.setattr(D, "RAW", tmp_path / "raw")
    monkeypatch.setattr(D, "REVIEWS", tmp_path / "reviews.jsonl")
    monkeypatch.setattr(D, "SAMPLE", 4)
    D.build()
    got = [json.loads(line) for line in open(tmp_path / "reviews.jsonl")]
    eligible = ["Digital_Music|a|u1|1000", "Digital_Music|d|u4|4000", "Gift_Cards|e|u5|1262304000000",
                "Magazine_Subscriptions|f|u6|1609459200000", "Subscription_Boxes|g|u7|1640995200000"]
    expected = sorted(sorted(eligible, key=lambda k: hashlib.sha256(f"p19|{k}".encode()).hexdigest())[:4])
    assert [r["key"] for r in got] == expected
    assert all(r["votes"] >= 1 for r in got) and {r["category"] for r in got} <= set(D.CATEGORIES)


def test_years_and_strata():
    assert D.year_of(1262304000000) == 2010 and D.year_of(1640995200000) == 2022
    assert list(D.strata(np.array([1, 2, 4, 5, 19, 20, 99, 100, 5000]))) == [0, 1, 1, 2, 2, 3, 3, 4, 4]


def reviews(n=300, seed=0):
    rng = np.random.default_rng(seed)
    votes = np.floor(np.exp(rng.normal(0.5, 1.4, n))) + 1
    years = rng.choice([2003, 2006, 2010, 2015, 2020], n)
    yg = np.where(years < D.FIRST_YEAR, 0, years - D.FIRST_YEAR + 1)
    rev = D.Reviews(np.array([f"k{i}" for i in range(n)]), (rng.random(n) < 0.7).astype(float), {"jev": rng.random(n), "kev-0.8b": rng.random(n)},
                    votes, rng.integers(0, 4, n), np.unique(yg, return_inverse=True)[1])
    rev.years = years
    return rev


def test_truths_follow_the_standard():
    rev = reviews()
    qs = D.queries(rev)
    for k in range(4):
        m = rev.category == k
        assert qs["R1"].truth(rev.y)[k] == pytest.approx(rev.votes[m] @ rev.y[m] / rev.votes[m].sum())
    for g in range(rev.year_group.max() + 1):
        m = rev.year_group == g
        assert qs["R2"].truth(rev.y)[g] == pytest.approx(rev.votes[m] @ rev.y[m] / rev.votes[m].sum())
    assert qs["R3"].truth(rev.y)[0] == pytest.approx(rev.y.mean())
    assert qs["R2"].outputs[0] == "2003-2007" and qs["R2"].outputs[1:] == ["2010", "2015", "2020"]
    assert qs["R1"].outputs == list(D.CATEGORIES)


def test_folds_and_random_numbers_follow_the_standard():
    import p19_run as R

    keys = ["Digital_Music|a|u1|1000", "Gift_Cards|e|u5|1262304000000"]
    assert list(D.folds(keys)) == [int(hashlib.sha256(f"p19|amazon|{k}".encode()).hexdigest()[0], 16) % 2 for k in keys]
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261113, 1, 7])))
    u1, u2 = R.uniforms(1, 7, 5)
    assert np.allclose(u1, rng.random(5)) and np.allclose(u2, rng.random(5))


def test_the_collection_sends_what_jev_noul_sends():
    from kevdb import sql

    review = {"key": "x", "title": "Nice \"box\"", "text": "a" * 2500, "rating": 5.0}
    state, questions = C.item(review)
    assert state == sql._state(json.dumps({"title": review["title"], "review": review["text"][:2000]}))
    assert questions == {"q": {"type": "noul", "instructions": C.QUESTION}} and "rating" not in json.dumps(state)


def test_the_cells_are_those_of_the_standard():
    import p19_run as R

    names = [c.name for c in R.cells()]
    assert len(names) == len(set(names)) == 2 * 3 * 5 * 8
    assert "J/jev/R1/QC.B1000" in names and "S1/kev-0.8b/R2/G.B16000" in names
