"""Phase 23 (experiments/database/protocol/p23.txt): the blind audit's sample, page and estimators."""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "database"))

import p23_report as R  # noqa: E402

FOLDER = ROOT / "out" / "database" / "p23"


def test_wilson_known_values():
    lo, hi = R.wilson(5, 10)
    assert abs(lo - 0.2366) < 1e-3 and abs(hi - 0.7634) < 1e-3
    lo, hi = R.wilson(0, 10)
    assert lo == 0.0 and abs(hi - 0.2775) < 1e-3


def test_combined_share():
    # all 119 confident read with share .5; 131 others with 13 hits
    c = R.combined(0.5, 13, 131)
    assert abs(c["estimate"] - (119 * 0.5 + 1243 * 13 / 131) / 1362) < 1e-12
    assert c["lo"] < c["estimate"] < c["hi"]
    # the finite-population size makes the interval narrower than Wilson with n = 131
    lo, hi = R.wilson(13, 131)
    assert c["s_U_hi"] - c["s_U_lo"] < hi - lo


def test_sides():
    dis = {"stratum": "U", "label": 1, "answer": 0}
    agr = {"stratum": "A", "label": 1, "answer": 1}
    assert R.side(dis, "positive") == "label" and R.side(dis, "negative") == "Jev" and R.side(dis, "cant") == "cant"
    assert R.side(agr, "positive") == "both" and R.side(agr, "negative") == "neither"


@pytest.mark.skipif(not (FOLDER / "key" / "key.csv").exists(), reason="the sample (p23_sample.py) is not on disk")
def test_sample_and_blinding():
    with open(FOLDER / "key" / "key.csv", newline="", encoding="utf-8") as f:
        key = list(csv.DictReader(f))
    assert len(key) == 300 and sorted(int(k["item"]) for k in key) == list(range(1, 301))
    assert {s: sum(k["stratum"] == s for k in key) for s in "CUA"} == {"C": 119, "U": 131, "A": 50}
    assert len({k["key"] for k in key}) == 300
    for k in key:
        p, y, a = float(k["p"]), int(k["label"]), int(k["answer"])
        assert a == int(p >= 0.5)
        if k["stratum"] == "C":
            assert a != y and (p >= 0.9 or p <= 0.1)
        elif k["stratum"] == "U":
            assert a != y and 0.1 < p < 0.9
        else:
            assert a == y
    page = (FOLDER / "audit.html").read_text(encoding="utf-8")
    items = json.loads(re.search(r"const ITEMS = (\[.*?\]);\n", page, re.S).group(1))
    assert len(items) == 300 and all(set(it) == {"item", "text"} for it in items)  # the item number and the text only
    assert not any(k["key"] in page for k in key)  # no movie or review id
    sheet = (FOLDER / "audit_sheet.csv").read_text(encoding="utf-8").splitlines()[0]
    assert sheet == "item,review,reading,note"


def test_rehearsal_runs(tmp_path, monkeypatch):
    if not (FOLDER / "key" / "key.csv").exists():
        pytest.skip("the sample is not on disk")
    monkeypatch.setattr(R, "OUT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["p23_report.py", "--rehearsal"])
    R.lines.clear()
    assert R.main() == 0
    res = json.loads((tmp_path / "p23_rehearsal" / "results.json").read_text())
    assert res["items"] == 300 and res["main1"] in ("material", "small", "unsettled")
