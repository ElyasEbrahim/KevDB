"""Phase 24, part E (experiments/database/protocol/p24.txt): 100 of phase 23's 300 items for a second, independent reader, the page they
read them on, a blank sheet and the key. Reads phase 23's key and phase 16's data; calls no model; downloads nothing. Everything goes to
out/database/p24/reader2 (the texts state no license: local only; the page is read on the owner's machine).

    python experiments/database/p24_sample.py      reader2.html, reader2_sheet.csv, key/key.csv, manifest.json
"""

from __future__ import annotations

import csv
import hashlib
import html
import json
import sys

import numpy as np

import p23_sample as S23
import p24_methods as M24
from paths import OUT

FOLDER = OUT / "p24" / "reader2"
KEY23 = OUT / "p23" / "key" / "key.csv"
SAVE_AS = ("out/database/p23/labels.csv", "out/database/p24/reader2/labels.csv")
STORE = ('const KEY = "p23-audit-v1";', 'const KEY = "p24-reader2-v1";')


def page_template() -> str:
    """Phase 23's page with p24.txt's two changes: where the file is saved, and the browser key the answers are kept under."""
    page = S23.PAGE
    for old, new in (SAVE_AS, STORE):
        if page.count(old) != 1:
            raise SystemExit(f"phase 23's page has changed: {old!r} found {page.count(old)} times")
        page = page.replace(old, new)
    return page


def page_html(items: list[dict]) -> str:
    """The page: the item number and the text only."""
    shown = [{"item": it["item"], "text": it["review"]} for it in items]
    body = page_template().replace("__QUESTION__", html.escape(S23.QUESTION)).replace("__ITEMS__", json.dumps(shown, ensure_ascii=False))
    return "<!doctype html>\n<meta charset=\"utf-8\">\n<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n" + body


def load_key23(path=KEY23) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return [{"item23": int(r["item"]), "row": int(r["row"]), "key": r["key"], "stratum": r["stratum"], "label": int(r["label"]),
                 "p": float(r["p"]), "answer": int(r["answer"])} for r in csv.DictReader(f)]


def draw(key23: list[dict]) -> list[dict]:
    """p24.txt: 40 of C, 44 of U, 16 of A from phase 23's items sorted by item number (rng.choice without replacement, in that order), then
    a permutation of the 100, which numbers them 1-100."""
    rng = M24.rng_of()
    by_item = sorted(key23, key=lambda k: k["item23"])
    picked = []
    for stratum in ("C", "U", "A"):
        pool = [k for k in by_item if k["stratum"] == stratum]
        idx = np.sort(rng.choice(len(pool), M24.DRAW[stratum], replace=False))
        picked += [pool[i] for i in idx]
    order = rng.permutation(len(picked))
    return [{**picked[j], "item": item} for item, j in enumerate(order, start=1)]


def sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    key23 = load_key23()
    sizes = {s: sum(k["stratum"] == s for k in key23) for s in ("C", "U", "A")}
    if sizes != {"C": 119, "U": 131, "A": 50}:
        raise SystemExit(f"phase 23's key has {sizes}")
    items = draw(key23)
    rows = S23.frame()  # phase 16's rows with their texts, checked against phase 16's text hashes
    for it in items:
        if rows.at[it["row"], "key"] != it["key"]:
            raise SystemExit(f"item {it['item']}: phase 23's row {it['row']} is not {it['key']}")
        it["review"] = rows.at[it["row"], "review"]
    FOLDER.mkdir(parents=True, exist_ok=True)
    (FOLDER / "key").mkdir(exist_ok=True)
    (FOLDER / "reader2.html").write_text(page_html(items), encoding="utf-8")
    with open(FOLDER / "reader2_sheet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "review", "reading", "note"])
        for it in items:
            w.writerow([it["item"], it["review"], "", ""])
    with open(FOLDER / "key" / "key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "item23", "row", "key", "stratum", "label", "p", "answer"])
        for it in items:
            w.writerow([it["item"], it["item23"], it["row"], it["key"], it["stratum"], it["label"], repr(it["p"]), it["answer"]])
    manifest = {"seed": [M24.SEED, M24.PHASE], "sizes": sizes, "items": len(items),
                "drawn": {s: sum(it["stratum"] == s for it in items) for s in ("C", "U", "A")},
                "sha256": {name: sha(FOLDER / name) for name in ("reader2.html", "reader2_sheet.csv", "key/key.csv")}}
    (FOLDER / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
