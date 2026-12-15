"""Phase 23 sample (experiments/database/protocol/p23.txt): 300 of phase 16's movie reviews for a blind audit, the page the owner reads
them on, a blank sheet, and the key. Reads phase 16's data; calls no model; downloads nothing. Everything goes to out/database/p23 (the
texts state no license: local only).

    python experiments/database/p23_sample.py      out/database/p23/audit.html, audit_sheet.csv, key/key.csv, manifest.json
"""

from __future__ import annotations

import csv
import hashlib
import html
import json
import sys

import duckdb
import numpy as np

import p16_data as D
from paths import OUT

SEED = (20261214, 23)
N_U, N_A = 131, 50  # drawn from the less confident disagreements and from the agreements; the confident disagreements are all taken
CONFIDENT = (0.9, 0.1)  # p >= .9 or p <= .1, as p23.txt (not 1 - .9, which is below .1 in floating point)
FOLDER = OUT / "p23"
QUESTION = "Is the movie review positive?"


def frame():
    """Phase 16's 15,388 rows (p16_data's order) with the text of each review, checked against p16_data's text hash."""
    rows = D._d1_frame().copy()
    con = duckdb.connect()
    texts = con.execute(f"""SELECT DISTINCT id, reviewId, reviewText, substr(sha256(reviewText), 1, 16) AS h
                            FROM read_csv('{D.MOVIE}/Reviews.csv')""").fetchdf()
    texts["key"] = texts["id"] + "|" + texts["reviewId"].astype(str)
    texts = texts.drop_duplicates(["key", "h"])
    if texts["key"].duplicated().any():
        raise SystemExit("a review id carries two texts")
    by_key = texts.set_index("key")
    rows["review"] = rows["key"].map(by_key["reviewText"])
    if (rows["key"].map(by_key["h"]) != rows["text"]).any():
        raise SystemExit("texts do not match phase 16's hashes")
    return rows


def draw(rows) -> list[dict]:
    p, y = rows["jev"].to_numpy(float), rows["y"].to_numpy(int)
    a = (p >= 0.5).astype(int)
    dis = a != y
    conf = (p >= CONFIDENT[0]) | (p <= CONFIDENT[1])
    C, U, A = np.flatnonzero(dis & conf), np.flatnonzero(dis & ~conf), np.flatnonzero(~dis)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(list(SEED))))
    u = np.sort(rng.choice(U, N_U, replace=False))
    ag = np.sort(rng.choice(A, N_A, replace=False))
    picked = [(i, "C", 1.0) for i in C] + [(i, "U", N_U / len(U)) for i in u] + [(i, "A", N_A / len(A)) for i in ag]
    order = rng.permutation(len(picked))
    items = []
    for item, j in enumerate(order, start=1):
        i, stratum, pi = picked[j]
        items.append({"item": item, "row": int(i), "key": rows.at[i, "key"], "stratum": stratum, "label": int(y[i]), "p": float(p[i]),
                      "answer": int(a[i]), "pi": pi, "review": rows.at[i, "review"]})
    sizes = {"C": len(C), "U": len(U), "A": len(A)}
    return items, sizes


PAGE = """<title>Review audit</title>
<style>
:root { --bg: #f7f6f2; --card: #ffffff; --ink: #1b1b19; --muted: #6b6a64; --line: #dcdad2; --accent: #2a78d6; --done: #1baf7a;
        color-scheme: light; }
@media (prefers-color-scheme: dark) { :root { --bg: #161615; --card: #20201e; --ink: #ecebe6; --muted: #a3a29b; --line: #3a3935;
        --accent: #6aa5ee; --done: #4cc99a; color-scheme: dark; } }
body { background: var(--bg); color: var(--ink); font: 16px/1.5 -apple-system, "Helvetica Neue", Arial, sans-serif; margin: 0;
       padding: 24px 16px; }
main { max-width: 720px; margin: 0 auto; }
h1 { font-size: 20px; margin: 0 0 4px; }
.lead { color: var(--muted); font-size: 14px; margin: 0 0 20px; }
.bar { height: 6px; background: var(--line); border-radius: 3px; overflow: hidden; margin: 8px 0 16px; }
.bar > div { height: 100%; background: var(--done); width: 0; }
.meta { display: flex; justify-content: space-between; font-size: 14px; color: var(--muted); }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 24px; font-size: 19px;
        line-height: 1.55; min-height: 120px; }
.q { font-weight: 600; margin: 20px 0 10px; }
.choices { display: flex; gap: 10px; flex-wrap: wrap; }
button { font: inherit; font-size: 15px; padding: 10px 16px; border-radius: 8px; border: 1px solid var(--line);
         background: var(--card); color: var(--ink); cursor: pointer; }
button.on { border-color: var(--accent); box-shadow: inset 0 0 0 2px var(--accent); }
.nav { display: flex; gap: 10px; margin-top: 18px; flex-wrap: wrap; align-items: center; }
input[type=text] { font: inherit; font-size: 14px; width: 100%; box-sizing: border-box; padding: 8px 10px; border-radius: 8px;
                   border: 1px solid var(--line); background: var(--card); color: var(--ink); margin-top: 14px; }
kbd { font-size: 12px; border: 1px solid var(--line); border-radius: 4px; padding: 0 5px; color: var(--muted); }
textarea { width: 100%; box-sizing: border-box; height: 140px; margin-top: 12px; font: 12px/1.4 Menlo, monospace; }
.small { font-size: 13px; color: var(--muted); }
</style>
<main>
  <h1>Review audit</h1>
  <p class="lead">Answer from the text alone: __QUESTION__ Keys: <kbd>P</kbd> positive, <kbd>N</kbd> negative, <kbd>C</kbd> can't
  tell, <kbd>&larr;</kbd> <kbd>&rarr;</kbd> previous and next. Answers are kept in this browser as you go. When every item is answered,
  press Export and save the file as <code>out/database/p23/labels.csv</code> in the project.</p>
  <div class="meta"><span id="pos"></span><span id="left"></span></div>
  <div class="bar"><div id="fill"></div></div>
  <div class="card" id="text"></div>
  <div class="q">__QUESTION__</div>
  <div class="choices">
    <button data-r="positive">Positive <kbd>P</kbd></button>
    <button data-r="negative">Negative <kbd>N</kbd></button>
    <button data-r="can't tell">Can't tell <kbd>C</kbd></button>
  </div>
  <input type="text" id="note" placeholder="Note (optional)">
  <div class="nav">
    <button id="prev">&larr; Previous</button>
    <button id="next">Next &rarr;</button>
    <button id="gap">Next unanswered</button>
    <button id="export">Export</button>
    <span class="small" id="msg"></span>
  </div>
  <textarea id="out" hidden readonly></textarea>
</main>
<script>
const ITEMS = __ITEMS__;
const KEY = "p23-audit-v1";
let answers = {};
try { answers = JSON.parse(localStorage.getItem(KEY) || "{}") || {}; } catch (e) { answers = {}; }
let at = 0;
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(answers)); } catch (e) {} };
const done = () => ITEMS.filter(it => answers[it.item] && answers[it.item].r).length;
function show() {
  const it = ITEMS[at], a = answers[it.item] || {};
  document.getElementById("text").textContent = it.text;
  document.getElementById("pos").textContent = "Item " + it.item + " of " + ITEMS.length;
  const n = done();
  document.getElementById("left").textContent = (ITEMS.length - n) + " left";
  document.getElementById("fill").style.width = (100 * n / ITEMS.length) + "%";
  document.querySelectorAll("button[data-r]").forEach(b => b.classList.toggle("on", b.dataset.r === a.r));
  document.getElementById("note").value = a.note || "";
}
function choose(r) {
  const it = ITEMS[at];
  answers[it.item] = Object.assign(answers[it.item] || {}, { r });
  save();
  if (at < ITEMS.length - 1) at += 1;
  show();
}
document.querySelectorAll("button[data-r]").forEach(b => b.addEventListener("click", () => choose(b.dataset.r)));
document.getElementById("note").addEventListener("input", e => {
  const it = ITEMS[at];
  answers[it.item] = Object.assign(answers[it.item] || {}, { note: e.target.value });
  save();
});
document.getElementById("prev").onclick = () => { if (at > 0) { at -= 1; show(); } };
document.getElementById("next").onclick = () => { if (at < ITEMS.length - 1) { at += 1; show(); } };
document.getElementById("gap").onclick = () => {
  const i = ITEMS.findIndex(it => !(answers[it.item] && answers[it.item].r));
  if (i >= 0) { at = i; show(); }
};
document.addEventListener("keydown", e => {
  if (e.target.id === "note") return;
  const k = e.key.toLowerCase();
  if (k === "p") choose("positive");
  else if (k === "n") choose("negative");
  else if (k === "c") choose("can't tell");
  else if (e.key === "ArrowLeft" && at > 0) { at -= 1; show(); }
  else if (e.key === "ArrowRight" && at < ITEMS.length - 1) { at += 1; show(); }
});
document.getElementById("export").onclick = () => {
  const missing = ITEMS.filter(it => !(answers[it.item] && answers[it.item].r)).map(it => it.item);
  const q = s => '"' + String(s || "").replace(/"/g, '""') + '"';
  const csv = "item,reading,note\\n" + ITEMS.map(it => {
    const a = answers[it.item] || {};
    return [it.item, q(a.r), q(a.note)].join(",");
  }).join("\\n") + "\\n";
  const out = document.getElementById("out");
  out.hidden = false;
  out.value = csv;
  document.getElementById("msg").textContent = missing.length ? (missing.length + " items unanswered: " + missing.slice(0, 12).join(", ")
    + (missing.length > 12 ? " ..." : "")) : "All answered. If no file was saved, copy the text below into labels.csv.";
  try {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    a.download = "labels.csv";
    document.body.appendChild(a);
    a.click();
    a.remove();
  } catch (e) {}
};
show();
</script>
"""


def sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    rows = frame()
    items, sizes = draw(rows)
    FOLDER.mkdir(parents=True, exist_ok=True)
    (FOLDER / "key").mkdir(exist_ok=True)
    page = [{"item": it["item"], "text": it["review"]} for it in items]
    body = PAGE.replace("__QUESTION__", html.escape(QUESTION)).replace("__ITEMS__", json.dumps(page, ensure_ascii=False))
    (FOLDER / "audit.html").write_text("<!doctype html>\n<meta charset=\"utf-8\">\n<meta name=\"viewport\" content=\"width=device-width, "
                                       "initial-scale=1\">\n" + body, encoding="utf-8")
    with open(FOLDER / "audit_sheet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "review", "reading", "note"])
        for it in items:
            w.writerow([it["item"], it["review"], "", ""])
    with open(FOLDER / "key" / "key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "row", "key", "stratum", "label", "p", "answer", "pi"])
        for it in items:
            w.writerow([it["item"], it["row"], it["key"], it["stratum"], it["label"], repr(it["p"]), it["answer"], repr(it["pi"])])
    manifest = {"sizes": sizes, "items": len(items), "drawn": {"C": sum(it["stratum"] == "C" for it in items),
                                                               "U": sum(it["stratum"] == "U" for it in items),
                                                               "A": sum(it["stratum"] == "A" for it in items)},
                "sha256": {name: sha(FOLDER / name) for name in ("audit.html", "audit_sheet.csv", "key/key.csv")}}
    (FOLDER / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
