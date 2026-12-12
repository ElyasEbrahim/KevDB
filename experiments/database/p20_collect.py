"""Phase 20, part A: Jev's and Kev-0.8B's answers on the 1,934 tier-S product reviews of DecideBench with a helpful vote
(data/p20/built/products_s_voted_texts.jsonl, written by p20_data.py build). One request per review with phase 19's question, in the form
of kevdb's <prefix>_noul; the state is DecideBench's cleaned title (no title Amazon generated from the rating) and body cut at 2,000
characters; the rating is never sent. Population, question and reading rules: experiments/database/protocol/p20.txt.

    python experiments/database/p20_collect.py plan              # no model call: reviews and an estimate of the cost
    python experiments/database/p20_collect.py run jev           # official Jev API, paid; stops once it has spent BUDGET_USD
    python experiments/database/p20_collect.py run kev-0.8b      # local Kev-0.8B, free; start its server first (scripts/open_models.sh serve kev-0.8b)
    python experiments/database/p20_collect.py check             # are the answer files complete?

Nothing here reads the answers together with the ratings.
"""

from __future__ import annotations

import json
import sys
import time

from paths import DATA, OUT as RESULTS

OUT = RESULTS / "p20"
TEXTS = DATA / "p20" / "built" / "products_s_voted_texts.jsonl"
NAMESPACE = "p20:"
SOURCES = {"jev": 16, "kev-0.8b": 16}
BUDGET_USD = 0.10  # the owner approved about $0.3, capped at $0.50, for Jev on part A's population
CHUNK = 500
TEXT_CHARS = 2000
QUESTION = "Would the author of this review rate the product 4 or 5 stars out of 5?"  # phase 19's, verbatim
QUESTION_SET = {"q": {"type": "noul", "instructions": QUESTION}}


def reviews() -> list[dict]:
    return [json.loads(line) for line in open(TEXTS)]


def item(r: dict) -> tuple[dict, dict]:
    """The state is what json_object('title', title, 'review', review) gives in SQL, so a query through jev_noul hits the same cache."""
    return {"title": r["title"], "review": r["body"][:TEXT_CHARS]}, QUESTION_SET


def plan() -> None:
    rs = reviews()
    chars = sum(len(r["title"]) + len(r["body"][:TEXT_CHARS]) for r in rs) + len(rs) * len(QUESTION)
    # phase 19: 7,826,098 input tokens for 19,952 requests cost $0.327
    tokens = chars / 4
    print(f"{len(rs)} reviews, one request each; about {tokens / len(rs):.0f} input tokens per request by the 4-characters rule; "
          f"projected Jev cost about ${tokens * 0.327 / 7_826_098:.3f} (cap ${BUDGET_USD:.2f})")


def run(source: str) -> None:
    from kevdb import jev_backend, open_backend
    from kevdb.cli import load_dotenv

    load_dotenv()
    OUT.mkdir(parents=True, exist_ok=True)
    rs = reviews()
    make = jev_backend if source == "jev" else lambda **kw: open_backend(source, **kw)
    backend = make(concurrency=SOURCES[source], cache_path=OUT / f"cache.{source}.sqlite", namespace=NAMESPACE)
    started, rows, models = time.perf_counter(), [], set()
    totals = {"requests": 0, "fresh": 0, "errors": 0, "input_tokens": 0, "cost_usd": 0.0}
    for start in range(0, len(rs), CHUNK):
        if source == "jev" and backend.spent > BUDGET_USD:
            raise SystemExit(f"Jev has spent ${backend.spent:.3f}, over the ${BUDGET_USD:.2f} fixed beforehand; stopping")
        chunk = rs[start:start + CHUNK]
        items = [item(r) for r in chunk]
        backend.reset()
        for _ in range(4):
            got = backend.ask_many(items)
            if not backend.meter.errors:
                break
        m = backend.meter
        for r, a in zip(chunk, got):
            if "_error" in a:
                rows.append({"item_id": r["item_id"], "error": a["_error"]})
            else:
                models.add(a.get("model"))
                rows.append({"item_id": r["item_id"], "p": a["answers"]["q"]["noul"], "tokens": a["usage"]["input_tokens"],
                             "latency": round(a["_latency"], 4), "cached": a["_cached"]})
        for k, name in (("calls", "requests"), ("fresh", "fresh"), ("errors", "errors"), ("input_tokens", "input_tokens"), ("cost", "cost_usd")):
            totals[name] += getattr(m, k)
        print(f"{source}: {start + len(chunk)}/{len(rs)} reviews, {m.errors} without an answer, spent ${backend.spent:.4f}", flush=True)
    backend.close()
    with (OUT / f"answers.{source}.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = {"source": source, "model": sorted(x for x in models if x), "namespace": NAMESPACE, "reviews": len(rs), **totals,
               "cost_usd": round(totals["cost_usd"], 5), "spent_usd": round(backend.spent, 5), "seconds": round(time.perf_counter() - started, 1),
               "concurrency": SOURCES[source]}
    (OUT / f"run.{source}.json").write_text(json.dumps(summary) + "\n")
    print(summary)


def check() -> int:
    n, bad = len(reviews()), 0
    for source in SOURCES:
        path = OUT / f"answers.{source}.jsonl"
        if not path.exists():
            print(f"missing: {path}")
            bad += 1
            continue
        rows = [json.loads(line) for line in path.open()]
        missing = n - sum("p" in r for r in rows)
        print(f"{source}: {len(rows)} rows for {n} reviews, {missing} without an answer; {json.loads((OUT / f'run.{source}.json').read_text())}")
        bad += missing > 0
    return bad


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "plan":
        plan()
    elif cmd == "run" and len(sys.argv) > 2 and sys.argv[2] in SOURCES:
        run(sys.argv[2])
    elif cmd == "check":
        sys.exit(check())
    else:
        sys.exit(__doc__)
