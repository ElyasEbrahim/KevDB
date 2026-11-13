"""Phase 19: the cheap models' answers on the 20,000 reviews of data/p19/reviews.jsonl. One request per review with one yes/no question, in
the form of kevdb's <prefix>_noul; the state is the review's title and text (the text cut at 2,000 characters); the rating is never sent.
Population, question and reading rules: experiments/database/protocol/p19.txt.

    python experiments/database/p19_collect.py plan              # no model call: reviews and an estimate of the cost
    python experiments/database/p19_collect.py plan --probe      # also asks Jev 20 reviews, to project the cost from its token counts
    python experiments/database/p19_collect.py run jev           # official Jev API, paid; stops once it has spent BUDGET_USD
    python experiments/database/p19_collect.py run kev-0.8b      # local Kev-0.8B, free; start its server first (scripts/open_models.sh serve kev-0.8b)
    python experiments/database/p19_collect.py check             # are the answer files complete?

Nothing here reads the answers together with the ratings.
"""

from __future__ import annotations

import json
import sys
import time

from paths import DATA, OUT as RESULTS

OUT = RESULTS / "p19"
NAMESPACE = "p19:"
SOURCES = {"jev": 16, "kev-0.8b": 16}
BUDGET_USD = 0.80  # the owner approved roughly $0.5 for this experiment
CHUNK = 1000
TEXT_CHARS = 2000
QUESTION = "Would the author of this review rate the product 4 or 5 stars out of 5?"
QUESTION_SET = {"q": {"type": "noul", "instructions": QUESTION}}


def reviews() -> list[dict]:
    return [json.loads(line) for line in open(DATA / "p19" / "reviews.jsonl")]


def item(r: dict) -> tuple[dict, dict]:
    """The state is what json_object('title', title, 'review', review) gives in SQL, so a query through jev_noul hits the same cache."""
    return {"title": r["title"], "review": r["text"][:TEXT_CHARS]}, QUESTION_SET


def plan(probe: bool) -> None:
    rs = reviews()
    chars = sum(len(r["title"]) + len(r["text"][:TEXT_CHARS]) for r in rs) + len(rs) * len(QUESTION)
    print(f"{len(rs)} reviews, one request each; about {chars / 4 / len(rs):.0f} input tokens per request by the 4-characters rule")
    if probe:
        from kevdb import jev_backend
        from kevdb.cli import load_dotenv

        load_dotenv()
        OUT.mkdir(parents=True, exist_ok=True)
        backend = jev_backend(concurrency=4, cache_path=OUT / "cache.jev.sqlite", namespace=NAMESPACE)
        got = backend.ask_many([item(r) for r in rs[:20]])
        backend.close()
        tokens = [a["usage"]["input_tokens"] for a in got if "_error" not in a]
        per_char = sum(tokens) / sum(len(r["title"]) + len(r["text"][:TEXT_CHARS]) + len(QUESTION) for r in rs[:20])
        print(f"probe: {len(tokens)}/20 answered, {sum(tokens) / len(tokens):.0f} input tokens per request, spent ${backend.spent:.5f}; "
              f"projected for all reviews ${per_char * chars * 42e-9:.2f} (budget ${BUDGET_USD:.2f})")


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
                rows.append({"key": r["key"], "error": a["_error"]})
            else:
                models.add(a.get("model"))
                rows.append({"key": r["key"], "p": a["answers"]["q"]["noul"], "tokens": a["usage"]["input_tokens"],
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
        plan("--probe" in sys.argv)
    elif cmd == "run" and len(sys.argv) > 2 and sys.argv[2] in SOURCES:
        run(sys.argv[2])
    elif cmd == "check":
        sys.exit(check())
    else:
        sys.exit(__doc__)
