"""Phase 17, part A: the cheap models' answers on the arXiv papers that p17_fetch.py downloaded. One request per paper with five yes/no
questions, one per topic, in the packed form of kevdb's <prefix>_nouls (phase 4: packing leaves Jev's answers unchanged). The state is the
title and abstract only; the categories are never sent. Population, questions and reading rules: experiments/database/protocol/p17.txt.

    python experiments/database/p17_collect.py plan              # no model call: papers and an estimate of the cost
    python experiments/database/p17_collect.py plan --probe      # also asks Jev the first 20 papers, to project the cost from its token counts
    python experiments/database/p17_collect.py run jev           # official Jev API, paid; stops once it has spent BUDGET_USD
    python experiments/database/p17_collect.py run kev-0.8b      # local Kev-0.8B, free; start its server first (scripts/open_models.sh serve kev-0.8b)
    python experiments/database/p17_collect.py check             # are the answer files complete?

Nothing here reads the answers together with the categories: the comparison with the human labels happens only in p17_run.py, after the
criteria are frozen.
"""

from __future__ import annotations

import json
import sys
import time

from paths import DATA, OUT as RESULTS

OUT = RESULTS / "p17"
NAMESPACE = "p17:"
SOURCES = {"jev": 16, "kev-0.8b": 16}  # concurrency: 16 measured fastest on the official Jev API; Kev's server is serial, 16 as in phase 6
BUDGET_USD = 1.0  # the owner approved roughly $0.3-1 for this step
CHUNK = 1000
# Asked in this order as q0..q4. The descriptions follow arXiv's category taxonomy; the label is the primary category the authors chose
TOPICS = ("cs.CV", "cs.CL", "cs.LG", "cs.RO", "cs.CR")
QUESTIONS = (
    "Is cs.CV (Computer Vision and Pattern Recognition: image processing, computer vision, pattern recognition and scene understanding) the "
    "primary arXiv category of this paper, the one category its authors chose first?",
    "Is cs.CL (Computation and Language: natural language processing and computational linguistics) the primary arXiv category of this "
    "paper, the one category its authors chose first?",
    "Is cs.LG (Machine Learning: all aspects of machine learning research, and also applications of machine learning methods) the primary "
    "arXiv category of this paper, the one category its authors chose first?",
    "Is cs.RO (Robotics) the primary arXiv category of this paper, the one category its authors chose first?",
    "Is cs.CR (Cryptography and Security: all areas of cryptography and computer security) the primary arXiv category of this paper, the one "
    "category its authors chose first?",
)
QUESTION_SET = {f"q{k}": {"type": "noul", "instructions": q} for k, q in enumerate(QUESTIONS)}


def papers() -> list[dict]:
    """Every paper of papers.jsonl (primary category cs.*). The population of p17.txt is selected afterwards, in p17_data.papers()."""
    return [json.loads(line) for line in open(DATA / "p17" / "papers.jsonl")]


def item(p: dict) -> tuple[dict, dict]:
    """The state is what json_object('title', title, 'abstract', abstract) gives in SQL, so a query through jev_nouls hits the same cache."""
    return {"title": p["title"], "abstract": p["abstract"]}, QUESTION_SET


def answers_file(source: str):
    return OUT / f"answers.{source}.jsonl"


def summary_file(source: str):
    return OUT / f"run.{source}.json"


def plan(probe: bool) -> None:
    ps = papers()
    chars = sum(len(p["title"]) + len(p["abstract"]) for p in ps) + len(ps) * sum(map(len, QUESTIONS))
    print(f"{len(ps)} papers, one request each with {len(QUESTIONS)} questions; about {chars / 4 / len(ps):.0f} input tokens per request "
          f"by the 4-characters rule, so about ${chars / 4 * 42e-9:.2f} on Jev")
    if probe:
        from kevdb import jev_backend
        from kevdb.cli import load_dotenv

        load_dotenv()
        OUT.mkdir(parents=True, exist_ok=True)
        backend = jev_backend(concurrency=4, cache_path=OUT / "cache.jev.sqlite", namespace=NAMESPACE)
        got = backend.ask_many([item(p) for p in ps[:20]])
        backend.close()
        tokens = [a["usage"]["input_tokens"] for a in got if "_error" not in a]
        mean_chars = sum(len(p["title"]) + len(p["abstract"]) for p in ps[:20]) / 20
        per_char = sum(tokens) / len(tokens) / (mean_chars + sum(map(len, QUESTIONS)))
        projected = per_char * chars * 42e-9
        print(f"probe: {len(tokens)}/20 answered, {sum(tokens) / len(tokens):.0f} input tokens per request, spent ${backend.spent:.5f}; "
              f"projected for all papers ${projected:.2f} (budget ${BUDGET_USD:.2f})")


def run(source: str) -> None:
    from kevdb import jev_backend, open_backend
    from kevdb.cli import load_dotenv

    load_dotenv()
    OUT.mkdir(parents=True, exist_ok=True)
    ps = papers()
    make = jev_backend if source == "jev" else lambda **kw: open_backend(source, **kw)
    backend = make(concurrency=SOURCES[source], cache_path=OUT / f"cache.{source}.sqlite", namespace=NAMESPACE)
    started, rows = time.perf_counter(), []
    totals = {"requests": 0, "fresh": 0, "errors": 0, "input_tokens": 0, "cost_usd": 0.0}
    models = set()
    for start in range(0, len(ps), CHUNK):
        if source == "jev" and backend.spent > BUDGET_USD:
            raise SystemExit(f"Jev has spent ${backend.spent:.3f}, over the ${BUDGET_USD:.2f} fixed beforehand; stopping")
        chunk = ps[start:start + CHUNK]
        items = [item(p) for p in chunk]
        backend.reset()
        for _ in range(4):
            got = backend.ask_many(items)
            if not backend.meter.errors:
                break
        m = backend.meter
        for p, a in zip(chunk, got):
            if "_error" in a:
                rows.append({"id": p["id"], "error": a["_error"]})
            else:
                models.add(a.get("model"))
                rows.append({"id": p["id"], "p": [a["answers"][f"q{k}"]["noul"] for k in range(len(QUESTIONS))],
                             "tokens": a["usage"]["input_tokens"], "latency": round(a["_latency"], 4), "cached": a["_cached"]})
        for k in ("calls", "fresh", "errors", "input_tokens", "cost"):
            totals[{"calls": "requests", "cost": "cost_usd"}.get(k, k)] += getattr(m, k)
        print(f"{source}: {start + len(chunk)}/{len(ps)} papers, {m.errors} without an answer, spent ${backend.spent:.4f}", flush=True)
    backend.close()
    with answers_file(source).open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = {"source": source, "model": sorted(m for m in models if m), "namespace": NAMESPACE, "papers": len(ps), **totals,
               "cost_usd": round(totals["cost_usd"], 5), "spent_usd": round(backend.spent, 5), "seconds": round(time.perf_counter() - started, 1),
               "concurrency": SOURCES[source]}
    summary_file(source).write_text(json.dumps(summary) + "\n")
    print(summary)


def check() -> int:
    n, bad = len(papers()), 0
    for source in SOURCES:
        path = answers_file(source)
        if not path.exists():
            print(f"missing: {path}")
            bad += 1
            continue
        rows = [json.loads(line) for line in path.open()]
        missing = n - sum("p" in r for r in rows)
        print(f"{source}: {len(rows)} rows for {n} papers, {missing} without an answer; {json.loads(summary_file(source).read_text())}")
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
