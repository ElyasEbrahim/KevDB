"""Phase 19 analysis: the readings of experiments/database/protocol/p19.txt. Reads the cell summaries written by p19_run.py, the reviews
and the collected answers; calls no model.

    python experiments/database/p19_report.py      out/database/p19/report.txt and results.json (p19_rehearsal with P19_REHEARSAL=1)
"""

from __future__ import annotations

import json
import sys

import numpy as np

import p19_data as D
import p16_report as P16
import p17_report as P17
import p18_mcerror as MC
import p19_run as R

PRIOR = ("U", "C", "G")
lines: list[str] = []


def say(text: str = "") -> None:
    lines.append(text)


def load() -> dict:
    return {r["name"]: r for r in (json.loads(p.read_text()) for p in (D.RESULTS / "cells").rglob("*.json"))}


def curves(cells: dict, part: str, query: str) -> dict:
    cv: dict = {}
    for r in cells.values():
        c = r["cell"]
        if c["part"] == part and c["query"] == query:
            cv.setdefault(c["design"], {})[c["budget"]] = r
    return cv


def readings(cells: dict, results: dict) -> None:
    for part, (cheap, queries) in R.PARTS.items():
        say(f"\n== Part {part}: cheap model {cheap} ==")
        for query in queries:
            cv = curves(cells, part, query)
            if set(cv) != set(R.DESIGNS) or any(len(by) != len(D.BUDGETS) for by in cv.values()):
                say(f"{query}: cells missing")
                continue
            N = cv["QC"][D.PRIMARY]["N"]
            read = P17.reading(cv, query, "QC", D.PRIMARY, PRIOR, N)
            # phase 18's Monte Carlo resampling of the verdict
            target = MC.loss_draws(cv["QC"][D.PRIMARY], "loss")
            rho = {d: MC.rho_draws(by, target, D.PRIMARY, N, "loss") for d, by in cv.items()}
            ok = {d: MC.covered_draws(by[D.PRIMARY]) for d, by in cv.items()}
            same = float((MC.verdicts(rho, ok, "QC", PRIOR) == read["verdict"]).mean())
            label = "control" if query == "R3" else read["verdict"]
            say(f"{query}: {label} (QC's loss at {D.PRIMARY}: {read['target']:.3f}; best prior design {read['best_prior']}: "
                f"{read['rho'].get(read['best_prior'], float('nan')):.2f}x; QU {read['rho']['QU']:.2f}x; same verdict in {same:.1%} of resamples)")
            say(f"  {'design':7s} {'labels needed':>14s} {'coverage mean':>14s} {'p10':>6s}   loss by budget " + " ".join(f"{b:>7d}" for b in D.BUDGETS))
            for d in R.DESIGNS:
                t = cv[d][D.PRIMARY]["by_truth"]["human"]
                curve = " ".join(f"{cv[d][b]['by_truth']['human']['loss_mean']:7.3f}" for b in D.BUDGETS)
                lo, hi = MC.interval(rho[d])
                say(f"  {d:7s} {read['rho'][d]:13.2f}x {t['coverage_mean']:14.3f} {t['coverage_p10']:6.3f}   {'':15s}{curve}   [{lo:.2f}, {hi:.2f}]")
            results.setdefault("readings", {}).setdefault(part, {})[query] = {**read, "same_verdict": same,
                                                                              "rho_interval": {d: MC.interval(rho[d]) for d in rho}}


def errors_and_reuse(results: dict) -> None:
    rev = D.reviews()
    st = D.strata(rev.votes)
    names = ["1", "2-4", "5-19", "20-99", ">=100"]
    say("\n== Errors against reuse (a review is wrong if (p >= .5) != label) ==")
    say(f"reviews per vote stratum {dict(zip(names, np.bincount(st, minlength=5).tolist()))}; share with 4-5 stars {rev.y.mean():.1%}")
    rng = np.random.default_rng(D.SEED)
    out = {}
    for cheap in D.CHEAP:
        wrong = ((rev.p[cheap] >= 0.5) != (rev.y == 1)).astype(float)
        by = [float(wrong[st == s].mean()) for s in range(5)]
        d = float(rev.votes @ wrong / rev.votes.sum() - wrong.mean())
        null = np.array([rng.permutation(rev.votes) @ wrong / rev.votes.sum() - wrong.mean() for _ in range(1000)])
        pval = float((1 + (np.abs(null) >= abs(d)).sum()) / 1001)
        fp = float(((rev.p[cheap] >= 0.5) & (rev.y == 0)).mean())
        fn = float(((rev.p[cheap] < 0.5) & (rev.y == 1)).mean())
        out[cheap] = {"by_stratum": by, "d": d, "p": pval, "related": pval < 0.01, "accuracy": float(1 - wrong.mean()), "false_pos": fp, "false_neg": fn}
        say(f"{cheap}: right on {1 - wrong.mean():.1%} (false positives {fp:.1%}, false negatives {fn:.1%}); wrong by stratum "
            + ", ".join(f"{n} {v:.1%}" for n, v in zip(names, by)))
        say(f"  vote-weighted minus plain error rate d = {d:+.4f}, permutation p = {pval:.3f}: {'related to reuse' if pval < 0.01 else 'not shown to be related'}")
    results["errors_and_reuse"] = out


def propagation(results: dict) -> None:
    rev = D.reviews()
    qs = D.queries(rev)
    say("\n== Propagation: model-only answers against the truth ==")
    out = {}
    for cheap in D.CHEAP:
        for query, q in qs.items():
            truth = q.truth(rev.y)
            for form, z in (("probability", rev.p[cheap]), ("yes/no", (rev.p[cheap] >= 0.5).astype(float))):
                err = q.truth(z) - truth
                out.setdefault(cheap, {}).setdefault(query, {})[form] = {"error": err.tolist(), "truth": truth.tolist(),
                                                                         "mean_abs": float(np.abs(err).mean()), "beyond_h": float((np.abs(err) > q.h).mean())}
                if query == "R2":
                    say(f"{cheap} {query} {form:11s} mean |error| {np.abs(err).mean():.3f}, beyond h {(np.abs(err) > q.h).mean():.0%}")
                else:
                    say(f"{cheap} {query} {form:11s} " + ", ".join(f"{o} {e:+.3f}" for o, e in zip(q.outputs, err)))
        q = qs["R1"]
        top = rev.votes >= np.quantile(rev.votes, 0.99)
        contrib = np.asarray(q.A.multiply((rev.p[cheap] - rev.y)[:, None]).sum(axis=0)).ravel()
        part = np.asarray(q.A[np.flatnonzero(top)].multiply((rev.p[cheap] - rev.y)[top][:, None]).sum(axis=0)).ravel()
        share = float(rev.votes[top].sum() / rev.votes.sum())
        out[cheap]["R1_top1pct"] = {"vote_share": share, "error_top": part.tolist(), "error_total": contrib.tolist()}
        say(f"{cheap} R1: the 1% most-voted reviews carry {share:.0%} of the votes; their part of the probability answer's error "
            + ", ".join(f"{o} {a:+.3f} of {b:+.3f}" for o, a, b in zip(q.outputs, part, contrib)))
    results["propagation"] = out


def main() -> None:
    cells = load()
    results: dict = {"rehearsal": D.REHEARSAL, "cells": len(cells)}
    rev = D.reviews()
    s = np.sort(rev.votes)[::-1]
    say(f"Phase 19 {'REHEARSAL (simulated labels)' if D.REHEARSAL else 'formal run'}: {len(cells)} cells")
    say(f"P: {rev.N} reviews with >= 1 helpful vote; {int(rev.votes.sum())} votes; the top 1% of reviews carry "
        f"{s[: max(1, len(s) // 100)].sum() / s.sum():.0%}, the top 10% {s[: max(1, len(s) // 10)].sum() / s.sum():.0%}")
    results["population"] = {"P": rev.N, "votes": int(rev.votes.sum())}
    for source in D.CHEAP:
        path = D.ANSWERS / f"run.{source}.json"
        if path.exists():
            say(f"collection: {json.loads(path.read_text())}")
    readings(cells, results)
    errors_and_reuse(results)
    propagation(results)
    D.RESULTS.mkdir(parents=True, exist_ok=True)
    (D.RESULTS / "report.txt").write_text("\n".join(lines) + "\n")
    (D.RESULTS / "results.json").write_text(json.dumps(results, indent=1, default=float) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
