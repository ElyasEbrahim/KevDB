"""Phase 17 analysis: the readings of experiments/database/protocol/p17.txt. Reads the cell summaries written by p17_run.py, the papers and
the collected answers; calls no model.

    python experiments/database/p17_report.py      out/database/p17/report.txt and results.json (p17_rehearsal with P17_REHEARSAL=1)
"""

from __future__ import annotations

import json
import sys

import numpy as np

import p17_data as D  # first: in a rehearsal it switches phase 16's data to simulated labels
import p16_report as P16
import p16_run as R16
import p17_methods as M17
import p17_run as R

PAYS = 1.5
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


def reading(cv: dict, query: str, primary: str, budget: int, prior: tuple, N: int) -> dict:
    """The primary reading of p17.txt (phase 16's, with the labels-needed rule of p17_methods)."""
    target = cv[primary][budget]["by_truth"]["human"]["loss_mean"]
    rho = {}
    for design, by_budget in cv.items():
        grid = sorted(by_budget)
        rho[design] = M17.labels_needed(grid, [by_budget[b]["by_truth"]["human"]["loss_mean"] for b in grid], target, N) / budget
    ok = {d: P16.covered(cv[d][budget]) for d in cv if budget in cv[d]}
    prior_ok = [d for d in prior if d in cv and ok.get(d)]
    if not ok[primary]:
        verdict = "not reliable"
    elif not prior_ok:
        verdict = "gain in validity"
    elif min(rho[d] for d in prior_ok) >= PAYS:
        verdict = "pays off"
    else:
        verdict = "does not pay off"
    return {"query": query, "primary": primary, "budget": budget, "target": target, "rho": rho, "coverage_ok": ok, "verdict": verdict,
            "best_prior": min(prior_ok, key=lambda d: rho[d]) if prior_ok else None}


def table(cv: dict, read: dict, budget: int) -> None:
    say(f"  {'design':7s} {'labels needed':>14s} {'coverage mean':>14s} {'p10':>6s}   loss by budget " + " ".join(f"{b:>7d}" for b in D.BUDGETS))
    for d in R.DESIGNS:
        if d not in cv:
            continue
        t = cv[d][budget]["by_truth"]["human"]
        losses = " ".join(f"{cv[d][b]['by_truth']['human']['loss_mean']:7.3f}" for b in D.BUDGETS)
        say(f"  {d:7s} {read['rho'][d]:13.2f}x {t['coverage_mean']:14.3f} {t['coverage_p10']:6.3f}   {'':15s}{losses}")


def part_a(cells: dict, results: dict) -> None:
    for part, (cheap, table_name, queries) in R.PARTS.items():
        say(f"\n== Part {part}: cheap model {cheap}, citations {table_name} ==")
        for query in queries:
            cv = curves(cells, part, query)
            if set(cv) != set(R.DESIGNS):
                say(f"{query}: cells missing")
                continue
            read = reading(cv, query, "QC", D.PRIMARY, PRIOR, cv["QC"][D.PRIMARY]["N"])
            fan = {"QU_vs_QC": read["rho"]["QU"], "best_prior": read["best_prior"]}
            if read["best_prior"]:
                fan["QU_vs_best_prior"] = read["rho"]["QU"] / read["rho"][read["best_prior"]]
            results.setdefault("A", {}).setdefault(part, {})[query] = {**read, **fan}
            say(f"{query}: {read['verdict'] if query != 'A3' else 'control'} (QC's loss at {D.PRIMARY}: {read['target']:.3f}; best prior design "
                f"{read['best_prior']}: {read['rho'].get(read['best_prior'], float('nan')):.2f}x; QU {read['rho']['QU']:.2f}x)")
            table(cv, read, D.PRIMARY)
            if query == "A3":
                same = {pair: all(np.isclose(cv[pair[0]][b]["by_truth"]["human"]["loss_mean"], cv[pair[1]][b]["by_truth"]["human"]["loss_mean"])
                                  for b in D.BUDGETS) for pair in (("QC", "C"), ("QU", "U"))}
                results["A"][part][query]["check_identical"] = {f"{a}={b}": v for (a, b), v in same.items()}
                say(f"  check: QC = C {same[('QC', 'C')]}, QU = U {same[('QU', 'U')]} (identical by construction)")


def errors_and_reuse(results: dict) -> None:
    pap = D.papers()
    c = pap.cites["merged"].sum(axis=1)
    stratum = D.strata(c)
    names = ["0", "1-4", "5-19", "20-99", ">=100"]
    say("\n== Errors against reuse (P; a paper is wrong on a topic if (p >= .5) != label) ==")
    say(f"papers per citation stratum {dict(zip(names, np.bincount(stratum, minlength=5).tolist()))}")
    out = {}
    rng = np.random.default_rng(D.SEED)
    for cheap in D.CHEAP:
        wrong = (pap.p[cheap] >= 0.5) != (pap.y == 1)
        anyw = wrong.any(axis=1).astype(float)
        by = {"any": [float(anyw[stratum == s].mean()) for s in range(5)]}
        for k, t in enumerate(D.TOPICS):
            by[t] = [float(wrong[stratum == s, k].mean()) for s in range(5)]
        d = float(c @ anyw / c.sum() - anyw.mean())
        null = np.array([rng.permutation(c) @ anyw / c.sum() - anyw.mean() for _ in range(1000)])
        pval = float((1 + (np.abs(null) >= abs(d)).sum()) / 1001)
        accuracy = {t: float(1 - wrong[:, k].mean()) for k, t in enumerate(D.TOPICS)}
        out[cheap] = {"by_stratum": by, "d": d, "p": pval, "related": pval < 0.01, "accuracy": accuracy, "any_wrong": float(anyw.mean())}
        say(f"{cheap}: right per topic " + ", ".join(f"{t} {a:.1%}" for t, a in accuracy.items()) + f"; any topic wrong {anyw.mean():.1%}")
        say(f"  any topic wrong by stratum " + ", ".join(f"{n} {v:.1%}" for n, v in zip(names, by["any"])))
        for t in D.TOPICS:
            say(f"  {t:6s} wrong by stratum " + ", ".join(f"{n} {v:.1%}" for n, v in zip(names, by[t])))
        say(f"  citation-weighted minus unweighted error rate d = {d:+.4f}, permutation p = {pval:.3f}: "
            f"{'related to reuse' if pval < 0.01 else 'not shown to be related'}")
    results["errors_and_reuse"] = out


def propagation(results: dict) -> None:
    pap = D.papers()
    qs = D.queries(pap)
    say("\n== Propagation: model-only answers against the truth ==")
    out = {}
    for cheap in D.CHEAP:
        for query in ("A1", "A2", "A3"):
            q = qs[query]
            truth = q.truth(pap.y)
            for form, z in (("probability", pap.p[cheap]), ("yes/no", (pap.p[cheap] >= 0.5).astype(float))):
                est = q.truth(z)
                err = est - truth
                out.setdefault(cheap, {}).setdefault(query, {})[form] = {"error": err.tolist(), "mean_abs": float(np.abs(err).mean()),
                                                                         "beyond_h": float((np.abs(err) > q.h).mean())}
                if query != "A2":
                    say(f"{cheap} {query} {form:11s} " + ", ".join(f"{o} {e:+.3f}" for o, e in zip(q.outputs, err)))
                else:
                    say(f"{cheap} {query} {form:11s} mean |error| {np.abs(err).mean():.3f}, beyond h {(np.abs(err) > q.h).mean():.0%}")
        q = qs["A1"]
        a = np.asarray(q.A[:, 0].todense()).ravel()
        top = a >= np.quantile(a, 0.99)
        contrib = a[:, None] * (pap.p[cheap][q.rows] - pap.y[q.rows])
        part = contrib[top].sum(axis=0)
        total = contrib.sum(axis=0)
        out[cheap]["A1_top1pct"] = {"weight_share": float(a[top].sum()), "error_top": part.tolist(), "error_total": total.tolist()}
        say(f"{cheap} A1: the 1% most-cited papers carry {a[top].sum():.0%} of the citations; their part of the probability answer's error "
            + ", ".join(f"{t} {p_:+.3f} of {tt:+.3f}" for t, p_, tt in zip(D.TOPICS, part, total)))
    results["propagation"] = out


def part_b(cells: dict, results: dict) -> None:
    say("\n== Part B: labelling each output until its requirement is met (movie reviews, Jev) ==")
    fixed = {q: curves(cells, "B", q) for q in R.B_FIXED}
    p16_dir = D.p16_data.RESULTS / "cells"
    same = []
    for q, (designs, budgets) in R.B_FIXED.items():
        for d in designs:
            for b in budgets:
                ref = p16_dir / (R16.Cell("primary", "D1", "jev", q, d, b).name + ".json")
                if ref.exists() and b in fixed[q].get(d, {}):
                    old = json.loads(ref.read_text())["by_truth"]["human"]["loss_mean"]
                    same.append(np.isclose(old, fixed[q][d][b]["by_truth"]["human"]["loss_mean"]))
    say(f"fixed designs at phase 16's budgets reproduce phase 16's cells: {sum(same)} of {len(same)}")
    out = {"reproduced": [int(sum(same)), len(same)]}
    for query, (key, rule) in R.B_SEQ.items():
        source = "Q2" if key == "movie" else "Q2b"
        cv = fixed[source]
        seq = {d: cells.get(f"Bseq/{query}/{d}") for d in ("SEQ", "SEQ0")}
        if any(v is None for v in seq.values()):
            say(f"{query}: cells missing")
            continue
        metric = (lambda r: r["q5"]["wrong_mean"] + 0.1) if rule == "verdict" else (lambda r: r["by_truth"]["human"]["loss_mean"])
        s = seq["SEQ"]
        target = s["wrong_mean"] + 0.1 if rule == "verdict" else s["loss_mean"]
        primary_budget = 2000 if source == "Q2" else 4000
        rho, ok = {}, {}
        for d, by in cv.items():
            grid = sorted(by)
            rho[d] = M17.labels_needed(grid, [metric(by[b]) for b in grid], target, s["N"]) / s["labels_mean"]
            ok[d] = P16.covered(by[primary_budget])
        seq_ok = s["coverage_mean"] >= P16.LINE_MEAN and s["coverage_p10"] >= P16.LINE_P10
        compare = [d for d in (("QP", "G", "D") if rule == "verdict" else cv) if ok.get(d)]
        if rule == "verdict":
            best = min(compare, key=lambda d: rho[d]) if compare else None
            verdict = "pays off" if seq_ok and best and rho[best] >= PAYS else "does not pay off"
        else:
            verdict = "pays off" if seq_ok and compare and min(rho[d] for d in compare) >= PAYS else "does not pay off"
        early = np.array(s["stopped_early"])
        out[query] = {"rule": rule, "SEQ": {k: s[k] for k in ("labels_mean", "labels_se", "coverage_mean", "coverage_p10", "loss_mean")},
                      "SEQ0": {k: seq["SEQ0"][k] for k in ("labels_mean", "coverage_mean", "coverage_p10", "loss_mean")},
                      "rho": rho, "fixed_meets_line": ok, "verdict": verdict, "share_stopped_early": float(early.mean())}
        if rule == "verdict":
            out[query]["SEQ"]["wrong_mean"] = s["wrong_mean"]
            out[query]["SEQ0"]["wrong_mean"] = seq["SEQ0"]["wrong_mean"]
        say(f"{query} ({key}, {'verdict at 60%' if rule == 'verdict' else 'half-width <= .10'}): {verdict}")
        say(f"  SEQ  labels {s['labels_mean']:8.0f} (se {s['labels_se']:.0f}), coverage {s['coverage_mean']:.3f} / p10 {s['coverage_p10']:.3f}, "
            + (f"wrong movies {s['wrong_mean']:.3f}" if rule == "verdict" else f"loss {s['loss_mean']:.3f}")
            + f"; outputs stopped before every row was labelled {early.mean():.0%}")
        z = seq["SEQ0"]
        say(f"  SEQ0 labels {z['labels_mean']:8.0f}, coverage {z['coverage_mean']:.3f} / p10 {z['coverage_p10']:.3f}, "
            + (f"wrong movies {z['wrong_mean']:.3f}" if rule == "verdict" else f"loss {z['loss_mean']:.3f}"))
        for d in cv:
            grid = sorted(cv[d])
            curve = ", ".join(f"{b}: {metric(cv[d][b]) - (0.1 if rule == 'verdict' else 0):.3f}" for b in grid)
            say(f"  fixed {d:3s} needs {rho[d]:5.2f}x SEQ's labels for SEQ's {'wrong movies' if rule == 'verdict' else 'loss'} "
                f"(coverage line at {primary_budget}: {'met' if ok[d] else 'missed'}); by budget {curve}")
    results["B"] = out


def main() -> None:
    cells = load()
    results: dict = {"rehearsal": D.REHEARSAL, "cells": len(cells)}
    pap = D.papers()
    c = pap.cites["merged"].sum(axis=1)
    s = np.sort(c)[::-1]
    say(f"Phase 17 {'REHEARSAL (simulated labels)' if D.REHEARSAL else 'formal run'}: {len(cells)} cells")
    say(f"P: {pap.N} papers; P+ (cited 2021-2025): {(c >= 1).sum()}; citations {int(c.sum())}; the top 1% of papers carry "
        f"{s[: max(1, len(s) // 100)].sum() / s.sum():.0%}, the top 10% {s[: max(1, len(s) // 10)].sum() / s.sum():.0%}")
    results["population"] = {"P": pap.N, "P+": int((c >= 1).sum()), "citations": int(c.sum())}
    for path in (D.ANSWERS / "run.jev.json", D.ANSWERS / "run.kev-0.8b.json"):
        if path.exists():
            say(f"collection: {json.loads(path.read_text())}")
    part_a(cells, results)
    errors_and_reuse(results)
    propagation(results)
    part_b(cells, results)
    D.RESULTS.mkdir(parents=True, exist_ok=True)
    (D.RESULTS / "report.txt").write_text("\n".join(lines) + "\n")
    (D.RESULTS / "results.json").write_text(json.dumps(results, indent=1, default=float) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
