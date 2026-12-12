"""Phase 20 analysis: the readings of experiments/database/protocol/p20.txt. Reads the cell summaries written by p20_run.py, DecideBench's
recordings and the collected answers; calls no model.

    python experiments/database/p20_report.py      out/database/p20/report.txt and results.json (p20_rehearsal with P20_REHEARSAL=1)
"""

from __future__ import annotations

import json
import sys
from collections import Counter

import numpy as np

import p20_data as D
import p20_run as R
import p16_report as P16
import p17_methods as M17
import p17_report as P17
import p18_mcerror as MC

PRIOR_A = ("U", "C", "G")
PRIOR_B = ("U", "C", "G", "S")
PAYS = 1.5
HONEST = 0.05
SUFFICE = 0.90
lines: list[str] = []


def say(text: str = "") -> None:
    lines.append(text)


def load() -> dict:
    return {r["name"]: r for r in (json.loads(p.read_text()) for p in (D.RESULTS / "cells").rglob("*.json"))}


def curves(cells: dict, part: str, tier: str, cheap: str, query: str, labeller: str = "") -> dict:
    cv: dict = {}
    for r in cells.values():
        c = r["cell"]
        if (c["part"], c["tier"], c["cheap"], c["query"], c["labeller"]) == (part, tier, cheap, query, labeller):
            cv.setdefault(c["design"], {})[c["budget"]] = r
    return cv


def mb_curve(cv: dict) -> dict:
    return {b: r["mb"] for b, r in cv.get("S", {}).items() if "mb" in r}


def valid_from(by_budget: dict, grid: tuple) -> int | None:
    """The smallest budget of the grid from which the coverage line holds at that budget and every larger one; None if it fails at the
    largest."""
    out = None
    for b in sorted(grid, reverse=True):
        if b in by_budget and P16.covered(by_budget[b]):
            out = b
        else:
            break
    return out


def fmt(x, spec=".2f") -> str:
    return "  -  " if x is None or (isinstance(x, float) and not np.isfinite(x)) else format(x, spec)


# ---------------------------------------------------------------- part A

def part_a(cells: dict, results: dict) -> None:
    say("\n== Part A: tier-S product reviews weighted by their helpful votes ==")
    pop = R.population_a()
    s = np.sort(pop.votes)[::-1]
    say(f"P: {pop.N} reviews with >= 1 helpful vote; {int(pop.votes.sum())} votes; the top 1% carry {s[: max(1, len(s) // 100)].sum() / s.sum():.0%}, "
        f"the top 10% {s[: max(1, len(s) // 10)].sum() / s.sum():.0%}; year groups {pop.names}")
    for cheap in R.CHEAP_A:
        role = "primary" if cheap in D.DMS else "secondary"
        say(f"\n-- cheap model {cheap} ({role}) --")
        for query in ("A1", "A2", "A3"):
            cv = curves(cells, "A", "products_s", cheap, query)
            if set(cv) != set(R.DESIGNS_A) or any(len(by) != len(R.BUDGETS_A) for by in cv.values()):
                say(f"{query}: cells missing")
                continue
            N = cv["QC"][R.PRIMARY_A]["N"]
            read = P17.reading(cv, query, "QC", R.PRIMARY_A, PRIOR_A, N)
            target = MC.loss_draws(cv["QC"][R.PRIMARY_A], "loss")
            rho = {d: MC.rho_draws(by, target, R.PRIMARY_A, N, "loss") for d, by in cv.items()}
            ok = {d: MC.covered_draws(by[R.PRIMARY_A]) for d, by in cv.items()}
            same = float((MC.verdicts(rho, ok, "QC", PRIOR_A) == read["verdict"]).mean())
            label = "control" if query == "A3" else read["verdict"]
            say(f"{query}: {label} (QC's loss at {R.PRIMARY_A}: {read['target']:.3f}; best prior design {read['best_prior']}: "
                f"{read['rho'].get(read['best_prior'], float('nan')):.2f}x; QU {read['rho']['QU']:.2f}x; same verdict in {same:.1%} of resamples)")
            say(f"  {'design':7s} {'labels needed':>14s} {'coverage mean':>14s} {'p10':>6s}   loss by budget " + " ".join(f"{b:>7d}" for b in R.BUDGETS_A))
            for d in R.DESIGNS_A:
                t = cv[d][R.PRIMARY_A]["by_truth"]["human"]
                curve = " ".join(f"{cv[d][b]['by_truth']['human']['loss_mean']:7.3f}" for b in R.BUDGETS_A)
                lo, hi = MC.interval(rho[d])
                say(f"  {d:7s} {read['rho'][d]:13.2f}x {t['coverage_mean']:14.3f} {t['coverage_p10']:6.3f}   {'':15s}{curve}   [{lo:.2f}, {hi:.2f}]")
            entry = {**read, "same_verdict": same, "rho_interval": {d: MC.interval(rho[d]) for d in rho}}
            if query == "A3":
                entry["check_identical"] = {f"{a}={b}": all(np.isclose(cv[a][x]["by_truth"]["human"]["loss_mean"], cv[b][x]["by_truth"]["human"]["loss_mean"])
                                                            for x in R.BUDGETS_A) for a, b in (("QC", "C"), ("QU", "U"))}
                say(f"  check: {entry['check_identical']} (identical by construction)")
            results.setdefault("A", {}).setdefault(cheap, {})[query] = entry


def errors_and_reuse(results: dict) -> None:
    pop = R.population_a()
    st = np.searchsorted(np.array([2, 5, 20, 100]), pop.votes, side="right")
    names = ["1", "2-4", "5-19", "20-99", ">=100"]
    say("\n== Part A: errors against reuse (a review is wrong if (p >= .5) != label) ==")
    say(f"reviews per vote stratum {dict(zip(names, np.bincount(st, minlength=5).tolist()))}; share with 4-5 stars {pop.y.mean():.1%}")
    rng = np.random.default_rng(D.SEED)
    out = {}
    for cheap in R.CHEAP_A:
        p = pop.p[cheap]
        wrong = ((p >= 0.5) != (pop.y == 1)).astype(float)
        by = [float(wrong[st == s].mean()) if (st == s).any() else float("nan") for s in range(5)]
        d = float(pop.votes @ wrong / pop.votes.sum() - wrong.mean())
        null = np.array([rng.permutation(pop.votes) @ wrong / pop.votes.sum() - wrong.mean() for _ in range(1000)])
        pval = float((1 + (np.abs(null) >= abs(d)).sum()) / 1001)
        fp, fn = float(((p >= 0.5) & (pop.y == 0)).mean()), float(((p < 0.5) & (pop.y == 1)).mean())
        out[cheap] = {"by_stratum": by, "d": d, "p": pval, "related": pval < 0.01, "accuracy": float(1 - wrong.mean()), "false_pos": fp, "false_neg": fn}
        say(f"{cheap}: right on {1 - wrong.mean():.1%} (false positives {fp:.1%}, false negatives {fn:.1%}); wrong by stratum "
            + ", ".join(f"{n} {v:.1%}" for n, v in zip(names, by)))
        say(f"  vote-weighted minus plain error rate d = {d:+.4f}, permutation p = {pval:.3f}: {'related to reuse' if pval < 0.01 else 'not shown to be related'}")
    results["A_errors_and_reuse"] = out


def propagation(results: dict) -> None:
    pop = R.population_a()
    qs = R.queries_a(pop)
    say("\n== Part A: propagation, model-only answers against the truth ==")
    out = {}
    top = pop.votes >= np.quantile(pop.votes, 0.99)
    for cheap in R.CHEAP_A:
        for query, q in qs.items():
            truth = q.truth(pop.y)
            for form, z in (("probability", pop.p[cheap]), ("yes/no", (pop.p[cheap] >= 0.5).astype(float))):
                err = q.truth(z) - truth
                out.setdefault(cheap, {}).setdefault(query, {})[form] = {"error": err.tolist(), "truth": truth.tolist(),
                                                                         "mean_abs": float(np.abs(err).mean()), "beyond_h": float((np.abs(err) > q.h).mean())}
                if query == "A2":
                    say(f"{cheap} {query} {form:11s} mean |error| {np.abs(err).mean():.3f}, beyond h in {(np.abs(err) > q.h).mean():.0%} of {q.K} groups")
                else:
                    say(f"{cheap} {query} {form:11s} error {err[0]:+.3f} (truth {truth[0]:.3f})")
        q = qs["A1"]
        resid = pop.p[cheap] - pop.y
        part = float(np.asarray(q.A[np.flatnonzero(top)].T @ resid[top]).ravel()[0])
        total = float(np.asarray(q.A.T @ resid).ravel()[0])
        share = float(pop.votes[top].sum() / pop.votes.sum())
        out[cheap]["A1_top1pct"] = {"vote_share": share, "error_top": part, "error_total": total}
        say(f"{cheap} A1: the 1% most-voted reviews ({int(top.sum())}) carry {share:.0%} of the votes and {part:+.3f} of the probability answer's {total:+.3f}")
    results["A_propagation"] = out


# ---------------------------------------------------------------- part B

def b_readings(cells: dict, results: dict, part: str) -> None:
    say(f"\n== Part {part}: {'counts per group (T6), B* = 200' if part == 'B1' else 'share per root, B* = 5% of the tier'} ==")
    out = results.setdefault(part, {})
    for tier in R.tier_names():
        domain, t = R.split(tier)
        N = D.tier(domain, t).N
        star = R.B1_STAR if part == "B1" else R.b2_star(N)
        queries = R.b1_instances(tier) if part == "B1" else R.b2_queries(tier)
        for cheap in D.DMS:
            tally, mb_ok, multiples = Counter(), 0, {d: [] for d in PRIOR_B + ("MB",)}
            valid_at = {d: [] for d in R.DESIGNS_B + ("MB",)}
            say(f"\n-- {tier}, cheap model {D.SHORT[cheap]} (B* = {star}) --")
            say(f"  {'query':14s} {'reading':17s} {'QC cov':>7s} {'p10':>5s} | " + " ".join(f"{d:>6s}" for d in PRIOR_B) + " |  MB: cov   p10  labels  valid")
            for query in queries:
                cv = curves(cells, part, tier, cheap, query)
                grid = R.budgets(N)
                if set(cv) != set(R.DESIGNS_B) or any(len(by) != len(grid) for by in cv.values()):
                    say(f"  {query}: cells missing")
                    continue
                read = P17.reading(cv, query, "QC", star, PRIOR_B, N)
                mbc = mb_curve(cv)
                vf = {d: valid_from(cv[d], grid) for d in R.DESIGNS_B}
                vf["MB"] = valid_from(mbc, grid)
                for d, b in vf.items():
                    valid_at[d].append(b)
                mb_rho = M17.labels_needed(sorted(mbc), [mbc[b]["by_truth"]["human"]["loss_mean"] for b in sorted(mbc)], read["target"], N) / star
                mb_valid = P16.covered(mbc[star])
                tally[read["verdict"]] += 1
                mb_ok += mb_valid
                for d in PRIOR_B:
                    multiples[d].append(read["rho"][d])
                multiples["MB"].append(mb_rho)
                qc = cv["QC"][star]["by_truth"]["human"]
                m = mbc[star]["by_truth"]["human"]
                say(f"  {query:14s} {read['verdict']:17s} {qc['coverage_mean']:7.3f} {qc['coverage_p10']:5.3f} | "
                    + " ".join(f"{read['rho'][d]:5.2f}x" + ("" if read["coverage_ok"].get(d) else "*") for d in PRIOR_B)
                    + f" | {m['coverage_mean']:9.3f} {m['coverage_p10']:5.3f} {mb_rho:6.2f}x  {'yes' if mb_valid else 'no'}")
                out.setdefault(tier, {}).setdefault(cheap, {})[query] = {**read, "mb_rho": mb_rho, "mb_valid": bool(mb_valid),
                                                                         "mb_coverage": [m["coverage_mean"], m["coverage_p10"]],
                                                                         "mb_loss": m["loss_mean"], "valid_from": vf}
            n_q = sum(tally.values())
            med = {d: float(np.median(v)) for d, v in multiples.items() if v}
            say(f"  summary: {dict(tally)}; MB valid on {mb_ok} of {n_q}; median labels needed relative to QC: "
                + ", ".join(f"{d} {v:.2f}x" for d, v in med.items()) + "   (* misses the coverage line at B*)")
            # diagnostic: coverage at B* by each group's true number of positives (pooled over the tier's queries)
            bins = ((0, 0), (1, 3), (4, 10), (11, 10**9))
            pooled = {d: {b: [] for b in bins} for d in R.DESIGNS_B + ("MB",)}
            for query in queries:
                cv = curves(cells, part, tier, cheap, query)
                if any(star not in cv.get(d, {}) for d in R.DESIGNS_B):
                    continue
                ref = cv["QC"][star]
                counts = np.rint(np.array(ref["by_truth"]["human"]["truth"]) * np.array(ref["sizes"])).astype(int)
                for d in R.DESIGNS_B + ("MB",):
                    r = cv["S"][star]["mb"] if d == "MB" else cv[d][star]
                    cov = np.array(r["by_truth"]["human"]["coverage"])
                    for b in bins:
                        m = (counts >= b[0]) & (counts <= b[1])
                        pooled[d][b].extend(cov[m].tolist())
            names = {(0, 0): "0", (1, 3): "1-3", (4, 10): "4-10", (11, 10**9): ">10"}
            say("  coverage at B* by the group's true count of positives (mean over groups; number of groups): "
                + "; ".join(f"{d} " + " ".join(f"{names[b]}:{np.mean(v):.2f}({len(v)})" if v else f"{names[b]}:-" for b, v in pooled[d].items())
                            for d in ("U", "QC", "MB")))
            by_count = {d: {names[b]: [float(np.mean(v)) if v else None, len(v)] for b, v in pooled[d].items()} for d in pooled}
            never = {d: sum(b is None for b in v) for d, v in valid_at.items()}
            med_vf = {d: (float(np.median([b if b is not None else np.inf for b in v])) if v else None) for d, v in valid_at.items()}
            say("  valid from (smallest budget from which the coverage line holds at every larger one; median over queries, and how many "
                "never): " + ", ".join(f"{d} {fmt(med_vf[d], '.0f') if np.isfinite(med_vf[d]) else 'never'} ({never[d]} never)" for d in valid_at))
            out.setdefault(tier, {}).setdefault(cheap, {})["_summary"] = {"readings": dict(tally), "mb_valid": mb_ok, "queries": n_q, "median_rho": med,
                                                                          "valid_from_median": med_vf, "valid_never": never, "coverage_by_count": by_count}


def b3(cells: dict, results: dict) -> None:
    say("\n== Part B3: HAVING (T7) memberships read at B1's per-make and B2's per-vehicle groups, at their B* ==")
    say("   decided = share of groups whose interval excludes the threshold; wrong = wrong answers among decided (honest if <= 5%)")
    out = results.setdefault("B3", {})
    for tier in ("vehicles_s", "vehicles_m"):
        domain, t = R.split(tier)
        N = D.tier(domain, t).N
        sources = [(q, "B1", R.B1_STAR) for q in R.b1_instances(tier) if R.query_b(tier, q).having] + \
                  [(q, "B2", R.b2_star(N)) for q in R.b2_queries(tier) if R.query_b(tier, q).having]
        for cheap in D.DMS:
            say(f"\n-- {tier}, cheap model {D.SHORT[cheap]} --")
            say(f"  {'T7':6s} {'k':>2s} {'groups':>6s} {'members':>7s} | " + " ".join(f"{d:>13s}" for d in R.DESIGNS_B + ("MB",)) + " | MB-late wrong")
            for query, part, star in sources:
                cv = curves(cells, part, tier, cheap, query)
                if any(star not in cv.get(d, {}) for d in R.DESIGNS_B):
                    say(f"  {query}: cells missing")
                    continue
                q = R.query_b(tier, query)
                for qid, k in q.having:
                    row, entry = [], {}
                    for d in R.DESIGNS_B + ("MB",):
                        h = cv["S"][star]["having_mb"][qid] if d == "MB" else cv[d][star]["having"][qid]
                        wad = h["wrong_among_decided"]
                        entry[d] = {"decided": h["decided_mean"], "wrong_among_decided": wad, "honest": wad is None or wad <= HONEST}
                        row.append(f"{h['decided_mean']:5.2f}/{fmt(wad, '.3f')}{'' if entry[d]['honest'] else '!'}".rjust(13))
                    late = cv["S"][star]["having_mb"][qid].get("late_wrong_mean")
                    entry["late_wrong"] = late
                    h0 = cv["S"][star]["having"][qid]
                    entry.update({"k": k, "groups": h0["groups"], "true_members": h0["true_members"], "budget": star})
                    say(f"  {qid:6s} {k:2d} {h0['groups']:6d} {h0['true_members']:7d} | " + " ".join(row) + f" | {fmt(late, '.3f')}")
                    out.setdefault(tier, {}).setdefault(cheap, {})[qid] = entry
    say("   (decided share / wrong among decided; ! = not honest)")


def b4(cells: dict, results: dict) -> None:
    say("\n== Part B4: the 60% verdict per movie (Movies S; band [.55, .65]) ==")
    tier = "movies_s"
    N = D.tier("movies", "s").N
    star = R.b2_star(N)
    grid = R.budgets(N)
    out = results.setdefault("B4", {})
    for cheap in D.DMS:
        bet = {d: cells.get(R.Cell("B4", tier, cheap, "root-positive", d, 0).name) for d in R.BET_KINDS}
        cv = curves(cells, "B2", tier, cheap, "root-positive")
        if any(v is None for v in bet.values()) or set(cv) != set(R.DESIGNS_B):
            say(f"{cheap}: cells missing")
            continue
        x = bet["BETX"]
        target = x["wrong_mean"] + 0.1
        bet_ok = x["coverage_mean"] >= MC.LINE_MEAN and x["coverage_p10"] >= MC.LINE_P10
        rho, ok = {}, {}
        for d in R.DESIGNS_B:
            wrong = [cv[d][b]["q5"]["wrong_mean"] + 0.1 for b in grid]
            rho[d] = M17.labels_needed(grid, wrong, target, N) / x["labels_mean"]
            ok[d] = P16.covered(cv[d][star])
        mbc = mb_curve(cv)
        mb_wrong = {b: mbc[b]["q5"]["wrong_mean"] for b in sorted(mbc)}
        meeting = [d for d in R.DESIGNS_B if ok[d]]
        if not bet_ok:
            verdict = "not reliable"
        elif not meeting:
            verdict = "gain in validity"
        elif min(rho[d] for d in meeting) >= PAYS:
            verdict = "pays off"
        else:
            verdict = "does not pay off"
        say(f"{D.SHORT[cheap]}: BETX {verdict}; BETX {x['labels_mean']:.0f} labels (BET0 {bet['BET0']['labels_mean']:.0f}), coverage at stopping "
            f"{x['coverage_mean']:.3f}/{x['coverage_p10']:.3f}, wrong movies {x['wrong_mean']:.3f} (BET0 {bet['BET0']['wrong_mean']:.3f})")
        say("  fixed designs, labels needed for BETX's wrong movies + .1 (relative to BETX's labels): "
            + ", ".join(f"{d} {rho[d]:.2f}x{'' if ok[d] else '*'}" for d in R.DESIGNS_B) + f"  (* misses the coverage line at {star})")
        say("  wrong movies by budget: " + "; ".join(f"{d} " + " ".join(f"{cv[d][b]['q5']['wrong_mean']:.1f}" for b in grid) for d in R.DESIGNS_B))
        say("  MB wrong movies by budget: " + " ".join(f"{b}:{v:.1f}" for b, v in mb_wrong.items()))
        out[cheap] = {"verdict": verdict, "betx": {k: x[k] for k in ("labels_mean", "coverage_mean", "coverage_p10", "wrong_mean")},
                      "bet0": {k: bet["BET0"][k] for k in ("labels_mean", "coverage_mean", "coverage_p10", "wrong_mean")},
                      "rho": rho, "coverage_ok": ok, "mb_wrong": mb_wrong}


# ---------------------------------------------------------------- part C

def part_c(cells: dict, results: dict) -> None:
    say("\n== Part C: LLM labels in place of people's (tier S, pplx as the cheap model; the reading at 20% of the tier, B* beside it) ==")
    say("   on the queries where U and QC with the labeller's labels meet the coverage line against its own answers, the share where they also "
        "meet it against the human answers (suffices if >= 90%; not assessable on fewer than 3 such queries)")
    out = results.setdefault("C", {})
    for tier in ("vehicles_s", "movies_s", "products_s"):
        N = D.tier(*R.split(tier)).N
        top = int(np.floor(R.C_TOP * N + 0.5))
        queries = [(q, R.B1_STAR) for q in R.b1_instances(tier)] + [(q, R.b2_star(N)) for q in R.b2_queries(tier)]
        say(f"\n-- {tier} ({len(queries)} queries; reading at {top} labels) --")
        for lab in R.labellers(tier):
            entry = {}
            for which in ("top", "star"):
                met, own, both, n = {"U": 0, "QC": 0}, {"U": 0, "QC": 0}, 0, 0
                valid_own, both_on_valid = 0, 0
                for q, star in queries:
                    b = top if which == "top" else star
                    r = {d: cells.get(R.Cell("C", tier, "pplx-decider-v1.2", q, d, b, lab).name) for d in ("U", "QC")}
                    if any(v is None for v in r.values()):
                        continue
                    n += 1
                    ok = {d: P16.covered(r[d], "human") for d in r}
                    ok_own = {d: P16.covered(r[d], "labeller") for d in r}
                    for d in r:
                        met[d] += ok[d]
                        own[d] += ok_own[d]
                    both += ok["U"] and ok["QC"]
                    if ok_own["U"] and ok_own["QC"]:
                        valid_own += 1
                        both_on_valid += ok["U"] and ok["QC"]
                entry[which] = {"queries": n, "both": both, "met": met, "met_own": own, "valid_own": valid_own, "both_on_valid": both_on_valid,
                                "share": both_on_valid / valid_own if valid_own else None}
            t_, s_ = entry["top"], entry["star"]
            if not t_["queries"]:
                say(f"  {lab}: cells missing")
                continue
            if t_["valid_own"] < 3:
                verdict = "not assessable"
            else:
                verdict = "suffices" if t_["share"] >= SUFFICE else "does not suffice"
            say(f"  {lab:42s} {verdict:16s} at {top}: of the {t_['valid_own']} queries where U and QC cover the labeller's own answers, they "
                f"also cover the human answers on {t_['both_on_valid']}; on all {t_['queries']}: {t_['both']} | at B*: {s_['both_on_valid']}/"
                f"{s_['valid_own']} (all: {s_['both']}/{s_['queries']})")
            out.setdefault(tier, {})[lab] = {"verdict": verdict, **entry}


def main() -> None:
    cells = load()
    results: dict = {"rehearsal": D.REHEARSAL, "cells": len(cells), "expected_cells": len(R.cells())}
    say(f"Phase 20 {'REHEARSAL (simulated labels)' if D.REHEARSAL else 'formal run'}: {len(cells)} of {results['expected_cells']} cells")
    for source in ("jev", "kev-0.8b"):
        path = D.ANSWERS / f"run.{source}.json"
        if path.exists():
            say(f"collection: {json.loads(path.read_text())}")
    part_a(cells, results)
    errors_and_reuse(results)
    propagation(results)
    b_readings(cells, results, "B1")
    b_readings(cells, results, "B2")
    b3(cells, results)
    b4(cells, results)
    part_c(cells, results)
    D.RESULTS.mkdir(parents=True, exist_ok=True)
    (D.RESULTS / "report.txt").write_text("\n".join(lines) + "\n")
    (D.RESULTS / "results.json").write_text(json.dumps(results, indent=1, default=float) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
