"""Phase 18, part C (post hoc; experiments/database/protocol/p18.txt): how much of each reading of phases 16 and 17 could be simulation
noise. Every setting was drawn 2,000 times, so each mean loss, each output's coverage and each mean label count carries Monte Carlo error.
This script reads the frozen cell summaries only (no new draw, no model call) and resamples them 2,000 times:

    mean loss of a design at a budget   normal with the stored standard error (wrong verdicts per draw: Poisson, variance = mean)
    coverage of one output              binomial over the 2,000 draws
    mean labels of a sequential design  normal with the stored standard error

Each resample recomputes the multiples (labels needed, phase 17's rule) and the verdicts with the frozen rules. The resamples are
independent across designs, budgets and outputs; the common random numbers of the runs make designs positively correlated, so the
intervals for multiples are conservative (wider than the true Monte Carlo error).

    python experiments/database/p18_mcerror.py      out/database/p18/mcerror.txt and mcerror.json
"""

from __future__ import annotations

import json
import sys

import numpy as np

import p16_data as D16
import p16_report as P16
import p16_run as R16
import p17_data as D17
import p17_methods as M17
import p17_report as P17
import p17_run as R17
from paths import OUT

RESULTS = OUT / "p18"
DRAWS = 2000
SEED = 20261113
LINE_MEAN, LINE_P10, PAYS, BIAS_AWARE = 0.93, 0.90, 1.5, 1.2
rng = np.random.default_rng(SEED)
lines: list[str] = []


def say(text: str = "") -> None:
    lines.append(text)


def loss_draws(r: dict, metric: str) -> np.ndarray:
    """DRAWS resamples of a cell's metric: mean loss, or mean wrong verdicts + .1."""
    if metric == "wrong":
        m = r["q5"]["wrong_mean"] if "q5" in r else r["wrong_mean"]
        n = r["reps"]
        return np.maximum(rng.normal(m, np.sqrt(max(m, 0.0) / n), DRAWS), 0.0) + 0.1
    t = r["by_truth"]["human"] if "by_truth" in r else r
    return np.maximum(rng.normal(t["loss_mean"], t["loss_se"], DRAWS), 1e-12)


def coverage_draws(r: dict) -> tuple[np.ndarray, np.ndarray]:
    """DRAWS resamples of (mean coverage over outputs, 10th percentile over outputs)."""
    t = r["by_truth"]["human"] if "by_truth" in r else r
    c = np.asarray(t["coverage"], float)
    n = r["reps"]
    sim = rng.binomial(n, np.clip(c, 0, 1), size=(DRAWS, len(c))) / n
    return sim.mean(axis=1), (np.quantile(sim, 0.10, axis=1) if len(c) > 1 else np.ones(DRAWS))


def covered_draws(r: dict) -> np.ndarray:
    mean, p10 = coverage_draws(r)
    return (mean >= LINE_MEAN) & (p10 >= LINE_P10)


def rho_draws(curve: dict, target: np.ndarray, budget: float, N: int, metric: str) -> np.ndarray:
    grid = sorted(curve)
    losses = np.stack([loss_draws(curve[b], metric) for b in grid], axis=1)
    return np.array([M17.labels_needed(grid, losses[i], target[i], N) / budget for i in range(DRAWS)])


def verdicts(rho: dict, ok: dict, primary: str, prior: tuple) -> np.ndarray:
    """The frozen primary reading, per resample."""
    out = np.empty(DRAWS, dtype=object)
    for i in range(DRAWS):
        prior_ok = [d for d in prior if d in rho and ok[d][i]]
        if not ok[primary][i]:
            out[i] = "not reliable"
        elif not prior_ok:
            out[i] = "gain in validity"
        elif min(rho[d][i] for d in prior_ok) >= PAYS:
            out[i] = "pays off"
        else:
            out[i] = "does not pay off"
    return out


def interval(x: np.ndarray) -> list[float]:
    return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]


def describe(name: str, reported: str, v: np.ndarray, rho: dict, ok: dict, point: dict) -> dict:
    same = float((v == reported).mean())
    say(f"{name}: reported '{reported}', the same verdict in {same:.1%} of resamples")
    for d in rho:
        lo, hi = interval(rho[d])
        say(f"  {d:6s} labels needed {point[d]:6.2f}x  95% Monte Carlo interval [{lo:6.2f}, {hi:6.2f}]  meets the coverage line in {ok[d].mean():6.1%}")
    return {"reported": reported, "same_verdict": same,
            "rho": {d: {"point": point[d], "interval": interval(rho[d])} for d in rho}, "meets_line": {d: float(ok[d].mean()) for d in ok}}


def phase16(results: dict) -> None:
    say("== Phase 16 primary readings (labels needed with phase 17's rule) ==")
    cells = P16.load()
    out = {}
    for query in P16.PRIMARY:
        pop = "D2" if query == "Q6" else "D1"
        cv = P16.curves(cells, "primary", pop, "jev", query)
        budget = R16.budgets_of("Q2" if query == "Q5" else query, pop)[1]
        N = R16.SIZES[pop]
        primary = "D" if query == "Q5" else "QP"
        metric = "wrong" if query == "Q5" else "loss"
        target = loss_draws(cv[primary][budget], metric)
        point_target = P16.metric(cv[primary][budget], query)
        rho, ok, point = {}, {}, {}
        for d, by in cv.items():
            if budget not in by:
                continue
            rho[d] = rho_draws(by, target, budget, N, metric)
            grid = sorted(by)
            point[d] = M17.labels_needed(grid, [P16.metric(by[b], query) for b in grid], point_target, N) / budget
            ok[d] = covered_draws(by[budget])
        reported = P16.reading(cv, query, primary, budget, P16.PRIOR)["verdict"]
        v = verdicts(rho, ok, primary, P16.PRIOR)
        out[query] = describe(f"{query} (primary {primary})", reported, v, rho, ok, point)
        if "QC" in rho and query != "Q5":  # the bias-aware reading: QC needs >= 1.2x QP's labels, or misses the line where QP meets it
            pilot = (rho["QC"] >= BIAS_AWARE) | (ok["QP"] & ~ok["QC"])
            out[query]["pilot_pays_off_share"] = float(pilot.mean())
            say(f"  pilot pays off (bias-aware reading) in {pilot.mean():.1%} of resamples")
    results["phase16"] = out


def phase17(results: dict) -> None:
    say("\n== Phase 17 part A readings ==")
    cells = P17.load()
    out = {}
    for part, (cheap, table, queries) in R17.PARTS.items():
        for query in queries:
            cv = P17.curves(cells, part, query)
            N = cv["QC"][D17.PRIMARY]["N"]
            target = loss_draws(cv["QC"][D17.PRIMARY], "loss")
            point_target = cv["QC"][D17.PRIMARY]["by_truth"]["human"]["loss_mean"]
            rho, ok, point = {}, {}, {}
            for d, by in cv.items():
                grid = sorted(by)
                rho[d] = rho_draws(by, target, D17.PRIMARY, N, "loss")
                point[d] = M17.labels_needed(grid, [by[b]["by_truth"]["human"]["loss_mean"] for b in grid], point_target, N) / D17.PRIMARY
                ok[d] = covered_draws(by[D17.PRIMARY])
            reported = P17.reading(cv, query, "QC", D17.PRIMARY, P17.PRIOR, N)["verdict"]
            v = verdicts(rho, ok, "QC", P17.PRIOR)
            out[f"{part}/{query}"] = describe(f"{part} {query} ({cheap}, {table})", reported, v, rho, ok, point)
    say("\n== Phase 17 part B readings (labelling until the requirement is met) ==")
    for query, (key, rule) in R17.B_SEQ.items():
        source = "Q2" if key == "movie" else "Q2b"
        cv = P17.curves(cells, "B", source)
        s = cells[f"Bseq/{query}/SEQ"]
        metric = "wrong" if rule == "verdict" else "loss"
        target = loss_draws(s, metric)
        labels = rng.normal(s["labels_mean"], s["labels_se"], DRAWS)
        primary_budget = 2000 if source == "Q2" else 4000
        rho, ok = {}, {}
        for d, by in cv.items():
            grid = sorted(by)
            losses = np.stack([loss_draws(by[b], metric) for b in grid], axis=1)
            rho[d] = np.array([M17.labels_needed(grid, losses[i], target[i], s["N"]) / labels[i] for i in range(DRAWS)])
            ok[d] = covered_draws(by[primary_budget])
        seq_mean, seq_p10 = coverage_draws(s)
        seq_ok = (seq_mean >= LINE_MEAN) & (seq_p10 >= LINE_P10)
        compare = ("QP", "G", "D") if rule == "verdict" else tuple(cv)
        v = np.empty(DRAWS, dtype=object)
        for i in range(DRAWS):
            meets = [d for d in compare if d in rho and ok[d][i]]
            v[i] = "pays off" if seq_ok[i] and meets and min(rho[d][i] for d in meets) >= PAYS else "does not pay off"
        reported = json.loads((D17.RESULTS / "results.json").read_text())["B"][query]["verdict"]
        same = float((v == reported).mean())
        say(f"{query}: reported '{reported}', the same verdict in {same:.1%} of resamples")
        for d in rho:
            lo, hi = interval(rho[d])
            say(f"  fixed {d:4s} needs [{lo:5.2f}, {hi:5.2f}]x SEQ's labels (95% Monte Carlo interval)")
        out[f"B/{query}"] = {"reported": reported, "same_verdict": same, "rho": {d: {"interval": interval(rho[d])} for d in rho}}
    results["phase17"] = out


def summary(results: dict) -> None:
    say("\n== Summary ==")
    shaky = [(k, v["same_verdict"]) for phase in ("phase16", "phase17") for k, v in results[phase].items() if v["same_verdict"] < 0.95]
    if shaky:
        say("Readings whose verdict changes in more than 5% of resamples: " + ", ".join(f"{k} ({s:.0%})" for k, s in shaky))
    else:
        say("Every reading keeps its verdict in at least 95% of resamples.")
    results["shaky"] = shaky


def main() -> None:
    results: dict = {"draws": DRAWS, "seed": SEED}
    say("Phase 18, part C (post hoc): Monte Carlo error of the readings of phases 16 and 17, from the frozen cell summaries.")
    say("Resamples are independent across designs, so intervals for multiples are conservative.\n")
    phase16(results)
    phase17(results)
    summary(results)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "mcerror.txt").write_text("\n".join(lines) + "\n")
    (RESULTS / "mcerror.json").write_text(json.dumps(results, indent=1, default=float) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
