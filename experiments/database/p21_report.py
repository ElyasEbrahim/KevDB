"""Phase 21 analysis: the readings and verdicts of experiments/database/protocol/p21.txt from the cells of p21_run.py. Reads out/database/p21
(p21_rehearsal with P20_REHEARSAL=1) only; calls no model.

    python experiments/database/p21_report.py      report.txt and results.json in that folder
"""

from __future__ import annotations

import json
import sys
import warnings
from collections import Counter

import numpy as np

import p16_report as P16
import p17_methods as M17
import p20_data as D
import p20_run as R20
import p21_run as R

LINE_MEAN, LINE_P10 = 0.93, 0.90
MIN_OUTPUTS = 20
WIDTH = 1.10
PAYS = 1.5
RULES = ("T", "D", "F", "W", "E", "B")  # read with verdicts (T for reference)
BESIDE = ("W4", "FW", "Estar")
DESIGNS = ("U", "C", "G", "QC", "S")
PRIMARY = ("QC", "U")
PRIOR_B = ("U", "C", "G", "S")
MC_DRAWS, MC_SEED, MC_CHUNK = 1000, 20261212, 50
lines: list[str] = []


def say(text: str = "") -> None:
    print(text, flush=True)
    lines.append(text)


def load() -> tuple[dict, list]:
    cells, missing = {}, []
    for c in R.cells():
        p = R.path_of(c)
        if p.exists():
            cells[c.name] = json.loads(p.read_text())
        else:
            missing.append(c.name)
    return cells, missing


def line_ok(cov: np.ndarray) -> bool:
    return bool(cov.mean() >= LINE_MEAN and np.quantile(cov, 0.10) >= LINE_P10)


# ---------------------------------------------------------------- B1 and B2: the outputs of a tier, design and budget, pooled

class Pool:
    """The tier's B1 and B2 outputs (three decision models) at one design and budget: per-output arrays for every rule."""

    def __init__(self, blocks: list):
        cat = lambda key: np.concatenate([np.asarray(b[key], float) for b in blocks]) if blocks else np.zeros(0)  # noqa: E731
        self.M, self.lam, self.mu = cat("rare_count"), cat("lambda"), cat("mu")
        self.npos = np.concatenate([np.asarray(b["truth"]) * np.asarray(b["sizes"]) for b in blocks]) if blocks else np.zeros(0)
        self.reps = np.concatenate([np.full(len(b["truth"]), b["reps"]) for b in blocks]) if blocks else np.zeros(0)
        rules = set.intersection(*(set(b["rules"]) for b in blocks)) if blocks else set()
        self.cov, self.hw, self.sd, self.rare_up = {}, {}, {}, {}
        for r in rules:
            self.cov[r] = np.concatenate([np.asarray(b["rules"][r]["cover"], float) / b["reps"] for b in blocks])
            self.hw[r] = np.concatenate([np.asarray(b["rules"][r]["halfwidth"], float) for b in blocks])
            self.sd[r] = np.concatenate([np.asarray(b["rules"][r]["halfwidth_sd"], float) for b in blocks])
            ups = []
            for b in blocks:
                u = b["rules"][r].get("rare_upper")
                ups.append(np.array([np.nan if v is None else v for v in u], float) if u else np.full(len(b["truth"]), np.nan))
            self.rare_up[r] = np.concatenate(ups)
        self.rare = (self.M >= 1) & (self.lam < 5) & (self.mu >= 2)
        self.none = (self.M == 0) & (self.mu >= 2)
        self.well = self.lam >= 5


def pools(cells: dict) -> dict:
    blocks: dict = {}
    for r in cells.values():
        c = r["cell"]
        if c["part"] in ("B1", "B2"):
            blocks.setdefault((c["tier"], c["design"], c["budget"]), []).append(r)
    return {k: Pool(v) for k, v in blocks.items()}


def width_ratio(pool: Pool, rule: str, covT=None, hwT=None, hwR=None):
    """Median over well-sampled outputs on which T covers at least .93 (and has a positive half-width) of the rule's half-width over T's."""
    covT = pool.cov["T"] if covT is None else covT
    hwT = pool.hw["T"] if hwT is None else hwT
    hwR = pool.hw[rule] if hwR is None else hwR
    m = pool.well & (covT >= LINE_MEAN) & (hwT > 0)
    if m.sum() < MIN_OUTPUTS:
        return None, int(m.sum())
    return float(np.median(hwR[m] / hwT[m])), int(m.sum())


def readings(pool: Pool, rule: str, cov=None, covT=None, hwT=None, hwR=None) -> dict:
    cov = pool.cov[rule] if cov is None else cov
    out = {"rare_n": int(pool.rare.sum()), "other_ok": line_ok(cov[~pool.rare]) if (~pool.rare).any() else True}
    if pool.rare.sum() >= MIN_OUTPUTS:
        c = cov[pool.rare]
        out.update(rare_mean=float(c.mean()), rare_p10=float(np.quantile(c, 0.10)), rare_ok=line_ok(c))
    else:
        out["rare_ok"] = None
    out["ratio"], out["ratio_n"] = width_ratio(pool, rule, covT, hwT, hwR)
    return out


def tier_reading(per_budget: dict) -> dict:
    """valid on rare labels: the line on rare-label outputs at every assessable budget and on the other outputs at every budget; keeps its
    width: ratio <= 1.10 at every assessable budget."""
    assess = [b for b, r in per_budget.items() if r["rare_ok"] is not None]
    valid = None if not assess else all(per_budget[b]["rare_ok"] for b in assess) and all(r["other_ok"] for r in per_budget.values())
    wb = [b for b, r in per_budget.items() if r["ratio"] is not None]
    keeps = None if not wb else all(per_budget[b]["ratio"] <= WIDTH for b in wb)
    return {"valid": valid, "keeps": keeps}


def verdict(tiers: dict) -> str:
    vals = [t["valid"] for t in tiers.values() if t["valid"] is not None]
    if not vals:
        return "not assessable"
    if all(vals):
        return "repairs" if all(t["keeps"] is not False for t in tiers.values() if t["valid"] is not None) else "valid, wider"
    return "partial" if any(vals) else "does not repair"


def grid_of(tier: str) -> tuple:
    domain, t = R20.split(tier)
    return R20.budgets(D.tier(domain, t).N)


def b_verdicts(P: dict) -> dict:
    out = {}
    for design in DESIGNS:
        for rule in RULES + BESIDE:
            tiers = {}
            for tier in R20.tier_names():
                per_budget = {b: readings(P[(tier, design, b)], rule) for b in grid_of(tier)
                              if (tier, design, b) in P and rule in P[(tier, design, b)].cov}
                if per_budget:
                    tiers[tier] = {"budgets": per_budget, **tier_reading(per_budget)}
            if tiers:
                out[(rule, design)] = {"tiers": tiers, "verdict": verdict(tiers)}
    return out


def report_b(P: dict, V: dict) -> None:
    say("\n== B1 and B2: rare-label outputs (M_k >= 1, lambda_k < 5, mu_k >= 2), pooled over B1, B2 and the three decision models ==")
    say("   per budget: coverage mean/10th percentile on rare-label outputs (n) | other outputs ok | width ratio on well-sampled outputs (n)")
    for design in DESIGNS:
        say(f"\n-- design {design} --")
        for rule in RULES + BESIDE:
            if (rule, design) not in V:
                continue
            v = V[(rule, design)]
            say(f"  {rule:5s} verdict: {v['verdict']}")
            for tier, t in v["tiers"].items():
                cells = []
                for b, r in t["budgets"].items():
                    rare = f"{r['rare_mean']:.3f}/{r['rare_p10']:.3f}{'' if r['rare_ok'] else '*'}" if r["rare_ok"] is not None else "  -  "
                    ratio = f"{r['ratio']:.2f}" if r["ratio"] is not None else "-"
                    cells.append(f"{b}: {rare} ({r['rare_n']}) {'' if r['other_ok'] else 'other* '}w {ratio}")
                say(f"     {tier:10s} valid {t['valid']!s:5s} keeps width {t['keeps']!s:5s} | " + " | ".join(cells))


def by_count(cells: dict) -> dict:
    """Coverage by the true count of positives (0, 1-3, 4-10, >10) at each part's B* (B1 200 labels, B2 5% of the tier), pooled over the
    three decision models, as phase 20's diagnostic."""
    bins = (("0", 0, 0), ("1-3", 1, 3), ("4-10", 4, 10), (">10", 11, 10**9))
    out = {}
    say("\n== Coverage at B* by the group's true count of positives (B1 at 200 labels, B2 at 5%; mean over groups) ==")
    for tier in R20.tier_names():
        domain, t = R20.split(tier)
        for part, star in (("B1", R20.B1_STAR), ("B2", R20.b2_star(D.tier(domain, t).N))):
            for design in PRIMARY:
                blocks = [r for r in cells.values() if (r["cell"]["part"], r["cell"]["tier"], r["cell"]["design"], r["cell"]["budget"]) ==
                          (part, tier, design, star)]
                if not blocks:
                    continue
                pool = Pool(blocks)
                row = {}
                for rule in RULES:
                    if rule not in pool.cov:
                        continue
                    row[rule] = {}
                    for name, a, b in bins:
                        m = (pool.npos >= a - 1e-9) & (pool.npos <= b + 1e-9)
                        row[rule][name] = [float(pool.cov[rule][m].mean()) if m.any() else None, int(m.sum())]
                out[f"{tier}/{part}/{design}"] = row
                say(f"  {tier:10s} {part} {design:2s} " + "; ".join(
                    f"{rule} " + " ".join(f"{k}:{v[0]:.2f}" if v[0] is not None else f"{k}:-" for k, v in r.items()) for rule, r in row.items()))
    return out


def price(P: dict) -> dict:
    """On rare-label outputs, the mean over outputs of the mean upper end of the rarer label's share in draws without a labelled row of it;
    QC divided by U, per tier and budget."""
    out = {}
    say("\n== The price of validity under QC: mean upper end of the rarer label's share on rare-label outputs, in draws without a labelled row "
        "of it (QC / U) ==")
    for tier in R20.tier_names():
        row = []
        for b in grid_of(tier):
            entry = {}
            for rule in ("E", "F", "W", "T"):
                vals = {}
                for design in ("U", "QC"):
                    pool = P.get((tier, design, b))
                    if pool is None or rule not in pool.rare_up:
                        continue
                    u = pool.rare_up[rule][pool.rare]
                    u = u[np.isfinite(u)]
                    vals[design] = float(u.mean()) if len(u) >= MIN_OUTPUTS else None
                if vals.get("U") and vals.get("QC"):
                    entry[rule] = {"U": vals["U"], "QC": vals["QC"], "ratio": vals["QC"] / vals["U"]}
            out[f"{tier}/{b}"] = entry
            if "E" in entry:
                e = entry["E"]
                row.append(f"{b}: E {e['U']:.3f}->{e['QC']:.3f} ({e['ratio']:.1f}x)" + (f", F {entry['F']['ratio']:.1f}x" if "F" in entry else ""))
        say(f"  {tier:10s} " + (" | ".join(row) if row else "not assessable"))
    return out


# ---------------------------------------------------------------- B3 and phase 20's readings, per rule

def b3(cells: dict) -> dict:
    out = {}
    say("\n== B3: HAVING (T7) memberships from each rule's intervals at B1's and B2's B* (share decided / wrong among decided; honest if <= .05) ==")
    for design in DESIGNS:
        for rule in RULES + BESIDE:
            decided, worst, honest, n = [], 0.0, 0, 0
            for r in cells.values():
                c = r["cell"]
                if c["part"] not in ("B1", "B2") or c["design"] != design or "having" not in r or rule not in r["having"]:
                    continue
                domain, t = R20.split(c["tier"])
                star = R20.B1_STAR if c["part"] == "B1" else R20.b2_star(D.tier(domain, t).N)
                if c["budget"] != star:
                    continue
                for qid, h in r["having"][rule].items():
                    d, w = h["decided_mean"], h["wrong_mean"]
                    rate = w / d if d > 0 else 0.0
                    decided.append(d)
                    worst = max(worst, rate)
                    honest += rate <= 0.05
                    n += 1
            if n:
                out[f"{rule}/{design}"] = {"instances": n, "honest": honest, "worst_wrong_among_decided": worst, "decided_mean": float(np.mean(decided))}
        say(f"  {design:2s} " + "; ".join(f"{rule} decided {out[f'{rule}/{design}']['decided_mean']:.2f}, honest "
                                          f"{out[f'{rule}/{design}']['honest']}/{out[f'{rule}/{design}']['instances']}, worst "
                                          f"{out[f'{rule}/{design}']['worst_wrong_among_decided']:.3f}" for rule in RULES + BESIDE if f"{rule}/{design}" in out))
    return out


def covered(cov: np.ndarray) -> bool:
    return bool(cov.mean() >= LINE_MEAN and (len(cov) == 1 or np.quantile(cov, 0.10) >= LINE_P10))


def phase20_readings(cells: dict) -> dict:
    """Phase 20's B1 and B2 readings at B* (QC primary; prior U, C, G, S), with each rule's coverage; the multiples are phase 20's."""
    curves: dict = {}
    for r in cells.values():
        c = r["cell"]
        if c["part"] in ("B1", "B2"):
            curves.setdefault((c["part"], c["tier"], c["cheap"], c["query"]), {}).setdefault(c["design"], {})[c["budget"]] = r
    tally = {rule: Counter() for rule in ("T", "D", "F", "W", "E", "W4", "FW")}
    for (part, tier, cheap, query), cv in curves.items():
        domain, t = R20.split(tier)
        N = D.tier(domain, t).N
        star = R20.B1_STAR if part == "B1" else R20.b2_star(N)
        if set(cv) != set(DESIGNS) or any(star not in by for by in cv.values()):
            continue
        target = cv["QC"][star]["T"]["by_truth"]["human"]["loss_mean"]
        rho = {}
        for design, by in cv.items():
            grid = sorted(by)
            rho[design] = M17.labels_needed(grid, [by[b]["T"]["by_truth"]["human"]["loss_mean"] for b in grid], target, N) / star
        for rule in tally:
            ok = {d: covered(np.asarray(cv[d][star]["rules"][rule]["cover"], float) / cv[d][star]["reps"]) for d in DESIGNS}
            prior_ok = [d for d in PRIOR_B if ok[d]]
            if not ok["QC"]:
                v = "not reliable"
            elif not prior_ok:
                v = "gain in validity"
            elif min(rho[d] for d in prior_ok) >= PAYS:
                v = "pays off"
            else:
                v = "does not pay off"
            tally[rule][(part, v)] += 1
    out = {rule: {f"{p}/{v}": n for (p, v), n in sorted(t.items())} for rule, t in tally.items()}
    say("\n== Phase 20's readings at B* recomputed with each rule's coverage (counts over queries x decision models) ==")
    for rule, t in out.items():
        say(f"  {rule:3s} " + ", ".join(f"{k} {v}" for k, v in t.items()))
    return out


# ---------------------------------------------------------------- part A

def part_a(cells: dict) -> dict:
    out = {}
    say("\n== Part A (weighted outputs): coverage line and width ratio per rule (QC; every budget) ==")
    for cheap in R20.CHEAP_A:
        for query in ("A1", "A2", "A3"):
            for design in ("U", "C", "G", "QU", "QC"):
                per_budget = {}
                for b in R20.BUDGETS_A:
                    name = R20.Cell("A", "products_s", cheap, query, design, b).name
                    r = cells.get(name)
                    if r is None:
                        continue
                    covT = np.asarray(r["rules"]["T"]["cover"], float) / r["reps"]
                    hwT = np.asarray(r["rules"]["T"]["halfwidth"], float)
                    entry = {}
                    for rule in R.RULES_A:
                        cov = np.asarray(r["rules"][rule]["cover"], float) / r["reps"]
                        hw = np.asarray(r["rules"][rule]["halfwidth"], float)
                        m = (covT >= LINE_MEAN) & (hwT > 0)
                        entry[rule] = {"covered": covered(cov), "mean": float(cov.mean()), "p10": float(np.quantile(cov, 0.10)),
                                       "ratio": float(np.median(hw[m] / hwT[m])) if m.any() else None}
                    per_budget[b] = entry
                out[f"{cheap}/{query}/{design}"] = per_budget
    readings_a = {}
    for cheap in R20.CHEAP_A:
        a1 = out.get(f"{cheap}/A1/QC", {})
        a2 = out.get(f"{cheap}/A2/QC", {})
        for rule in R.RULES_A:
            keeps = bool(a1) and all((not e["T"]["covered"]) or e[rule]["covered"] for e in a1.values()) and \
                all(e[rule]["ratio"] is None or e[rule]["ratio"] <= WIDTH for e in a1.values())
            rep = None
            if 200 in a2 and not a2[200]["T"]["covered"]:
                rep = a2[200][rule]["covered"]
            readings_a[f"{cheap}/{rule}"] = {"keeps_A1": keeps, "repairs_A2": rep}
        say(f"  {D.SHORT[cheap]:9s} QC: " + "; ".join(
            f"{rule} keeps A1 {readings_a[f'{cheap}/{rule}']['keeps_A1']}, repairs A2 {readings_a[f'{cheap}/{rule}']['repairs_A2']}"
            for rule in R.RULES_A if rule != "T"))
        for q, entries in (("A1", a1), ("A2", a2)):
            say(f"      {q}: " + " | ".join(f"{b}: " + " ".join(f"{rule} {e[rule]['mean']:.3f}/{e[rule]['p10']:.3f}"
                                                                   + ("" if e[rule]["covered"] else "*")
                                                                   + (f" w{e[rule]['ratio']:.2f}" if e[rule]["ratio"] is not None and rule != "T" else "")
                                                                   for rule in R.RULES_A) for b, e in entries.items()))
    return {"cells": out, "readings": readings_a}


# ---------------------------------------------------------------- Monte Carlo resampling of the primary verdicts

def _line_rows(cov: np.ndarray) -> np.ndarray:
    """The coverage line for each row (resample) of cov (S, n)."""
    return (cov.mean(axis=1) >= LINE_MEAN) & (np.quantile(cov, 0.10, axis=1) >= LINE_P10)


def _readings_rows(pool: Pool, cov, covT, hwT, hwR) -> dict:
    """readings() for S resamples at once: rare_ok (S,) or None, other_ok (S,), ratio (S,) with nan where not assessable."""
    S = cov.shape[0]
    rare_ok = _line_rows(cov[:, pool.rare]) if pool.rare.sum() >= MIN_OUTPUTS else None
    other_ok = _line_rows(cov[:, ~pool.rare]) if (~pool.rare).any() else np.ones(S, bool)
    mask = pool.well[None, :] & (covT >= LINE_MEAN) & (hwT > 0)
    with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # rows without an assessable output: nan, treated as not assessable below
        ratio = np.nanmedian(np.where(mask, hwR / np.where(hwT > 0, hwT, 1.0), np.nan), axis=1) if mask.any() else np.full(S, np.nan)
    ratio = np.where(mask.sum(axis=1) >= MIN_OUTPUTS, ratio, np.nan)
    return {"rare_ok": rare_ok, "other_ok": other_ok, "ratio": ratio}


def monte_carlo(P: dict, V: dict) -> dict:
    """Each output's coverage from Binomial(reps, coverage)/reps and each mean half-width from a normal with its standard error (rule and T
    drawn independently); every reading and primary verdict recomputed, vectorised over chunks of resamples."""
    rng = np.random.default_rng(MC_SEED)
    out = {}
    for design in PRIMARY:
        rules = [r for r in RULES if (r, design) in V]
        agree = {r: 0 for r in rules}
        for start in range(0, MC_DRAWS, MC_CHUNK):
            S = min(MC_CHUNK, MC_DRAWS - start)
            valid = {r: {} for r in rules}  # tier -> (S,) bool or None
            keeps = {r: {} for r in rules}
            for tier in R20.tier_names():
                per = {r: [] for r in rules}
                for b in grid_of(tier):
                    pool = P.get((tier, design, b))
                    if pool is None:
                        continue
                    reps = pool.reps.astype(np.int64)
                    covT = rng.binomial(reps[None, :], np.clip(pool.cov["T"], 0, 1)[None, :], size=(S, len(reps))) / reps
                    hwT = pool.hw["T"] + rng.standard_normal((S, len(reps))) * pool.sd["T"] / np.sqrt(reps)
                    for rule in rules:
                        if rule not in pool.cov:
                            continue
                        if rule == "T":
                            cov, hwR = covT, hwT
                        else:
                            cov = rng.binomial(reps[None, :], np.clip(pool.cov[rule], 0, 1)[None, :], size=(S, len(reps))) / reps
                            hwR = pool.hw[rule] + rng.standard_normal((S, len(reps))) * pool.sd[rule] / np.sqrt(reps)
                        per[rule].append(_readings_rows(pool, cov, covT, hwT, hwR))
                for rule in rules:
                    if not per[rule]:
                        continue
                    assess = [r_ for r_ in per[rule] if r_["rare_ok"] is not None]
                    if assess:
                        v = np.logical_and.reduce([r_["rare_ok"] for r_ in assess]) & np.logical_and.reduce([r_["other_ok"] for r_ in per[rule]])
                    else:
                        v = None
                    ratios = np.stack([r_["ratio"] for r_ in per[rule]])  # (budgets, S)
                    has = np.isfinite(ratios)
                    k = np.where(has.any(axis=0), np.all(~has | (ratios <= WIDTH), axis=0), True)
                    valid[rule][tier] = v
                    keeps[rule][tier] = np.where(has.any(axis=0), k, True)  # no assessable budget: not counted against it
            for rule in rules:
                for s in range(S):
                    tiers = {t: {"valid": (None if v is None else bool(v[s])), "keeps": bool(keeps[rule][t][s])} for t, v in valid[rule].items()}
                    agree[rule] += verdict(tiers) == V[(rule, design)]["verdict"]
        for rule in rules:
            out[f"{rule}/{design}"] = agree[rule] / MC_DRAWS
    say("\n== Monte Carlo resampling of the primary verdicts (share of 1,000 resamples giving the same verdict) ==")
    say("  " + "; ".join(f"{k} {v:.3f}" for k, v in out.items()))
    return out


def main() -> None:
    cells, missing = load()
    expected = len(R.cells())
    say(f"Phase 21 {'rehearsal (simulated labels)' if D.REHEARSAL else 'formal run'}: {len(cells)} of {expected} cells")
    if missing:
        say(f"missing: {len(missing)} cells, e.g. {missing[:3]}")
    P = pools(cells)
    V = b_verdicts(P)
    say("\n== Verdicts (B1 and B2; repairs / valid, wider / partial / does not repair) ==")
    for design in DESIGNS:
        say(f"  {design:2s} " + "; ".join(f"{rule} {V[(rule, design)]['verdict']}" for rule in RULES + BESIDE if (rule, design) in V))
    report_b(P, V)
    results = {"rehearsal": D.REHEARSAL, "cells": len(cells), "expected_cells": expected,
               "verdicts": {f"{r}/{d}": {"verdict": v["verdict"],
                                          "tiers": {t: {"valid": x["valid"], "keeps": x["keeps"], "budgets": {str(b): y for b, y in x["budgets"].items()}}
                                                    for t, x in v["tiers"].items()}} for (r, d), v in V.items()}}
    results["by_count"] = by_count(cells)
    results["price"] = price(P)
    results["B3"] = b3(cells)
    results["phase20_readings"] = phase20_readings(cells)
    results["A"] = part_a(cells)
    results["monte_carlo"] = monte_carlo(P, V)
    R.RESULTS.mkdir(parents=True, exist_ok=True)
    (R.RESULTS / "report.txt").write_text("\n".join(lines) + "\n")
    (R.RESULTS / "results.json").write_text(json.dumps(results, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    sys.exit(main())
