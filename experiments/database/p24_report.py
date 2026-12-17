"""Phase 24 analysis: parts A-D of experiments/database/protocol/p24.txt. Reads part B's cells (p24_run.py) and the earlier phases' frozen
cells, units and results; calls their report functions in memory and writes none of their files; calls no model.

    python experiments/database/p24_report.py [--parts A,B,C,D]
        out/database/p24/report.txt and results.json (p24_rehearsal with P24_REHEARSAL=1)

Part E (the second reader) is p24_sample.py and p24_reader.py.
"""

from __future__ import annotations

import p24_run as R  # first: in a rehearsal it switches every earlier phase to simulated labels

import argparse  # noqa: E402
import contextlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

import p16_report as P16  # noqa: E402
import p17_methods as M17  # noqa: E402
import p17_report as P17  # noqa: E402
import p17_run as R17  # noqa: E402
import p18_mcerror as MC  # noqa: E402
import p19_data as D19  # noqa: E402
import p19_run as R19  # noqa: E402
import p20_data as D20  # noqa: E402
import p20_report as P20  # noqa: E402
import p20_run as R20  # noqa: E402
import p21_methods as M21  # noqa: E402
import p21_report as P21  # noqa: E402
import p21_run as R21  # noqa: E402
import p22_methods as M22  # noqa: E402
import p22_report as P22  # noqa: E402
import p22_run as R22  # noqa: E402
import p24_methods as M24  # noqa: E402

PRIOR = ("U", "C", "G")
DRAWS = MC.DRAWS  # 2,000 resamples (phase 18's)
A_DRAWS = 2000  # part A: replications for the Kish number of the labelled sample
CHUNK = 100  # resamples per chunk where outputs are many (phase 21's pools, MB's groups)
WEIGHT = {"pays off": "the weight does it", "gain in validity": "the weight does it (in validity)",
          "does not pay off": "the weight does not do it", "not reliable": "not reliable (QU misses the line)"}
DOES = ("pays off", "gain in validity")
P19_GROUPS = {"jev": "J", "kev-0.8b": "S1"}
lines: list[str] = []


def say(text: str = "") -> None:
    lines.append(text)


def quiet(fn, *args, **kwargs):
    """An earlier phase's report function, with its printing kept out of this report."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


@contextlib.contextmanager
def line(mean: float, p10: float):
    """The coverage line every frozen rule reads (p16_report and p21_report), set in memory for the block."""
    saved = (P16.LINE_MEAN, P16.LINE_P10, P21.LINE_MEAN, P21.LINE_P10)
    P16.LINE_MEAN, P16.LINE_P10, P21.LINE_MEAN, P21.LINE_P10 = mean, p10, mean, p10
    try:
        yield
    finally:
        P16.LINE_MEAN, P16.LINE_P10, P21.LINE_MEAN, P21.LINE_P10 = saved


def fmt(x, spec=".3f") -> str:
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else format(x, spec)


# ---------------------------------------------------------------- inputs, cached

_CACHE: dict = {}


def cached(key, build):
    if key not in _CACHE:
        _CACHE[key] = build()
    return _CACHE[key]


def p22_units() -> dict:
    return cached("p22_units", P22.load_units)


def load_folder(folder) -> dict:
    return {r["name"]: r for r in (json.loads(p.read_text()) for p in sorted(folder.rglob("*.json")))}


def p20_cells(parts=("B1", "B2")) -> dict:
    """Phase 20's cells of the given parts, in the order p20_report.load reads them (its rglob order within each part's folder)."""
    def build():
        out = {}
        for part in parts:
            folder = D20.RESULTS / "cells" / part
            out.update({r["name"]: r for r in (json.loads(p.read_text()) for p in folder.rglob("*.json"))})
        return out
    return cached(("p20", parts), build)


def p21_cells() -> dict:
    return cached("p21_cells", lambda: P21.load()[0])


def p21_pools() -> dict:
    return cached("p21_pools", lambda: P21.pools(p21_cells()))


def b_cells() -> dict:
    return cached("b_cells", lambda: load_folder(R.RESULTS / "cells") if (R.RESULTS / "cells").exists() else {})


def curves22(phase: int, group: str, cheap: str, query: str) -> tuple:
    """A frozen query of phases 17, 19 or 20 part A with phase 22's PPS cells: (cv, B*, N, loss of the yes answers without labels)."""
    def build():
        unit = R22.Unit("A", phase, group, cheap, query)
        ctx, truth, h, _, _, frozen_of, grid, free, _ = R22.context(unit)
        cv: dict = {}
        for d in R22.DESIGNS:
            for b in grid:
                path = frozen_of(d, b)
                if path.exists():
                    cv.setdefault(d, {})[b] = json.loads(path.read_text())
        units = p22_units()
        for b in grid:
            name = R22.Unit("A", phase, group, cheap, query, b).name
            if name in units:
                cv.setdefault("PPS", {})[b] = units[name]
        B = P22.primary_of(phase, query)
        return cv, B, cv["QU"][B]["N"], M22.label_free_loss(truth, free[0], h)
    return cached(("c22", phase, group, cheap, query), build)


def pairs17() -> list:
    return [(17, part, R22.P17_PARTS[part][0], q) for part in ("A", "S1", "S2") for q in ("A1", "A2")]


def pairs19() -> list:
    return [(19, P19_GROUPS[c], c, q) for c in D19.CHEAP for q in ("R1", "R2")]


def pairs20(queries=("A1",)) -> list:
    return [(20, "A", c, q) for c in R20.CHEAP_A for q in queries]


# ---------------------------------------------------------------- A: the effective number of rows

def measures_of(ctx, outputs: list, budget: int, uniforms) -> list[dict]:
    pi = M17.static_pi(ctx, "QU", budget)
    kish = np.zeros(ctx.K)
    for r in range(A_DRAWS):
        U1 = uniforms(r)[0]
        kish += M21.kish(ctx, U1 < pi, pi)
    kish /= A_DRAWS
    csc = ctx.A.tocsc()
    out = []
    for k in range(ctx.K):
        a = np.asarray(csc[:, k].todense()).ravel()
        m = M24.column_measures(a, pi)
        m.update(output=str(outputs[k]), kish_labelled=float(kish[k]))
        out.append(m)
    return out


def part_a(results: dict) -> None:
    say("== A: how concentrated the weights are (no label read) ==")
    say("   per output: rows with weight, Kish's n_eff, the largest row's share, the top 1%'s share; under QU at B*: rows labelled for certain "
        "and their share of the weight, and the mean Kish number of the labelled sample (2,000 draws)")
    out = {}
    jobs = []
    for table, part in (("merged", "A"), ("arxiv", "S2")):
        for query in ("A1", "A2"):
            jobs.append((f"p17/{table}", query, part, None))
    for k in ("k0",) + M24.KS:
        for query in ("R1", "R2"):
            jobs.append((f"p19/{k}", query, None, k))
        for query in ("A1", "A2"):
            jobs.append((f"p20A/{k}", query, None, k))
    for source, query, part, k in jobs:
        if source.startswith("p17"):
            cheap, table, _ = R22.P17_PARTS[part]
            q, ctx = R17.context(cheap, table, query)
            rows = measures_of(ctx, q.outputs, 1000, lambda r: M17.uniforms(q.stream, r, ctx.N))  # noqa: B023
        else:
            src = source.split("/")[0]
            cheap = "jev"
            ctx, q, _, uniforms, gone = R.context(src, k, cheap, query)
            rows = measures_of(ctx, q.outputs, 1000 if src == "p19" else 200, uniforms)
        out.setdefault(source, {})[query] = rows
        ne = [r["n_eff"] for r in rows]
        cs = [r["certain_share"] for r in rows]
        if len(rows) <= 5:
            detail = "; ".join(f"{r['output']}: {r['rows']} rows, n_eff {r['n_eff']:.1f}, largest {r['largest']:.3f}, top 1% "
                               f"({r['top1pct_rows']}) {r['top1pct']:.3f}, certain {r['certain_rows']} ({r['certain_share']:.3f}), "
                               f"Kish labelled {r['kish_labelled']:.1f}" for r in rows)
        else:
            detail = (f"{len(rows)} outputs: n_eff {min(ne):.1f}-{max(ne):.1f}, largest {min(r['largest'] for r in rows):.3f}-"
                      f"{max(r['largest'] for r in rows):.3f}, top 1% {min(r['top1pct'] for r in rows):.3f}-{max(r['top1pct'] for r in rows):.3f}, "
                      f"certain share {min(cs):.3f}-{max(cs):.3f}, Kish labelled {min(r['kish_labelled'] for r in rows):.1f}-"
                      f"{max(r['kish_labelled'] for r in rows):.1f}")
        say(f"{source:12s} {query}: {detail}")
    results["A"] = out


# ---------------------------------------------------------------- B: leave the most-voted reviews out

def readings_of(cv: dict, query: str, B: int, N: int) -> dict:
    """Phase 22's three readings of one query and model at B* (p22_report.part_a's rules)."""
    read_qu = P17.reading(cv, query, "QU", B, PRIOR, N)
    read_qc = P17.reading({d: v for d, v in cv.items() if d != "PPS"}, query, "QC", B, PRIOR, N)
    ok = read_qu["coverage_ok"]
    return {"weight": WEIGHT[read_qu["verdict"]], "verdict": read_qu["verdict"], "rho_vs_QU": read_qu["rho"], "coverage_ok": ok,
            "QU_vs_QC": read_qc["rho"]["QU"], "uncertainty": P22.classify_uncertainty(read_qc["rho"]["QU"], ok["QC"]),
            "PPS_vs_QU": read_qu["rho"]["PPS"], "model": P22.classify_model(read_qu["rho"]["PPS"], ok["PPS"], ok["QU"]),
            "coverage": {d: [cv[d][B]["by_truth"]["human"]["coverage_mean"], cv[d][B]["by_truth"]["human"]["coverage_p10"]] for d in cv}}


def b_curve(cells: dict, source: str, k: str, cheap: str, query: str) -> dict:
    cv: dict = {}
    for r in cells.values():
        c = r["cell"]
        if (c["source"], c["k"], c["cheap"], c["query"]) == (source, k, cheap, query):
            cv.setdefault(c["design"], {})[c["budget"]] = r
    return cv


def b_readings(cells: dict) -> dict:
    """Part B's readings at each k (the frozen cells with phase 22's PPS units for k0), at the line currently set."""
    out = {}
    for source, (models, queries, grid, B) in R.SOURCES.items():
        for cheap in models:
            for query in queries:
                for k in ("k0",) + M24.KS:
                    if k == "k0":
                        phase, group = (19, P19_GROUPS[cheap]) if source == "p19" else (20, "A")
                        cv, _, N, _ = curves22(phase, group, cheap, query)
                    else:
                        cv = b_curve(cells, source, k, cheap, query)
                        if set(cv) != set(R.DESIGNS) or any(B not in by for by in cv.values()):
                            continue
                        N = cv["QU"][B]["N"]
                    out.setdefault(source, {}).setdefault(cheap, {}).setdefault(query, {})[k] = readings_of(cv, query, B, N)
    return out


def rests(readings: dict) -> list:
    """C1 rests on the top k: at some k the weight no longer does it where it did at k0 (weighted queries)."""
    out = []
    for source, by_model in readings.items():
        for cheap, by_query in by_model.items():
            for query, by_k in by_query.items():
                if query in ("R3", "A3") or "k0" not in by_k or by_k["k0"]["verdict"] not in DOES:
                    continue
                for k in M24.KS:
                    if k in by_k and by_k[k]["verdict"] not in DOES:
                        out.append({"source": source, "cheap": cheap, "query": query, "k": k, "reading": by_k[k]["weight"]})
    return out


def part_b(results: dict) -> None:
    say("\n== B: the vote joins with the k most-voted reviews of each category left out (phase 22's readings at B*) ==")
    cells = b_cells()
    expected = len(R.cells())
    say(f"cells: {len(cells)} of {expected}")
    readings = b_readings(cells)
    for source, by_model in readings.items():
        for cheap, by_query in by_model.items():
            for query, by_k in by_query.items():
                tag = " (control)" if query in ("R3", "A3") else ""
                say(f"{source} {cheap:24s} {query}{tag}: " + " | ".join(
                    f"{k}: {r['weight']}; unc {r['uncertainty']} ({r['QU_vs_QC']:.2f}x); model {r['model']} ({r['PPS_vs_QU']:.2f}x); "
                    + " ".join(f"{d} {r['rho_vs_QU'][d]:.2f}{'' if r['coverage_ok'][d] else '*'}" for d in ("U", "C", "G")) for k, r in by_k.items()))
    rest = rests(readings)
    say("C1 rests on the top k (the weight no longer does it where it did with every review): "
        + ("; ".join(f"{x['source']} {x['cheap']} {x['query']} at {x['k']}: {x['reading']}" for x in rest) if rest else "nowhere"))
    removed = {}
    for k in M24.KS:
        removed[k] = {"p19": int(R.p19_data(k)[1].sum()), "p20A": int(R.p20_data(k)[1].sum())}
    say("rows removed: " + "; ".join(f"{k} phase 19 {v['p19']}, DecideBench {v['p20A']}" for k, v in removed.items()))
    results["B"] = {"cells": len(cells), "expected_cells": expected, "readings": readings, "rests": rest, "removed": removed}


# ---------------------------------------------------------------- C: a stricter line

def statements() -> dict:
    """S1-S7 of p24.txt at the line currently set."""
    res22: dict = {}
    quiet(P22.part_a, p22_units(), res22)
    keep = ("weight", "uncertainty", "model", "coverage_ok")
    s1 = {f"{r['group']}/{r['cheap']}/{r['query']}": {k: r[k] for k in keep} for r in res22["A"] if r["phase"] == 17 and not r["control"]}
    s2 = {f"p{r['phase']}/{r['group']}/{r['cheap']}/{r['query']}": {k: r[k] for k in keep} for r in res22["A"]
          if r["phase"] in (19, 20) and not r["control"]}
    res20: dict = {}
    cells20 = p20_cells()
    for part in ("B1", "B2"):
        quiet(P20.b_readings, cells20, res20, part)
    s3 = {}
    for part in ("B1", "B2"):
        valid = {d: 0 for d in (*R20.DESIGNS_B, "MB")}
        tally: dict = {}
        n = 0
        for tier, by_cheap in res20[part].items():
            for cheap, by_q in by_cheap.items():
                for query, r in by_q.items():
                    if query == "_summary":
                        continue
                    n += 1
                    for d in R20.DESIGNS_B:
                        valid[d] += bool(r["coverage_ok"].get(d))
                    valid["MB"] += bool(r["mb_valid"])
                    tally[r["verdict"]] = tally.get(r["verdict"], 0) + 1
        s3[part] = {"readings": n, "valid": valid, "verdicts": dict(sorted(tally.items()))}
    V = quiet(P21.b_verdicts, p21_pools())
    s4 = {f"{rule}/{design}": {"verdict": v["verdict"], "tiers": {t: [x["valid"], x["keeps"]] for t, x in v["tiers"].items()}}
          for (rule, design), v in V.items()}
    s5 = quiet(P21.part_a, p21_cells())["readings"]
    pg = json.loads((R22.RESULTS / "results.json").read_text())["B"]["pgdocket"]
    s6 = {}
    for name in ("own", "T", "E"):
        meets = [c for c in pg if c["coverage"][name] >= P16.LINE_MEAN]
        s6[name] = {"meets_of_45": len(meets), "meets_of_15_uniform": sum(c["design"] == "uniform" for c in meets),
                    "uniform_mean": float(np.mean([c["coverage"][name] for c in pg if c["design"] == "uniform"]))}
    s6["E_repairs"] = all(c["coverage"]["E"] >= P16.LINE_MEAN for c in pg)
    s7 = {}
    for source, by_model in b_readings(b_cells()).items():
        for cheap, by_query in by_model.items():
            for query, by_k in by_query.items():
                if query in ("R3", "A3"):
                    continue
                for k, r in by_k.items():
                    s7[f"{source}/{cheap}/{query}/{k}"] = {x: r[x] for x in keep}
    return {"S1": s1, "S2": s2, "S3": s3, "S4": s4, "S5": s5, "S6": s6, "S7": s7}


def diff(a, b, path="") -> list:
    """Where two nested readings differ: [(path, at the paper's line, at the strict line)]."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            out += diff(a.get(k), b.get(k), f"{path}/{k}" if path else str(k))
        return out
    if isinstance(a, float) and isinstance(b, float) and np.isclose(a, b, rtol=0, atol=1e-12):
        return []
    return [] if a == b else [(path, a, b)]


def part_c(results: dict) -> None:
    say("\n== C: the conclusions at the strict line (mean >= .94, 10th percentile >= .92) beside the paper's (.93, .90) ==")
    with line(*M24.PAPER_LINE):
        paper = statements()
    with line(*M24.STRICT_LINE):
        strict = statements()
    out = {}
    names = {"S1": "phase 22 A on citations", "S2": "phase 22 A on the vote joins", "S3": "phase 20 B1 and B2 at B*",
             "S4": "phase 21 B: every rule's verdict", "S5": "phase 21 A: keeps A1, repairs A2", "S6": "pgdocket", "S7": "part B at each k"}
    for s in paper:
        d = [x for x in diff(paper[s], strict[s]) if not x[0].endswith("uniform_mean")]
        out[s] = {"reading": "unchanged" if not d else "changes", "differences": [list(x) for x in d], "paper": paper[s], "strict": strict[s]}
        say(f"{s} ({names[s]}): {out[s]['reading']}" + (f", {len(d)} differences" if d else ""))
        for path, a, b in d[:40]:
            say(f"     {path}: {a} -> {b}")
        if len(d) > 40:
            say(f"     ... {len(d) - 40} more in results.json")
    for part in ("B1", "B2"):
        say(f"S3 {part} at the paper's line: {paper['S3'][part]['valid']}; at the strict line: {strict['S3'][part]['valid']} "
            f"(of {paper['S3'][part]['readings']})")
    say(f"S6 pgdocket, cells meeting the line under uniform labels (of 15): paper "
        + ", ".join(f"{n} {paper['S6'][n]['meets_of_15_uniform']}" for n in ("own", "T", "E"))
        + "; strict " + ", ".join(f"{n} {strict['S6'][n]['meets_of_15_uniform']}" for n in ("own", "T", "E")))
    results["C"] = out


# ---------------------------------------------------------------- D: Monte Carlo error of the headline numbers

def weight_draws(cv: dict, primary: str, B: int, N: int, prior: tuple) -> tuple:
    """Phase 18 part C's resampling of a reading, in p20_report.part_a's order of draws: the primary's loss, every design's multiple,
    every design's coverage line, the verdicts."""
    target = MC.loss_draws(cv[primary][B], "loss")
    rho = {d: MC.rho_draws(by, target, B, N, "loss") for d, by in cv.items()}
    ok = {d: MC.covered_draws(by[B]) for d, by in cv.items()}
    return rho, ok, MC.verdicts(rho, ok, primary, prior)


def phase20_shares() -> dict:
    """Phase 20 part A's shares of resamples with the same verdict, recomputed with weight_draws from phase 18's seed in phase 20's order.
    Equal to phase 20's results.json only in a fresh process (tests/test_p24.py)."""
    MC.rng = np.random.default_rng(MC.SEED)
    cells = p20_cells(("A",))
    out = {}
    for cheap in R20.CHEAP_A:
        for query in ("A1", "A2", "A3"):
            cv = P20.curves(cells, "A", "products_s", cheap, query)
            N = cv["QC"][R20.PRIMARY_A]["N"]
            read = P17.reading(cv, query, "QC", R20.PRIMARY_A, P20.PRIOR_A, N)
            _, _, v = weight_draws(cv, "QC", R20.PRIMARY_A, N, P20.PRIOR_A)
            out[f"{cheap}/{query}"] = float((v == read["verdict"]).mean())
    return out


def member(name: str, value: float, draws: np.ndarray, **extra) -> dict:
    return {"member": name, "value": float(value), **M24.summary(draws), **extra}


def range_row(members: list, draws: list) -> dict:
    """The value range over a row's members, with the resampled minimum and maximum."""
    stack = np.stack(draws)
    vals = [m["value"] for m in members]
    return {"min": float(min(vals)), "max": float(max(vals)), "resampled_min": M24.summary(stack.min(axis=0)),
            "resampled_max": M24.summary(stack.max(axis=0)), "largest_relative_se": float(max(m["se"] / abs(m["value"]) for m in members
                                                                                              if m["se"] is not None and m["value"]))}


def d1() -> dict:
    MC.rng = M24.rng_of(4, 1)
    members, draws, does, exact = [], [], [], {}
    for phase, group, cheap, query in pairs17():
        cv, B, N, _ = curves22(phase, group, cheap, query)
        cv = {d: v for d, v in cv.items() if d != "PPS"}
        read = P17.reading(cv, query, "QU", B, PRIOR, N)
        rho, ok, v = weight_draws(cv, "QU", B, N, PRIOR)
        for d in PRIOR:
            members.append(member(f"{group}/{query}/{d}", read["rho"][d], rho[d]))
            draws.append(rho[d])
        does.append(np.isin(v, DOES))
        exact[f"{group}/{query}"] = {"reported": read["verdict"], "same": float((v == read["verdict"]).mean()),
                                     "does": float(np.isin(v, DOES).mean())}
    return {"members": members, "range": range_row(members, draws), "verdict": float(np.logical_and.reduce(does).mean()), "pairs": exact}


def d2() -> dict:
    MC.rng = M24.rng_of(4, 2)
    members, draws = [], []
    for _, group, cheap, query in pairs20():
        cv, B, _, _ = curves22(20, group, cheap, query)
        for d in PRIOR:
            c = cv[d][B]["by_truth"]["human"]["coverage"][0]
            x = MC.coverage_draws(cv[d][B])[0]
            members.append(member(f"{cheap}/{d}", c, x))
            draws.append(x)
    miss = np.logical_and.reduce([x < 0.93 for x in draws])
    return {"members": members, "range": range_row(members, draws), "verdict": float(miss.mean())}


def d3() -> dict:
    MC.rng = M24.rng_of(4, 3)
    members, draws, same = [], [], []
    for phase, group, cheap, query in pairs17() + pairs19() + pairs20():
        cv, B, N, _ = curves22(phase, group, cheap, query)
        read = P17.reading(cv, query, "QU", B, PRIOR, N)
        reported = P22.classify_model(read["rho"]["PPS"], read["coverage_ok"]["PPS"], read["coverage_ok"]["QU"])
        target = MC.loss_draws(cv["QU"][B], "loss")
        rho = MC.rho_draws(cv["PPS"], target, B, N, "loss")
        okp, okq = MC.covered_draws(cv["PPS"][B]), MC.covered_draws(cv["QU"][B])
        cls = np.array([P22.classify_model(rho[i], okp[i], okq[i]) for i in range(DRAWS)], dtype=object)
        members.append(member(f"p{phase}/{group}/{cheap}/{query}", read["rho"]["PPS"], rho, reported=reported,
                              same=float((cls == reported).mean())))
        draws.append(rho)
        same.append(cls == reported)
    return {"members": members, "range": range_row(members, draws), "verdict": float(np.logical_and.reduce(same).mean())}


def d4() -> dict:
    MC.rng = M24.rng_of(4, 4)
    members, draws, same = [], [], []
    for phase, group, cheap, query in pairs19() + pairs20() + pairs17():
        cv, B, N, _ = curves22(phase, group, cheap, query)
        cv = {d: v for d, v in cv.items() if d != "PPS"}
        read = P17.reading(cv, query, "QC", B, PRIOR, N)
        reported = P22.classify_uncertainty(read["rho"]["QU"], read["coverage_ok"]["QC"])
        target = MC.loss_draws(cv["QC"][B], "loss")
        rho = MC.rho_draws(cv["QU"], target, B, N, "loss")
        okc = MC.covered_draws(cv["QC"][B])
        cls = np.array([P22.classify_uncertainty(rho[i], okc[i]) for i in range(DRAWS)], dtype=object)
        members.append(member(f"p{phase}/{group}/{cheap}/{query}", read["rho"]["QU"], rho, reported=reported,
                              same=float((cls == reported).mean())))
        draws.append(rho)
        same.append(cls == reported)
    return {"members": members, "range": range_row(members, draws), "verdict": float(np.logical_and.reduce(same).mean())}


def d5() -> dict:
    MC.rng = M24.rng_of(4, 5)
    members, holds = [], []
    by_class: dict = {}
    pairs = [x for x in pairs17() if x[1] != "S1"] + pairs19() + pairs20()
    for phase, group, cheap, query in pairs:
        cv, B, N, target = curves22(phase, group, cheap, query)
        be, point = {}, {}
        for d in ("QU", "QC", "U", "C", "G", "PPS"):
            grid = sorted(cv[d])
            losses = np.stack([MC.loss_draws(cv[d][b], "loss") for b in grid], axis=1)
            be[d] = np.array([M17.labels_needed(grid, losses[i], target, N) for i in range(DRAWS)])
            point[d] = M17.labels_needed(grid, [cv[d][b]["by_truth"]["human"]["loss_mean"] for b in grid], target, N)
            members.append(member(f"p{phase}/{group}/{cheap}/{query}/{d}", point[d], be[d]))
            cls = "weighted" if d in ("QU", "QC") else ("ignores the weight" if d in PRIOR else "PPS")
            by_class.setdefault((phase, cls), []).append((members[-1], be[d]))
        holds.append(np.maximum(be["QU"], be["QC"]) < np.minimum.reduce([be["U"], be["C"], be["G"]]))
    classes = {f"p{phase}/{cls}": range_row([m for m, _ in v], [x for _, x in v]) for (phase, cls), v in by_class.items()}
    return {"members": members, "classes": classes, "verdict": float(np.logical_and.reduce(holds).mean())}


def b1_readings() -> list:
    cells = p20_cells()
    out = []
    for tier in R20.tier_names():
        for cheap in D20.DMS:
            for query in R20.b1_instances(tier):
                out.append((tier, cheap, P20.curves(cells, "B1", tier, cheap, query)))
    return out


def d6() -> dict:
    MC.rng = M24.rng_of(4, 6)
    names = (*R20.DESIGNS_B, "MB")
    point = {d: 0 for d in names}
    count = {d: np.zeros(DRAWS, np.int64) for d in names}
    readings = b1_readings()
    for _, _, cv in readings:
        for d in names:
            r = cv["S"][R20.B1_STAR]["mb"] if d == "MB" else cv[d][R20.B1_STAR]
            point[d] += P16.covered(r)
            count[d] += MC.covered_draws(r)
    members = [member(d, point[d], count[d]) for d in names]
    design = np.minimum.reduce([count[d] for d in ("U", "C", "G", "S")])
    holds = (count["MB"] < np.minimum(design, count["QC"])) & (count["QC"] < design)
    return {"readings": len(readings), "members": members, "verdict": float(holds.mean())}


def pooled_draws(cov: np.ndarray, reps: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """DRAWS resamples of the mean coverage over outputs, each a Binomial(reps, c) / reps, in chunks."""
    out = []
    for start in range(0, DRAWS, CHUNK):
        S = min(CHUNK, DRAWS - start)
        out.append((rng.binomial(reps[None, :], np.clip(cov, 0, 1)[None, :], size=(S, len(cov))) / reps).mean(axis=1))
    return np.concatenate(out)


def d7() -> dict:
    rng = M24.rng_of(4, 7)
    pools = {"0": ([], []), ">10": ([], [])}
    for _, _, cv in b1_readings():
        ref = cv["QC"][R20.B1_STAR]
        counts = np.rint(np.array(ref["by_truth"]["human"]["truth"]) * np.array(ref["sizes"])).astype(int)
        mb = cv["S"][R20.B1_STAR]["mb"]
        cov = np.asarray(mb["by_truth"]["human"]["coverage"], float)
        for name, m in (("0", counts == 0), (">10", counts >= 11)):
            pools[name][0].append(cov[m])
            pools[name][1].append(np.full(m.sum(), mb["reps"]))
    members, draws = [], {}
    for name, (covs, reps) in pools.items():
        cov, rep = np.concatenate(covs), np.concatenate(reps).astype(np.int64)
        draws[name] = pooled_draws(cov, rep, rng)
        members.append(member(f"MB, {name} positives ({len(cov)} groups)", cov.mean(), draws[name]))
    holds = (draws["0"] >= 0.93) & (draws[">10"] < 0.93)
    return {"members": members, "verdict": float(holds.mean())}


def d8() -> dict:
    rng = M24.rng_of(4, 8)
    P = p21_pools()
    e_mean, e_p10, valid, t_p10 = [], [], {}, {}
    point_mean, point_p10, point_t = [], [], {}
    for tier in R20.tier_names():
        grid = P21.grid_of(tier)
        tier_valid = np.ones(DRAWS, bool)
        assessable = False
        for b in grid:
            pool = P.get((tier, "U", b))
            if pool is None:
                continue
            reps = pool.reps.astype(np.int64)
            rare = pool.rare
            for rule in ("E", "T"):
                if rule == "T" and not (tier.startswith("vehicles") and b == max(grid)):
                    continue
                cov = pool.cov[rule]
                means, p10s, other = [], [], []
                for start in range(0, DRAWS, CHUNK):
                    S = min(CHUNK, DRAWS - start)
                    sim = rng.binomial(reps[None, :], np.clip(cov, 0, 1)[None, :], size=(S, len(reps))) / reps
                    if rare.sum() >= P21.MIN_OUTPUTS:
                        means.append(sim[:, rare].mean(axis=1))
                        p10s.append(np.quantile(sim[:, rare], 0.10, axis=1))
                    other.append(P21._line_rows(sim[:, ~rare]) if (~rare).any() else np.ones(S, bool))
                other = np.concatenate(other)
                if rule == "T":
                    t_p10[f"{tier}/{b}"] = np.concatenate(p10s)
                    point_t[f"{tier}/{b}"] = float(np.quantile(cov[rare], 0.10))
                    continue
                tier_valid &= other
                if rare.sum() >= P21.MIN_OUTPUTS:
                    assessable = True
                    m, q = np.concatenate(means), np.concatenate(p10s)
                    e_mean.append(m)
                    e_p10.append(q)
                    point_mean.append(float(cov[rare].mean()))
                    point_p10.append(float(np.quantile(cov[rare], 0.10)))
                    tier_valid &= (m >= P21.LINE_MEAN) & (q >= P21.LINE_P10)
        if assessable:
            valid[tier] = tier_valid
    mins_mean, mins_p10 = np.min(np.stack(e_mean), axis=0), np.min(np.stack(e_p10), axis=0)
    members = [member("E's smallest rare-label mean (U)", min(point_mean), mins_mean),
               member("E's smallest rare-label 10th percentile (U)", min(point_p10), mins_p10)]
    members += [member(f"T's rare-label 10th percentile, {k} (U)", point_t[k], v) for k, v in t_p10.items()]
    holds = np.logical_and.reduce(list(valid.values())) & np.logical_and.reduce([v < 0.90 for v in t_p10.values()])
    return {"members": members, "tiers": sorted(valid), "verdict": float(holds.mean())}


def ratio_draws(pool, rule: str, rng: np.random.Generator) -> np.ndarray:
    """DRAWS resamples of phase 21's width ratio of a rule to T on a pool (as its monte_carlo: coverage binomial, half-width normal)."""
    reps = pool.reps.astype(np.int64)
    out = []
    for start in range(0, DRAWS, CHUNK):
        S = min(CHUNK, DRAWS - start)
        covT = rng.binomial(reps[None, :], np.clip(pool.cov["T"], 0, 1)[None, :], size=(S, len(reps))) / reps
        hwT = pool.hw["T"] + rng.standard_normal((S, len(reps))) * pool.sd["T"] / np.sqrt(reps)
        cov = rng.binomial(reps[None, :], np.clip(pool.cov[rule], 0, 1)[None, :], size=(S, len(reps))) / reps
        hw = pool.hw[rule] + rng.standard_normal((S, len(reps))) * pool.sd[rule] / np.sqrt(reps)
        out.append(P21._readings_rows(pool, cov, covT, hwT, hw)["ratio"])
    return np.concatenate(out)


def d9() -> dict:
    rng = M24.rng_of(4, 9)
    P = p21_pools()
    out = {"members": []}
    for design in ("U", "QC"):
        points, draws = {}, {}
        for tier in R20.tier_names():
            for b in P21.grid_of(tier):
                pool = P.get((tier, design, b))
                if pool is None or "E" not in pool.cov:
                    continue
                ratio, _ = P21.width_ratio(pool, "E")
                if ratio is None:
                    continue
                points[f"{tier}/{b}"] = ratio
                draws[f"{tier}/{b}"] = ratio_draws(pool, "E", rng)
        top = max(points, key=points.get)
        out["members"].append(member(f"E/T under {design}, largest ({top})", points[top], draws[top]))
        if design == "U":
            rest = [k for k in points if k != top]
            out["members"].append(member("E/T under U, largest of the rest", max(points[k] for k in rest),
                                         np.nanmax(np.stack([draws[k] for k in rest]), axis=0)))
        else:
            out["members"].append(member("E/T under QC, largest over settings (resampled)", points[top],
                                         np.nanmax(np.stack(list(draws.values())), axis=0)))
    cells = p21_cells()
    repairs = []
    for cheap in ("pplx-decider-flash-v1.2", "elephant-1", "jev", "kev-0.8b"):
        r = cells[R20.Cell("A", "products_s", cheap, "A2", "QC", 200).name]
        reps = int(r["reps"])
        covT, hwT, sdT = (np.asarray(r["rules"]["T"][k], float) for k in ("cover", "halfwidth", "halfwidth_sd"))
        covF, hwF, sdF = (np.asarray(r["rules"]["F"][k], float) for k in ("cover", "halfwidth", "halfwidth_sd"))
        covT, covF = covT / reps, covF / reps
        mask = (covT >= P21.LINE_MEAN) & (hwT > 0)
        point = float(np.median(hwF[mask] / hwT[mask]))
        ct = rng.binomial(reps, np.clip(covT, 0, 1)[None, :], size=(DRAWS, len(covT))) / reps
        ht = hwT + rng.standard_normal((DRAWS, len(covT))) * sdT / np.sqrt(reps)
        cf = rng.binomial(reps, np.clip(covF, 0, 1)[None, :], size=(DRAWS, len(covF))) / reps
        hf = hwF + rng.standard_normal((DRAWS, len(covF))) * sdF / np.sqrt(reps)
        m = (ct >= P21.LINE_MEAN) & (ht > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.nanmedian(np.where(m, hf / np.where(ht > 0, ht, 1.0), np.nan), axis=1)
        out["members"].append(member(f"F/T on A2, QC, 200 labels, {cheap}", point, ratio))
        repairs.append(P21._line_rows(cf) & ~P21._line_rows(ct))
    out["F_repairs_A2"] = float(np.logical_and.reduce(repairs).mean())
    V = quiet(P21.b_verdicts, P)
    saved = (P21.MC_DRAWS, P21.MC_SEED)
    try:
        own = quiet(P21.monte_carlo, P, V)
        reported = json.loads((R21.RESULTS / "results.json").read_text())["monte_carlo"]
        out["check_phase21"] = {"reproduced": all(abs(own[k] - reported[k]) < 1e-12 for k in reported), "shares": own}
        P21.MC_DRAWS, P21.MC_SEED = DRAWS, np.random.SeedSequence([M24.SEED, M24.PHASE, 4, 9, 1])
        out["verdicts"] = quiet(P21.monte_carlo, P, V)
    finally:
        P21.MC_DRAWS, P21.MC_SEED = saved
    out["verdict"] = out["verdicts"].get("E/U")
    return out


def d10() -> dict:
    rng = M24.rng_of(4, 10)
    units = p22_units()
    cells = [u for u in units.values() if u["unit"]["part"] == "P" and u["unit"]["group"] == "uniform"]
    draws, members = {}, []
    for name in ("own", "T", "E"):
        cov = np.array([c["coverage"][name] for c in cells])
        reps = np.array([c["reps"] for c in cells], np.int64)
        draws[name] = pooled_draws(cov, reps, rng)
        members.append(member(f"pgdocket uniform, {name} ({len(cells)} cells)", cov.mean(), draws[name]))
    holds = (draws["own"] < draws["T"]) & (draws["T"] < draws["E"])
    return {"members": members, "verdict": float(holds.mean()), "E_at_least_93": float((draws["E"] >= 0.93).mean())}


ROWS = {"D1": ("C1 citations: U, C, G against QU (labels needed, x)", d1), "D2": ("C1 DecideBench A1: coverage of U, C, G", d2),
        "D3": ("C2 PPS against QU (x)", d3), "D4": ("C2 QU against QC (x)", d4), "D5": ("C2 break-even labels", d5),
        "D6": ("C3 phase 20 B1: readings meeting the line (of 108)", d6), "D7": ("C3 MB's coverage by the group's positives", d7),
        "D8": ("C3 phase 21 rare labels under U", d8), "D9": ("C3 widths against T", d9), "D10": ("C3 pgdocket under uniform labels", d10)}


def part_d(results: dict) -> None:
    say("\n== D: Monte Carlo error of the headline numbers (2,000 resamples; value, standard error, 95% range; verdict share) ==")
    out = {}
    for key, (title, fn) in ROWS.items():
        started = time.perf_counter()
        with line(*M24.PAPER_LINE):
            row = fn()
        row["seconds"] = round(time.perf_counter() - started, 1)
        out[key] = row
        say(f"{key} {title}: verdict holds in {fmt(row.get('verdict'), '.1%')} of resamples")
        if "range" in row:
            g = row["range"]
            say(f"     range {g['min']:.3f}-{g['max']:.3f}; resampled minimum [{fmt(g['resampled_min']['lo'])}, {fmt(g['resampled_min']['hi'])}], "
                f"maximum [{fmt(g['resampled_max']['lo'])}, {fmt(g['resampled_max']['hi'])}]; largest relative standard error "
                f"{g['largest_relative_se']:.1%}")
        if "classes" in row:
            for c, g in row["classes"].items():
                say(f"     {c}: {g['min']:.1f}-{g['max']:.1f} labels; resampled minimum [{fmt(g['resampled_min']['lo'], '.1f')}, "
                    f"{fmt(g['resampled_min']['hi'], '.1f')}], maximum [{fmt(g['resampled_max']['lo'], '.1f')}, {fmt(g['resampled_max']['hi'], '.1f')}]")
        for m in row["members"]:
            extra = f"; {m['reported']} recurs in {m['same']:.1%}" if "reported" in m else ""
            say(f"     {m['member']:52s} {m['value']:9.3f}  se {fmt(m['se'], '.4f')}  [{fmt(m['lo'])}, {fmt(m['hi'])}]{extra}")
        if key == "D1":
            say("     per pair: " + "; ".join(f"{k} {v['reported']} (same {v['same']:.1%}, the weight does it {v['does']:.1%})"
                                         for k, v in row["pairs"].items()))
        if key == "D9":
            say(f"     F repairs A2 with the four models in {row['F_repairs_A2']:.1%}; phase 21's monte_carlo reproduced with its seed: "
                f"{row['check_phase21']['reproduced']}; verdict shares at 2,000 draws: "
                + ", ".join(f"{k} {v:.3f}" for k, v in row["verdicts"].items()))
        if key == "D10":
            say(f"     E's pooled mean at least .93 in {row['E_at_least_93']:.1%}")
    results["D"] = out


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="A,B,C,D")
    args = ap.parse_args()
    parts = args.parts.split(",")
    results: dict = {"rehearsal": R.REHEARSAL, "parts": parts}
    say(f"Phase 24 {'REHEARSAL (simulated labels)' if R.REHEARSAL else 'analysis'}: parts {', '.join(parts)}")
    for name, fn in (("A", part_a), ("B", part_b), ("C", part_c), ("D", part_d)):
        if name in parts:
            started = time.perf_counter()
            fn(results)
            results.setdefault("seconds", {})[name] = round(time.perf_counter() - started, 1)
            print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} part {name} done in {results['seconds'][name]}s", flush=True)
    R.RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = "" if parts == ["A", "B", "C", "D"] else "." + "".join(parts)
    (R.RESULTS / f"report{suffix}.txt").write_text("\n".join(lines) + "\n")
    (R.RESULTS / f"results{suffix}.json").write_text(json.dumps(results, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
