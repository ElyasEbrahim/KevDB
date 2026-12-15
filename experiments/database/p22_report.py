"""Phase 22 analysis: the readings of experiments/database/protocol/p22.txt. Reads the units written by p22_run.py, the earlier phases'
frozen cells and results, and the export check; calls no model.

    python experiments/database/p22_report.py      out/database/p22/report.txt and results.json (p22_rehearsal with P22_REHEARSAL=1)
"""

from __future__ import annotations

import json
import sys

import numpy as np

import p22_run as R  # first: in a rehearsal it switches every earlier phase to simulated labels
import p17_methods as M17
import p17_report as P17
import p22_methods as M22

PAYS, ADDS, NONE_ABOVE = 1.5, 1.1, 0.9
PRIOR = ("U", "C", "G")
CONTROLS = {16: ("Q3a",), 17: ("A3",), 19: ("R3",), 20: ("A3",)}
lines: list[str] = []


def say(text: str = "") -> None:
    lines.append(text)


def load_units() -> dict:
    return {r["name"]: r for r in (json.loads(p.read_text()) for p in (R.RESULTS / "units").rglob("*.json"))}


# ---------------------------------------------------------------- A

def groups_a() -> list[tuple]:
    out = [(16, "D1", "jev", q) for q in R.P16_A]
    out += [(17, part, cheap, q) for part, (cheap, _, queries) in R.P17_PARTS.items() for q in queries]
    out += [(19, part, cheap, q) for part, (cheap, queries) in R.P19_PARTS.items() for q in queries]
    out += [(20, "A", cheap, q) for cheap in R.R20.CHEAP_A for q in ("A1", "A2", "A3")]
    return out


def primary_of(phase: int, query: str) -> int:
    return {16: lambda: R.R16.budgets_of(query, "D1")[1], 17: lambda: R.D17.PRIMARY, 19: lambda: R.D19.PRIMARY,
            20: lambda: R.R20.PRIMARY_A}[phase]()


def frozen_rho(phase: int, group: str, cheap: str, query: str):
    """The multiples each phase reported with QC as the reference (phases 17, 19 and 20 part A), for the check."""
    if phase == 16:
        return None
    base = {17: R.D17.RESULTS, 19: R.D19.RESULTS, 20: R.D20.RESULTS}[phase]
    res = json.loads((base / "results.json").read_text())
    try:
        return {17: lambda: res["A"][group][query]["rho"], 19: lambda: res["readings"][group][query]["rho"],
                20: lambda: res["A"][cheap][query]["rho"]}[phase]()
    except KeyError:
        return None


def classify_uncertainty(rho_qu: float, qc_ok: bool) -> str:
    if not qc_ok:
        return "not reliable"
    return "adds" if rho_qu >= ADDS else ("no gain" if rho_qu >= NONE_ABOVE else "costs")


def classify_model(rho_pps: float, pps_ok: bool, qu_ok: bool) -> str:
    if not qu_ok:
        return "not reliable"
    if not pps_ok or rho_pps >= PAYS:
        return "adds"
    return "a little" if rho_pps > ADDS else "nothing"


def part_a(units: dict, results: dict) -> None:
    say("== A: the weighted draw (QU) as the baseline ==")
    say("   per query: the weight does it (U, C, G against QU) | uncertainty adds (QU against QC, frozen) | the model adds to the estimate "
        "(PPS against QU) | labels each design needs for QU's loss at B*, coverage line (* = missed) | break-even budgets")
    checks = []
    for phase, group, cheap, query in groups_a():
        unit = R.Unit("A", phase, group, cheap, query)
        ctx, truth, h, _, _, frozen_of, grid, free, _ = R.context(unit)
        B = primary_of(phase, query)
        cv: dict = {}
        for d in R.DESIGNS:
            for b in grid:
                path = frozen_of(d, b)
                if path.exists():
                    cv.setdefault(d, {})[b] = json.loads(path.read_text())
        for b in grid:
            name = R.Unit("A", phase, group, cheap, query, b).name
            if name in units:
                cv.setdefault("PPS", {})[b] = units[name]
        if set(cv) != set(R.DESIGNS) | {"PPS"} or any(B not in cv[d] for d in cv):
            say(f"p{phase} {group} {cheap} {query}: cells missing")
            continue
        N = cv["QU"][B]["N"]
        read_qu = P17.reading(cv, query, "QU", B, PRIOR, N)
        read_qc = P17.reading({d: v for d, v in cv.items() if d != "PPS"}, query, "QC", B, PRIOR, N)
        ref = frozen_rho(phase, group, cheap, query)
        if ref is not None:
            same = all(abs(read_qc["rho"][d] - ref[d]) <= 1e-12 for d in ref)
            checks.append(same)
        weight = {"pays off": "the weight does it", "gain in validity": "the weight does it (in validity)",
                  "does not pay off": "the weight does not do it", "not reliable": "not reliable (QU misses the line)"}[read_qu["verdict"]]
        ok = read_qu["coverage_ok"]
        unc = classify_uncertainty(read_qc["rho"]["QU"], ok["QC"])
        mod = classify_model(read_qu["rho"]["PPS"], ok["PPS"], ok["QU"])
        loss_yes, loss_prob = M22.label_free_loss(truth, free[0], h), M22.label_free_loss(truth, free[1], h)
        even = {}
        for d, by_b in cv.items():
            g = sorted(by_b)
            losses = [by_b[b]["by_truth"]["human"]["loss_mean"] for b in g]
            even[d] = {"yes": M17.labels_needed(g, losses, loss_yes, N), "prob": M17.labels_needed(g, losses, loss_prob, N)}
        control = query in CONTROLS[phase]
        rec = {"phase": phase, "group": group, "cheap": cheap, "query": query, "budget": B, "N": N, "control": control,
               "rho_vs_QU": read_qu["rho"], "coverage_ok": ok, "weight": weight, "QU_vs_QC": read_qc["rho"]["QU"], "uncertainty": unc,
               "PPS_vs_QU": read_qu["rho"]["PPS"], "model": mod, "label_free_loss": {"yes": loss_yes, "prob": loss_prob},
               "break_even": even, "frozen_check": None if ref is None else bool(checks[-1])}
        results.setdefault("A", []).append(rec)
        tag = " (control)" if control else ""
        say(f"p{phase} {group:3s} {cheap:24s} {query:7s}{tag}: {weight}; uncertainty {unc} ({read_qc['rho']['QU']:.2f}x); model {mod} "
            f"(PPS {read_qu['rho']['PPS']:.2f}x{'' if ok['PPS'] else '*'})")
        say("      vs QU at B=" + str(B) + ": " + " ".join(f"{d} {read_qu['rho'][d]:.2f}{'' if ok[d] else '*'}" for d in (*R.DESIGNS, "PPS")))
        say(f"      without labels: loss {loss_yes:.3f} (yes answers), {loss_prob:.3f} (probabilities); break-even labels: "
            + " ".join(f"{d} {even[d]['yes']:.0f}" for d in (*R.DESIGNS, "PPS")))
    results["A_frozen_check"] = {"compared": len(checks), "identical": int(sum(checks))}
    say(f"check: with QC as the reference the multiples equal the frozen ones in {sum(checks)} of {len(checks)} queries")


# ---------------------------------------------------------------- B

def flatten_b(units: dict) -> dict:
    cols = {k: [] for k in ("phase", "group", "cheap", "query", "tier", "design", "budget", "M_err", "lambda_err", "lambda_half", "mu",
                            "cover_T", "cover_E")}
    for r in units.values():
        u = r["unit"]
        if u["part"] != "B":
            continue
        for rec in r["records"]:
            K = len(rec["cover_T"])
            for key, val in (("phase", u["phase"]), ("group", u["group"]), ("cheap", u["cheap"]), ("query", u["query"]), ("tier", u["tier"]),
                             ("design", rec["design"]), ("budget", rec["budget"])):
                cols[key] += [val] * K
            for key in ("M_err", "lambda_err", "lambda_half", "mu", "cover_T"):
                cols[key] += rec[key]
            cols["cover_E"] += rec.get("cover_E", [np.nan] * K)
    out = {k: np.asarray(v) for k, v in cols.items()}
    for k in ("M_err", "lambda_err", "lambda_half", "mu", "cover_T", "cover_E"):
        out[k] = out[k].astype(float)
    return out


def gaps(lam: np.ndarray, cover: np.ndarray, design: np.ndarray, mask: np.ndarray) -> list[dict]:
    """Per bin: U's mean coverage minus C's and QC's, where each has at least MIN_OUTPUTS outputs."""
    b = M22.bin_index(lam)
    out = []
    for i, name in enumerate(M22.BIN_NAMES):
        row = {"bin": name}
        u = cover[mask & (b == i) & (design == "U")]
        for d in ("C", "QC"):
            x = cover[mask & (b == i) & (design == d)]
            row[d] = float(u.mean() - x.mean()) if u.size >= M22.MIN_OUTPUTS and x.size >= M22.MIN_OUTPUTS else None
        out.append(row)
    return out


def part_b(units: dict, results: dict) -> None:
    say("\n== B: where phase 16's interval breaks ==")
    f = flatten_b(units)
    ok_mu = f["mu"] >= M22.MIN_MU
    mask = (f["M_err"] >= 1) & ok_mu
    none = (f["M_err"] == 0) & ok_mu
    res = {"outputs": int(mask.sum()), "without_wrong_rows": {"n": int(none.sum()),
                                                                "mean": float(f["cover_T"][none].mean()) if none.any() else None}}
    say(f"assessable outputs (at least one wrong row, mu >= 2): {mask.sum()}; without a wrong row: {none.sum()} (T covers "
        f"{res['without_wrong_rows']['mean'] if res['without_wrong_rows']['mean'] is None else round(res['without_wrong_rows']['mean'], 3)})")
    for axis in ("lambda_err", "lambda_half"):
        pooled = M22.bin_table(f[axis][mask], f["cover_T"][mask])
        res[f"pooled_{axis}"] = pooled
        say(f"\nT's coverage by {axis}, pooled over designs (n, mean, 10th percentile; - = fewer than {M22.MIN_OUTPUTS} outputs, not read):")
        say("   " + " | ".join(f"{r['bin']}: {r['n']} {r['mean']:.3f}/{r['p10']:.3f}{'' if r['read'] else ' -'}" if r["n"] else f"{r['bin']}: 0"
                               for r in pooled))
        res[f"by_design_{axis}"] = {}
        for d in ("U", "C", "G", "QU", "QC", "S"):
            sel = mask & (f["design"] == d)
            table = M22.bin_table(f[axis][sel], f["cover_T"][sel])
            res[f"by_design_{axis}"][d] = table
            say(f"   {d:3s}" + " | ".join(f"{r['bin']}: {r['n']} {r['mean']:.3f}" if r["n"] else f"{r['bin']}: 0" for r in table))
    # one mechanism
    pooled = res["pooled_lambda_err"]
    low = [r for r in pooled[:3] if r["read"]]
    high = [r for r in pooled[5:] if r["read"]]
    if not low or not high:
        one = "not assessable"
    else:
        one = "holds" if all(r["mean"] < M22.LINE for r in low) and all(r["mean"] >= M22.LINE for r in high) else "does not hold"
    res["one_mechanism"] = one
    say(f"\none mechanism (T below .93 in every lambda_err bin below 2, at least .93 from 10): {one}")
    # the design beyond lambda_err, and lambda_half
    g_err = gaps(f["lambda_err"], f["cover_T"], f["design"], mask)
    g_half = gaps(f["lambda_half"], f["cover_T"], f["design"], mask)
    big = sum(1 for r in g_err if any(r[d] is not None and r[d] >= 0.03 for d in ("C", "QC")))
    matters = big >= 2
    readable_half = [r for r in g_half if any(r[d] is not None for d in ("C", "QC"))]
    accounts = matters and bool(readable_half) and all(r[d] is None or r[d] < 0.03 for r in readable_half for d in ("C", "QC"))
    res.update({"gaps_lambda_err": g_err, "gaps_lambda_half": g_half, "design_matters": matters,
                "lambda_half_accounts": accounts if matters else None})
    say("U minus C and QC by lambda_err bin: " + " | ".join(f"{r['bin']}: " + ", ".join(f"{d} {r[d]:+.3f}" for d in ("C", "QC") if r[d] is not None)
                                                           for r in g_err if r["C"] is not None or r["QC"] is not None))
    say("U minus C and QC by lambda_half bin: " + " | ".join(f"{r['bin']}: " + ", ".join(f"{d} {r[d]:+.3f}" for d in ("C", "QC") if r[d] is not None)
                                                            for r in g_half if r["C"] is not None or r["QC"] is not None))
    say(f"the design matters beyond lambda_err: {'yes' if matters else 'no'} ({big} bins with a gap of .03 or more)"
        + (f"; lambda_half accounts for it: {'yes' if accounts else 'no'}" if matters else ""))
    # E on phase 21's outputs
    sel = mask & ~np.isnan(f["cover_E"])
    res["E_by_lambda_err"] = M22.bin_table(f["lambda_err"][sel], f["cover_E"][sel])
    res["T_same_outputs_by_lambda_err"] = M22.bin_table(f["lambda_err"][sel], f["cover_T"][sel])
    say("phase 20-21 outputs, T and E by lambda_err: " + " | ".join(
        f"{t['bin']}: {t['n']} T {t['mean']:.3f} E {e['mean']:.3f}" for t, e in zip(res["T_same_outputs_by_lambda_err"], res["E_by_lambda_err"]) if t["n"]))
    # expectation 7: phases 16-19 at their primary budgets
    res["primary_share_10"] = {}
    for phase in (16, 17, 19):
        for d in R.DESIGNS:
            sel = mask & (f["phase"] == phase) & (f["design"] == d)
            if phase == 16:
                prim = np.array([f["budget"][i] == R.R16.budgets_of(f["query"][i], f["group"][i])[1] for i in np.flatnonzero(sel)], bool)
                idx = np.flatnonzero(sel)[prim]
            else:
                idx = np.flatnonzero(sel & (f["budget"] == (R.D17.PRIMARY if phase == 17 else R.D19.PRIMARY)))
            if idx.size:
                low = idx[f["lambda_err"][idx] < 10]
                res["primary_share_10"][f"p{phase}/{d}"] = {"outputs": int(idx.size), "below_10": int(low.size),
                                                             "below_10_queries": sorted({str(f["query"][i]) for i in low})}
    say("phases 16-19 at B*: outputs with lambda_err below 10 (of assessable): " + "; ".join(
        f"{k} {v['below_10']}/{v['outputs']}" + (f" ({', '.join(v['below_10_queries'])})" if v["below_10"] else "")
        for k, v in res["primary_share_10"].items()))
    # pgdocket
    pg = []
    for r in units.values():
        if r["unit"]["part"] != "P":
            continue
        u = r["unit"]
        b = int(M22.bin_index([r["lambda_err"]])[0])
        ref = pooled[b]["mean"] if pooled[b]["read"] else None
        same = {k: None if ref is None else bool((r["coverage"][k] < M22.LINE) == (ref < M22.LINE)) for k in ("own", "T")}
        pg.append({"answer": u["query"], "design": u["group"], "budget": u["budget"], "lambda_err": r["lambda_err"],
                   "lambda_half": r["lambda_half"], "mu": r["mu"], "coverage": r["coverage"], "halfwidth": r["halfwidth"],
                   "bin": M22.BIN_NAMES[b], "kevdb_bin_mean": ref, "same_side": same, "switched": r["switched"]})
    pg.sort(key=lambda x: (M22.PG_ANSWERS.index(x["answer"]), M22.PG_DESIGNS.index(x["design"]), x["budget"]))
    res["pgdocket"] = pg
    if pg:
        share = {k: [x["same_side"][k] for x in pg if x["same_side"][k] is not None] for k in ("own", "T")}
        res["pgdocket_same_side"] = {k: [int(sum(v)), len(v)] for k, v in share.items()}
        res["pgdocket_E_repairs"] = all(x["coverage"]["E"] >= M22.LINE for x in pg)
        say(f"\npgdocket's 45 cells (coverage: its own interval / T / E; lambda_err):")
        for x in pg:
            c = x["coverage"]
            say(f"   {x['answer']:14s} {x['design']:7s} {x['budget']:3d}: {c['own']:.3f} / {c['T']:.3f} / {c['E']:.3f}  lambda_err "
                f"{x['lambda_err']:.1f} half {x['lambda_half']:.2f} (bin {x['bin']}, KevDB pooled "
                f"{'-' if x['kevdb_bin_mean'] is None else format(x['kevdb_bin_mean'], '.3f')})")
        say(f"same side of .93 as KevDB's pooled mean in its bin: own interval {res['pgdocket_same_side']['own'][0]} of "
            f"{res['pgdocket_same_side']['own'][1]}, T {res['pgdocket_same_side']['T'][0]} of {res['pgdocket_same_side']['T'][1]}; "
            f"E repairs every cell: {res['pgdocket_E_repairs']} (lowest {min(x['coverage']['E'] for x in pg):.3f})")
    results["B"] = res


# ---------------------------------------------------------------- C

def part_c(results: dict) -> None:
    path = R.RESULTS / "export" / "check.json"
    if not path.exists():
        say("\n== C: export: not run ==")
        results["C"] = None
        return
    check = json.loads(path.read_text())
    results["C"] = check
    say(f"\n== C: export for pgdocket: {check['passed']} of {check['sets']} sets reproduce the frozen cells "
        f"(coverage exactly, half-width within 1e-9) ==")


def main() -> int:
    units = load_units()
    expected = len(R.units())
    results = {"rehearsal": R.REHEARSAL, "units": len(units), "expected_units": expected}
    say(f"Phase 22 {'rehearsal (simulated labels)' if R.REHEARSAL else 'formal run'}: {len(units)} of {expected} units")
    part_a(units, results)
    part_b(units, results)
    part_c(results)
    (R.RESULTS / "report.txt").write_text("\n".join(lines) + "\n")
    (R.RESULTS / "results.json").write_text(json.dumps(results, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
