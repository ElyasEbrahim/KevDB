"""Phase 22, C (experiments/database/protocol/p22.txt): KevDB's three real joins and draws, for pgdocket's estimate --weight. Replays the
frozen cells of QU and QC at the primary budget (phase 17 part A: Jev, merged citations; phase 19 part J: Jev; phase 20 part A: each of
the five models; queries A1/A2, R1/R2), checks that the replay gives each output's coverage exactly as the frozen cell and its mean
half-width within 1e-9, and writes Parquet files with no text. Local only (out/, not committed): the Amazon reviews state no license.

    python experiments/database/p22_export.py      out/database/p22/export (p22_rehearsal with P22_REHEARSAL=1)
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import p22_run as R  # first: in a rehearsal it switches every earlier phase to simulated labels
import p16_methods as M
import p17_methods as M17

DESIGNS = ("QU", "QC")
TOL = 1e-9
README = """KevDB phase 22 export for pgdocket (experiments/database/protocol/p22.txt, part C). No text; local use only.

Per set (phase, model, query):
  memberships_<set>.parquet  row, output, a (the row's influence on the output: weights / their total), y (the label people gave),
                             p (the model's P(yes) for the output's question), answer (p >= .5)
  rows_<set>.parquet         row, key (arXiv id, review key or DecideBench item id)
  pi_<set>_<design>.parquet  row, pi (the chance of being labelled; 1 = labelled for certain)
  draws_<set>_<design>.parquet       draw, row (the labelled rows of each of the 2,000 replications)
  estimates_<set>_<design>.parquet   draw, output, theta, lo, hi (KevDB's estimate and 95% interval, phase 16's interval)
  outputs_<set>.parquet      output, name, truth
Designs: QU (weight only: the weighted draw) and QC (weight times the model's uncertainty), at the phase's primary budget.
check.json: per set and design, whether the replay reproduces the frozen cell (coverage exactly, mean half-width within 1e-9).
"""


def sets() -> list[tuple]:
    out = [(17, "A", "jev", q) for q in ("A1", "A2")] + [(19, "J", "jev", q) for q in ("R1", "R2")]
    out += [(20, "A", cheap, q) for cheap in R.R20.CHEAP_A for q in ("A1", "A2")]
    return out


def keys_of(phase: int, query: str, cheap: str) -> np.ndarray:
    if phase == 17:
        pap = R.D17.papers()
        q = R.D17.queries(pap, "merged")[query]
        return np.asarray(pap.keys)[q.rows]
    if phase == 19:
        return np.asarray(R.D19.reviews().keys)
    return np.asarray(R.R20.population_a().item_id)


def export_set(phase: int, group: str, cheap: str, query: str, folder) -> list[dict]:
    unit = R.Unit("A", phase, group, cheap, query)
    ctx, truth, h, _, uniforms, frozen_of, _, _, outputs = R.context(unit)
    B = {17: R.D17.PRIMARY, 19: R.D19.PRIMARY, 20: R.R20.PRIMARY_A}[phase]
    tag = f"p{phase}_{cheap}_{query}"
    coo = ctx.A.tocoo()
    col = coo.col if ctx.C > 1 else np.zeros_like(coo.col)
    pd.DataFrame({"row": coo.row, "output": coo.col, "a": coo.data, "y": ctx.y[coo.row, col], "p": ctx.p[coo.row, col],
                  "answer": ctx.p[coo.row, col] >= 0.5}).to_parquet(folder / f"memberships_{tag}.parquet", index=False)
    pd.DataFrame({"row": np.arange(ctx.N), "key": keys_of(phase, query, cheap).astype(str)}).to_parquet(folder / f"rows_{tag}.parquet",
                                                                                                       index=False)
    pd.DataFrame({"output": np.arange(ctx.K), "name": [str(o) for o in outputs], "truth": truth}).to_parquet(
        folder / f"outputs_{tag}.parquet", index=False)
    report = []
    for design in DESIGNS:
        frozen = json.loads(frozen_of(design, B).read_text())
        reps = frozen["reps"]  # as many replications as the frozen cell
        pi = M17.static_pi(ctx, design, B)
        draws, est = [], []
        cover, half = np.zeros(ctx.K), np.zeros(ctx.K)
        for r in range(reps):
            U1, U2 = uniforms(r)
            theta, V, df, certain, xi = M17.draw(ctx, design, B, U1, U2, pi)
            lo, hi = M.interval(theta, V, df, certain)
            cover += (lo <= truth + 1e-12) & (truth <= hi + 1e-12)
            half += (hi - lo) / 2
            rows = np.flatnonzero(xi)
            draws.append(pd.DataFrame({"draw": np.full(rows.size, r, np.int32), "row": rows.astype(np.int32)}))
            est.append(pd.DataFrame({"draw": np.full(ctx.K, r, np.int32), "output": np.arange(ctx.K, dtype=np.int32), "theta": theta,
                                     "lo": lo, "hi": hi}))
        pd.DataFrame({"row": np.arange(ctx.N), "pi": pi}).to_parquet(folder / f"pi_{tag}_{design}.parquet", index=False)
        pd.concat(draws).to_parquet(folder / f"draws_{tag}_{design}.parquet", index=False)
        pd.concat(est).to_parquet(folder / f"estimates_{tag}_{design}.parquet", index=False)
        coverage = cover / reps
        f_cov = np.asarray(frozen["by_truth"]["human"]["coverage"])
        f_half = np.asarray(frozen["halfwidth"])
        same_cov = bool(np.array_equal(coverage, f_cov))
        diff_half = float(np.max(np.abs(half / reps - f_half)))
        report.append({"set": tag, "design": design, "budget": B, "reps": reps, "coverage_equal": same_cov, "max_halfwidth_diff": diff_half,
                       "passed": same_cov and diff_half <= TOL})
    return report


def main() -> int:
    folder = R.RESULTS / "export"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "README.txt").write_text(README)
    report = []
    for phase, group, cheap, query in sets():
        report += export_set(phase, group, cheap, query, folder)
        last = report[-2:]
        print(f"p{phase} {cheap} {query}: " + "; ".join(f"{x['design']} {'passed' if x['passed'] else 'FAILED'}" for x in last), flush=True)
    check = {"sets": len(report), "passed": sum(x["passed"] for x in report), "detail": report}
    (folder / "check.json").write_text(json.dumps(check, indent=1))
    print(f"export: {check['passed']} of {check['sets']} sets reproduce the frozen cells")
    return 0 if check["passed"] == check["sets"] else 1


if __name__ == "__main__":
    sys.exit(main())
