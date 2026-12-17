"""Phase 24, part E analysis (experiments/database/protocol/p24.txt): the second reader against the owner's phase 23 reading, on the 100
items of p24_sample.py. Frozen before the page is handed over; runs once on the returned file. Calls no model.

    python experiments/database/p24_reader.py                 out/database/p24/reader2/labels.csv -> report.txt, results.json there
    python experiments/database/p24_reader.py --rehearsal     simulated readings for both readers -> out/database/p24_rehearsal/reader2
"""

from __future__ import annotations

import argparse
import csv
import json
import sys

import numpy as np

import p23_report as P23
import p24_methods as M24
from paths import OUT

FOLDER = OUT / "p24" / "reader2"
OWNER = OUT / "p23" / "labels.csv"
BOOT = 2000
lines: list[str] = []


def say(text: str = "") -> None:
    lines.append(text)


def load_key(path=FOLDER / "key" / "key.csv") -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return [{"item": int(r["item"]), "item23": int(r["item23"]), "stratum": r["stratum"], "label": int(r["label"]),
                 "answer": int(r["answer"])} for r in csv.DictReader(f)]


def simulated(key: list[dict]) -> tuple[dict, dict]:
    """Rehearsal only: reader 1 as phase 23's rehearsal reader (with the label 60%, Jev 25%, can't tell 15% on disagreements; 90%, 5%, 5% on
    agreements); reader 2 repeats reader 1 on 65% of the items and answers at random otherwise."""
    rng = M24.rng_of(99)
    r1, r2 = {}, {}
    for k in key:
        lab = "positive" if k["label"] else "negative"
        other = "negative" if k["label"] else "positive"
        u = rng.random()
        if k["stratum"] == "A":
            a = lab if u < 0.90 else (other if u < 0.95 else "cant")
        else:
            a = lab if u < 0.60 else (other if u < 0.85 else "cant")
        b = a if rng.random() < 0.65 else str(rng.choice(M24.READINGS))
        r1[k["item"]] = {"reading": a, "note": ""}
        r2[k["item"]] = {"reading": b, "note": ""}
    return r1, r2


def analyse(key: list[dict], r1: list[str], r2: list[str], rng: np.random.Generator) -> dict:
    """kappa, the table, agreement and phase 23's shares per reader; with bootstrap intervals within strata."""
    strata = np.array([k["stratum"] for k in key])
    labels = np.array([k["label"] for k in key])
    r1, r2 = np.array(r1, dtype=object), np.array(r2, dtype=object)

    def stats(idx: np.ndarray) -> dict:
        s, a, b = strata[idx], r1[idx], r2[idx]
        dis = s != "A"
        both = (a != "cant") & (b != "cant")
        out = {"kappa_all": M24.kappa(M24.table(a, b)), "kappa_dis": M24.kappa(M24.table(a[dis], b[dis])),
               "agree_all": float((a == b).mean()), "agree_verdicts": float((a[both] == b[both]).mean()) if both.any() else float("nan")}
        for who, rr in (("reader1", a), ("reader2", b)):
            sides = [M24.side(st, int(lb), x) for st, lb, x in zip(s, labels[idx], rr)]
            sC = [x for x, st in zip(sides, s) if st == "C"]
            sU = [x for x, st in zip(sides, s) if st == "U"]
            for name in ("label", "Jev", "cant"):
                out[f"{who}_{name}"] = M24.combined(sC, sU, name)
        for name in ("label", "Jev", "cant"):
            out[f"diff_{name}"] = out[f"reader2_{name}"] - out[f"reader1_{name}"]
        return out

    point = stats(np.arange(len(key)))
    boots = M24.bootstrap_indices(strata, rng, BOOT)
    draws = [stats(b) for b in boots]
    intervals = {}
    for name in point:
        x = np.array([d[name] for d in draws], float)
        x = x[np.isfinite(x)]
        intervals[name] = [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))] if x.size else [None, None]
    dis = strata != "A"
    return {"point": point, "intervals": intervals, "table_all": M24.table(r1, r2).tolist(),
            "table_dis": M24.table(r1[dis], r2[dis]).tolist()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rehearsal", action="store_true")
    ap.add_argument("--labels", default=str(FOLDER / "labels.csv"))
    args = ap.parse_args()
    target = OUT / ("p24_rehearsal" if args.rehearsal else "p24") / "reader2"
    target.mkdir(parents=True, exist_ok=True)
    key = load_key()
    if args.rehearsal:
        own, second = simulated(key)
        own = {k["item23"]: own[k["item"]] for k in key}
    else:
        own, second = P23.load_readings(OWNER), P23.load_readings(args.labels)
    missing = [k["item"] for k in key if not second.get(k["item"], {}).get("reading")]
    missing_own = [k["item23"] for k in key if not own.get(k["item23"], {}).get("reading")]
    if missing or missing_own:
        print(f"items without a valid reading (positive, negative, can't tell): reader 2 {missing[:40]}; phase 23 {missing_own[:40]}")
        return 1
    r1 = [own[k["item23"]]["reading"] for k in key]
    r2 = [second[k["item"]]["reading"] for k in key]
    res = analyse(key, r1, r2, M24.rng_of(5))
    p, iv = res["point"], res["intervals"]
    n = {s: sum(k["stratum"] == s for k in key) for s in ("C", "U", "A")}
    res.update({"rehearsal": args.rehearsal, "items": len(key), "drawn": n})
    say(f"Phase 24 part E {'rehearsal (simulated readings)' if args.rehearsal else 'analysis'}: {len(key)} items (C {n['C']}, U {n['U']}, "
        f"A {n['A']}); reader 1 the owner's phase 23 reading, reader 2 the second reader")
    say(f"kappa over the 100 items {p['kappa_all']:.3f} [{iv['kappa_all'][0]:.3f}, {iv['kappa_all'][1]:.3f}] ({M24.band(p['kappa_all'])}); "
        f"over the 84 disagreements {p['kappa_dis']:.3f} [{iv['kappa_dis'][0]:.3f}, {iv['kappa_dis'][1]:.3f}]")
    say(f"raw agreement {p['agree_all']:.3f}; where both give positive or negative {p['agree_verdicts']:.3f}")
    say("table (rows reader 1, columns reader 2; positive, negative, can't tell): " + str(res["table_all"]))
    say("\nShares on the 1,362 disagreements (strata 119/1,362 and 1,243/1,362), per reader [95% bootstrap interval]:")
    for name, label in (("label", "side with the label"), ("Jev", "side with Jev"), ("cant", "can't tell")):
        say(f"  {label:20s} reader 1 {p[f'reader1_{name}']:.3f} [{iv[f'reader1_{name}'][0]:.3f}, {iv[f'reader1_{name}'][1]:.3f}]   reader 2 "
            f"{p[f'reader2_{name}']:.3f} [{iv[f'reader2_{name}'][0]:.3f}, {iv[f'reader2_{name}'][1]:.3f}]   difference "
            f"{p[f'diff_{name}']:+.3f} [{iv[f'diff_{name}'][0]:+.3f}, {iv[f'diff_{name}'][1]:+.3f}]")
    holds = iv["reader2_Jev"][0] >= 0.10
    differ = abs(p["diff_cant"]) > 0.10
    res["readings"] = {"reliability": M24.band(p["kappa_all"]), "phase23_holds": bool(holds), "readers_differ": bool(differ)}
    say(f"\nReliability: {M24.band(p['kappa_all'])}. Phase 23 holds with a second reader: {'yes' if holds else 'no'}. The readers differ on "
        f"what the text settles: {'yes' if differ else 'no'}.")
    (target / "report.txt").write_text("\n".join(lines) + "\n")
    (target / "results.json").write_text(json.dumps(res, indent=1))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
