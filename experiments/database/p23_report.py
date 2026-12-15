"""Phase 23 analysis: the readings of experiments/database/protocol/p23.txt. Reads the key and the owner's readings; calls no model.

    python experiments/database/p23_report.py                 out/database/p23/labels.csv -> out/database/p23/report.txt, results.json
    python experiments/database/p23_report.py --rehearsal     simulated readings -> out/database/p23_rehearsal
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys

import numpy as np

from paths import OUT

Z = 1.959964
FOLDER = OUT / "p23"
N_STRATA = {"C": 119, "U": 1243, "A": 14026}  # p23.txt: the strata's sizes in phase 16's 15,388 reviews
N_DIS = N_STRATA["C"] + N_STRATA["U"]
READINGS = {"positive": "positive", "negative": "negative", "can't tell": "cant", "cant tell": "cant", "cant_tell": "cant",
            "can't_tell": "cant", "cant": "cant"}
lines: list[str] = []


def say(text: str = "") -> None:
    lines.append(text)


def wilson(x: float, n: float) -> tuple[float, float]:
    """The Wilson score interval for x successes in n (n may be an effective, non-integer size)."""
    if n <= 0:
        return 0.0, 1.0
    p = x / n
    den = 1 + Z**2 / n
    mid = (p + Z**2 / (2 * n)) / den
    half = Z * math.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def load_key() -> list[dict]:
    with open(FOLDER / "key" / "key.csv", newline="", encoding="utf-8") as f:
        return [{"item": int(r["item"]), "stratum": r["stratum"], "label": int(r["label"]), "answer": int(r["answer"]),
                 "p": float(r["p"])} for r in csv.DictReader(f)]


def load_readings(path) -> dict:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        value = READINGS.get(str(r.get("reading", "")).strip().lower())
        out[int(r["item"])] = {"reading": value, "note": (r.get("note") or "").strip()}
    return out


def simulated(key: list[dict]) -> dict:
    """Rehearsal only: a reader who sides with the label 60%, with Jev 25%, can't tell 15% on disagreements; departs on 5% of the
    agreements and can't tell on 5%."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261214, 230])))
    out = {}
    for k in key:
        lab = "positive" if k["label"] else "negative"
        other = "negative" if k["label"] else "positive"
        u = rng.random()
        if k["stratum"] == "A":
            value = lab if u < 0.90 else (other if u < 0.95 else "cant")
        else:
            value = lab if u < 0.60 else (other if u < 0.85 else "cant")
        out[k["item"]] = {"reading": value, "note": ""}
    return out


def side(k: dict, reading: str) -> str:
    if reading == "cant":
        return "cant"
    r = 1 if reading == "positive" else 0
    if k["stratum"] == "A":
        return "both" if r == k["label"] else "neither"
    return "label" if r == k["label"] else "Jev"


def shares(sides: list[str], names: tuple) -> dict:
    n = len(sides)
    return {s: (sum(x == s for x in sides) / n if n else float("nan")) for s in names}


def combined(sC: float, xU: int, nU: int) -> dict:
    """p23.txt: s = (119 s_C + 1,243 s_U) / 1,362; the interval from s_U's Wilson interval with n = n_U / (1 - n_U / 1,243)."""
    sU = xU / nU
    n_eff = nU / (1 - nU / N_STRATA["U"])
    lo, hi = wilson(sU * n_eff, n_eff)
    mix = lambda u: (N_STRATA["C"] * sC + N_STRATA["U"] * u) / N_DIS  # noqa: E731
    return {"estimate": mix(sU), "lo": mix(lo), "hi": mix(hi), "s_C": sC, "s_U": sU, "s_U_lo": lo, "s_U_hi": hi}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rehearsal", action="store_true")
    ap.add_argument("--labels", default=str(FOLDER / "labels.csv"))
    args = ap.parse_args()
    target = OUT / ("p23_rehearsal" if args.rehearsal else "p23")
    target.mkdir(parents=True, exist_ok=True)
    key = load_key()
    readings = simulated(key) if args.rehearsal else load_readings(args.labels)
    missing = [k["item"] for k in key if not readings.get(k["item"], {}).get("reading")]
    if missing:
        print(f"{len(missing)} items without a valid reading (positive, negative, can't tell): {missing[:40]}")
        return 1
    by = {s: [k for k in key if k["stratum"] == s] for s in ("C", "U", "A")}
    sid = {k["item"]: side(k, readings[k["item"]]["reading"]) for k in key}
    res = {"rehearsal": args.rehearsal, "items": len(key), "drawn": {s: len(v) for s, v in by.items()}}
    say(f"Phase 23 {'rehearsal (simulated readings)' if args.rehearsal else 'analysis'}: {len(key)} items "
        f"(C {len(by['C'])}, U {len(by['U'])}, A {len(by['A'])})")
    names = ("label", "Jev", "cant")
    per = {s: shares([sid[k["item"]] for k in by[s]], names) for s in ("C", "U")}
    res["disagreements"] = {}
    for s in names:
        xU = sum(sid[k["item"]] == s for k in by["U"])
        res["disagreements"][s] = combined(per["C"][s], xU, len(by["U"]))
    j = res["disagreements"]["Jev"]
    main1 = "material" if j["lo"] >= 0.10 else ("small" if j["hi"] < 0.10 else "unsettled")
    main2 = "larger where Jev was confident" if j["s_C"] > j["s_U_hi"] else ("smaller" if j["s_C"] < j["s_U_lo"] else "unsettled")
    controls = shares([sid[k["item"]] for k in by["A"]], ("both", "neither", "cant"))
    nA = len(by["A"])
    ctl = {s: {"share": controls[s], "interval": wilson(controls[s] * nA, nA)} for s in controls}
    stands = j["lo"] > ctl["neither"]["interval"][1]
    res.update({"main1": main1, "main2": main2, "controls": ctl, "stands_out": stands})
    say("\nDisagreements (1,362; all 119 confident read, 131 of the other 1,243): share of readings")
    for s, label in (("label", "side with the label (Jev erred)"), ("Jev", "side with Jev's answer"), ("cant", "can't tell")):
        d = res["disagreements"][s]
        say(f"  {label:34s} {d['estimate']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]   confident {d['s_C']:.3f}; others {d['s_U']:.3f} "
            f"[{d['s_U_lo']:.3f}, {d['s_U_hi']:.3f}]")
    say(f"Main 1 (the text sides with Jev on a material share): {main1}")
    say(f"Main 2: {main2}")
    say(f"\nControls (50 agreements): with the label and Jev {ctl['both']['share']:.3f}, neither {ctl['neither']['share']:.3f} "
        f"[{ctl['neither']['interval'][0]:.3f}, {ctl['neither']['interval'][1]:.3f}], can't tell {ctl['cant']['share']:.3f}")
    say(f"the share siding with Jev stands out from the reader's departures on agreements: {'yes' if stands else 'no'}")
    # Jev's agreement with the reader over the 15,388 reviews
    agree_both = controls["both"] / max(1e-12, 1 - controls["cant"])
    dis_jev = j["estimate"] / max(1e-12, 1 - res["disagreements"]["cant"]["estimate"])
    N = N_STRATA["A"] + N_DIS
    acc_excl = (N_STRATA["A"] * agree_both + N_DIS * dis_jev) / N
    acc_cons = (N_STRATA["A"] * controls["both"] + N_DIS * j["estimate"]) / N
    res["jev_agreement"] = {"cant_left_out": acc_excl, "cant_as_disagreement": acc_cons, "against_labels": N_STRATA["A"] / N}
    say(f"\nJev agrees with the reader on {acc_excl:.3f} of the reviews (can't tell left out), {acc_cons:.3f} (can't tell counted "
        f"against Jev); with the labels on {N_STRATA['A'] / N:.3f}")
    # direction
    res["direction"] = {}
    for name, ans in (("Jev negative, label positive", 0), ("Jev positive, label negative", 1)):
        cC = [k for k in by["C"] if k["answer"] == ans]
        cU = [k for k in by["U"] if k["answer"] == ans]
        sC = sum(sid[k["item"]] == "Jev" for k in cC) / len(cC) if cC else float("nan")
        sU = sum(sid[k["item"]] == "Jev" for k in cU) / len(cU) if cU else float("nan")
        res["direction"][name] = {"confident_n": len(cC), "confident_Jev": sC, "others_n": len(cU), "others_Jev": sU}
        say(f"{name}: sides with Jev {sC:.3f} of {len(cC)} confident, {sU:.3f} of {len(cU)} others")
    notes = [(k["item"], readings[k["item"]]["note"]) for k in key if readings[k["item"]]["note"]]
    res["notes"] = len(notes)
    (target / "report.txt").write_text("\n".join(lines) + "\n")
    (target / "results.json").write_text(json.dumps(res, indent=1))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
