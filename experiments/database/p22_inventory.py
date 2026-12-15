"""Phase 22 inventory (experiments/database/protocol/p22.txt), before the freeze; reads no result on real labels.

1. Every SHA-256 frozen in the standards of phases 16-21 against the files on disk.
2. The frozen cells' combined hashes: sha256 of the sorted lines '<path under cells/> <sha256 of the file>\n' (phases 16, 17, 19, 20, 21;
   the rehearsal's with P22_REHEARSAL=1).
3. pgdocket's #18 inputs (read only): the SHA-256 of its files, and its answers loaded with its own loader
   (harness/jevbench/frontier.py load_check("check-k8s-sig")) into out/database/p22/pgdocket.k8s.npz, which the run reads.

    python experiments/database/p22_inventory.py [--pgdocket ~/Projects/Postgres-Jev]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from pathlib import Path

import numpy as np

from paths import OUT, ROOT

PG_FILES = ("results/check-k8s-sig/report.json", "results/check-k8s-sig/judgments.jsonl", "results/frontier-2026-10/results.json",
            "harness/jevbench/frontier.py")
PHASES = (16, 17, 19, 20, 21)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def frozen_checksums() -> tuple[int, list]:
    pat = re.compile(r"^([0-9a-f]{64})\s+(\S.*)$")
    checked, bad = 0, []
    for n in (16, 17, 18, 19, 20, 21):
        seen = {}
        for line in (ROOT / f"experiments/database/protocol/p{n}.txt").read_text().split("\n"):
            m = pat.match(line.strip())
            if m:
                seen[m.group(2).split(":")[0].split(" (")[0].strip()] = m.group(1)
        for path, digest in seen.items():
            f = ROOT / path
            if f.is_file():
                checked += 1
                if sha(f) != digest:
                    bad.append(f"p{n} {path}")
    return checked, bad


def cells_hash(folder: Path) -> tuple[int, str]:
    files = sorted(p for p in folder.rglob("*.json"))
    lines = "".join(f"{p.relative_to(folder)} {sha(p)}\n" for p in files)
    return len(files), hashlib.sha256(lines.encode()).hexdigest()


def pgdocket(root: Path) -> dict:
    sys.path[:0] = [str(root / "harness"), str(root)]  # its harness and its package, as its own runs see them
    cwd = os.getcwd()
    os.chdir(root)
    try:
        from jevbench.frontier import load_check  # pgdocket's own loader, read only

        d = load_check("check-k8s-sig")
    finally:
        os.chdir(cwd)
    target = OUT / "p22" / "pgdocket.k8s.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, P=np.asarray(d["P"], float), names=np.asarray(d["names"], dtype=object), pred=np.asarray(d["pred"], dtype=object),
             label=np.asarray(d["label"], dtype=object), score=np.asarray(d["score"], float))
    return {"rows": len(d["score"]), "options": list(d["names"]), "npz": str(target.relative_to(ROOT)), "npz_sha256": sha(target)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pgdocket", default=str(Path.home() / "Projects" / "Postgres-Jev"))
    args = ap.parse_args()
    rehearsal = os.environ.get("P22_REHEARSAL") == "1"
    checked, bad = frozen_checksums()
    print(f"frozen checksums of phases 16-21: {checked} checked, {len(bad)} differ" + (f": {bad}" if bad else ""))
    for n in PHASES:
        folder = OUT / (f"p{n}_rehearsal" if rehearsal else f"p{n}") / "cells"
        count, digest = cells_hash(folder)
        print(f"{digest}  {folder.relative_to(ROOT)}: {count} cells, sha256 of the sorted lines '<path under cells/> <sha256>\\n'")
    root = Path(args.pgdocket).expanduser()
    for rel in PG_FILES:
        print(f"{sha(root / rel)}  pgdocket {rel}")
    info = pgdocket(root)
    print(f"{info['npz_sha256']}  {info['npz']} ({info['rows']} rows, options {info['options']})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
