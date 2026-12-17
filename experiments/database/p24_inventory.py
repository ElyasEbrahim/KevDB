"""Phase 24 inventory (experiments/database/protocol/p24.txt), before the freeze; reads no result on real labels beyond file hashes.

1. Every SHA-256 frozen in the standards of phases 16-23 against the files on disk.
2. The result files the execution records of phases 20-23 hash (report.txt, results.json and the like).
3. The frozen cells' combined hashes (phases 17, 19, 20 and 21, as p22.txt froze them) and phase 22's units: sha256 of the sorted lines
   '<path under the folder> <sha256 of the file>\n' (the rehearsal's folders with P24_REHEARSAL=1).

    python experiments/database/p24_inventory.py
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
from pathlib import Path

from paths import OUT, ROOT

PROTOCOL = ROOT / "experiments" / "database" / "protocol"
PAT = re.compile(r"^([0-9a-f]{64})\s+(\S.*)$")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def frozen_checksums() -> tuple[int, list, dict]:
    """(files checked, files that differ, combined-hash lines '<digest>  <folder>: ...' found in the standards)."""
    checked, bad, combined = 0, [], {}
    for n in range(16, 24):
        seen = {}
        for line in (PROTOCOL / f"p{n}.txt").read_text().split("\n"):
            m = PAT.match(line.strip())
            if not m:
                continue
            target = m.group(2).split(":")[0].split(" (")[0].strip()
            if m.group(2).startswith("out/database/") and m.group(2).split(":")[0].endswith("cells"):
                combined[target] = m.group(1)
                continue
            seen[target] = m.group(1)
        for path, digest in seen.items():
            f = Path(path).expanduser() if path.startswith("~") else ROOT / path
            if f.is_file():
                checked += 1
                if sha(f) != digest:
                    bad.append(f"p{n} {path}")
    return checked, bad, combined


def result_files() -> tuple[int, list]:
    """The 'Result files (sha256): <path> <digest>, <name> <digest>, ...' lines of phases 20-23 (names relative to the first path's folder)."""
    checked, bad = 0, []
    for n in range(20, 24):
        text = (PROTOCOL / f"p{n}.txt").read_text()
        for block in re.findall(r"Result files \(sha256\):(.*?)(?:\n\n|\Z)", text, flags=re.S):
            folder = None
            for path, digest in re.findall(r"([\w./-]+)\s+([0-9a-f]{64})", block.replace("\n", " ")):
                if path.startswith("out/"):
                    folder = (ROOT / path).parent
                    f = ROOT / path
                else:
                    f = folder / path
                checked += 1
                if not f.is_file() or sha(f) != digest:
                    bad.append(f"p{n} {f.relative_to(ROOT)}")
    return checked, bad


def folder_hash(folder: Path) -> tuple[int, str]:
    files = sorted(p for p in folder.rglob("*.json"))
    lines = "".join(f"{p.relative_to(folder)} {sha(p)}\n" for p in files)
    return len(files), hashlib.sha256(lines.encode()).hexdigest()


def main() -> int:
    rehearsal = os.environ.get("P24_REHEARSAL") == "1"
    checked, bad, combined = frozen_checksums()
    print(f"frozen checksums of phases 16-23: {checked} checked, {len(bad)} differ" + (f": {bad}" if bad else ""))
    n_res, bad_res = result_files()
    print(f"result files of phases 20-23: {n_res} checked, {len(bad_res)} differ" + (f": {bad_res}" if bad_res else ""))
    mismatch = []
    for n in (17, 19, 20, 21):
        folder = OUT / (f"p{n}_rehearsal" if rehearsal else f"p{n}") / "cells"
        count, digest = folder_hash(folder)
        key = str(folder.relative_to(ROOT))
        frozen = combined.get(key)
        same = "" if rehearsal else (" (as frozen in p22.txt)" if frozen == digest else " (DIFFERS from p22.txt)")
        if not rehearsal and frozen != digest:
            mismatch.append(key)
        print(f"{digest}  {key}: {count} cells, sha256 of the sorted lines '<path under cells/> <sha256>\\n'{same}")
    folder = OUT / ("p22_rehearsal" if rehearsal else "p22") / "units"
    count, digest = folder_hash(folder)
    print(f"{digest}  {folder.relative_to(ROOT)}: {count} units, the same recipe")
    return 1 if bad or bad_res or mismatch else 0


if __name__ == "__main__":
    sys.exit(main())
