#!/bin/sh
# Phase 20's data, into experiments/database/data/p20/ (not committed):
# - DecideBench's reproduction package (decidesql/decide-study, Apache-2.0) at a pinned commit, with its data archive v1.0 (177 MB:
#   recorded decisions and result files; unpacks into decide-study/study/results and study/data);
# - DecideSQL (IBM-Labs/decide-sql, Apache-2.0) at a pinned commit, for its aggregate functions;
# - the first 250,000 lines of Amazon Reviews 2023 Electronics.jsonl (McAuley Lab; Hou et al., arXiv:2403.03952), the lines DecideBench's
#   product reviews were built from, read with a byte range from a 22.6 GB file (about 153 MB). The dataset states no license; it is used
#   locally for research and not redistributed.
# Each file is checked against a SHA-256: the archive's and the Electronics head's as their publishers give them, the code tarballs' as
# recorded when first fetched (2026-12-11). Safe to re-run: files already present with the right checksum are kept.
set -eu

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
D="$ROOT/experiments/database/data/p20"
RAW="$D/raw"
STUDY_COMMIT=13ce686698081a97e1123f52be92f4f76491051a  # main on 2026-12-11; v1.0 (5dc31da) plus the paper with appendices
SQL_COMMIT=6b1bd793cc7396e29d950f2ba73e938017e180bd    # main on 2026-12-11; v0.1.0 plus licence headers and the technical report
HF_REV=2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e        # the revision decide-sql's datasets.py names (and phase 19 used)

sha() { shasum -a 256 "$1" | cut -d' ' -f1; }

fetch() {  # file  url  SHA-256
    if [ -s "$RAW/$1" ] && [ -n "$3" ] && [ "$(sha "$RAW/$1")" = "$3" ]; then
        echo "already present: $1"; return 0
    fi
    mkdir -p "$RAW"
    curl -sS --fail -L -m 1800 -o "$RAW/$1.part" "$2"
    got=$(sha "$RAW/$1.part")
    if [ -n "$3" ] && [ "$got" != "$3" ]; then
        echo "$1 has the wrong SHA-256 ($got) and was not kept" >&2; rm -f "$RAW/$1.part"; return 1
    fi
    mv "$RAW/$1.part" "$RAW/$1"
    echo "downloaded: $1 ($(wc -c < "$RAW/$1" | tr -d ' ') bytes, sha256 $got)"
}

unpack() {  # tarball  directory  (a code tarball: its top folder is dropped)
    if [ -d "$D/$2" ]; then echo "already unpacked: $2"; return 0; fi
    mkdir -p "$D/$2.part"
    tar -xzf "$RAW/$1" -C "$D/$2.part" --strip-components=1
    mv "$D/$2.part" "$D/$2"
    echo "unpacked: $2"
}

fetch decide-study-$STUDY_COMMIT.tar.gz https://codeload.github.com/decidesql/decide-study/tar.gz/$STUDY_COMMIT 19bb6f259e1c3d5154381bd7c886a22deec67680eeb4a45297929226fe6feeaf
fetch decide-sql-$SQL_COMMIT.tar.gz https://codeload.github.com/IBM-Labs/decide-sql/tar.gz/$SQL_COMMIT 2997cdc96362ae1d543af3604fb859e03279c7ece4dd6e531bf57a131f6582b6
fetch decide-study-data-v1.tar.gz https://github.com/decidesql/decide-study/releases/download/v1.0/decide-study-data-v1.tar.gz \
    69d2dae62152045adee4c7d1f64e1c18c4168bf5087e76e2a6fa8abd965f9e85
unpack decide-study-$STUDY_COMMIT.tar.gz decide-study
unpack decide-sql-$SQL_COMMIT.tar.gz decide-sql
if [ ! -d "$D/decide-study/study/results" ]; then
    tar -xzf "$RAW/decide-study-data-v1.tar.gz" -C "$D/decide-study"
    echo "unpacked the data archive into decide-study/study"
fi
# the package's own manifest of the archive's files (what its `make data-check` compares)
(cd "$D/decide-study" && shasum -a 256 -c release/MANIFEST.sha256 > "$RAW/manifest-check.txt" 2>&1) \
    && echo "every file matches release/MANIFEST.sha256 ($(wc -l < "$RAW/manifest-check.txt" | tr -d ' ') files)" \
    || { echo "files differ from release/MANIFEST.sha256: see $RAW/manifest-check.txt" >&2; exit 1; }

# The first 250,000 lines of Electronics.jsonl (decide-sql's datasets.py: "head -n 250000", SHA-256 68528fed...)
E=electronics_head250k.jsonl
ESHA=68528fed721ea793929211c9948fdbfa9692966da86b6666aa1d90026dd81f22
if [ -s "$RAW/$E" ] && [ "$(sha "$RAW/$E")" = "$ESHA" ]; then
    echo "already present: $E"
else
    curl -sS --fail -L -m 1800 -r 0-179999999 \
        "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/$HF_REV/raw/review_categories/Electronics.jsonl" \
        -o "$RAW/$E.range"
    head -n 250000 "$RAW/$E.range" > "$RAW/$E.part"
    rm -f "$RAW/$E.range"
    got=$(sha "$RAW/$E.part")
    if [ "$got" != "$ESHA" ]; then
        echo "$E has the wrong SHA-256 ($got; $(wc -l < "$RAW/$E.part" | tr -d ' ') lines) and was not kept" >&2; rm -f "$RAW/$E.part"; exit 1
    fi
    mv "$RAW/$E.part" "$RAW/$E"
    echo "downloaded: $E (250,000 lines, $(wc -c < "$RAW/$E" | tr -d ' ') bytes, sha256 $got)"
fi
