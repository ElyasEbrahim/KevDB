#!/bin/sh
# Phase 19's data: four review files of Amazon Reviews 2023 (McAuley Lab, UC San Diego; Hou et al., arXiv:2403.03952), about 171 MB,
# into experiments/database/data/p19/raw/ (not committed; the dataset states no license, so it is used locally and not redistributed).
# Each review has the reviewer's star rating (the human label), a title and text, and the number of "helpful" votes it received.
# Pinned to the dataset revision below; each file is checked against its SHA-256 (recorded when first fetched on 2026-11-13).
# Safe to re-run: files already present with the right checksum are kept.
set -eu

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
REV=2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e
BASE=https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/$REV/raw/review_categories
D="$ROOT/experiments/database/data/p19/raw"

fetch() {  # file  SHA-256
    if [ -s "$D/$1" ] && [ -n "$2" ] && [ "$(shasum -a 256 "$D/$1" | cut -d' ' -f1)" = "$2" ]; then
        echo "already present: $1"; return 0
    fi
    mkdir -p "$D"
    curl -sS --fail -L -m 1800 -o "$D/$1.part" "$BASE/$1"
    got=$(shasum -a 256 "$D/$1.part" | cut -d' ' -f1)
    if [ -n "$2" ] && [ "$got" != "$2" ]; then
        echo "$1 has the wrong SHA-256 and was not kept" >&2; rm -f "$D/$1.part"; return 1
    fi
    mv "$D/$1.part" "$D/$1"
    echo "downloaded: $1 ($(wc -l < "$D/$1" | tr -d ' ') reviews, sha256 $got)"
}

fetch Subscription_Boxes.jsonl 52e08112faa2b8769b35d364cbd3b8ac674ddd56621b171e7531a5a2071f460f
fetch Magazine_Subscriptions.jsonl bf36b04bbfb41f43c49b4adbdc13969014311ffb2344f706d13c35cdea5662da
fetch Gift_Cards.jsonl b7ceead0dd6378eebfc6f4736402f85cc08e8dcb328f813c95ca68fc62d9544e
fetch Digital_Music.jsonl 9ac137137e55e34fce290670fdf44acee5afa2ffae541f4f3b366a835930a7c3
