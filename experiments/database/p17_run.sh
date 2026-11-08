#!/bin/sh
# Phase 17, one command: every cell of experiments/database/protocol/p17.txt, then the analysis. Replays the collected answers
# (experiments/database/p17_collect.py); calls no model; free.
#   ./experiments/database/p17_run.sh               formal run, into out/database/p17
#   ./experiments/database/p17_run.sh --rehearsal   the same on simulated labels, into out/database/p17_rehearsal
# Finished cells are skipped, so running it again resumes an interrupted run.
set -eu
cd "$(dirname "$0")/../.."
if [ "${1:-}" = "--rehearsal" ]; then
  export P17_REHEARSAL=1
  OUT=out/database/p17_rehearsal
else
  unset P17_REHEARSAL P16_REHEARSAL || true
  OUT=out/database/p17
fi
mkdir -p "$OUT"
LOG="$OUT/run.log"
stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
echo "$(stamp) start: $OUT" >> "$LOG"
.venv/bin/python experiments/database/p17_run.py --workers "${P17_WORKERS:-14}" >> "$LOG" 2>&1
echo "$(stamp) cells done, analysis" >> "$LOG"
.venv/bin/python experiments/database/p17_report.py > "$OUT/report.console.txt" 2>> "$LOG"
echo "$(stamp) finished this invocation" >> "$LOG"
