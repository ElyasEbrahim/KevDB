#!/bin/sh
# Phase 19, one command: every cell of experiments/database/protocol/p19.txt, then the analysis. Replays the collected answers
# (experiments/database/p19_collect.py); calls no model; free.
#   ./experiments/database/p19_run.sh               formal run, into out/database/p19
#   ./experiments/database/p19_run.sh --rehearsal   the same on simulated labels, into out/database/p19_rehearsal
# Finished cells are skipped, so running it again resumes an interrupted run.
set -eu
cd "$(dirname "$0")/../.."
if [ "${1:-}" = "--rehearsal" ]; then
  export P19_REHEARSAL=1
  OUT=out/database/p19_rehearsal
else
  unset P19_REHEARSAL || true
  OUT=out/database/p19
fi
mkdir -p "$OUT"
LOG="$OUT/run.log"
stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
echo "$(stamp) start: $OUT" >> "$LOG"
.venv/bin/python experiments/database/p19_run.py --workers "${P19_WORKERS:-14}" >> "$LOG" 2>&1
echo "$(stamp) cells done, analysis" >> "$LOG"
.venv/bin/python experiments/database/p19_report.py > "$OUT/report.console.txt" 2>> "$LOG"
echo "$(stamp) finished this invocation" >> "$LOG"
