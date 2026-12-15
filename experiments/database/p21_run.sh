#!/bin/sh
# Phase 21, one command: every cell of experiments/database/protocol/p21.txt, then the analysis. Replays phase 20's draws on DecideBench's
# recorded decisions with every interval rule; calls no model; free.
#   ./experiments/database/p21_run.sh               formal run, 2,000 draws per cell, into out/database/p21
#   ./experiments/database/p21_run.sh --rehearsal   the same on phase 20's simulated labels, 200 draws per cell, into out/database/p21_rehearsal
# Finished cells are skipped, so running it again resumes an interrupted run.
set -eu
cd "$(dirname "$0")/../.."
if [ "${1:-}" = "--rehearsal" ]; then
  export P20_REHEARSAL=1
  OUT=out/database/p21_rehearsal
  REPS=200
else
  unset P20_REHEARSAL || true
  OUT=out/database/p21
  REPS=2000
fi
mkdir -p "$OUT"
LOG="$OUT/run.log"
stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
echo "$(stamp) start: $OUT" >> "$LOG"
.venv/bin/python experiments/database/p21_run.py --workers "${P21_WORKERS:-14}" --reps "$REPS" >> "$LOG" 2>&1
echo "$(stamp) cells done, analysis" >> "$LOG"
.venv/bin/python experiments/database/p21_report.py > "$OUT/report.console.txt" 2>> "$LOG"
echo "$(stamp) finished this invocation" >> "$LOG"
