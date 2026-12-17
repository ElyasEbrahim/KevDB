#!/bin/sh
# Phase 24, one command: part B's cells of experiments/database/protocol/p24.txt, then the analysis of parts A-D. Replays the collected
# answers; calls no model; free. Part E (the second reader) is p24_sample.py before the freeze and p24_reader.py once on the returned file.
#   ./experiments/database/p24_run.sh               formal run, 2,000 replications per cell, into out/database/p24
#   ./experiments/database/p24_run.sh --rehearsal   the same on simulated labels, 200 replications per cell, into out/database/p24_rehearsal
# Finished cells are skipped, so running it again resumes an interrupted run.
set -eu
cd "$(dirname "$0")/../.."
if [ "${1:-}" = "--rehearsal" ]; then
  export P24_REHEARSAL=1
  OUT=out/database/p24_rehearsal
  REPS=200
else
  unset P24_REHEARSAL P16_REHEARSAL P17_REHEARSAL P19_REHEARSAL P20_REHEARSAL P22_REHEARSAL || true
  OUT=out/database/p24
  REPS=2000
fi
mkdir -p "$OUT"
LOG="$OUT/run.log"
stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
echo "$(stamp) start: $OUT" >> "$LOG"
.venv/bin/python experiments/database/p24_run.py --workers "${P24_WORKERS:-14}" --reps "$REPS" >> "$LOG" 2>&1
echo "$(stamp) cells done, analysis" >> "$LOG"
.venv/bin/python experiments/database/p24_report.py > "$OUT/report.console.txt" 2>> "$LOG"
echo "$(stamp) finished this invocation" >> "$LOG"
