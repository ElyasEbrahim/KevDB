#!/bin/sh
# Phase 22, one command: every unit of experiments/database/protocol/p22.txt, the export for pgdocket, then the analysis. Replays earlier
# phases' answers and pgdocket's stored answers; calls no model; free. Run p22_inventory.py once before (it writes pgdocket's arrays).
#   ./experiments/database/p22_run.sh               formal run, 2,000 replications per new cell, into out/database/p22
#   ./experiments/database/p22_run.sh --rehearsal   the same on simulated labels, 200 replications per new cell, into out/database/p22_rehearsal
# Finished units are skipped, so running it again resumes an interrupted run.
set -eu
cd "$(dirname "$0")/../.."
if [ "${1:-}" = "--rehearsal" ]; then
  export P22_REHEARSAL=1
  OUT=out/database/p22_rehearsal
  REPS=200
else
  unset P22_REHEARSAL P16_REHEARSAL P17_REHEARSAL P19_REHEARSAL P20_REHEARSAL || true
  OUT=out/database/p22
  REPS=2000
fi
mkdir -p "$OUT"
LOG="$OUT/run.log"
stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
echo "$(stamp) start: $OUT" >> "$LOG"
.venv/bin/python experiments/database/p22_run.py --workers "${P22_WORKERS:-14}" --reps "$REPS" >> "$LOG" 2>&1
echo "$(stamp) units done, export" >> "$LOG"
.venv/bin/python experiments/database/p22_export.py >> "$LOG" 2>&1
echo "$(stamp) export done, analysis" >> "$LOG"
.venv/bin/python experiments/database/p22_report.py > "$OUT/report.console.txt" 2>> "$LOG"
echo "$(stamp) finished this invocation" >> "$LOG"
