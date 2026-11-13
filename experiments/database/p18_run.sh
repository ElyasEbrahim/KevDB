#!/bin/sh
# Phase 18, one command: part B's nine cells (betting confidence sequences on phase 17's queries B1-B3), then the analysis. Replays cached
# answers; calls no model; free. Part C (post hoc) is experiments/database/p18_mcerror.py, run on its own.
#   ./experiments/database/p18_run.sh               formal run, into out/database/p18
#   ./experiments/database/p18_run.sh --rehearsal   the same on simulated labels, into out/database/p18_rehearsal
# Finished cells are skipped, so running it again resumes an interrupted run.
set -eu
cd "$(dirname "$0")/../.."
if [ "${1:-}" = "--rehearsal" ]; then
  export P18_REHEARSAL=1
  OUT=out/database/p18_rehearsal
else
  unset P18_REHEARSAL P17_REHEARSAL P16_REHEARSAL || true
  OUT=out/database/p18
fi
mkdir -p "$OUT"
LOG="$OUT/run.log"
stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
echo "$(stamp) start: $OUT" >> "$LOG"
.venv/bin/python experiments/database/p18_run.py --workers "${P18_WORKERS:-9}" >> "$LOG" 2>&1
echo "$(stamp) cells done, analysis" >> "$LOG"
.venv/bin/python experiments/database/p18_report.py > "$OUT/report.console.txt" 2>> "$LOG"
echo "$(stamp) finished this invocation" >> "$LOG"
