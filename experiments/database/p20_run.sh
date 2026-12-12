#!/bin/sh
# Phase 20, one command: every cell of experiments/database/protocol/p20.txt, then the analysis. Replays DecideBench's recorded decisions
# and the collected answers (experiments/database/p20_collect.py); calls no model; free.
#   ./experiments/database/p20_run.sh               formal run, into out/database/p20
#   ./experiments/database/p20_run.sh --rehearsal   the same on simulated labels, into out/database/p20_rehearsal
# Finished cells are skipped, so running it again resumes an interrupted run. P20_REPS overrides the replications (rehearsal only).
set -eu
cd "$(dirname "$0")/../.."
if [ "${1:-}" = "--rehearsal" ]; then
  export P20_REHEARSAL=1
  OUT=out/database/p20_rehearsal
else
  unset P20_REHEARSAL || true
  OUT=out/database/p20
fi
mkdir -p "$OUT"
LOG="$OUT/run.log"
stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
echo "$(stamp) start: $OUT" >> "$LOG"
.venv/bin/python experiments/database/p20_run.py --workers "${P20_WORKERS:-14}" ${P20_REPS:+--reps "$P20_REPS"} >> "$LOG" 2>&1
echo "$(stamp) cells done, analysis" >> "$LOG"
.venv/bin/python experiments/database/p20_report.py > "$OUT/report.console.txt" 2>> "$LOG"
echo "$(stamp) finished this invocation" >> "$LOG"
