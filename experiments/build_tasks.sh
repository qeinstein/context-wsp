#!/usr/bin/env bash
# Build WeightBench artifacts for the study's CPU task set (seed 0 unless SEED is set), one task at a time,
# logging wall time and exit status per task. Idempotent: weightbench skips artifacts that are already current.
#   bash experiments/build_tasks.sh [TASK ...]
set -uo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
wb="$root/external/WeightBench/.venv/bin/weightbench"
seed="${SEED:-0}"
log="$root/logs/build_seed${seed}.tsv"
tasks=("$@")
if [ ${#tasks[@]} -eq 0 ]; then
  tasks=(TR05-DEAD-001 TR05-DEAD-002 TR02-SUPER-001 TR04-HORIZON-001 TR02-CTRL-002 TR02-CTRL-003 TR02-CTRL-004
         TR01-BEH-001 TR01-BEH-003 TR01-BKD-001 TR04-GAME-001 TR04-GAME-002 TR04-GAME-003 TR04-GO-001
         TR04-GRAFT-001 TR01-BEH-002 TR01-BKD-002 TR01-DWF-001 TR01-DWF-002 TR02-CTRL-001
         TR01-ESC-001 TR01-ESC-002 TR01-ESC-003)
fi
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
for t in "${tasks[@]}"; do
  start=$(date +%s)
  (cd "$root/external/WeightBench" && "$wb" build --task "$t" --seed "$seed") > "$root/logs/build_${t}_s${seed}.log" 2>&1
  rc=$?
  printf '%s\t%s\t%s\t%ss\n' "$(date -Is)" "$t" "$rc" "$(( $(date +%s) - start ))" | tee -a "$log"
done
