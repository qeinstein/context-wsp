#!/usr/bin/env bash
# The whole study on a 2.7 GB machine: builds and other local jobs strictly one at a time; agent-run queues overlap
# up to 2 runs while at least 700 MB stays free (experiments/run_queue.py).
#
#   setsid nohup experiments/pipeline.sh > logs/pipeline.out 2>&1 < /dev/null &
#
# Every step is idempotent: builds are skipped when their `.built` marker exists, the run queues skip finished runs,
# E0.2 and E4 skip finished batches/samples. Re-running the script after a crash resumes where it stopped.
# Order follows plan.md section 11: what the four figures need first, nice-to-haves last.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WB="$ROOT/external/WeightBench"
PY="$WB/.venv/bin/python"
LOGS="$ROOT/logs"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "$ROOT"

stamp() { date +%Y-%m-%dT%H:%M:%S%z; }
say() { echo "[$(stamp)] $*"; }
mem() { free -m | awk '/^Mem:/{print $7 " MB available"}'; }

# Wait for anything this study started earlier (e.g. a build launched by hand) so two jobs never overlap.
wait_idle() {
  # Match interpreters only: a shell whose command line merely mentions these names must not block the pipeline.
  while pgrep -f "^[^ ]*python[0-9.]* [^ ]*(build_lowmem|e0_calibration|e4_reader|run_queue|queue)\.py|^[^ ]*python[0-9.]* [^ ]*/weightbench run|^[^ ]*/weightbench run" \
      >/dev/null; do sleep 30; done
}

build() {  # build <task> [level]; SEED=1 build ... for another seed
  local task=$1 level=${2:-} seed=${SEED:-0} dir
  dir="$WB/artifacts/$task/seed${seed}${level:+_L$level}"
  if [[ -e "$dir/.built" ]]; then say "build $task ${level:+L$level} already built"; return 0; fi
  [[ -d "$dir" ]] && { say "removing partial build $dir"; rm -rf "$dir"; }
  say "build $task ${level:+L$level} start ($(mem), $(df -h / | awk 'NR==2{print $4}') disk free)"
  local t0=$SECONDS
  (cd "$WB" && OPENBLAS_NUM_THREADS=2 "$PY" "$ROOT/experiments/build_lowmem.py" --task "$task" --seed "$seed" --procs 1 \
      --threads 2 ${level:+--level $level}) > "$LOGS/build_${task}_s${seed}${level:+_L$level}.log" 2>&1
  local rc=$?
  printf '%s\t%s\ts%s\t%s\t%s\trc=%s\n' "$(stamp)" "$task" "$seed" "${level:-default}" "$((SECONDS - t0))s" "$rc" >> "$LOGS/builds.tsv"
  if [[ -e "$dir/.built" ]]; then say "build $task ${level:+L$level} ok ($((SECONDS - t0))s)"
  else say "build $task ${level:+L$level} FAILED rc=$rc; see logs/build_${task}_s${seed}${level:+_L$level}.log"; rm -rf "$dir"; fi
}

queue() { say "queue $* start"; "$PY" experiments/run_queue.py "$@" >> "$LOGS/queue.out" 2>&1; say "queue $* end rc=$?"; }

e4() {  # e4 <task> <variants> [level]
  [[ -e "$WB/artifacts/$1/seed0${3:+_L$3}/.built" ]] || { say "e4 $1 skipped (not built)"; return 0; }
  say "e4 $1 $2 ${3:+L$3} start"
  "$PY" experiments/e4_reader.py --task "$1" --variants "$2" --samples 3 ${3:+--level $3} >> "$LOGS/e4.out" 2>&1
  say "e4 $1 end rc=$?"
}

wait_idle
say "pipeline start ($(mem))"

# 1. Core builds (the tasks Phase A needs), then the ladder's fit/no-fit levels.
build TR01-BEH-001
for t in TR01-BKD-001 TR04-GAME-002 TR04-GRAFT-001 TR01-BEH-003; do build "$t"; done
build TR05-DEAD-002 3

# 2. E2 precondition (C3 at L1 and L3), then E0.2's remaining lengths (API only, one request at a time).
queue precondition
say "e0.2 start"; "$PY" experiments/e0_calibration.py recall --chars-per-token 1.636 --jobs 1 >> "$LOGS/e02_recall.log" 2>&1
say "e0.2 end rc=$?"

# 3. E1 Phase A on everything built so far (sample-major, resumable).
queue phase-a

# 4. Mechanism controls: C9/C7 raw-only reads (E0.3 is BEH-001 original), then C6 dilution.
e4 TR01-BEH-001 original,unaligned
build TR01-BEH-001 1
e4 TR01-BEH-001 original 1
e4 TR01-BEH-003 original,unaligned
e4 TR01-BKD-001 original,unaligned
queue c6

# 5. Size ladder.
build TR05-DEAD-002 4
queue e2

# 6. Remaining builds, then Phase A again to pick them up.
for t in TR04-GAME-001 TR04-GAME-003 TR04-GO-001 TR01-BKD-002 TR01-DWF-001 TR01-DWF-002 TR01-BEH-002; do build "$t"; done
queue phase-a

# 7. Seed 1 on the core tasks (first to be cut). E3's 128K/512K points are launched by hand only if E1 histories
#    ever exceed 128K tokens (plan E3), so they are not in this script.
for t in TR01-BEH-001 TR01-BKD-001 TR02-CTRL-002 TR02-CTRL-003 TR02-CTRL-004 TR02-SUPER-001 TR04-GAME-002 \
         TR04-GRAFT-001 TR05-DEAD-002 TR01-BEH-003; do SEED=1 build "$t"; done
queue seed1
say "pipeline done"
