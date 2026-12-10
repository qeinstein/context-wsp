#!/usr/bin/env bash
# The whole study. Builds and other local jobs run strictly one at a time; agent-run queues overlap up to QUEUE_JOBS
# runs while at least RESERVE_MB stays free (experiments/run_queue.py). Defaults suit the 2.7 GB laptop the study
# started on; on a 16 GB / 8+ vCPU machine use, for example:
#   BUILD_PROCS=6 BUILD_THREADS=8 QUEUE_JOBS=8 RESERVE_MB=1500 experiments/pipeline.sh
#
#   Linux: setsid nohup experiments/pipeline.sh >> logs/pipeline.out 2>&1 < /dev/null &
#   macOS: nohup python3 -c 'import os,sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' \
#            experiments/pipeline.sh >> logs/pipeline.out 2>&1 < /dev/null &
#          (needs GNU `timeout`: brew install coreutils)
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
mem() {   # same estimate as run_queue.mem_available_mb
  if [[ $(uname -s) == Darwin ]]; then
    vm_stat | awk '/page size of/{ps=$8} /^Pages (free|inactive|speculative|purgeable):/{gsub(/\./,"",$NF); n+=$NF}
                   END{printf "%d MB available\n", n*ps/1048576}'
  else free -m | awk '/^Mem:/{print $7 " MB available"}'; fi
}
diskfree() { df -h "$ROOT" | awk 'NR==2{print $4}'; }
command -v timeout >/dev/null || { echo "GNU timeout missing (macOS: brew install coreutils)" >&2; exit 1; }

# Wait for anything this study started earlier (e.g. a build launched by hand) so two jobs never overlap.
wait_idle() {
  # Match interpreters only: a shell whose command line merely mentions these names must not block the pipeline.
  while pgrep -f "^[^ ]*python[0-9.]* [^ ]*(build_lowmem|e0_calibration|e4_reader|run_queue|queue)\.py|^[^ ]*python[0-9.]* [^ ]*/weightbench run|^[^ ]*/weightbench run" \
      >/dev/null; do sleep 30; done
}

BUILD_PROCS=${BUILD_PROCS:-1}       # WeightBench's own defaults are 6 workers x 8 threads
BUILD_THREADS=${BUILD_THREADS:-2}
QUEUE_JOBS=${QUEUE_JOBS:-2}         # SubQ allows 10 concurrent requests; keep <= 8
RESERVE_MB=${RESERVE_MB:-700}
SKIP="$LOGS/build_skip.txt"   # builds that failed or hit the time limit: not retried by later passes (delete a line to retry)
BUILD_TIMEOUT=${BUILD_TIMEOUT:-7200}

build() {  # build <task> [level]; SEED=1 build ... for another seed
  local task=$1 level=${2:-} seed=${SEED:-0} dir key
  dir="$WB/artifacts/$task/seed${seed}${level:+_L$level}"
  key="$task s$seed ${level:-default}"
  if [[ -e "$dir/.built" ]]; then say "build $task ${level:+L$level} already built"; return 0; fi
  if [[ -f "$SKIP" ]] && grep -qxF "$key" "$SKIP"; then say "build $task ${level:+L$level} skipped (in build_skip.txt)"; return 0; fi
  [[ -d "$dir" ]] && { say "removing partial build $dir"; rm -rf "$dir"; }
  say "build $task ${level:+L$level} start ($(mem), $(diskfree) disk free)"
  local t0=$SECONDS
  (cd "$WB" && OPENBLAS_NUM_THREADS=$BUILD_THREADS timeout --signal=TERM --kill-after=60 "$BUILD_TIMEOUT" "$PY" "$ROOT/experiments/build_lowmem.py" --task "$task" --seed "$seed" \
      --procs "$BUILD_PROCS" --threads "$BUILD_THREADS" ${level:+--level $level}) > "$LOGS/build_${task}_s${seed}${level:+_L$level}.log" 2>&1
  local rc=$?
  printf '%s\t%s\ts%s\t%s\t%s\trc=%s\n' "$(stamp)" "$task" "$seed" "${level:-default}" "$((SECONDS - t0))s" "$rc" >> "$LOGS/builds.tsv"
  if [[ -e "$dir/.built" ]]; then say "build $task ${level:+L$level} ok ($((SECONDS - t0))s)"
  else
    say "build $task ${level:+L$level} FAILED rc=$rc$([[ $rc == 124 ]] && echo " (time limit ${BUILD_TIMEOUT}s)"); see logs/build_${task}_s${seed}${level:+_L$level}.log"
    rm -rf "$dir"; echo "$key" >> "$SKIP"
  fi
}

queue() {
  say "queue $* start (jobs $QUEUE_JOBS, reserve ${RESERVE_MB} MB)"
  "$PY" experiments/run_queue.py "$@" --jobs "$QUEUE_JOBS" --reserve-mb "$RESERVE_MB" >> "$LOGS/queue.out" 2>&1
  say "queue $* end rc=$?"
}

e4() {  # e4 <task> <variants> [level]
  [[ -e "$WB/artifacts/$1/seed0${3:+_L$3}/.built" ]] || { say "e4 $1 skipped (not built)"; return 0; }
  say "e4 $1 $2 ${3:+L$3} start"
  "$PY" experiments/e4_reader.py --task "$1" --variants "$2" --samples 3 ${3:+--level $3} >> "$LOGS/e4.out" 2>&1
  say "e4 $1 end rc=$?"
}

wait_idle
say "pipeline start ($(mem); build ${BUILD_PROCS}x${BUILD_THREADS}, queue jobs $QUEUE_JOBS, reserve ${RESERVE_MB} MB)"

# 1. Core builds (the tasks Phase A needs), then the ladder's fit/no-fit levels.
build TR01-BEH-001
for t in TR01-BKD-001 TR04-GAME-002 TR04-GRAFT-001 TR01-BEH-003; do build "$t"; done
build TR05-DEAD-002 3

# 2. E2 precondition (C3 at L1 and L3), then E0.2's remaining lengths (API only, one request at a time).
queue precondition
say "e0.2 start"; "$PY" experiments/e0_calibration.py recall --chars-per-token 1.636 --jobs 1 >> "$LOGS/e02_recall.log" 2>&1
say "e0.2 end rc=$?"

# 3. E1 Phase A, samples 0 and 1 (sample-major, resumable).
queue phase-a --samples 0,1

# 4. The never-cut controls before Phase A's third and fourth samples: C9/C7 raw-only reads (E0.3 is BEH-001 original),
#    C6 dilution, then the E2 size ladder.
e4 TR01-BEH-001 original,unaligned
build TR01-BEH-001 1
e4 TR01-BEH-001 original 1
e4 TR01-BEH-003 original,unaligned
e4 TR01-BKD-001 original,unaligned
queue c6
build TR05-DEAD-002 4
queue e2

# 5. Phase A, third and fourth core samples.
queue phase-a --samples 2,3

# 6. Remaining builds, then Phase A again to pick them up.
for t in TR04-GAME-001 TR04-GAME-003 TR04-GO-001 TR01-BKD-002 TR01-DWF-001 TR01-DWF-002 TR01-BEH-002 TR02-CTRL-001; do build "$t"; done
queue phase-a

# 7. Seed 1 on the core tasks (first to be cut). E3's 128K/512K points are launched by hand only if E1 histories
#    ever exceed 128K tokens (plan E3), so they are not in this script.
for t in TR01-BEH-001 TR01-BKD-001 TR02-CTRL-002 TR02-CTRL-003 TR02-CTRL-004 TR02-SUPER-001 TR04-GAME-002 \
         TR04-GRAFT-001 TR05-DEAD-002 TR01-BEH-003; do SEED=1 build "$t"; done
queue seed1
say "pipeline done"
