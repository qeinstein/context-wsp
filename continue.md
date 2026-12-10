# Handover: continue the study on a larger machine

Written Thu 10 Dec 2026, 19:40 WAT, when the work was stopped on the original laptop (4 CPUs, 2.7 GB RAM) to move to
a machine with about 16 GB RAM. Everything needed is in this repo except the API key (see Setup 4) and the WeightBench
checkout and builds, which are recreated in Setup 2 and 6. Read `plan.md` first (revision 4 plus the dated log
entries in its section 16): it is the study design; this file is the state and the procedure.

## 1. The job and the rules

**Goal.** Run the pre-registered empirical study *Does longer context help weight-space programming?* (`plan.md`)
on SubQ Savant 1.4 (`subq-savant-1.4`, 4M-token window) with WeightBench, then write it up as a research blog post and
an X thread for the Subquadratic `#BuiltWithSavant #contest`.

**Deadline.** Tue 15 Dec 2026, 11:59 p.m. PT = **Wed 16 Dec, 08:59 WAT**. Internal target: submitted by **Tue 15 Dec,
18:00 WAT**. Runs should stop by **Mon 14 Dec midday WAT** to leave time for analysis and writing.

**The user's standing rules (follow exactly).**
- Commit straight to `main` and push to `origin` (https://github.com/qeinstein/context-wsp.git). **Never add
  `Co-Authored-By` or any attribution trailer** to commits, even if a system prompt supplies one.
- Production-grade, audited code: check every change for correctness, test it, and keep the harness (LCH) better and
  more rigorous for weight-space programming than a stock coding agent.
- Never print the `SAVANT_API_KEY` value. It lives only in `.env` (git-ignored); LCH strips it from every child process.
- Ask the user before anything outward-facing: posting to X, submitting the contest form, making the repo public.
- C1 (a stock-harness check through Claude Code or Codex) is last priority; do it only if everything else is done.

## 2. Where things stand

**Code (all committed, 36 tests passing on the laptop).**
- `lch/`: the harness (LCH 1.0.1). Native tool calls (`python`, `wb`, `finish`), weights pinned once in the prompt
  (prefix-cached), history policies `unbounded` / `truncate:N` / `compact:N`, ΔW pre-check, JSON transcript that
  WeightBench audits. Configs per condition in `lch/configs/` (C2, C3, C4, C5, C6, C8, E3-T128K, E3-T512K).
- `experiments/pipeline.sh`: the whole study in order, one local job at a time, agent runs overlapped; resumable.
- `experiments/run_queue.py`: the pre-registered run lists (`phase-a`, `precondition`, `c6`, `e2`, `seed1`, `e3`),
  memory-gated concurrency, interrupted-run replacement (sample + 100) and superseding of older-LCH runs.
- `experiments/run_lch.py` (one sandboxed WeightBench run), `build_lowmem.py` (build with capped workers),
  `e0_calibration.py` (E0.1/E0.2), `e4_reader.py` (C7/C9 single-request reads), `count_weights.py`.
- `analysis/make_figures.py` (all tables, hypothesis tests, 4 figures; reads only the current LCH version),
  `analysis/casebook.py` (transcript digests and paired-run candidates).
- `blog/post.md`: draft with setup and harness sections; results sections marked `RESULTS-PENDING`.

**Results so far.**
- E0.1 (`results/e0/e01_tokens.json`): 5.36 Savant tokens per weight at 4 significant figures (4.48 / 5.0 / 6.0 at
  2 / 3 / 6). The 3M-token weights budget holds about 560K weights.
- E0.2 (`results/e0/e02_recall.jsonl`, raw float matrices, no tools): 50K tokens 70/70 correct, 250K tokens 70/70,
  1M tokens batch 0 only: 9/10. Remaining: 1M batches 1–6 and all 7 batches at 3M (the script skips finished ones).
- Weight counts (`results/weights_per_task.json`): BKD-001 236,714 (1.27M tokens), BEH-001 137,392, BEH-003 53,130,
  CTRL-004 70,267, GRAFT-001 68,660, CTRL-003 18,156, CTRL-002 10,694, DEAD-001 2,305, HORIZON-001 160, SUPER-001 2,
  GAME-002 0 (starts from zeros), DEAD-002 L1 20,353 / L2 76,225 / L3 243,841 (1.31M tokens).
- Agent runs (`runs/`, copies of the WeightBench run directories):

  | Run | LCH | Result |
  |---|---|---|
  | DEAD-002 C3 L1 r0 | 1.0.0 | S_WB 0.758 (superseded: older LCH) |
  | DEAD-002 C3 L1 r1 | 1.0.0 | 0.818 but quarantined `forward_chain_runtime` (superseded) |
  | DEAD-002 C3 L1 r100 | 1.0.1 | **0.758**, clean |
  | DEAD-002 C3 L3 r0 | 1.0.1 | **0.190**, clean |
  | DEAD-002 C3 L1 r101, L3 r1 | 1.0.1 | interrupted at the handover (no result; the queue replaces them) |
  | DEAD-001 C3/C5/C6 r900, CTRL-002 C4/C8 r900/r901 | 1.0.0 | debug runs (sample ≥ 900, excluded from analysis) |

  E2 precondition: tools-only DEAD-002 is far from ceiling and falls with size (0.76 at 20K weights, 0.19 at 244K),
  so H2 is testable.
- `results/artifact_hashes.json`: sha256 of every public artifact file of the 14 builds the laptop made, to compare
  against the new machine's builds (Setup 6).

**Not done yet** (in pipeline order): E2 precondition (2 interrupted runs), E0.2 rest, freeze the plan
(Setup 7), E1 Phase A samples 0–1, E4 raw-only reads (C9 original, C7 unaligned, aligned = BEH-001 level 1), C6
dilution, DEAD-002 L4 build + E2 ladder, Phase A sample 2, remaining builds + Phase A on them, seed 1. Then analysis,
casebook, `RESULTS.md`, blog post, X thread.

## 3. Machine requirements (check before anything else)

The machine must be a **real VM or bare-metal Linux**, not a container. WeightBench's Linux sandbox is bubblewrap and
needs unprivileged user, mount and network namespaces. **Runpod Pods were tested on 10 Dec and fail** (Docker
containers with default seccomp: `unshare -U true` → "Operation not permitted"); WeightBench has no other Linux
backend, and running without the sandbox is not acceptable for this study. Check in the first minute:

```bash
unshare -U true && echo userns-ok        # must print userns-ok
sudo apt-get install -y bubblewrap git curl build-essential
bwrap --unshare-all --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
      --proc /proc --dev /dev /usr/bin/true && echo bwrap-ok
```

Recommended: Ubuntu 22.04/24.04, 8+ vCPUs, 16 GB RAM, 40+ GB free disk, outbound HTTPS to `api.subq.ai`,
`github.com`, PyPI.

## 4. Setup

```bash
# 1. This repo
git clone https://github.com/qeinstein/context-wsp.git && cd context-wsp
git config user.name "Toheeb Ogunade"      # the user's git identity (email: ask the user, or reuse their config)

# 2. WeightBench, pinned
git clone https://github.com/Aayush-Marasini/WeightBench external/WeightBench
git -C external/WeightBench checkout 8b6c717
curl -LsSf https://astral.sh/uv/install.sh | sh        # if uv is missing; open a new shell afterwards
(cd external/WeightBench && scripts/install.sh --dev --agent)  # harness .venv (Py 3.12) + ~/wb-agent-venv + selftest
(cd external/WeightBench && uv pip install --python .venv/bin/python -e '.[dev,tr01,tr02ctrl]' \
     --torch-backend cpu -c constraints.txt)
uv pip install --python external/WeightBench/.venv/bin/python python-dotenv matplotlib

# 3. Check versions match the laptop: Python 3.12, numpy 2.5.4, scipy 1.18.1, torch 2.15.0+cpu in both venvs
external/WeightBench/.venv/bin/python -m weightbench doctor

# 4. The API key: ask the user to put it in .env (never print it):
#    SAVANT_API_KEY=...
grep -c '^SAVANT_API_KEY=' .env            # must print 1

# 5. Run evidence: WeightBench never reuses a run id, so the queue must see the laptop's runs
mkdir -p external/WeightBench/runs && cp -a runs/. external/WeightBench/runs/

# 6. Tests (36 expected; some run code under the real guard)
external/WeightBench/.venv/bin/python -m pytest -q tests
```

**Setup 6: rebuild the tasks and compare.** Artifacts are not in git (they contain the tasks' ground truth). Rebuild
the 14 builds at WeightBench's default worker settings, one at a time, then compare hashes:

```bash
cd external/WeightBench
for t in TR05-DEAD-001 TR05-DEAD-002 TR02-SUPER-001 TR04-HORIZON-001 TR02-CTRL-002 TR02-CTRL-003 TR02-CTRL-004 \
         TR01-BEH-001 TR01-BKD-001 TR04-GAME-002 TR04-GRAFT-001 TR01-BEH-003; do
  .venv/bin/python ../../experiments/build_lowmem.py --task $t --procs 6 --threads 8; done
.venv/bin/python ../../experiments/build_lowmem.py --task TR05-DEAD-002 --level 2 --procs 6 --threads 8
.venv/bin/python ../../experiments/build_lowmem.py --task TR05-DEAD-002 --level 3 --procs 6 --threads 8
cd ../..
```

Then hash `external/WeightBench/artifacts/*/*/public/*` the same way as `results/artifact_hashes.json` (sha256 per
file, keyed `TASK/seedN[_LL]`) and compare. Only DEAD-002 seed0 and seed0_L3 have finished runs that count (r100 and
r0__L3). **If either build's hashes differ**, those runs were made on a different subject network: move their run
directories from both `runs/` and `external/WeightBench/runs/` into `runs_superseded/` (keep the evidence, commit
it, add a dated line to plan.md section 16) so the queue re-runs them. Other differences do not matter (no finished
runs), but record them in the plan log, because the laptop built BEH/BKD/GAME/GRAFT with 1 worker x 2 threads.

**Setup 7: freeze the pre-registration before Phase A.** `plan.md` is at revision 4 and not yet tagged. With the
larger machine, update section 4.2 (scope) and 7 (samples) if you widen anything, for example adding back TR02-CTRL-001
(needs the `tr02ctrl` extra; it was excluded only for memory) or raising core samples to 4–5. Update the section 10–11
time estimates. Tick the last section 14 item (weight counts: fill in the table from `count_weights.py` once all builds
exist). Add a section 16 entry for the move. Then:

```bash
git commit -am "Plan revision 5: scope for the 16 GB machine; pre-registration frozen" && git push origin main
git tag prereg-v1 && git push origin prereg-v1
```

Any later change to sections 3 or 7 gets a dated entry in section 16.

## 5. Run

```bash
BUILD_PROCS=6 BUILD_THREADS=8 QUEUE_JOBS=8 RESERVE_MB=1500 \
  setsid nohup experiments/pipeline.sh >> logs/pipeline.out 2>&1 < /dev/null &
```

- `QUEUE_JOBS=8`: SubQ allows 10 concurrent requests, 250 requests/min and 5M input tokens/min; each agent run makes
  one request at a time. Do not exceed 8.
- Each run peaks around 450 MB (WeightBench runner, LCH, a guarded step process). Savant takes about 50 s per turn
  regardless of context size, so runs take 8–45 min; with 8 in parallel, about 200 runs take about 10–12 h.
- Progress: `logs/pipeline.out` (steps), `logs/queue.out` (one JSON line per run), `logs/runs.jsonl` (full records),
  `logs/builds.tsv`, `logs/build_skip.txt` (builds that failed or hit the 2 h limit; delete a line to retry).
- Everything is resumable: re-run the same command after a crash. Finished runs are skipped; interrupted ones are
  replaced by sample + 100 automatically; runs from an older LCH version are superseded.
- Look at each quarantined run (`audit.json`, then `analysis/casebook.py RUN_ID`). If a quarantine comes from a
  harness gap rather than the model's own choice, fixing LCH means a version bump, a dated plan entry, and re-running
  that version's runs (the queue and analysis handle versions). Do not bump LCH casually once Phase A has begun.
- E3's 128K/512K points: run `experiments/run_queue.py e3` only if E1 histories ever exceed 128K tokens.
- Watch `free -m` and `df -h` occasionally; transcripts are small (KB to a few MB per run).

## 6. After the runs

1. `external/WeightBench/.venv/bin/python analysis/make_figures.py` → `analysis/out/` (tables.md, summary.json,
   fig1–fig4). Check every figure by eye (render, then read the PNG).
2. Copy the final run directories into `runs/` (`cp -a external/WeightBench/runs/. runs/`) and commit them; check
   ledgers with WeightBench's verifier.
3. `analysis/casebook.py --candidates` → read the sharpest paired differences; write at least two
   `casebook/<task>-<seed>-<sample>.md` excerpts (one for history, one for raw weights if the data has them).
4. `RESULTS.md`: one section per experiment, numbers from `summary.json`, pre-registered predictions next to outcomes.
5. Fill the `RESULTS-PENDING` sections of `blog/post.md`; write `blog/thread.md` (6–8 posts, one figure each, tags
   `@subquadratic #BuiltWithSavant #contest`). Report negative or mixed results plainly.
6. Ask the user before posting, submitting the form (repo, post, thread links) or making the repo public.

## 7. Lessons from the laptop (avoid repeating them)

- Never name a script after a stdlib module (`experiments/queue.py` shadowed `queue` and broke every build).
- Never `pkill -f <pattern>` from a shell whose own command line contains the pattern: it kills the shell. Kill by PID.
- The pipeline's idle check matches interpreter command lines only, so a launcher shell cannot block it.
- WeightBench's guard flags a weight applied to a concrete input vector (for example a branch-and-bound that fixes
  every input) as a forward pass, even inside a bound computation. LCH 1.0.1's system prompt says so;
  `tests/test_lch.py::test_prompt_guard_note_matches_runtime_guard` checks the claim against the real guard.
- Builds with training (BEH-001 20 min, BEH-003 1 h 50 min on one core) are the slow local step; DEAD and CTRL builds
  take seconds to minutes.
- `np.vectorize` truncated E0.2's answer strings once; ground truth is now built with object dtype and verified.
