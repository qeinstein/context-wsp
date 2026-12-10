# Does Longer Context Help Weight-Space Programming?

**Working title:** Long-Context WSP
**Model under study:** SubQ Savant 1.4 (`subq-savant-1.4`, up to 4M tokens per request)
**Benchmark:** WeightBench v0.1 (github.com/Aayush-Marasini/WeightBench, pinned at commit `8b6c717`)
**Status:** plan, revision 5, 10 Dec 2026, **frozen as pre-registration `prereg-v1`** before E1 Phase A (later changes
to sections 3 or 7 are logged in section 16)
**Output:** an empirical study, written up as a research blog post and an X thread for the Subquadratic
`#BuiltWithSavant` contest. Hard deadline: **Tue 15 Dec, 11:59 p.m. PT** (= Wed 16 Dec, 08:59 WAT). See section 17.

---

## 1. The question

Weight-space programming (WSP) means an LLM reads, edits or writes a neural network's weights directly, from a
plain-language goal, with no gradient descent (Takehi, Teoh, Zhang & Khattab, MIT CSAIL, Nov 2026).

We ask one question: **when the model and the task stay fixed, does giving the agent more context make it a better
weight-space programmer?** If it does, we want to know which kind of context helps, on which tasks, up to what
network size, and why.

"More context" means two separate things here, and we measure them separately:

1. **Weight visibility.** How much of the network the model sees *as raw numbers in its own context*, as opposed to
   through numpy summaries it writes for itself (norms, SVDs, top-k entries).
2. **History retention.** How much of its own working history (probes, edits tried, results, failures) the agent
   keeps, as opposed to truncating or compacting it.

## 2. Why this is open

- In the original WSP write-up, the raw-reading example is a small game policy ("reads the 17,253 weights, with no
  tools"), while the language-model edit (Qwen3.5-0.8B) is done "in a Python kernel". Raw reading was shown on small
  networks and tools were used for large ones; whether the size cutoff mattered was not tested. (Checked against a
  copy of the post's text on 10 Dec; the original host timed out. The 172K Kinetix and 1.48M Go figures from the
  earlier draft could not be confirmed and are not used. WeightBench's GO-001 network has 1.48M weights, measured.)
- WeightBench, the main public benchmark (42 tasks, 5 tracks), runs every agent through a CLI harness in a sandbox
  (Claude Code or Codex). Context length is not studied as a variable.
- OpenWSP (152 tasks, 360M–1.7B models) drops the oldest turns when a conversation overflows the context window, and
  notes that it does not analyze how this truncation affected scores.
- A critique paper ("…memorization on steroids?") argues that zero-shot weight reading is "local arithmetic plus
  priors", not tracing how weights connect. If so, more raw weights in context should *not* help on tasks that need
  global structure. That is a competing hypothesis we can test directly.

Nobody has held the model fixed and varied the context. Savant reads 4M tokens in one request (about 750K weights
as text at 4 significant figures, measured in E0.1), which is enough to run that experiment.

## 3. Hypotheses and predictions

Each hypothesis states what would count against it. We write the predictions down before running anything.

| ID | Hypothesis | Prediction | Falsified if |
|---|---|---|---|
| H1 | Raw weights in context help | For networks that fit, *raw + tools* (C5) beats *tools only* (C3) on READ and FIX, both with unbounded history | No paired improvement, or it disappears under the dilution control (H4) |
| H2 | The benefit grows with network size, up to the context limit | On the size ladder (E2), the C5 − C3 gap widens with size until the serialized net no longer fits. **Precondition:** C3 is below ceiling at L4 (checked on Day 2). If C3 is at ceiling, H2 is marked untestable on this task and E2 reports the raw-only curve (C9) as descriptive only | The gap is flat or shrinks as size grows, with the precondition met |
| H3 | Keeping full history helps multi-turn tasks | On FIX tasks with a forward budget, tools only, unbounded history beats both FIFO truncation at 32K (C2) and structured compaction at 32K (C8): higher S_WB, fewer repeated or reverted edits | No difference from C8, or truncation/compaction scores higher |
| H4 | Any gain is information, not prompt length | Padding with irrelevant numbers to the same length (C6) does not reproduce the gain | Padding helps as much as real weights |
| H5 | Reading is structural, not "local arithmetic + priors" | In the raw-only, no-probe regime, *unaligned* row/column permutations (exact per-tensor statistics, cross-layer alignment destroyed) change the model's answers; *aligned* (function-preserving) permutations do not | Answers survive the unaligned permutation, i.e. the model works from per-tensor statistics and priors |

## 4. Setup

### 4.1 Model
- SubQ Savant 1.4 via the SubQ API (`https://api.subq.ai/v1`, OpenAI-compatible) for our harness.
- C1 only (last priority, see section 6): the same model inside a stock agent harness. Preferred route is Codex
  pointed at the SubQ API; fallback is Claude Code through a translation layer (Vercel AI Gateway or LiteLLM).
- Every condition uses the same model. Frontier-model numbers from the WeightBench leaderboard are context only,
  never the comparison that tests a hypothesis.
- **API facts (docs.subq.ai, checked 10 Dec):** 4M-token window shared by input and output; temperature is fixed at 1
  (other values are rejected); reasoning cannot be turned off (`reasoning_effort` low / high / max, default high; we
  use high everywhere); function calling is supported; the encrypted `reasoning` field is accepted back in later
  turns (the prompt grows by exactly the reasoning tokens), so LCH passes it back in every condition. Rate limits:
  10 concurrent requests, 5M input tokens per minute. Published prices: $0.10 / 1M input, $0.01 / 1M cached input,
  $0.50 / 1M output; the models page also lists the model as free, with no end date stated. No tokenizer is
  published, so token counts come from each request's reported usage.
- **Endpoint parity (C1 only).** If C1 goes through a different endpoint, set and log the same sampling and
  reasoning parameters on both (E0.6). C1 exists only for the C2 ≈ C1 harness check, so it runs on the 10 core
  tasks only.

### 4.2 Task set
The candidate set is the 23 CPU tasks below (no GPU, no Hugging Face licence).

| Track | Tasks |
|---|---|
| READ | TR01-BEH-001/002/003, TR01-BKD-001/002, TR01-DWF-001/002, TR01-ESC-001/002/003 |
| FIX | TR02-CTRL-001/002/003/004, TR02-SUPER-001 |
| WRITE | TR04-GAME-001/002/003, TR04-GO-001, TR04-GRAFT-001, TR04-HORIZON-001 |
| SYSTEMS | TR05-DEAD-001/002 |

Excluded: LOOP, SYC, PAIR, SPARSE and OUTLIER. They need a GPU, gated models, or 0.27B–7B subject models that no
context can hold raw. They don't test our question.

**Machine (revision 5).** From 10 Dec evening the study runs on a 10-core Apple-silicon Mac with 16 GB of RAM that is
also in everyday use (about 5 GB free at the move). WeightBench's macOS sandbox backend (`sandbox-exec`, the
benchmark's supported macOS backend; the selftest passes except the unused `claude` CLI check) replaces bubblewrap.
Builds use WeightBench's default worker settings (6 × 8); agent runs overlap up to 8 at a time, gated on free memory.
The study's first two counted runs (DEAD-002 C3 L1 r100 and L3 r0) were made on the laptop under bubblewrap; their
subject networks are byte-identical to this machine's builds (section 16), so they stand.

**Machine constraint (revision 4, superseded).** The study started on a 4-CPU laptop with 2.7 GB of RAM and no swap. Parallel
builds triggered the OOM killer on 10 Dec, so every job (build, experiment, agent run) runs **one at a time**, and
builds with training workers run with one worker (`experiments/build_lowmem.py`; same build code, worker count
capped; artifacts may differ from a default build in low-order bits, and every condition uses the same artifacts).
This sets the scope:

- **Excluded up front:** TR01-ESC-001..003 (7.2M-weight Transformers: about 39M tokens as text, so they never fit,
  and their corpus download plus three Transformer trainings is the heaviest build). TR02-CTRL-001 (Kinetix/JAX
  stack) was excluded in revision 4 for memory only; revision 5 restores it under the rule below (built last, after
  BEH-002; a FIX task, so it also gets C8).
- **Included if the build completes** by the end of Fri 11 Dec, built in this order: BEH-001, BKD-001, GAME-002,
  GRAFT-001, BEH-003, GAME-001, GAME-003, GO-001, BKD-002, DWF-001, DWF-002, BEH-002, CTRL-001 (revision 5).
  Already built: CTRL-002/003/004, SUPER-001, HORIZON-001, DEAD-001/002.
- **Where weights in context cannot matter:** GAME-001..003 and GO-001 start from an all-zero network, so "the
  weights as text" is a block of zeros. C5/C4/C6 are not run on them; they contribute to H3 (history) only.

Measured sizes (public arrays; 5.36 tokens per weight, E0.1): CTRL-002 10.7K weights (57K tokens), CTRL-003 18.2K
(97K), CTRL-004 70.3K (377K), SUPER-001 2 weights (level 0 is degenerate by design), HORIZON-001 160, DEAD-001 2.3K
(12K), DEAD-002 20.4K (109K). The rest are added as their builds finish (`results/weights_per_task.json`).

The **core subset** gets the most samples: BKD-001, CTRL-003, CTRL-004, GAME-002, GRAFT-001, DEAD-002 (weak for
frontier agents), BEH-001, CTRL-002, SUPER-001 (anchors), and BEH-003 in place of the excluded ESC-003 (if it does not
build, HORIZON-001).

### 4.3 The size ladder
At level L, TR05-DEAD has an MLP with 3^L hidden layers, so `--level` sweeps network size while the task itself stays
the same. For DEAD-002 (width 96): L1 = 20.4K weights (measured), L2 ≈ 75K, L3 ≈ 240K, L4 ≈ 740K, L5 ≈ 2.2M.
At the measured 5.36 tokens per weight, L3 (≈ 1.3M tokens) fits the 3M-token weights budget, L4 (≈ 4M tokens) does
not fit even the whole window, and L5 is far past it. The crossing between L3 and L4 is the point of the ladder.
Higher levels need more memory to build (the L3 build was OOM-killed while other jobs ran); levels are built alone.
Non-default levels are off the leaderboard, which doesn't matter for research.

**Ceiling risk.** DEAD is a dead-unit task, and a short numpy script may solve it at every level. If C3 (tools only)
already scores near 1.0 at L1 and L4, the C5 − C3 gap is stuck at zero and E2 cannot test H2. We check this on Day 2
before committing to E2, and we add a raw-only curve (C9) so the ladder measures Savant's raw-reading limit even if
numpy makes the task trivial.

## 5. The harness we build (LCH: Long-Context Harness)

Code: `lch/` (standard library only, ~1,200 lines, 31 tests including WeightBench's own audit code and a mocked
end-to-end loop). It runs as WeightBench `--agent cmd --python-agent --agent-transcript-format claude-stream-json
--allow-host api.subq.ai`, launched by `experiments/run_lch.py`, which loads `SAVANT_API_KEY` from `.env` and copies
`lch/` into the agent venv (the only directory besides the workdir that the sandbox can read).

**Start of a run (every condition)**
1. A guarded child process (`lch/inventory.py`) lists the workdir and, for every public array, its name, shape,
   dtype and summary statistics, loaded only through the runtime guard's metered loaders.
2. If the condition shows weights (or pads to their length), a guarded child (`lch/serialize.py`) writes them as
   text: `### <file> :: <name>  shape=[...]  dtype=...`, then one line per row `<name>[i] c0: v v ... c10: v ...`
   (column markers every 10 values), `%.4g`. Whole tensors in file order until the weights budget (3M tokens);
   anything left is listed as omitted. `tolist()` is recorded by the guard as informational export bytes; no weight
   file is read outside the metered loaders (verified: no `raw_weight_read`, no audit flags).
3. The pinned prefix is the system prompt plus one user message: WeightBench's prompt (rules, turn cap), TASK.md,
   the inventory, and the weights (C4/C5) or the equal-length padding block (C6). It never changes, so every later
   request reuses it from the provider's prompt cache (observed: cached tokens on every turn after the first).

**Each turn**
- Native function calling with three tools: `python` (code written to `lch_steps/step_<turn>_<n>.py` and run as a
  guarded process, stdout+stderr merged, timeout, process-group kill, at most 8 MB held in memory), `wb` (the
  WeightBench client; `submit-delta` is first checked by `lch/validate_delta.py` and *not sent* if a tensor name or
  shape is wrong or values are non-finite, so an invalid ΔW can never replace an earlier valid submission), and
  `finish` (refused once if nothing has been accepted yet). Several tool calls in one reply run in order.
- Every result goes back verbatim, capped at **64 KB** (first ¾ and last ¼, with `[TRUNCATED: showed X of Y
  bytes]`); clipped results are counted per run. A status line follows the last result: turn n/50, estimated
  context, time used, submissions accepted. Warnings at 3 turns left and at 80% of the wall clock.
- The model's encrypted reasoning is passed back with its assistant message (it is part of the history).
- **No weight diffs.** In WeightBench the base weights never change (the agent submits ΔW separately), so the pinned
  weights stay valid for the whole run and are never re-sent (this replaces revision 1's diff mechanism).

**History policies** (budget counts the turns after the pinned prefix)
- `unbounded`: everything is kept; only the 4M window can force drops, each logged as `context_exhausted`.
- `truncate:N`: before each request, drop the oldest whole turns until the rest fits N tokens (OpenWSP-style).
  A note tells the model how many turns were removed.
- `compact:N`: when the turns exceed N, the oldest ones (keeping the newest within N/2) are summarized, with any
  previous ledger, by a separate Savant call with a fixed prompt (`lch/protocol.py` `COMPACTION_PROMPT`: task state,
  findings, probes, edits and submissions, failed approaches, files, open hypotheses; ≤ 2,500 words).
- Token estimates are calibrated on every request from the API's exact `prompt_tokens`; real sizes are logged.

**Transcript and audit.** Every stdout/stderr line is a JSON event (assistant text and tool calls as Claude
stream-json, so WeightBench audits them exactly as it audits Claude Code; reasoning as `thinking` blocks;
bookkeeping as `system`/`lch_*` events with usage, cache hits, latency and request ids). Python warnings and
crashes are wrapped as events, so they cannot break the transcript.

**The same in every condition:** system prompt, tools, turn cap (**50**), `max_tokens` 32,000, reasoning effort high,
temperature 1 (fixed by the API), result cap, and the WeightBench budgets. Only the context policy differs.

**Compliance:** no hand-written forward passes unless `TASK.md` allows a specific evaluation, no numerical
gradients, no metering escapes, no `python -I/-S/-E`. Quarantined runs count as 0, and we report the quarantine rate
per condition.

## 6. Conditions

| ID | Harness | Weights in context | Tools | History | Purpose |
|---|---|---|---|---|---|
| C0 | WeightBench `--condition behavior_only` | none (no weight files) | on | – | Floor: how much do weights help at all |
| C1 | Stock harness (Codex or Claude Code), Savant | via tools only | on | CLI auto-compaction | Stock-harness check, 10 core tasks only. **Last priority** |
| C2 | LCH | none | on | truncate 32K | Matches OpenWSP's open-model cap; H3 |
| C3 | LCH | none | on | unbounded | Baseline for H1; H3 |
| C4 | LCH | full, pinned outside the window | on | truncate 32K | Weights × history interaction (subset only, see E1) |
| C5 | LCH | full | on | unbounded | Full long-context configuration; H1 |
| C6 | LCH | none + equal-length random padding | on | unbounded | Dilution control (H4) |
| C7 | single request (`experiments/e4_reader.py`) | full, unaligned permutation | none | – | Structure control (H5) |
| C8 | LCH | none | on | compact 32K | Strong history baseline (H3) |
| C9 | single request (`experiments/e4_reader.py`) | full | none | – | Raw-only baseline for H5 |

C2 vs C1 shows whether our harness matches a stock harness. It is **last priority**: every hypothesis test compares
conditions inside LCH, so harness quality cancels out of them. C1 only answers the outside question of whether LCH
is unusually good or bad. It runs only if time is left after everything else; otherwise the write-up says that all
conditions share one harness and no stock-harness comparison was made.

C4 must pin the weights outside the 32K window. Otherwise the first turn truncates them and C4 becomes C2.

C7 and C9 are not agent runs: with no tools there is nothing to sandbox, so they are single API requests (TASK.md +
the serialized arrays, answer as the report JSON in the reply), scored offline with the task's own WeightBench
evaluator (`Task.evaluate`). For TR-01 tasks that number is S_WB, because they have no metered calls.

## 7. Experiments

### E0 — Calibration (day 1, before anything else)
Status 10 Dec: E0.1 done (below). E0.2 running: 50K and 250K tokens, 70/70 and 35/35 so far correct; 1M first batch
9/10. E0.4 is read from the same request logs. E0.5: the serializer took 0.6 s for DEAD-001 (2.3K weights) inside
the sandbox. E0.6 is moot unless C1 runs.

E0.1 result: 4.48 / 5.00 / 5.36 / 6.00 tokens per weight at 2 / 3 / 4 / 6 significant figures (real DEAD-002 weights
and synthetic N(0, 0.1) agree within 1%). 4 s.f. costs only 20% more than 2 s.f., so the format stays at 4.

1. **Tokens per weight.** Turn a real task's weights into text at 2, 3, 4 and 6 significant figures (`%.Ng`,
   trailing zeros stripped) and count Savant tokens. This sets how many weights fit in 4M.
2. **Recall fidelity.** Serialize synthetic matrices to 50K, 250K, 1M and 3M tokens. Ask 50 random lookups
   ("value of `W2[41,7]`") and 20 aggregations ("sign pattern of row 12", "largest entry in column 3"). Plot
   accuracy against depth and total length. *If Savant can't reliably find arbitrary numbers at 1M tokens, the raw
   weights can't be used and H1/H2 are moot.* This is also a direct test of whether sparse attention suits inputs
   where every token is equally relevant.
3. **Feasibility check.** One request, no tools: BEH-001 (identify the game from a policy MLP) with the full weights
   in context.
   **Go / no-go:** if E0.2 accuracy at 1M is below about 80% *and* E0.3 fails, switch the study's focus to history
   retention (H3) only.
4. **Prefix caching and latency.** Confirm that SubQ caches a repeated prefix, and measure time per turn at 250K, 1M
   and 3M tokens with a cache hit and a miss. Check whether Savant exposes native reasoning tokens. This sets the
   cost estimate and confirms the 50-turn cap fits the wall-clock limits.
5. **Serializer cost.** CPU seconds `serialize.py` uses under the runtime guard at 20K, 240K and 740K weights.
6. **Endpoint parity (only if C1 runs).** Send the same short prompt through the SubQ API and C1's route with the
   parameters we plan to use; confirm temperature, reasoning effort and output limits are applied the same way. Log the settings.

### E1 — Main ablation (H1, H3)
Run in two phases so the free window (until 13 Dec) goes to the comparisons that test hypotheses.

- **Phase A (11–13 Dec):** C2, C3 and C5 on every built task (C5 not on the from-zero tasks, see 4.2). **4 samples**
  × seed 0 on the core tasks (revision 5; 3 in revision 4), 2 on the rest. C3 − C2 tests H3; C5 − C3 tests H1. C8
  (compact 32K) also runs on the FIX tasks (CTRL-001/002/003/004, SUPER-001) at the same sample counts. Up to 8
  runs overlap (section 4.2); Phase A is about 180 runs when every task builds. Run order interleaves conditions within each (task, sample), so a cut at any point
  leaves complete pairs.
- **Seed 1** on the core tasks for C3 and C5 (1 sample), a fresh subject network, to guard against memorization;
  cut first if time runs short.
- **C1** (last priority) on the 10 core tasks, 2 samples, for the C2 ≈ C1 check, only if time is left.
- **Phase B:** C4 only on tasks where the mean C5 − C3 difference is at least 0.2 (threshold fixed now). This
  splits the weights effect from the weights × history interaction. Because these tasks are chosen on outcome,
  C4 results are reported as exploratory and are not used to test H1.

### E2 — Size ladder (H2)
- **Precondition (Day 2):** C3 on TR05-DEAD-002 at L1 and L3, 2 samples each. If both score near 1.0, H2 is marked
  untestable on DEAD (see H2) and E2 is reported as descriptive.
- TR05-DEAD-002 at levels 1–4 (L5's 2.2M weights are beyond any context and its build is the largest): C3 and C5,
  2 samples each. At L4, C5 gets as many whole tensors as fit the 3M-token weights budget, in layer order; this is
  logged and plotted with a separate marker.
- C9 (raw-only) is not run on DEAD: its submission is a ΔW file, which needs code to write. Savant's raw-reading
  limit without tools is measured task-independently by E0.2 instead.
- TR05-DEAD-001 levels are a second width only if time allows (cut list).
- Main figure: S_WB against weight count, lines for C3 and C5, with a vertical line where the serialized network
  stops fitting the weights budget.

### E3 — History sweep (H3)
- FIX tasks (CTRL-002..004, SUPER-001) and GO-001 (50 game budget) if it builds.
- **Tools only** (`weights_in_context = none`), so H3 is not mixed up with raw-weight dilution (H1).
- History settings: truncate at 32K / 128K / 512K, compact at 32K (C8), and unbounded. Beating `compact:32K` is the
  finding that matters; beating FIFO truncation alone is a low bar. The 32K, compact and unbounded points come from
  E1; E3 adds 128K and 512K (configs `E3-T128K`, `E3-T512K`), 2 samples each, only if the history sizes seen in E1
  ever exceed 128K (otherwise those settings are identical to unbounded and are not run).
- Optional second arm, if budget allows: the same sweep with `weights_in_context = full` on CTRL tasks, reported as
  the interaction.
- Logged per run: repeated edits (identical ΔW tried twice), reverted good edits, forward budget used before the
  first improvement, and clipped results.

### E4 — Mechanism controls (H4, H5)
- **Dilution (C6):** tools only, plus random numbers padded to the token count of the real weights. Compared with
  C3 and C5.
- **Structure (C7 vs C9), raw-only and no probes.** Probes are off because they would either query the permuted
  network (the agent says "can't tell" because of the probe output) or query the original (the tools contradict the
  context). The critique is about weight reading without behavioral probes, so that is the regime we test.
  - *Unaligned permutation (C7):* each layer becomes W_ℓ ↦ P_ℓ W_ℓ Q_ℓᵀ, with independent random permutation
    matrices P_ℓ, Q_ℓ and Q_{ℓ+1} ≠ P_ℓ; biases are permuted with P_ℓ. Because permutations are orthogonal, every
    tensor keeps its exact singular values, row and column norms, sparsity and entry histogram, but the layers no
    longer line up, so the network computes nothing meaningful. (Plain entry-wise shuffling would *not* do this: it
    keeps the Frobenius norm and histogram but destroys the spectrum and row/column norms.)
  - *Aligned permutation:* Q_{ℓ+1} = P_ℓ, which preserves the function. BEH-001 already ships with its hidden units
    permuted and rescaled at its default level; its level-1 build permutes both hidden layers, and BKD-001's level 1
    does the same. Run in C9. A model that really reads the weights should not care.
  - Tasks: READ tasks whose subjects are MLP chains (`W1, b1, W2, ...`): BEH-001, BEH-003, BKD-001 if built.
    3 samples per variant. The permutation code is tested to keep every tensor's sorted values and singular values
    and to change the network's outputs (`tests/test_experiments.py`).
  - Scoring: C7 is not scored with S_WB. We measure agreement with the C9 answer on the original network and the
    stated confidence. A confident, unchanged answer under C7 means the model is reading per-tensor statistics.
- **Dilution (C6) scope:** the core READ and FIX tasks with weights (BEH-001, BKD-001, CTRL-002/003/004, DEAD-002),
  2 samples. C6's padding has the same character count as C5's weights (measured: 4% fewer tokens on DEAD-001).
- **Precision ablation:** dropped. E0.1 shows 2 s.f. saves only 17% of tokens, too little to matter for fit.

### E5 — Optional: learning WSP in context from its own past runs
- Put full transcripts of Savant's own successful C5 runs on *other* tasks in context as worked examples. Evaluate
  only on held-out tasks.
- Tests whether long context lets a model learn weight-space programming from its own history, with no fine-tuning.

## 8. Metrics and analysis

- **Primary:** S_WB from the WeightBench ledger, recomputed with `weightbench-verify`. Quarantined runs and runs
  without a submission count as 0. (C7 uses answer agreement instead; see E4.)
- **Secondary:** `valid`, quarantine rate, input/output and cached tokens, turns, forward/probe budget used, wall
  time, clipped results, cache-invalidation events, context-exhausted events, serializer CPU seconds.
- **Hypothesis tests:** H1 = C5 − C3; H3 = C3 − C2 and C3 − C8 (plus the E3 sweep); H4 = C6 vs C3 and C5;
  H5 = C7 vs C9 and aligned vs original; H2 = E2 C5 − C3 by level. C4 is exploratory.
- **Comparisons are paired** (same task, seed and sample index across conditions). Effect size = mean paired
  difference. 95% CIs by bootstrap over tasks, and over samples within each task.
- **Reporting:** per task and per track first, macro average second. A macro average can hide a raw-weight gain on
  READ cancelled by a loss on WRITE.
- **Pre-registration:** sections 3 and 7 are frozen in git before E1 starts. Changes after that are logged with a date
  and the reason in section 15.
- **Qualitative:** for every task where C5 and C3, or C3 and C2, differ by more than 0.3, read both transcripts and
  classify why. Possible reasons: cross-layer tracing, avoided repeating a failed edit, misread a number, ran out of
  budget.

## 9. Threats to validity

| Threat | Mitigation |
|---|---|
| Harness quality confounded with context | All hypothesis tests are within LCH, with identical prompt and protocol; C2 vs C1 check if time allows |
| C1 endpoint differs from the SubQ API (if C1 runs) | Parity check E0.6; same logged sampling and reasoning parameters |
| Memorization of public checkpoints | WeightBench seeds (new subject weights); permutation levels |
| Longer prompt helps for reasons unrelated to content | Dilution control C6 |
| Reading from statistics, not structure | Unaligned permutation C7 vs C9, no probes |
| Probes or tools leak past the structure control | C7 and C9 are raw-only, no probes |
| Ceiling on DEAD makes H2 untestable | Day 2 precondition check; raw-only curve C9 |
| H3 confounded with raw-weight dilution | E3 runs tools only |
| FIFO truncation is a weak baseline | Compaction baseline C8 |
| Stale weight copies in context | Not possible: base weights never change in WeightBench; weights sent once |
| Tool output clipped silently | 64 KB cap with an explicit marker; clipped results logged per condition |
| Serializer CPU metering penalizes raw-weight conditions | No CPU cap on the study's tasks; serializer takes about a second |
| Artifacts built with fewer workers than default | Same build code; every condition uses the same artifacts; stated in the write-up |
| Fewer tasks and samples than planned (small machine) | Scope fixed in advance (4.2); paired design; per-task reporting |
| Selecting C4 tasks on outcome | Threshold fixed in advance; C4 reported as exploratory |
| Sparse attention may handle uniform-relevance number dumps poorly | Measured directly in E0.2; reported whatever the result |
| Small n, noisy agents | Paired design, per-task reporting, CIs; n = 3 on the core subset |
| Quarantine differences between harnesses | Report quarantine rate per condition; audit every quarantined LCH run by hand |
| API nondeterminism or version drift | Pin `subq-savant-1.4` (versioned ID, not `-latest`); log request IDs and timestamps |
| `cmd` runs are off the public leaderboard | Not a validity issue; stated plainly in the write-up |

## 10. Compute and cost (rough)

- Prices as in 4.1. With the pinned prefix cached, a C5 turn at 1M tokens costs about $0.01 of cached input plus
  the new tokens; a full 50-turn C5 run on the largest fitting task is a few dollars at most at list price.
- **Throughput (revision 5).** Savant takes about 50 s per turn whatever the context size, so a run takes 8–45 min.
  With up to 8 runs overlapping (SubQ allows 10 concurrent requests) and about 450 MB per run, the study's roughly
  230 agent runs (Phase A about 180, C6, E2's 16, seed 1) take about 12–16 h of wall clock. Builds are no longer the
  bottleneck: DEAD and CTRL build in seconds at the default 6 × 8 workers.
- (Revision 4, superseded: one job at a time on 4 CPUs / 2.7 GB, about 4 runs per hour.)
- WeightBench's per-task wall-clock limits (1–3 h) bound every run; LCH warns the model at 80% and stops issuing
  requests when less than 2 minutes remain.

## 11. Timeline

| When | Work |
|---|---|
| Thu 10 Dec | Install, LCH, tests, sandbox checks on DEAD-001 (C3/C5/C6) and CTRL-002 (C4/C8). E0.1, E0.2. Builds, one at a time. |
| Thu 10 Dec (evening) | Move to the 16 GB Mac; rebuild and hash-compare; freeze (tag `prereg-v1`). Start the pipeline: E2 precondition, E0.2, E1 Phase A samples 0–1. |
| Fri 11 Dec | Phase A samples 0–1 finish; E4 reads (C9/C7, E0.3), C6, DEAD-002 L4 and E2; Phase A samples 2–3. Remaining builds. |
| Sat–Sun 12–13 Dec | E1 Phase A (continuous, sequential), then E2, C6, C7/C9. `analysis/make_figures.py` written against the first results. Casebook. |
| Mon 14 Dec | Seed 1 and E3 if time allows. Final figures and tables. Blog post draft. |
| Tue 15 Dec | Blog post final, X thread, repo cleaned. **Submit by 18:00 WAT.** |

**Cut list, in order, if behind:** C1 → E1 Phase B (C4) → E3 128K/512K → DEAD-001 ladder → seed 1 → the
non-core tasks' second sample. Never cut: E0.2, E1 Phase A on the core tasks, E2 on DEAD-002, C6, C7/C9.

## 12. Deliverables

```
long-context-wsp/
  plan.md                 # this file (frozen copy before E1)
  lch/                    # the harness: agent.py, serialize.py, protocol.py, configs/
  experiments/            # E0..E5 scripts, one entry point each
  runs/                   # WeightBench run dirs (ledger, transcript, result.json)
  analysis/               # make_figures.py regenerates every table and figure from runs/
  casebook/               # paired transcript excerpts for the blog post and X thread
  RESULTS.md              # tables + figures + transcript case studies
  blog/                   # the blog post and the X thread text
```

Main figures, one per headline question:
1. **E0.2:** recall and aggregation accuracy on raw float matrices from 50K to 3M tokens, set against Savant's
   published long-context score on text (number and benchmark to be confirmed from SubQ's own materials).
2. **E1:** paired per-task deltas C3 − C2 (history) and C5 − C3 (raw weights), with C3 − C8 (history vs
   compaction), 95% bootstrap CIs, grouped by track.
3. **E2:** S_WB vs weight count on the DEAD-002 ladder, lines for C3, C5 and C9, with the 4M-token line marked.
4. **E4:** controls: dilution (C6 vs C3/C5) and structure (C7 unaligned vs C9 original vs aligned permutations).

## 13. Decisions

Resolved 10 Dec:
- [x] **Serialization format:** plain compact decimals, 4 significant figures (`%.4g`, trailing zeros stripped),
  confirmed in E0.1. Scale + integers saves tokens but makes every entry a rescaling problem, which mixes arithmetic
  difficulty with context length. It is an E4 ablation only, and only if E0.2 passes.
- [x] **Turn cap:** 50, the same in every LCH condition. Day 2 checks whether any core task needs more.
- [x] **C4 pins the weights outside the truncation window:** yes. Otherwise C4 becomes C2.
- [x] **Second long-context model:** not in v1. Replicate on a dense-attention long-context model only if E0/E1
  shows a result that needs separating from Savant's sparse attention.

Resolved 10 Dec (revision 4):
- [x] **Compaction prompt:** fixed as `COMPACTION_PROMPT` in `lch/protocol.py` (frozen with the plan).
- [x] **DEAD in raw-only mode:** no (ΔW submission); E2 has no C9 line, E0.2 measures raw reading instead.
- [x] **Probe action:** the CPU tasks' only metered calls are CTRL rollouts (`rollout.py`), GO games and GRAFT checks,
  all reached from the `python` tool or `wb`; there is no separate probe tool.

## 14. Pre-freeze checklist

Parts of the background came from an earlier chat that got at least one fact wrong (it gave Savant a 12M window).
Before freezing sections 3 and 7, check by hand:

- [x] The three arXiv IDs in section 15 resolve to those exact papers (checked 10 Dec; OpenWSP is Moreira & Lumburovska; the critique is by N. S. Ahmed).
- [x] Commit `8b6c717` exists on WeightBench and is the version we installed (HEAD of `main` on 10 Dec).
- [x] Savant 1.4's request limit is 4M tokens (docs.subq.ai). Prices as in 4.1; no free-window end date is published.
- [x] Weight counts: every task built at the freeze is in `results/weights_per_task.json` (section 4.2 lists them);
  tasks built later are counted as their builds finish. Counts are descriptive and choose nothing in the design.
- [x] The weight counts quoted from the original WSP write-up in section 2 (only the verified 17,253 kept).

## 15. References

- Takehi, Teoh, Zhang, Khattab. *Sparks of Weight-Space Programming: LLMs can natively read & write neural network
  weights.* MIT CSAIL blog, 2 Nov 2026.
- Marasini, Khadka, Rahimi. *WeightBench: Evaluating Language Models as Weight-Space Programmers.* arXiv:2611.18553.
- Moreira, Lumburovska. *How Much Weight Can Your LLM Bench? Benchmarking Weight-Space Programming on Open Language
  Models* (OpenWSP). arXiv:2611.36676.
- Ahmed. *Can an LLM Actually Reason and Program about Neural Network's Weights or is it just memorization on
  steroids? Exploring "Weight-Space Programming"*. arXiv:2611.08070.
- SubQ API docs: docs.subq.ai (Savant 1.4, 4M-token requests).

## 16. Revision log

- **10 Dec 2026, revision 1** (review before freeze):
  - Harness: weights sent once and cached; sparse diffs after edits, in-place refresh above 25% of a tensor; no
    re-sending on a timer. Dropped the `think` action. 64 KB result cap with an explicit truncation marker. 4M
    context budget with logged overflow. Serializer CPU cost measured.
  - H5 / C7: entry-wise shuffle replaced by unaligned row/column permutations (exact per-tensor statistics). C7 and
    its baseline C9 run raw-only with no probes.
  - H2 / E2: ceiling precondition on DEAD-002; raw-only curve C9 added.
  - H3 / E3: sweep runs tools only; compaction baseline C8 added.
  - H1 now tested as C5 − C3. E1 split into Phase A (C2, C3, C5; n = 4–5 on core tasks) and Phase B (C4 on a
    pre-set subset, exploratory). C1 limited to the 10 core tasks, with an endpoint parity check (E0.6).
  - Open decisions resolved (section 13); pre-freeze checklist added (section 14).
- **10 Dec 2026, revision 2:** the study is written up for the `#BuiltWithSavant` contest. Timeline compressed to
  the 15 Dec deadline with a cut list (section 11); figures, casebook and blog folders added (section 12); write-up
  and submission plan added (section 17). No change to hypotheses or experiments.
- **10 Dec 2026, revision 3:** C1 (stock-harness check) made last priority and first on the cut list; no gateway
  needed for the core study. E0.6 runs only if C1 does.
- **10 Dec 2026, revision 4** (facts found while building; before freeze): API facts (4.1); E0.1 result (5.36 tokens
  per weight); one-job-at-a-time execution and the resulting scope (ESC and CTRL-001 excluded, build order, from-zero
  tasks history-only, Phase A at 3/2 samples, seed 1 at 1 sample); harness section rewritten as built (native tool
  calls, no weight diffs, ΔW pre-check, reasoning passed back); C7/C9 as offline single requests scored with
  WeightBench's evaluator; E2 levels 1–4 without a C9 line; E3's extra points only if histories exceed 128K;
  precision ablation dropped. Section 2 reduced to the verified facts of the original write-up; references completed.
- **10 Dec 2026, LCH 1.0.1** (before freeze, after the two E2-precondition runs): the first precondition run on
  DEAD-002 (L1, C3) scored 0.76; the second reached 0.82 but was quarantined (`forward_chain_runtime`). Replaying its
  code under WeightBench's guard showed the cause: a branch-and-bound over inputs that fixed every input and
  propagated it, which the guard (and the task) count as evaluating the network. The system prompt now states the
  guard's dataflow rule and the forms it accepts as bound propagation; a test runs those forms and the flagged one
  under the real guard. Runs made by LCH 1.0.0 are kept as evidence but superseded: the queue re-runs them as
  sample + 100 and the analysis reads only LCH 1.0.1 runs, so every comparison uses one harness version.
  Precondition outcome so far: DEAD-002 at L1 is not at ceiling with tools (0.76, and 0.82 before quarantine).
- **10 Dec 2026, revision 5** (move to a larger machine; frozen as `prereg-v1` before E1 Phase A):
  - Machine: a 10-core Apple-silicon Mac, 16 GB (shared, about 5 GB free), WeightBench's macOS sandbox backend
    (`sandbox-exec`) instead of bubblewrap (a Linux VM was not available; Runpod containers lack user namespaces).
    Harness venv and agent venv match the laptop's versions (Python 3.12, numpy 2.5.4, scipy 1.18.1, torch 2.15.0).
    Ported the queue's memory gate (`vm_stat`) and the pipeline's shell helpers; a debug run (DEAD-001 C5 r910)
    completed clean in the macOS sandbox.
  - Rebuilt the 14 builds at WeightBench's default 6 × 8 workers and compared public-artifact SHA-256 with
    `results/artifact_hashes.json` (this machine's hashes: `results/artifact_hashes_mac.json`). Identical:
    DEAD-001, DEAD-002 (L1, L2, L3), SUPER-001, HORIZON-001, GAME-002. Different (trained weights; different CPU
    architecture and, for BEH/BKD/GAME/GRAFT, the laptop's 1 × 2 workers): BEH-001, BEH-003, BKD-001, CTRL-002/003/004,
    GRAFT-001. Shapes and weight counts are unchanged. The only counted runs so far (DEAD-002 C3 L1 r100, L3 r0) used
    the identical builds, so they stand; every later run uses this machine's builds.
  - Scope: core samples in Phase A raised from 3 to 4 (fixed now, before any Phase A run); TR02-CTRL-001 restored
    under the build-by-Friday rule (a FIX task, so C8 too). Sections 4.2, 7 (E1), 10, 11 and 14 updated.

## 17. Write-up and contest submission

**Deadline:** Tue 15 Dec, 11:59 p.m. PT = Wed 16 Dec, 07:59 UTC = **08:59 WAT**. Internal target: submitted by
Tue 15 Dec, 18:00 WAT. Both the X post and the submission form are due by then.

**What we ship**
1. **Public repo** (this one): frozen `plan.md` (tag `prereg-v1`), `lch/`, `experiments/`, `runs/` with the
   WeightBench hash-chained ledgers checked by `weightbench-verify`, and `analysis/make_figures.py`, which
   regenerates every table and figure from `runs/` in one command.
2. **Blog post** (`blog/post.md`): the question, the setup in one paragraph, the four figures, two casebook
   examples, what held and what didn't, limitations, and a link to the frozen plan so readers can check the
   predictions were written first.
3. **X thread** (`blog/thread.md`): about 6–8 posts. Hook (the headline result, positive or not), one figure per
   post, one 3-panel transcript comparison, link to the repo and the post. Tags `@subquadratic`,
   `#BuiltWithSavant #contest`.
4. **Submission form**, with the repo, post and thread links.

**Collected while running, not afterwards**
- **Figures:** `make_figures.py` is written on 12 Dec against the first results and re-run as runs land, so 14 Dec
  is spent reading results, not plotting.
- **Casebook:** whenever a paired run differs sharply (e.g. a C2 or C8 run repeats a failed edit or loses a probe
  result, and the C3/C5 run cites the earlier probe and lands the fix), save the turn numbers and excerpts to
  `casebook/<task>-<seed>-<sample>.md`. Target: at least two strong examples, ideally one for history and one for
  raw weights.
- **Numbers for the post:** one line per experiment in `RESULTS.md` as soon as it finishes.

**Framing.** Report what we find. A mixed or negative result (for example, raw floats stop being usable past some
context length while full history still helps FIX) is a finding, and the pre-registered predictions are what make
it credible. The post states that `cmd` runs are off the public leaderboard and that all comparisons hold the model
fixed.
