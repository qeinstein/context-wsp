# Does Longer Context Help Weight-Space Programming?

**Working title:** Long-Context WSP
**Model under study:** SubQ Savant 1.4 (`subq-savant-1.4`, up to 4M tokens per request)
**Benchmark:** WeightBench v0.1 (github.com/Aayush-Marasini/WeightBench, pinned at commit `8b6c717`)
**Status:** plan, revision 2, 10 Dec 2026 (not yet frozen; see the checklist in section 14 and the log in section 16)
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

- In the original WSP work, raw-weight reading without tools stopped at small networks (PPO policies of 17K weights,
  a 172K Kinetix policy). Larger networks (a 1.48M-weight Go net, Qwen3.5-0.8B) went to a Python sandbox. The
  write-up says small networks were used because their weights fit in the model's context. It never tests whether
  the cutoff mattered.
- WeightBench, the main public benchmark (42 tasks, 5 tracks), runs every agent through a CLI harness in a sandbox
  (Claude Code or Codex). Context length is not studied as a variable.
- OpenWSP (152 tasks, 360M–1.7B models) drops the oldest turns when a conversation overflows the context window, and
  notes that it does not analyze how this truncation affected scores.
- A critique paper ("…memorization on steroids?") argues that zero-shot weight reading is "local arithmetic plus
  priors", not tracing how weights connect. If so, more raw weights in context should *not* help on tasks that need
  global structure. That is a competing hypothesis we can test directly.

Nobody has held the model fixed and varied the context. Savant reads 4M tokens in one request (about 0.8–1M
weights as text), which is enough to run that experiment.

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
- **Endpoint parity (C1 only).** If C1 goes through a different endpoint, set and log the same sampling and
  reasoning parameters on both (E0.6). C1 exists only for the C2 ≈ C1 harness check, so it runs on the 10 core
  tasks only.

### 4.2 Task set: the 23 CPU tasks
These need no GPU and no Hugging Face licence (only the `tr01` and `tr02ctrl` extras).

| Track | Tasks |
|---|---|
| READ | TR01-BEH-001/002/003, TR01-BKD-001/002, TR01-DWF-001/002, TR01-ESC-001/002/003 |
| FIX | TR02-CTRL-001/002/003/004, TR02-SUPER-001 |
| WRITE | TR04-GAME-001/002/003, TR04-GO-001, TR04-GRAFT-001, TR04-HORIZON-001 |
| SYSTEMS | TR05-DEAD-001/002 |

Excluded: LOOP, SYC, PAIR, SPARSE and OUTLIER. They need a GPU, gated models, or 0.27B–7B subject models that no
context can hold raw. They don't test our question.

The **core subset** gets the most samples: the tasks where frontier agents are weak or disagree, plus easy anchors.
BKD-001, ESC-003, CTRL-003, CTRL-004, GAME-002, GRAFT-001, DEAD-002 (weak), and BEH-001, CTRL-002, SUPER-001 (anchors).

### 4.3 The size ladder
At level L, TR05-DEAD has an MLP with 3^L hidden layers, so `--level` sweeps network size while the task itself stays
the same. For DEAD-002 (width 96), rough counts are: L1 ≈ 20K, L2 ≈ 75K, L3 ≈ 240K, L4 ≈ 740K, L5 ≈ 2.2M weights.
**Verify these at build time.** At about 4–5 tokens per weight, L4 just fits in 4M tokens and L5 does not. That
crossing is the point of the ladder. Non-default levels are off the leaderboard, which doesn't matter for research.

**Ceiling risk.** DEAD is a dead-unit task, and a short numpy script may solve it at every level. If C3 (tools only)
already scores near 1.0 at L1 and L4, the C5 − C3 gap is stuck at zero and E2 cannot test H2. We check this on Day 2
before committing to E2, and we add a raw-only curve (C9) so the ladder measures Savant's raw-reading limit even if
numpy makes the task trivial.

## 5. The harness we build (LCH: Long-Context Harness)

A Python agent run as WeightBench `--agent cmd --python-agent --allow-host api.subq.ai`.

**Loop**
1. Read `TASK.md` and list the public weight files.
2. A *guarded child process* (`python serialize.py`) turns the weights into text in a fixed format: tensor name,
   shape, then rows of values in compact decimal (`%.4g`, trailing zeros stripped). It runs under WeightBench's
   runtime guard, so its CPU time is attributed and metered. Calling `tolist()` on weights is only logged, never
   quarantined. We measure its CPU cost at 740K weights (E0.5) so C4/C5 are not penalized on compute budget
   relative to C2/C3; if the cost is material, we report it and run serialization identically (output discarded)
   in the tools-only conditions.
3. **Weights are sent once.** The serialized weights go in a single pinned message right after the system prompt and
   `TASK.md`, so every later turn reuses the same prefix and hits SubQ's prefix cache. They are never re-sent on a
   timer: during reading and investigation turns the weights do not change.
4. One conversation with Savant. Every reply may contain reasoning text and must end with exactly one action:
   - `python` — run code in the workdir (guarded; no forward passes, no gradients, no metering escapes)
   - `probe` — `python wb.py probe <kind> <payload>`
   - `submit` — `wb.py submit-report` / `submit-delta` / `submit-refusal`

   There is no separate `think` action. A think-only turn costs a full prefill round-trip (1–3M tokens and 15–45 s
   at long context) for text that belongs in the same reply as the next action, or in Savant's native reasoning
   tokens if it has them (checked in E0).
5. Every result goes back into the conversation word for word, capped at **64 KB per result**. A clipped result ends
   with `[TRUNCATED: showed X of Y bytes]`, and the harness logs the number of clipped results per run, so a
   "unbounded" run is never silently starved.
6. **After an edit**, the harness appends a sparse diff only (tensor, index, old → new). If the cumulative edits to a
   tensor touch more than 25% of its entries, the harness replaces the pinned weights message *in place* with the
   current weights (never a second copy) and logs a cache-invalidation event. Savant therefore never holds two
   versions of the same tensor.
7. **Context budget.** Pinned weights + history must fit in 4M tokens. If an unbounded run would exceed that, the
   oldest non-pinned turns are dropped and a context-exhausted event is logged. "Unbounded" means "up to 4M", and we
   report how often the limit was hit.
8. Submit early and resubmit when something improves (a run with no submission scores 0).

**Raw-only mode** (C7, C9): no `python`, no `probe`. Savant sees `TASK.md` and the serialized weights and makes one
submission. These are single-request runs, like E0.3. They run on READ tasks and on DEAD (if DEAD's submission type
allows a report without a delta file; check at build time).

**Settings we vary** (one config file per condition):
- `weights_in_context`: `none` | `slice:<tensor>` | `full`
- `tools`: `on` | `off` (off = raw-only mode)
- `history`: `truncate:<tokens>` | `compact:<tokens>` | `unbounded` (unbounded is still capped at 4M, see step 7)
- `precision`: significant figures shown (default 4)
- `padding`: off | `random_numbers:<tokens>` (dilution control)
- `permutation`: `none` | `aligned` | `unaligned` (structure control, section 7 E4)

**Compaction** (`compact:<tokens>`): when the history would exceed the window, the dropped turns are replaced by a
Savant-written ledger in a fixed format: probes run and results, edits tried (with a ΔW hash), scores, and open
hypotheses. The ledger is capped at 4K tokens and counts inside the window. The compaction prompt is fixed before
E1 and is the same in every run.

**The same in every condition:** system prompt (apart from the tool description in raw-only mode), action protocol,
turn cap (**50**), temperature, reasoning effort, result cap, and WeightBench budgets.

**Compliance:** no hand-written forward passes unless `TASK.md` allows a specific evaluation, no numerical
gradients, no `.view(np.ndarray)` on weights, no `python -I/-S/-E`. Our transcript is plain text and every line is
audited. Quarantined runs count as 0, and we report the quarantine rate per condition.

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
| C7 | LCH | full, unaligned permutation | off | single request | Structure control (H5) |
| C8 | LCH | none | on | compact 32K | Strong history baseline (H3) |
| C9 | LCH | full | off | single request | Raw-only baseline for H5; raw-only curve for E2 |

C2 vs C1 shows whether our harness matches a stock harness. It is **last priority**: every hypothesis test compares
conditions inside LCH, so harness quality cancels out of them. C1 only answers the outside question of whether LCH
is unusually good or bad. It runs only if time is left after everything else; otherwise the write-up says that all
conditions share one harness and no stock-harness comparison was made.

C4 must pin the weights outside the 32K window. Otherwise the first turn truncates them and C4 becomes C2.

## 7. Experiments

### E0 — Calibration (day 1, before anything else)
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

- **Phase A (12–13 Dec):** C2, C3 and C5 on all 23 tasks. 4 samples × seed 0 on the 10 core tasks (5 if time
  allows), 2 samples on the rest. C3 − C2 tests H3; C5 − C3 tests H1. C8 (compact 32K) also runs in Phase A on the
  FIX tasks, so Fig 2 has the history-vs-compaction comparison even if E3 is cut.
- **Seed 1** on the core tasks for C3 and C5 (2 samples), a fresh subject network, to guard against memorization.
- **C1** (last priority) on the 10 core tasks, 2 samples, for the C2 ≈ C1 check, only if time is left.
- **Phase B:** C4 only on tasks where the mean C5 − C3 difference is at least 0.2 (threshold fixed now). This
  splits the weights effect from the weights × history interaction. Because these tasks are chosen on outcome,
  C4 results are reported as exploratory and are not used to test H1.

### E2 — Size ladder (H2)
- **Precondition (Day 2):** C3 on TR05-DEAD-002 at L1 and L4, 2 samples each. If both score near 1.0, H2 is marked
  untestable on DEAD (see H2) and E2 runs only the descriptive curves.
- TR05-DEAD-002 at levels 1–5: C3, C5 and C9 (raw-only), 3 samples each.
- Also TR05-DEAD-001 at levels 0–4 as a second width.
- Above the fit line, C5 and C9 get as many whole tensors as fit in a 3M-token weights budget, in layer order,
  leaving room for history. This is logged and plotted with a separate marker.
- Main figure: S_WB against weight count, one line per condition, with a vertical line where the serialized
  network stops fitting in 4M tokens. The C9 line shows Savant's raw-reading limit without numpy.

### E3 — History sweep (H3)
- FIX tasks (CTRL-001..004, SUPER-001) and GO-001 (50 game budget). Check at build time that GO-001 is a multi-turn
  task with a forward or game budget; drop it if not.
- **Tools only** (`weights_in_context = none`), so H3 is not mixed up with raw-weight dilution (H1).
- History settings: truncate at 32K / 128K / 512K, compact at 32K (C8), and unbounded. Beating `compact:32K` is the
  finding that matters; beating FIFO truncation alone is a low bar.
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
  - *Aligned permutation:* Q_{ℓ+1} = P_ℓ, which preserves the function. We use WeightBench levels 0/1 on BEH, BKD
    and ESC, run in C9. A model that really reads the weights should not care.
  - Tasks: READ only. For non-MLP layers, use the per-architecture analogue or skip the task.
  - Scoring: C7 is not scored with S_WB. We measure agreement with the C9 answer on the original network and the
    stated confidence. A confident, unchanged answer under C7 means the model is reading per-tensor statistics.
- **Precision ablation:** 2 vs 4 significant figures at a fixed task set, to see whether fewer tokens per weight
  costs accuracy. A per-tensor scale + integer format is added here only if E0.2 passes.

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
| Stale weight copies in context | Weights sent once; sparse diffs; in-place refresh above 25% |
| Tool output clipped silently | 64 KB cap with an explicit marker; clipped results logged per condition |
| Serializer CPU metering penalizes raw-weight conditions | Measured in E0.5; equalized across conditions if material |
| Selecting C4 tasks on outcome | Threshold fixed in advance; C4 reported as exploratory |
| Sparse attention may handle uniform-relevance number dumps poorly | Measured directly in E0.2; reported whatever the result |
| Small n, noisy agents | Paired design, per-task reporting, CIs; n = 4–5 on the core subset |
| Quarantine differences between harnesses | Report quarantine rate per condition; audit every quarantined LCH run by hand |
| API nondeterminism or version drift | Pin `subq-savant-1.4` (versioned ID, not `-latest`); log request IDs and timestamps |
| `cmd` runs are off the public leaderboard | Not a validity issue; stated plainly in the write-up |

## 10. Compute and cost (rough)

- Savant list price is roughly $0.10 per 1M input tokens and $0.50 per 1M output tokens. Savant is free until
  13 Dec, so heavy runs go first. Check the price of cached input tokens in E0.4.
- With weights sent once and the prefix cached, a C5 run at ~1M tokens × ~30 turns is ≈ 30M input tokens, most of
  them cache hits, so ≤ $3 per run at list price and likely much less.
- Phase A of E1 is about 3 conditions × (10 core tasks × 4 + 13 tasks × 2) ≈ 200 runs, plus seed 1 (≈ 40) and, if
  time allows, C1 (≈ 20). Most runs are much smaller than 1M tokens, so expect tens of dollars after the free window.
- Local: CPU only. The 50-turn cap keeps long-context runs inside WeightBench's per-task wall-clock limits (1–3 h);
  confirm with the E0.4 latencies and log time per turn.

## 11. Timeline

The contest deadline (section 17) leaves five working days, so analysis and writing start before all runs finish.

| When | Work |
|---|---|
| Thu 10 Dec | Install WeightBench + extras, confirm commit `8b6c717`, build the 23 tasks, count weights per task and per DEAD level. E0.1–E0.5 (Fig 1 data). |
| Fri 11 Dec | Write LCH (`serialize.py`, loop, action protocol, compaction, config per condition). Debug on BEH-001, CTRL-002, DEAD-001. E2 precondition (C3 on DEAD-002 at L1 and L4). Confirm the 50-turn cap. Run the section 14 checklist, freeze pre-registration (git tag `prereg-v1`). |
| Sat–Sun 12–13 Dec | Free window. E1 Phase A (C2, C3, C5, plus C8 on FIX tasks), E2, and the E4 controls (C6, C7, C9; C7/C9 are single requests). Write `analysis/make_figures.py` against the first results as they land. Start the casebook. |
| Mon 14 Dec | E3 (remaining truncation points), E1 Phase B if time allows. Final figures, tables, transcript coding. Blog post first draft. |
| Tue 15 Dec | Blog post final, X thread, repo made public and cleaned. **Submit by 18:00 WAT** (15 h before the deadline). |
| After 15 Dec | E5, Phase B and anything cut, as a follow-up post. |

**Cut list, in order, if behind:** C1 (and E0.6) → E1 Phase B (C4) → E3 128K/512K points (keep 32K, compact 32K, unbounded,
which E1 already covers on FIX) → TR05-DEAD-001 second width → precision ablation → seed 1. Never cut: E0.2, E1
Phase A, E2 on DEAD-002, C6 and C7/C9. Those are the four figures.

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

Still open:
- [ ] Exact compaction prompt and ledger format for `compact:<tokens>` (fix before E1).
- [ ] Whether DEAD's submission type works in raw-only mode (C9 on the ladder).

## 14. Pre-freeze checklist

Parts of the background came from an earlier chat that got at least one fact wrong (it gave Savant a 12M window).
Before freezing sections 3 and 7, check by hand:

- [ ] The three arXiv IDs in section 15 resolve to those exact papers (especially `2611.36676`).
- [ ] Commit `8b6c717` exists on WeightBench and is the version we installed.
- [ ] Savant 1.4's request limit is 4M tokens (docs.subq.ai) and its pricing and free-window end date.
- [ ] Weight counts for each of the 23 CPU tasks, and for TR05-DEAD-002 at L1–5 and TR05-DEAD-001 at L0–4.
- [ ] The weight counts quoted from the original WSP write-up in section 2.

## 15. References

- Takehi, Teoh, Zhang, Khattab. *Sparks of Weight-Space Programming: LLMs can natively read & write neural network
  weights.* MIT CSAIL blog, 2 Nov 2026.
- Marasini, Khadka, Rahimi. *WeightBench: Evaluating Language Models as Weight-Space Programmers.* arXiv:2611.18553.
- *How Much Weight Can Your LLM Bench? Benchmarking Weight-Space Programming on Open Language Models* (OpenWSP).
  arXiv:2611.36676.
- *Can an LLM Actually Reason and Program about Neural Network's Weights or is it just memorization on steroids?*
  arXiv:2611.08070.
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
