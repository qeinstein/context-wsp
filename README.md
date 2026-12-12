# Xenolang: learning a programming language nobody has seen, from its codebase alone

**Question.** Give a model a large codebase written in a programming language it has never seen. There is no
documentation, no specification, and no explanation anywhere. Can it learn the language well enough to write new,
correct programs in it? And does that need the whole codebase in one context, or would retrieval of the relevant
files do as well?

The model is **SubQ Savant 1.4** (`subq-savant-1.4`), used through its API in one request per task.

> **Second experiment: [Legacy migration](LEGACY.md).** This experiment found that MBPP-sized tasks do not need
> the whole codebase. The follow-up builds a task that does: rebuild a system whose pieces are scattered across a
> 571K-token Vesh codebase. The whole codebase in one request gets 68% of operations exactly right; BM25
> retrieval gets 20% and a multi-hop retriever 38%.

![The context ladder](figures/ladder.png)

## Findings in brief

Three languages, 70 distinct tasks (110 task–language pairs), 3 samples each, up to 10 context conditions, from no
code to more than 2M tokens in a single request: 3,210 scored requests.

1. **Savant learns a language from its code alone.** With no code it solves 0% of tasks in Vesh and Gorth. With
   a random 1/16 of the codebase (about 13K tokens) it solves 69% in Vesh and 74% in Gorth (67% and 73% with the
   hidden tests added). Each answer must be written only in the language's own made-up vocabulary.
2. **Past that point, more code does not help on these tasks.** From 1/16 to the whole corpus (about 200K tokens)
   to twice that, the pass rate stays flat within noise. The whole codebase does no better than BM25 retrieval of
   the same small size (pooled difference −1.5 points, p = 0.63). This is the pre-registered comparison, and the
   answer is no.
3. **At 2M+ tokens in one request Savant still works, but it is worse.** Vesh scores 67% at 2.2M tokens, Blood
   80% at 2.0M, and Gorth 55% at 2.1M. Pooled against the 200K rung that is −10.9 points (p = 0.0002), driven by
   Gorth. Most of the top rung is stdin scripts whose style the model drifts towards: it drops the explicit return,
   and its syntax errors triple. So the drop is partly a change in what the extra code contains, not only its
   length (see [Results](#results)).
4. **Blood, the real 2026 language, is mostly known already.** Savant scores 79% with no code at all. Context
   moves it by a few points at most.

We pre-registered the claim "long context helps if `full-L` beats `rag`". It does not, and we report it that way.

## The languages

Two of the three languages are generated here, so that no model has seen them in training. Their rules exist only
implicitly in the code.

- **Vesh.** An infix language whose familiar symbols mean something else.
  - `~` adds, `+` subtracts, and a prefix `+` negates.
  - `-` is the remainder, `/` floor-divides and `//` divides.
  - `<` means *greater than*, and `>` means *less than*.
  - Sequences are indexed from 1, and index 0 is the last element.
  - Slices and ranges include their end.
  - Call arguments are written in reverse order.
  - Every builtin, method, module and named argument is a made-up word.
  - Example: `bytmam!(b + a)` is `abs(b - a)`.
- **Gorth.** A postfix stack language written with glyphs.
  - Right operands are pushed first, so `b a ⊖` is `a - b`.
  - Calls carry their arity (`x y f↑2`).
  - Control flow uses quotations (`c ⟦ … ⟧ ⟦ … ⟧ ⇔`, `xs ⟦ →x … ⟧ ∀`).
  - Comprehensions are built from filter, map and flat-map combinators.
  - It has its own made-up vocabulary.
- **Blood** (third language). A real systems language: [jkindrix/blood](https://github.com/jkindrix/blood),
  created January 2026 and licensed Apache-2.0/MIT. It has algebraic effects, multiple dispatch and generational
  references. Programs are checked by compiling and running them with Blood's own compiler.

**Corpora.** The generated languages' corpora are MBPP ([google-research/mbpp](https://github.com/google-research/google-research/tree/master/mbpp),
CC-BY-4.0), translated into each language. MBPP is about 1,000 small Python problems, each with a solution and
three tests.

A translated program is kept only if its round trip still works: Python → the language → back through the
language's own parser → executed with the language's runtime. It must pass its tests. That keeps 912 programs in
Vesh (about 200K tokens) and 932 in Gorth.

## Pre-registered design

This was fixed before any result was collected. Code: `xenolang/experiment.py`.

**Tasks.** 40 MBPP test-split problems, drawn with seed 20261211 from those kept in both generated languages. The
same 40 are used for Vesh and Gorth. They are held out of every corpus. Each prompt gives:
- the task in English,
- the function name,
- one of its three tests, written in the language.

**Conditions.** One task per request. Reasoning effort is high, and `max_tokens` is 64,000.

| Condition | Context |
|---|---|
| `zero` | No code at all |
| `rag` | BM25 over the corpus files, using the task text and the shown test as the query. Takes the best-ranked files up to the size of `full-S`. This is the short-context-with-retrieval baseline. |
| `full-S` | A random 1/16 of the corpus (about 27K characters) |
| `full-M` | A random 1/4 of the corpus |
| `full-L` | The whole corpus (about 440K characters, about 200K tokens) |

The random order is fixed, so `full-S` is contained in `full-M`, which is contained in `full-L`.

**Scoring.** A task passes only if the reply's program meets all three conditions:
1. It parses with the language's parser.
2. It uses only the language's own names. Any Python builtin, method, named argument or module written directly
   is rejected (`strict_violations`).
3. It passes all three tests, including the two never shown, in an isolated interpreter with restricted builtins.

**Claims.**
- Long context helps this task if `full-L` passes more tasks than `rag`.
- Breadth of context, as opposed to relevance, is measured by `full-S` against `rag`, which are the same size.

We report the results whichever way they go.

## Robustness additions

These were added on 11 Dec, about 40 minutes into the first runs, when about 150 of the 400 generated-language
results had come in. They were fixed before any comparison between conditions was looked at. The primary score and
the primary comparison above are unchanged.

- **Hidden tests** (`xenolang/hidden.py`, `data/hidden_tests.json`). There are 649 extra tests, 6–10 per task. They
  are made by perturbing each task's own inputs:
  - argument shapes are kept;
  - an integer equal to another argument's length is kept;
  - the expected outputs come from MBPP's reference solution.

  Every reference solution, written in Vesh and in Gorth, passes all of its hidden tests. The *strict* score is the
  three MBPP tests plus the hidden ones. It is reported next to the primary score. `python -m xenolang.rescore`
  recomputes both scores from the saved code.
- **Stronger retrieval baselines:**
  - `rag-M`: BM25 with the budget of `full-M`.
  - `oracle` (Vesh and Gorth only): BM25 queried with the task's reference solution and tests, at the size of
    `full-S`. That is retrieval that has already seen the answer, an upper bound on what retrieval can do.
- **Repeats.** Each condition is run more than once (`--sample`), and per-task pass rates are averaged over samples.
- **Statistics** (`analysis/report.py`):
  - Wilson 95% intervals.
  - Paired comparisons on the same tasks: a two-sided permutation test on per-task differences (exact when small)
    and a bootstrap 95% interval over tasks. Results are given per language and pooled across languages.
- **Leakage.** MBPP contains sibling problems (for example "is the word length odd" and "is it even"). 15 of the
  40 generated-language tasks have a sibling in the corpus: a solution or de-boilerplated description with a
  difflib ratio of at least 0.9. The key comparisons are repeated without those 15 tasks.

## The context ladder, extended (added 11 Dec, 22:45–23:10 WAT, during the first runs)

The question is whether more of the codebase helps, so each language is also run at **half** the current maximum and
at **twice** it, and at a top rung of **at least 2M tokens**. Every rung contains the rung below it.

| Rung | Vesh / Gorth | Blood |
|---|---|---|
| `zero` | no code | no code |
| `full-S` | 1/16 of MBPP | 1/16 of the capped repo sample |
| `full-M` | 1/4 | 1/4 |
| `full-H` | 1/2 | 1/2 |
| `full-L` (the original maximum) | all of MBPP (about 200K tokens) | 2M characters of the repo (552K tokens) |
| `full-2x` | `full-L` plus CRUXEval (799 functions, MIT) and HumanEval (164 problems, MIT), then APPS, up to twice the characters | `full-L` plus more of the repo, up to twice the characters (about 1.1M tokens) |
| `full-max` | everything up to about 2.05M tokens: CRUXEval and HumanEval, then APPS (MIT) stdin/stdout programs | every `.blood` file in the repository, including the self-hosted compiler (2,015,270 tokens) |

The added code goes through the same verification:
- CRUXEval and HumanEval functions must pass their tests after the round trip.
- APPS solutions must first pass their own tests in Python. The round-tripped program must then print exactly the
  same output on every test input.
- The vocabulary only grows: words for names that MBPP never uses are added, and no existing word changes. So
  `full-L` and everything below it are byte-identical to before.

A probe confirmed that Savant accepts the top rung: a single 2,015,270-token Blood request was answered correctly in
60 s.

**Running.** All jobs go through `python -m xenolang.queue`, which keeps a bounded number of requests in flight.
Earlier runs hit HTTP 429 "Concurrent requests limit exceeded"; those records are kept, marked as API errors,
excluded from scoring and re-run. Each (language, rung, sample) is run up to 3 times.

**Data.** `data/apps_train.jsonl` (107 MB) is not committed. It is
`https://huggingface.co/datasets/codeparrot/apps/resolve/main/train.jsonl`. The translated and verified result is
in `corpora/<lang>/apps.jsonl`.

## Results

All numbers below are produced by `analysis/report.py` (`results/report.md`, `results/summary.json`) from the saved
replies in `results/<lang>.jsonl`. Each cell is 40 tasks (30 for Blood) × 3 samples. Primary score = MBPP's three
tests; strict = plus the hidden tests.

| Rung | Vesh | Gorth | Blood | prompt tokens (Vesh / Gorth / Blood) |
|---|---|---|---|---|
| `zero` | 0% | 0% | 79% | 0.2K / 0.2K / 0.2K |
| `rag` (BM25, size of 1/16) | 73% | 80% | 83% | 13K / 13K / 32K |
| `oracle` (retrieval that saw the answer) | 72% | 82% | – | 13K / 14K / – |
| `full-S` (1/16) | 69% | 74% | 88% | 13K / 13K / 33K |
| `rag-M` (BM25, size of 1/4) | 81% | 79% | 86% | 51K / 53K / 132K |
| `full-M` (1/4) | 76% | 72% | 83% | 51K / 53K / 138K |
| `full-H` (1/2) | 72% | 72% | 79% | 100K / 105K / 279K |
| `full-L` (1×, the original maximum) | 73% | 77% | 82% | 202K / 210K / 552K |
| `full-2x` | 72% | 71% | 81% | 414K / 430K / 1.05M |
| `full-max` | 67% | 55% | 80% | **2.21M / 2.08M / 2.02M** |

Strict scores are 0–4 points lower and follow the same pattern (`results/report.md`). Wilson 95% intervals are about
±8 points per cell.

**Paired tests** (per-task pass rate over the 3 samples; two-sided permutation p; pooled over languages unless
noted):

| Comparison | Difference | 95% CI | p |
|---|---|---|---|
| `full-S` vs `zero` (Vesh + Gorth + Blood) | +54.5 pts | +46.1 to +62.4 | < 0.0001 |
| `full-L` vs `rag` (pre-registered) | −1.5 | −6.4 to +3.6 | 0.63 |
| `full-L` vs `rag-M` | −4.5 | −9.7 to +0.3 | 0.11 |
| `full-L` vs `full-S` | +0.9 | −4.8 to +6.7 | 0.84 |
| `full-2x` vs `full-L` | −3.0 | −8.5 to +2.4 | 0.33 |
| `full-max` vs `full-L` | −10.9 | −16.4 to −5.8 | 0.0002 |
| ... Gorth only | −21.7 | −31.7 to −11.7 | 0.0004 |
| ... Vesh only | −6.7 | −15.8 to +1.7 | 0.21 |
| ... Blood only | −2.2 | −8.9 to +4.4 | 0.75 |

Removing the 15 tasks with a near-twin in the corpus does not change any conclusion (`full-L` vs `rag` pooled:
−1.3 points, p = 0.79).

**Why Gorth falls at the top rung** (`analysis/top_rung.py`, exploratory). The rungs up to `full-L` are MBPP
functions; `full-2x` adds CRUXEval and HumanEval functions and a little APPS; `full-max` is about 91% APPS, which are
stdin/stdout scripts. Only 13% of APPS programs in Gorth contain `⏎` (return a value), against 100% of the rest.
Savant's Gorth answers contain `⏎` 98% of the time at `full-L`, 91% at `full-2x` and 77% at `full-max`, and syntax
failures (mostly "a block leaves values on the stack": a value computed but never returned) go 10 → 19 → 36. The
model is imitating the dominant style of its context. Vesh marks a return with a keyword that appears in every
function, and its drop is small and not significant. So the top-rung result mixes two things this design cannot
separate: the length of the context and what the extra code contains. There is no 2M-token MBPP to hold content
fixed.

**Rare words** (`analysis/rare_words.py`, exploratory). Some tasks need a vocabulary word (a translated builtin or
method) that never appears in the 1/16 slice: 10 tasks in Vesh, 13 in Gorth. If the whole codebase helped anywhere,
it should help there, since only a larger slice contains the word. It does not: Vesh 14/30 at `full-S` and 14/30
at `full-L`, Gorth 23/39 and 27/39. The model mostly copes by guessing or by writing around the missing word.

**What this does and does not show.**
- It shows that a model can pick up an unseen, deliberately misleading language from a few hundred example
  programs with no documentation, and that Savant keeps doing so with up to 2.2M tokens of code in one request.
- It does not show that the whole codebase is needed. For MBPP-sized tasks a 13K-token sample, or retrieval, is
  enough. A task that needs facts spread across a whole codebase (the definition of a rarely used construct, a
  convention visible only in aggregate) is the next experiment, [Legacy migration](LEGACY.md); MBPP-level tasks do
  not need it.
- Blood is not a clean unseen language for Savant: it already solves 79% of the tasks without context.

## Layout

| Path | What it holds |
|---|---|
| `xenolang/core.py` | The Python subset, alien vocabularies, subscript type tracing, the sandbox and the strict-name check |
| `xenolang/vesh.py`, `xenolang/gorth.py` | Each language: printer, lexer, parser and runtime |
| `xenolang/corpus.py` | Builds and round-trip-verifies each corpus into `corpora/<lang>/` |
| `xenolang/experiment.py`, `xenolang/blood.py` | The experiment: Vesh and Gorth, and Blood |
| `xenolang/hidden.py`, `xenolang/rescore.py` | Hidden tests, and rescoring from saved code |
| `xenolang/queue.py` | Runs every (language, rung, sample) with bounded concurrency |
| `analysis/report.py` | Every table and statistic (`results/report.md`, `results/summary.json`) |
| `analysis/figures.py` | The figures in `figures/` |
| `analysis/rare_words.py`, `analysis/top_rung.py` | The two exploratory analyses |
| `blog/thread.md` | Draft announcement thread |
| `LEGACY.md`, `xenolang/legacy.py`, `analysis/legacy_*.py` | The second experiment (see [LEGACY.md](LEGACY.md#layout)) |
| `xenolang/api.py` | The SubQ API client (standard library only) |
| `results/<lang>.jsonl` | Every request's record and reply |
