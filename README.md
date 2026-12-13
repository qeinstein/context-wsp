# Legacy migration: a task that needs the whole codebase in one request

**Question.** A system's logic is scattered across a large codebase written in a language the model has never seen.
The pieces have random names that never appear in the task. Some of the values are overwritten later, in another
file. Can the model rebuild the system exactly? And can a short-context model with retrieval do the same?

It builds on an earlier experiment, [Xenolang](docs/xenolang.md), which found that a model learns the unseen
language Vesh from about 13K tokens of its code, and that for MBPP-sized tasks the whole codebase does no better than retrieval.
Those tasks are local. This one is built so that it is not. The model is **SubQ Savant 1.4**
(`subq-savant-1.4`), one request per task.

![Results](figures/legacy.png)

## In short

*An entry for Subquadratic's [ContextMax](https://subq.ai/contextmax) contest (#BuiltWithSavant).*

I hid 10 small programs inside a large codebase (571K tokens) written in Vesh, a language I made up, so no model
has seen it. Vesh is built to confuse: `+` subtracts, `<` means "greater than", and arguments go in reverse. Each
hidden program is split into 60 small pieces, and every piece sits in a different random file. Nothing has a
meaningful name, and some values are changed later in another file, where the later value is the one that counts.
Getting one rule right can take 7 pieces from 7 places, none of them mentioned in the question.

Then I asked Savant to rebuild each program, in one request.

- **Reading the whole codebase at once: 68% of operations exactly right.** The better of two search approaches got
  38%; plain keyword search got 20%. Reading everything won on 9 of 10 programs.
- **Search falls short because it cannot collect the pieces.** Savant got right almost exactly what search found,
  and nothing more. Given just the 60 right files, it scored 100%.
- **Even half the codebase in one request got only 11%.** The task needs all of it at once.
- **Where it stops working:** with every piece kept in and only more code added around them, Savant gets 98% at
  150K tokens, 90% at 556K, 41% at 1.1M and 15% at 2.2M. The sweet spot is around half a million tokens.

Everything is here: the code, the made-up language, every answer Savant gave, and how each one was scored. The
details follow.

## Findings in brief

Ten systems, 3 samples each, 8 conditions: 240 scored requests on the main grid (`results/legacy_500k.jsonl`),
plus a length sweep on a 2.2M-token build.

1. **The whole codebase in one request beats retrieval by a wide margin.** With all 571K tokens, Savant rebuilds
   **68%** of the operations exactly. BM25 retrieval gets 20%, and a stronger multi-hop retriever that follows
   identifiers from file to file gets 38%. Full context is ahead of the multi-hop retriever on 9 of 10 systems
   (+30 points, p = 0.008) and ahead of BM25 on all 10 (+48 points, p = 0.002).
2. **Retrieval loses because the pieces are not there, not because the model reads badly.** Both retrievers score
   exactly at their ceilings (the share of operations whose every piece they retrieved): 20% vs 20%, and 38% vs
   37%. Savant uses everything it is given. A retriever with a quarter of the codebase simply cannot collect the
   chains of a rule, its helpers, their constants and the later patches. Even half the codebase in one request
   (277K tokens) gets 11%, under its ceiling of 20%.
3. **Savant learns the language and does the bookkeeping at the same time.** Vesh's operators lie, and every name is
   an alien word. With perfect retrieval (only the 60 relevant files) Savant scores **100%**: 896 of 900 operations over 30 runs.
   So the task itself is solvable from the code alone; what is hard is finding the pieces.
4. **The cost of length is real.** The same 60 pieces inside the whole 571K-token codebase give 68%, not 100%.
   Deeper rules suffer most: 90% of level-0 rules are right, but 51% of level-4 rules, which chain seven files.
   On a 2.2M-token build, with every piece always present, exact recall is 98% at 150K tokens and 90% at 556K, then
   falls to 41% at 1.1M and 15% at 2.2M (see [Length](#how-far-it-holds)). For this task, Savant's useful range is the
   high hundreds of thousands of tokens, not millions.

## The task

The codebase is the Vesh corpus from the first experiment (MBPP, then CRUXEval and HumanEval, then APPS programs,
all translated to Vesh), cut to 2,331 files and about **571K tokens**. Ten made-up systems (`tariff`, `ledger`,
`payroll`, `freight`, `rebate`, `quota`, `billing`, `routing`, `audit`, `escrow`) are hidden inside it. Each system
has 60 pieces, and each piece is inserted into a different, randomly chosen file:

- **1 dispatch function**, `<system>_dispatch(op, x)`, which maps operation codes 1–30 to 30 rule functions;
- **30 rules**, each a few lines of arithmetic and branches;
- **10 helpers** called by the rules (5 of them read a constant);
- **14 module-level constants**, with random values;
- **5 patches**: a later reassignment of a constant that is used. The later value is the one that counts.

The rules come in five dependency levels, six rules each. A level-0 rule needs only its own file. A level-4 rule
needs the rule, two helpers that each read a constant, and a constant of its own: up to seven files, any of which
may be anywhere in the codebase. All names are random alien words, and all numbers are random, so nothing can be
guessed. The ground truth is the system's Python source executed in codebase order. The build checks that the Vesh
version gives exactly the same outputs.

The task gives the model the dispatch function. It must write, in Vesh, a **self-contained** `<system>_dispatch`
that returns exactly what the project's function returns for every operation code. The answer runs on its own, so
every rule, helper and constant must be copied in with its final value. Each operation is scored on 3 inputs; the
score is the number of the 30 operations that pass all 3. Answers are also checked to use only Vesh's own names.

Here is what one operation takes: operation 22 of `tariff`, a level-3 rule. The pieces are in six files, here
listed with how far into the codebase each one sits. The Vesh operators lie (`+` subtracts, `~` adds, `<` means
greater-than, `>` means less-than, `#` multiplies, `x => t` assigns `x` to `t`). There is no documentation; the
model has to work this out from the code around it.

```
25%  rune meilkouk_zain ⟨x⟩                 the rule
       rumnous_nous!(x) => t
       ish t < FAIRKOUK_SORLE ::
         pal t + 16
       hsi
       pal t # 6 ~ FAIRKOUK_SORLE
     enur
36%  42 => DA_DIKMU                         a constant
51%  rune rumnous_nous ⟨x⟩                  the helper it calls
       ish x > DA_DIKMU ::
         pal x # 8 + 5
       hsi
       pal x + DA_DIKMU ~ 27
     enur
52%  50 => FAIRKOUK_SORLE                   another constant
62%  ... ishno op = 22 :: pal meilkouk_zain!(x) ...      the dispatch (given in the task)
75%  7 => DA_DIKMU                          a patch: the value that counts is 7, not 42
78%  80 => FAIRKOUK_SORLE                   a patch: 80, not 50
```

Read from BM25's point of view, nothing in the task mentions `rumnous_nous`, `DA_DIKMU` or either patch. A retriever
has to find the rule from the dispatch, then the helper from the rule, then the constants from both, and then it
still has to find the later reassignments, which look like any other line of code. Missing any one of them gives a
wrong number.

## Conditions

Every condition uses the same task text. The retrieval conditions get a budget of 284,000 characters (about 140K
tokens), roughly a quarter of the codebase.

| Condition | Context | Prompt tokens |
|---|---|---|
| `zero` | no code | 0.8K |
| `rag` | BM25 over the files, query = the task, best files up to the budget | 142K |
| `rag-iter` | a code-aware multi-hop retriever: it searches only on rare identifiers (found in at most 12 files), takes the 40 best new files, adds every rare identifier in them to the query, and repeats 4 times; then fills the budget by rank | 133K |
| `oracle` | exactly the 60 files that hold this system's pieces, in codebase order: perfect retrieval | 18K |
| `full-S`, `full-M`, `full-H` | the first 1/16, 1/4, 1/2 of the codebase | 36K, 138K, 277K |
| `full` | the whole codebase | 571K |

The **ceiling** of a condition is the share of operations whose every piece is in its context
(`analysis/legacy_coverage.py`). No model can do better than its ceiling without guessing random numbers.

## Results

All numbers come from `analysis/legacy_report.py` (`results/legacy_report.md`, `results/legacy_summary.json`). Each
cell is 10 systems × 3 samples; the score of a system is its mean over samples, and confidence intervals are a
bootstrap over systems.

| Condition | Ops correct | 95% CI | Ceiling | Level 0 / 1 / 2 / 3 / 4 | Prompt tokens |
|---|---|---|---|---|---|
| `zero` | 0% | 0–0% | 0% | 0 / 0 / 0 / 0 / 0% | 0.8K |
| `rag` (BM25) | 20% | 16–25% | 20% | 68 / 3 / 30 / 1 / 0% | 142K |
| `rag-iter` (multi-hop) | 38% | 33–43% | 37% | 98 / 46 / 28 / 14 / 2% | 133K |
| `full-S` (1/16) | 2% | 0–3% | 2% | 8 / 0 / 0 / 0 / 0% | 36K |
| `full-M` (1/4) | 4% | 2–7% | 4% | 14 / 3 / 3 / 0 / 0% | 138K |
| `full-H` (1/2) | 11% | 7–15% | 20% | 55 / 15 / 18 / 5 / 0% | 277K |
| **`full` (whole codebase)** | **68%** | **57–78%** | 100% | 90 / 77 / 82 / 65 / 51% | **571K** |
| `oracle` (perfect retrieval) | 100% | 99–100% | 100% | 100 / 99 / 100 / 98 / 100% | 18K |

**Paired tests** (by system; exact sign-flip test over the 10 systems; bootstrap CI of the mean difference):

| Comparison | Difference | 95% CI | p | Systems better / worse |
|---|---|---|---|---|
| `full` vs `rag-iter` | +30 pts | +16 to +44 | 0.008 | 9 / 1 |
| `full` vs `rag` | +48 | +35 to +59 | 0.002 | 10 / 0 |
| `full` vs `full-H` | +57 | +44 to +69 | 0.002 | 10 / 0 |
| `full` vs `oracle` | −32 | −43 to −21 | 0.002 | 0 / 10 |
| `rag-iter` vs `rag` | +17 | +13 to +21 | 0.002 | 10 / 0 |

With 10 systems, p = 0.002 is the smallest value an exact two-sided sign-flip test can give.

**Reading the table.**
- A retriever's ceiling is set before the model reads anything. With the same budget, BM25 found every piece for
  20% of the operations and the multi-hop retriever for 37%; Savant then got those right and almost nothing else.
  (A few operations score without every piece, when the missing piece does not change the output on the three test
  inputs.) BM25 does well only on level-0 rules, where the rule's own file is enough; the multi-hop retriever
  follows the chain one or two steps, but rarely all the way to a level-4 rule's seven files.
- Prefixes of the codebase (`full-S`, `full-M`, `full-H`) show the same thing from the other side: their scores track
  their ceilings, because the pieces are spread evenly through the code.
- `full-H` falls short of its ceiling for a specific reason. In 12 of its 30 runs Savant wrote no answer at all: it
  spent the whole 64K-token output budget reasoning, apparently searching for pieces that were not in its context.
  With the whole codebase this happened in 2 of 30 runs. Those runs count as zero.
- Most `full` runs land between 19 and 27 of 30 operations (median 23). Three runs score 0 (two cut off at the
  output limit, and one that numbered the operation codes 31–60 instead of 1–30) and pull the mean down to 68%.

<a id="how-far-it-holds"></a>
## How far it holds: the length sweep

![Recall against length](figures/legacy_length.png)

The first version of this experiment used a 2.2M-token codebase (`XL_SCALE=2m`). There, the whole codebase did
*worse* than the multi-hop retriever: 10 and 1 of 30 operations on the two pilot systems, against 19 and 20. Even
asking for only 5 operations gave 0, 0 and 1 of 5. To find out why, the sweep keeps all 60 of a system's pieces in
the prompt and only adds more of the surrounding codebase:

<!--SWEEP-->
| Context | Prompt tokens | Systems | Ops correct | 95% CI |
|---|---|---|---|---|
| only the 60 pieces (`oracle`) | 22K | 2 | 100% | 100%–100% |
| pieces + 1/16 of the codebase | 150K | 5 | 98% | 94%–100% |
| pieces + 1/4 | 556K | 10 | 90% | 82%–96% |
| pieces + 1/2 | 1.1M | 10 | 41% | 19%–62% |
| the whole 2.2M-token codebase | 2.2M | 10 | 15% | 6%–24% |
<!--/SWEEP-->

Up to about half a million tokens, Savant finds and uses 60 scattered facts well (90% or more of operations right).
Past a million it
loses most of them. So the main grid uses a codebase of 571K tokens: large enough that no retriever with a
quarter of it can collect the pieces, and inside the range where Savant's recall is reliable. The sweep was run
with one sample per system; the main grid's whole-codebase point (571K tokens, 3 samples, 68%) sits below the
sweep's 556K point (90%), so the sweep is likely somewhat optimistic. Of the 10 runs at 1.1M tokens, 4 scored zero
(3 wrote no answer, 1 a syntax error); at 2.2M, 5 of 10 scored at most 1 operation.

## What this does and does not show

- It shows a task where a long context is necessary, not merely convenient: the answer depends on many small facts
  with no shared vocabulary, placed anywhere in the codebase and sometimes overridden later. Two retrievers with a
  140K-token budget are capped at 20% and 37% before the model reads a word; one request with the whole 571K-token
  codebase gets 68%.
- It shows that Savant does this in a language it has never seen, with lying operators and no documentation.
- It does not show that this holds at 2M tokens. On this task, recall falls off sharply past about 550K tokens.
- The systems are synthetic. Real legacy code has more structure (names that mean something, call graphs a tool
  could follow), which helps retrieval. The design removes those on purpose, to measure the case retrieval
  cannot rescue.
- The retrievers are two reasonable designs, not the best possible. A retriever with a larger budget, or an agent
  that searches over many turns, could do better; the comparison here is one request against one request.

## Layout

| Path | What it holds |
|---|---|
| `xenolang/vesh.py`, `xenolang/core.py`, `xenolang/corpus.py` | The Vesh language (printer, parser, runtime), the sandbox and strict-name check, and the round-trip-verified corpus the codebase is built from |
| `xenolang/api.py` | The SubQ API client (standard library only) |
| `xenolang/legacy.py` | Generates the systems, places them in the codebase, verifies the round trip, builds every condition's context, runs and scores |
| `corpora/vesh/legacy_500k/`, `corpora/vesh/legacy_2m/` | The two builds: `files.json` (the codebase), `systems.json` (pieces, placements, tests), `report.json` |
| `analysis/legacy_coverage.py` | The ceiling of each condition |
| `analysis/legacy_report.py` | Every table, test and figure (`results/legacy_report.md`, `results/legacy_summary.json`) |
| `results/legacy_500k.jsonl`, `results/legacy_2m.jsonl` | Every request's record and reply |

Reproduce: `python -m xenolang.legacy build`, then `python -m xenolang.legacy run --cond <condition> --samples 3`
for each condition, then `python analysis/legacy_coverage.py` and `python analysis/legacy_report.py`. Set
`XL_SCALE=2m` for the 2.2M-token build. The earlier experiment's code and results are described in
[docs/xenolang.md](docs/xenolang.md). The API key is read from `.env` as `SAVANT_API_KEY`.
