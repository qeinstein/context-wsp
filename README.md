# Legacy migration: a job that needs the whole codebase at once

*An entry for Subquadratic's [ContextMax](https://subq.ai/contextmax) contest (#BuiltWithSavant), using
**SubQ Savant 1.4** (`subq-savant-1.4`).*

I hid 10 small programs inside a large codebase (571K tokens) written in a language I made up, so no model has seen
it. Then I asked Savant to rebuild each program in one request.

Reading the whole codebase at once, it got **68%** of the operations exactly right. The best search approach I
built got **38%**, and plain keyword search got **20%**.

![Results](figures/legacy.png)

## What I found

- **Reading everything beats searching.** The whole codebase in one request won on 9 of 10 programs against the
  better search method, by 30 points on average (p = 0.008), and on all 10 against keyword search (+48 points).
- **Search loses because it can't collect the pieces.** Savant got right almost exactly what search managed to find,
  and nothing more. Given just the 60 right files, it scored 100% (896 of 900 operations). The language and the
  logic are not the hard part. Finding everything is.
- **Half the codebase is not enough.** With the first half in one request (277K tokens), Savant got 11%. The task
  needs all of it at once.
- **There is a limit.** Keeping every piece in and only adding more code around them, Savant gets 98% at 150K
  tokens, 90% at 556K, 41% at 1.1M and 15% at 2.2M. For this kind of job, its sweet spot is around half a million
  tokens, not millions.

These come from 240 scored requests (10 programs, 8 setups, 3 tries each), plus a length test on a bigger build.
Every answer Savant gave is saved in `results/`.

## Why I built it this way

I first ran an earlier experiment, [Xenolang](docs/xenolang.md). It showed that Savant can learn a made-up
language from about 13K tokens of its code, but also that for small, self-contained coding tasks, giving it the
whole codebase did no better than a quick search. Those tasks only needed a few examples.

So this time I wanted a job where the answer really is spread all over the code, the way it is when you inherit an
old system nobody documented: the logic is split across many files, the names tell you nothing, and some settings
get quietly overridden somewhere else later on.

## The setup

**The language.** Vesh is built to confuse: `+` subtracts, `~` adds, `<` means "greater than", `#` multiplies,
arguments go in reverse, and every built-in function has a made-up name. There is no documentation. Savant only
sees code.

**The codebase.** About 2,300 Vesh files (571K tokens), translated from public Python programming problems (MBPP,
CRUXEval, HumanEval and APPS). It is ordinary code with nothing to do with the hidden programs.

**The hidden programs.** Ten of them (`tariff`, `ledger`, `payroll`, `freight`, `rebate`, `quota`, `billing`,
`routing`, `audit`, `escrow`). Each one is split into 60 pieces, and every piece goes into a different random file:

- 1 main function that sends each of 30 operation codes to a rule;
- 30 rules, each a few lines of arithmetic and if-statements;
- 10 helper functions the rules call;
- 14 settings (constants) with random values;
- 5 overrides: a setting changed again later, in another file. The later value is the one that counts.

All names are random made-up words and all numbers are random, so nothing can be guessed. Rules come in five levels
of difficulty: the easiest needs only its own file, and the hardest needs pieces from up to 7 files.

**The job.** Savant is shown the main function and asked to write a complete, standalone version of the program in
Vesh: every rule, every helper, and every setting with its final value. Each of the 30 operations is tested on 3
inputs, and counts as right only if all 3 match. Answers must use only Vesh's own names.

**One example.** Here is what operation 22 of `tariff` takes. The pieces sit in six files, shown with how far into
the codebase each one is:

```
25%  rune meilkouk_zain ⟨x⟩                 the rule
       rumnous_nous!(x) => t
       ish t < FAIRKOUK_SORLE ::
         pal t + 16
       hsi
       pal t # 6 ~ FAIRKOUK_SORLE
     enur
36%  42 => DA_DIKMU                         a setting
51%  rune rumnous_nous ⟨x⟩                  the helper it calls
       ish x > DA_DIKMU ::
         pal x # 8 + 5
       hsi
       pal x + DA_DIKMU ~ 27
     enur
52%  50 => FAIRKOUK_SORLE                   another setting
62%  ... ishno op = 22 :: pal meilkouk_zain!(x) ...      the main function (shown in the question)
75%  7 => DA_DIKMU                          override: the value that counts is 7, not 42
78%  80 => FAIRKOUK_SORLE                   override: 80, not 50
```

Nothing in the question mentions `rumnous_nous`, `DA_DIKMU` or the overrides. A search tool has to find the rule
from the main function, then the helper from the rule, then the settings, and then the later overrides, which look
like any other line of code. Missing any one of them gives a wrong number.

## What I compared

Every setup gets the same question. The two search setups get the same budget, about 140K tokens, roughly a quarter
of the codebase.

| Setup | What Savant sees | Prompt tokens |
|---|---|---|
| `zero` | no code | 0.8K |
| `rag` | keyword search (BM25): the files that best match the question | 142K |
| `rag-iter` | smarter search that follows the trail: it searches for rare names, reads what it finds, adds the new rare names to the search, and repeats four times | 133K |
| `oracle` | only the 60 files that hold the pieces (perfect search, for reference) | 18K |
| `full-S`, `full-M`, `full-H` | the first 1/16, 1/4 or 1/2 of the codebase | 36K, 138K, 277K |
| `full` | the whole codebase | 571K |

For each setup I also worked out its **ceiling**: the share of operations whose pieces are all in what Savant sees.
Without every piece, an operation can't be done except by luck.

## Results

| Setup | Operations right | 95% range | Ceiling | By difficulty, easiest → hardest | Prompt tokens |
|---|---|---|---|---|---|
| `zero` | 0% | 0–0% | 0% | 0 / 0 / 0 / 0 / 0% | 0.8K |
| `rag` (keyword search) | 20% | 16–25% | 20% | 68 / 3 / 30 / 1 / 0% | 142K |
| `rag-iter` (trail-following search) | 38% | 33–43% | 37% | 98 / 46 / 28 / 14 / 2% | 133K |
| `full-S` (1/16) | 2% | 0–3% | 2% | 8 / 0 / 0 / 0 / 0% | 36K |
| `full-M` (1/4) | 4% | 2–7% | 4% | 14 / 3 / 3 / 0 / 0% | 138K |
| `full-H` (1/2) | 11% | 7–15% | 20% | 55 / 15 / 18 / 5 / 0% | 277K |
| **`full` (whole codebase)** | **68%** | **57–78%** | 100% | 90 / 77 / 82 / 65 / 51% | **571K** |
| `oracle` (perfect search) | 100% | 99–100% | 100% | 100 / 99 / 100 / 98 / 100% | 18K |

Each row is 10 programs × 3 tries. A program's score is the average of its 3 tries, and the 95% range is a
bootstrap over the 10 programs.

**Head-to-head, program by program** (exact sign-flip test over the 10 programs):

| Comparison | Difference | 95% range | p | Programs better / worse |
|---|---|---|---|---|
| `full` vs `rag-iter` | +30 points | +16 to +44 | 0.008 | 9 / 1 |
| `full` vs `rag` | +48 | +35 to +59 | 0.002 | 10 / 0 |
| `full` vs `full-H` | +57 | +44 to +69 | 0.002 | 10 / 0 |
| `full` vs `oracle` | −32 | −43 to −21 | 0.002 | 0 / 10 |
| `rag-iter` vs `rag` | +17 | +13 to +21 | 0.002 | 10 / 0 |

With 10 programs, 0.002 is the smallest p-value this test can give.

**What the numbers say.**
- **Search sets the limit before Savant reads anything.** Keyword search collected every piece for 20% of the
  operations, and the trail-following search for 37%. Savant got those right and almost nothing else. (A few
  operations come out right without every piece, when the missing piece doesn't change the answer on the three test
  inputs.) Keyword search mostly finds the easiest rules. The smarter search follows the trail a step or two, but
  rarely all the way to the 7 files the hardest rules need.
- **Slices of the codebase behave the same way.** The first 1/16, 1/4 and 1/2 score close to their ceilings,
  because the pieces are spread evenly through the code.
- **With half the codebase, Savant often gives up.** In 12 of 30 runs it wrote no answer at all. It spent its whole
  64K-token output budget reasoning, apparently looking for pieces that weren't there. With the whole codebase
  that happened in 2 of 30 runs. Those runs count as zero.
- **Most whole-codebase runs get 19 to 27 of 30 operations right** (the middle run gets 23). Three runs score 0 (two
  ran out of output budget, and one numbered the operations 31–60 instead of 1–30). They pull the average down to
  68%.
- **Harder rules suffer more.** Savant gets 90% of the easiest rules but 51% of the hardest, which need pieces from
  7 places.

<a id="how-far-it-holds"></a>
## How far it goes

![Accuracy against length](figures/legacy_length.png)

I first built this with a 2.2M-token codebase, and full context lost to search: 10 and 1 of 30 operations on the
first two programs, against 19 and 20 for the smarter search. Even asking for only 5 operations got 0, 0 and 1 of
5.

To see where it breaks, I kept all 60 pieces in the prompt and only added more of the surrounding code:

<!--SWEEP-->
| What Savant sees | Prompt tokens | Programs | Operations right | 95% range |
|---|---|---|---|---|
| only the 60 pieces (`oracle`) | 22K | 2 | 100% | 100%–100% |
| pieces + 1/16 of the codebase | 150K | 5 | 98% | 94%–100% |
| pieces + 1/4 | 556K | 10 | 90% | 82%–96% |
| pieces + 1/2 | 1.1M | 10 | 41% | 19%–62% |
| the whole 2.2M-token codebase | 2.2M | 10 | 15% | 6%–24% |
<!--/SWEEP-->

Up to about half a million tokens, Savant finds and uses 60 scattered facts well. Past a million, it loses most of
them. That's why the main test uses 571K tokens: big enough that no search with a quarter of the code can collect
the pieces, and small enough that Savant still reads reliably.

Two caveats. The length test used one try per program, and the main test's whole-codebase result (68% at 571K)
sits below the length test's 90% at 556K, so the length test is probably a bit optimistic. And at the long end
many runs simply failed: 4 of 10 scored zero at 1.1M, and 5 of 10 got at most one operation at 2.2M.

## What this does and doesn't show

- **It does show** a job where long context is necessary, not just convenient. The answer depends on many small
  facts with nothing in common, placed anywhere and sometimes overridden later. Two search tools with a 140K-token
  budget are capped at 20% and 37% before Savant reads a word. One request with the whole 571K-token codebase gets
  68%.
- **It does show** Savant doing this in a language it has never seen, with misleading operators and no
  documentation.
- **It doesn't show** that this works at 2M tokens. On this job, accuracy drops sharply past about half a million.
- **The programs are made up.** Real old code has names that mean something and structure a tool could follow, which
  helps search. I removed those on purpose, to test the case where search can't save you.
- **The search tools are reasonable, not the best possible.** A bigger budget, or an agent that searches over many
  rounds, could do better. This compares one request against one request.

## What's in the repo

| Path | What it holds |
|---|---|
| `xenolang/vesh.py`, `xenolang/core.py`, `xenolang/corpus.py` | The Vesh language (printer, parser, runtime), the sandbox and name check, and the verified corpus the codebase is built from |
| `xenolang/api.py` | The SubQ API client (standard library only) |
| `xenolang/legacy.py` | Generates the hidden programs, places them in the codebase, checks them, builds what each setup sees, runs and scores |
| `corpora/vesh/legacy_500k/`, `corpora/vesh/legacy_2m/` | The two builds: `files.json` (the codebase), `systems.json` (the pieces, where they are, and the tests), `report.json` |
| `analysis/legacy_coverage.py` | The ceiling of each setup |
| `analysis/legacy_report.py` | Every table, test and figure (`results/legacy_report.md`, `results/legacy_summary.json`) |
| `results/legacy_500k.jsonl`, `results/legacy_2m.jsonl` | Every request and every answer |
| `docs/xenolang.md` | The earlier experiment: learning a made-up language from code alone |

**To reproduce:** run `python -m xenolang.legacy build`, then `python -m xenolang.legacy run --cond <setup>
--samples 3` for each setup, then `python analysis/legacy_coverage.py` and `python analysis/legacy_report.py`. Set
`XL_SCALE=2m` for the 2.2M-token build. The API key is read from `.env` as `SAVANT_API_KEY`.
