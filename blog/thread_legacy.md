# X thread: legacy migration (draft — not posted)

Each post is under 280 characters. Replace `<REPO>` with the public link to LEGACY.md before posting (X counts any link as 23 characters).

---

**1/7** — image: `figures/legacy.png`

Can a model rebuild a system whose logic is scattered across a 571K-token codebase, in a language it has never seen?

One request with the whole codebase: 68% exactly right.
The best retriever I built: 38%. BM25: 20%.

🧵 @subquadratic #BuiltWithSavant #contest

---

**2/7** — no image

The setup: 10 made-up systems hidden in a Vesh codebase (my generated language, where + subtracts and < means >).

Each has 30 rules, helpers, random constants and 5 later patches that override them. 60 pieces, each in a different random file. Random names, random numbers.

---

**3/7** — no image

The task shows only the dispatch function. Savant must write a self-contained version: every rule, helper and final constant value.

A level-4 rule needs 7 files from anywhere in the codebase. Nothing in the task names them. Missing one piece gives a wrong number.

---

**4/7** — no image

Why retrieval loses: both retrievers scored exactly at their ceilings, the share of operations whose every piece they found (20% and 37%).

Savant used everything it was given. With only the 60 right files it scores 100%. Finding the pieces is the hard part.

---

**5/7** — no image

Whole codebase vs the multi-hop retriever: +30 points, better on 9 of 10 systems (p = 0.008).
vs BM25: +48 points, 10 of 10.

Even half the codebase in one request (277K tokens) gets only 11%. The task needs all of it at once.

---

**6/7** — image: `figures/legacy_length.png`

The honest limit: I first built this at 2.2M tokens and full context lost to retrieval.

Keeping all 60 pieces in the prompt and growing only the code around them: 98% at 150K, 95% at 554K, 52% at 1.1M, 18% at 2.2M. So I ran the main test at 571K.

---

**7/7** — no image

240 scored requests, 8 conditions, 3 samples, paired tests, a coverage ceiling for each condition, every reply saved:

<REPO>

Part 2. Part 1: can Savant learn an unseen language from code alone?

@subquadratic #BuiltWithSavant #contest
