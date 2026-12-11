# X thread (draft — not posted)

Each post is under 280 characters. Replace `<REPO>` with the public repo URL before posting.

---

**1/8** — image: `figures/languages.png`

I invented two programming languages no model has seen. No docs, no spec. @subquadratic's Savant got only code written in them.

Could it learn them well enough to write new, correct programs?

Then I pushed it to 2M+ tokens in one request. 🧵 #BuiltWithSavant #contest

---

**2/8** — no image

Vesh lies to you: `+` subtracts, `~` adds, `<` means greater-than, arguments go in reverse, lists start at 1 and index 0 is the last item.

Gorth is a postfix stack language made of glyphs.

Every builtin in both is a made-up word. 900+ verified programs each.

---

**3/8** — image: `figures/ladder.png`

Result 1: with no code, Savant solves 0% of tasks in either language.

With ~13K tokens of example code: 69% (Vesh) and 74% (Gorth), written only in the language's own vocabulary. With hidden extra tests too: 67% and 73%.

It learned the languages from code alone.

---

**4/8** — image: `figures/retrieval.png`

Result 2, the honest one: past that point, more code didn't help.

1/16 → 1/4 → 1/2 → the whole corpus → 2x: flat within noise. BM25 retrieval at 13K tokens matched the whole codebase (−1.5 pts, p=0.63).

I pre-registered that test, and the answer was no.

---

**5/8** — image: `figures/example.png`

Result 3: Savant still writes working code with 2.1–2.2M tokens of an alien language in one request.

Here it is in Gorth at 2,083,604 tokens: 13/13 tests passed, including hidden ones.

Vesh at 2.2M: 67%. Blood at 2.0M: 80%.

---

**6/8** — no image

But Gorth drops to 55% at 2M, and I traced why.

The top rung is mostly stdin scripts that never `return`. Savant copies the dominant style: its answers drop the return glyph (98% → 77%) and syntax errors triple.

Long context also means absorbing the context's habits.

---

**7/8** — no image

Third language: Blood, a real systems language first released in Jan 2026, compiled and run with its own compiler.

Savant already solved 79% with no context, so it isn't truly unseen. A useful control, not the headline.

---

**8/8** — no image

3,210 scored requests, 3 languages, 10 context rungs, 3 samples, paired permutation tests, hidden tests, leakage checks. Everything is reproducible:

<REPO>

@subquadratic #BuiltWithSavant #contest
