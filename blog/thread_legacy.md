# X thread: legacy migration (draft — not posted)

Each post is under 280 characters (X counts the link as 23).

---

**1/7** — image: `figures/legacy.png`

I hid 10 small programs inside a huge codebase (571K tokens), written in a language I made up, so no AI has seen it.

Then I asked @subquadratic's Savant to rebuild them.

Reading the whole codebase at once: 68% right.
Best search approach: 38%.

🧵 #BuiltWithSavant #contest

---

**2/7** — no image

The language is called Vesh, and it's built to confuse: + subtracts, < means "greater than", and arguments go in reverse.

Each hidden program is split into 60 small pieces, and every piece goes into a different random file. Nothing has a meaningful name.

---

**3/7** — no image

Some values are changed later in another file, and the later one is what counts.

So getting one rule right can take 7 pieces from 7 places, none of them mentioned in the question. Miss one and the answer is wrong.

---

**4/7** — no image

Why search falls short: it only gets a slice of the codebase, and it can't follow the trail far enough.

Savant got right almost exactly what search found, and nothing more. Given just the 60 right files, it scored 100%. Finding the pieces is the hard part.

---

**5/7** — no image

Reading everything beat the better search method on 9 of 10 programs, by 30 points on average. Plain keyword search got 20%.

Even half the codebase in one request only got 11%. You really need all of it.

---

**6/7** — image: `figures/legacy_length.png`

Where it stops working: I first tried this at 2.2M tokens and it fell apart.

So I kept every piece in and only added more code around them: 98% right at 150K tokens, 90% at 556K, 41% at 1.1M, 15% at 2.2M.

The sweet spot is around half a million.

---

**7/7** — no image

Everything is open: the code, the made-up language, every answer Savant gave, and how each one was scored.

https://github.com/qeinstein/context-wsp/blob/main/LEGACY.md

@subquadratic #BuiltWithSavant #contest
