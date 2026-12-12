"""Legacy migration: reimplement a system whose logic is scattered across a large codebase in an unseen language.

    python -m xenolang.legacy build                         # generate, place and verify the project
    python -m xenolang.legacy run --cond full [--samples 3] [--workers 2] [--only tariff] [--dry-run]
    XL_SCALE=2m python -m xenolang.legacy ...               # the 2.2M-token build (default: 500k, ~571K tokens)

Why this needs a long context
-----------------------------
The first experiment (``experiment.py``) showed that MBPP-sized tasks are local: any 13K-token sample of the code
teaches enough of the language, and more context does not help. Here a task's answer depends on many small facts,
each stated exactly once at a random place in a large Vesh codebase:

- a *system* (e.g. ``tariff_dispatch(op, x)``) dispatches each operation code to a rule function;
- each rule may call one or two helpers and read module-level constants;
- some helpers read a constant too;
- some constants are reassigned later in the codebase (a patch), and the later value is the one that counts.

The rules, helpers and constants have random names, and their constants are random, so nothing can be guessed: a
rule is right only if every piece it depends on was found and read. The task shows the dispatch function; the model
must write a self-contained Vesh function equal to it for every operation, scored per operation (3 tests each).

The codebase is the Vesh corpus (MBPP, then CRUXEval/HumanEval, then APPS, in the same fixed order as before), with
each project piece inserted into a different, randomly chosen file, up to MAX_CHARS. Ten systems share the codebase.

Conditions (each one task per request; Savant 1.4, reasoning high):
  zero        no code
  rag         BM25 over the files, query = the task, best files up to RAG_CHARS (~140K tokens)
  rag-iter    multi-hop retrieval that follows rare identifiers from the task and from retrieved files, same budget
  oracle      exactly the files that hold this system's pieces, in codebase order (perfect retrieval; an upper bound)
  full-S/M/H  the first 1/16, 1/4, 1/2 of the codebase (pieces sit in random files, so each holds a share of them)
  full        the whole codebase
  hay-S/M/H   every piece of this system, plus the first 1/16, 1/4, 1/2 of the codebase: recall against length
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import experiment as E
from . import vesh
from .core import ROOT, run_python, strict_violations

LANG = "vesh"
SEED = 20261212
SCALES = {"2m": 4_500_000, "500k": 1_150_000}               # codebase size in characters (~2.05 per token)
SCALE = os.environ.get("XL_SCALE", "500k")                  # which build: XL_SCALE=2m for the 2.2M-token one
OUT = ROOT / "corpora" / LANG / f"legacy_{SCALE}"
RESULTS = ROOT / "results" / f"legacy_{SCALE}.jsonl"
SYSTEMS = ("tariff", "ledger", "payroll", "freight", "rebate", "quota", "billing", "routing", "audit", "escrow")
N_OPS, N_HELPERS, N_CONSTS, N_PATCHES, N_TESTS = 30, 10, 14, 5, 3
MAX_CHARS = SCALES[SCALE]
RAG_CHARS = 284_000                                         # retrieval budget, ~140K tokens, at every scale
FRACTION = {"full-S": 1 / 16, "full-M": 1 / 4, "full-H": 1 / 2, "full": 1.0}
CONDS = ("zero", "rag", "rag-iter", "oracle", "full-S", "full-M", "full-H", "full", "hay-S", "hay-M", "hay-H")
HAY = {"hay-S": 1 / 16, "hay-M": 1 / 4, "hay-H": 1 / 2}


# ------------------------------------------------------------------------------------------------------- generation

def word_maker(rng: random.Random, avoid: set[str]):
    on, nu, co = "bdfgklmnprstvzh", ["a", "e", "i", "o", "u", "ai", "ou", "ei"], ["", "", "n", "r", "l", "s", "k", "m"]
    seen = set(avoid)

    def make(parts: int = 2, upper: bool = False) -> str:
        while True:
            w = "_".join("".join(rng.choice(on) + rng.choice(nu) + rng.choice(co) for _ in range(rng.choice((1, 2))))
                         for _ in range(parts))
            w = w.upper() if upper else w
            if w not in seen and w.lower() not in seen and len(w) >= 5:
                seen.add(w)
                return w
    return make


LEVELS = 5                                                  # dependency depth of an operation: 0 (rule only) .. 4


def make_system(name: str, rng: random.Random, word) -> dict:
    """Python source pieces for one system, plus its ground-truth tests.

    Operations have five dependency levels, six operations each, so a partial context can answer some of them:
      0: the rule uses only literals                    (needs the entry and the rule: 2 files)
      1: the rule reads one constant                    (3 files: plus the constant's final value)
      2: the rule calls one helper that uses literals   (3 files)
      3: the rule calls a helper that reads a constant, and reads a constant itself   (up to 5 files)
      4: the rule calls two such helpers and reads a constant                         (up to 7 files)
    """
    consts = [word(2, upper=True) for _ in range(N_CONSTS)]
    value = {c: rng.randint(3, 97) for c in consts}
    pure = [word(2) for _ in range(N_HELPERS // 2)]
    reads = [word(2) for _ in range(N_HELPERS - N_HELPERS // 2)]
    rules = [word(2) for _ in range(N_OPS)]
    levels = [i % LEVELS for i in range(N_OPS)]
    rng.shuffle(levels)
    lit = lambda lo, hi: rng.randint(lo, hi)  # noqa: E731
    pieces = [{"kind": "const", "name": c, "src": f"{c} = {value[c]}\n"} for c in consts]
    used: set[str] = set()
    for h in pure:
        a, b, m = lit(2, 9), lit(1, 19), lit(7, 41)
        body = rng.choice([f"    return (x * {a} + {b}) % {m}\n",
                           f"    return abs(x - {m}) // {a} + {b}\n",
                           f"    if x < {m}:\n        return x * {a} - {b}\n    return x - {m} + {b}\n"])
        pieces.append({"kind": "helper", "name": h, "src": f"def {h}(x):\n{body}"})
    for h in reads:
        k, a, b, m = rng.choice(consts), lit(2, 9), lit(1, 19), lit(7, 41)
        used.add(k)
        body = rng.choice([f"    return (x * {a} + {k}) % {m}\n",
                           f"    return abs(x - {k}) // {a} + {b}\n",
                           f"    if x < {k}:\n        return x * {a} - {b}\n    return x - {k} + {m}\n",
                           f"    return max(x % {m}, {k} % {m}) * {a} - {b}\n"])
        pieces.append({"kind": "helper", "name": h, "src": f"def {h}(x):\n{body}"})
    for r, level in zip(rules, levels):
        c, d, e, m = lit(2, 7), lit(2, 13), lit(1, 40), lit(7, 53)
        k1, k2 = rng.sample(consts, 2)
        if level == 0:
            body = rng.choice([f"    return (x * {c} + {e}) % {m} - {d}\n",
                               f"    if x % {d} == {c}:\n        return x // {c} + {e}\n    return x * {c} - {m}\n",
                               f"    return max(x - {e}, {m}) * {c} - min(x, {d})\n"])
        elif level == 1:
            used.add(k1)
            body = rng.choice([f"    return (x * {c} + {k1}) % {m}\n",
                               f"    if x > {k1}:\n        return x - {k1} * {c}\n    return x + {e}\n",
                               f"    return abs(x - {k1}) * {c} + {d}\n"])
        elif level == 2:
            h = rng.choice(pure)
            body = rng.choice([f"    return {h}(x + {c}) * {d} - {e}\n",
                               f"    t = {h}(x)\n    if t > {e}:\n        return t - {d}\n    return t * {c}\n"])
        elif level == 3:
            h = rng.choice(reads)
            used.add(k1)
            body = rng.choice([f"    t = {h}(x)\n    if t > {k1}:\n        return t - {e}\n    return t * {c} + {k1}\n",
                               f"    return max({h}(x), {k1}) - min(x, {e}) * {c}\n"])
        else:
            h1, h2 = rng.sample(reads, 2)
            used.add(k1)
            body = rng.choice([f"    return {h1}(x + {c}) - {h2}(x) * {d} + {k1}\n",
                               f"    t = {h1}(x) + {h2}(x)\n    if t % 2 == 0:\n        return t // 2 + {k1}\n"
                               f"    return t * {c} - {e}\n",
                               f"    if x % {d} == {k1} % {d}:\n        return {h1}(x) + {e}\n    return {h2}(x - {k1})\n"])
        pieces.append({"kind": "rule", "name": r, "src": f"def {r}(x):\n{body}"})
    entry = f"{name}_dispatch"
    branches = "".join(f"    {'if' if i == 0 else 'elif'} op == {i + 1}:\n        return {r}(x)\n"
                       for i, r in enumerate(rules))
    pieces.append({"kind": "entry", "name": entry, "src": f"def {entry}(op, x):\n{branches}    return 0\n"})
    for c in rng.sample(sorted(used), min(N_PATCHES, len(used))):   # patch constants that matter
        new = rng.choice([v for v in range(3, 98) if v != value[c]])
        pieces.append({"kind": "patch", "name": c, "src": f"{c} = {new}\n"})
    xs = [[rng.randint(-60, 300) for _ in range(N_TESTS)] for _ in range(N_OPS)]
    return {"system": name, "entry": entry, "pieces": pieces, "xs": xs, "rules": rules, "levels": levels}


def place(systems: list[dict], n_files: int, rng: random.Random) -> None:
    """Give every piece its own file index, all distinct; a patch always lands after its constant's definition."""
    total = sum(len(s["pieces"]) for s in systems)
    slots = rng.sample(range(n_files), total)
    i = 0
    for s in systems:
        defs = {}
        for p in s["pieces"]:
            p["file"] = slots[i]
            i += 1
            if p["kind"] == "const":
                defs[p["name"]] = p
        for p in s["pieces"]:
            if p["kind"] == "patch" and p["file"] < defs[p["name"]]["file"]:
                d = defs[p["name"]]
                p["file"], d["file"] = d["file"], p["file"]  # swap so the definition comes first


def codebase_records() -> list[dict]:
    recs, _ = E.load(LANG)
    files = list(recs)
    random.Random(E.ORDER_SEED).shuffle(files)
    return files + E.beyond(LANG)


def insert(text: str, piece: str) -> str:
    """Put a project piece into a rendered file, after the program and before its tests or example run."""
    for marker in ("\n⍝ tests\n", "\n⍝ example input:\n"):
        if marker in text:
            a, b = text.split(marker, 1)
            return a + "\n" + piece.rstrip() + marker + b
    return text.rstrip() + "\n" + piece


def build() -> dict:
    rng = random.Random(SEED)
    _, vocab = E.load(LANG)
    recs = codebase_records()
    texts = [E.render(LANG, r) for r in recs]
    keep, size = [], 0
    for t in texts:                                        # the codebase: the first MAX_CHARS of the fixed order
        if size + len(t) > MAX_CHARS:
            break
        keep.append(t)
        size += len(t)
    filler_words = set(re.findall(r"[A-Za-z_]\w*", "".join(keep)))
    word = word_maker(rng, filler_words | set(vocab.to_py) | set(vocab.to_alien) | vesh.RESERVED)
    systems = [make_system(n, rng, word) for n in SYSTEMS]
    place(systems, len(keep), rng)
    names = {p["name"] for s in systems for p in s["pieces"]} | {"x", "op", "t"}
    # Ground truth: run the whole project in codebase order (later assignments win, as in Python modules).
    order = sorted((p for s in systems for p in s["pieces"]), key=lambda p: p["file"])
    py = "".join(p["src"] for p in order)
    ns: dict = {}
    exec(compile(py, "project", "exec"), ns)               # trusted: generated above
    for s in systems:
        s["want"] = [[ns[s["entry"]](op + 1, x) for x in s["xs"][op]] for op in range(N_OPS)]
    # Vesh: print each piece, then check the whole project round-trips through Vesh's parser to the same answers.
    for p in order:
        p["vesh"] = vesh.print_module(ast.parse(p["src"]), vocab, {}, defined=names)
    back = vesh.parse_source("".join(p["vesh"] for p in order), vocab)
    ns2: dict = {}
    exec(compile(vesh.RUNTIME + ast.unparse(back), "project-vesh", "exec"), ns2)
    for s in systems:
        got = [[ns2[s["entry"]](op + 1, x) for x in s["xs"][op]] for op in range(N_OPS)]
        assert got == s["want"], f"round trip differs for {s['system']}"
    for p in order:
        keep[p["file"]] = insert(keep[p["file"]], p["vesh"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "files.json").write_text(json.dumps(keep, ensure_ascii=False))
    (OUT / "systems.json").write_text(json.dumps(systems, ensure_ascii=False, indent=1))
    report = {"files": len(keep), "chars": sum(map(len, keep)), "systems": len(systems),
              "pieces": len(order), "project_chars": sum(len(p["vesh"]) for p in order)}
    (OUT / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


# --------------------------------------------------------------------------------------------------------- contexts

def load_built() -> tuple[list[str], list[dict]]:
    return json.loads((OUT / "files.json").read_text()), json.loads((OUT / "systems.json").read_text())


def task_text(s: dict) -> str:
    entry = next(p["vesh"] for p in s["pieces"] if p["kind"] == "entry")
    return (f"The project's function `{s['entry']}(op, x)` takes an operation code `op` (an integer from 1 to "
            f"{N_OPS}) and an integer `x`, and returns an integer. Here it is, as it appears in the codebase:\n\n"
            f"```vsh\n{entry.rstrip()}\n```")


class Index:
    """BM25 over the files with an inverted index (the query can be thousands of terms)."""

    def __init__(self, files: list[str], k1: float = 1.5, b: float = 0.75):
        import math
        self.n = len(files)
        self.tf: list[dict[str, int]] = []
        self.post: dict[str, list[int]] = {}
        lens = []
        for i, f in enumerate(files):
            tf: dict[str, int] = {}
            for w in E.TOKEN.findall(f.lower()):
                tf[w] = tf.get(w, 0) + 1
            self.tf.append(tf)
            lens.append(sum(tf.values()))
            for w in tf:
                self.post.setdefault(w, []).append(i)
        avg = sum(lens) / len(lens)
        self.norm = [k1 * (1 - b + b * n / avg) for n in lens]
        self.idf = {w: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5)) for w, p in self.post.items()}
        self.k1 = k1

    def df(self, w: str) -> int:
        return len(self.post.get(w, ()))

    def rank(self, terms) -> list[int]:
        score: dict[int, float] = {}
        for w in set(terms):
            for i in self.post.get(w, ()):
                t = self.tf[i][w]
                score[i] = score.get(i, 0.0) + self.idf[w] * t * (self.k1 + 1) / (t + self.norm[i])
        return sorted(score, key=lambda i: -score[i])


_INDEX: dict[int, Index] = {}


def index_of(files: list[str]) -> Index:
    if id(files) not in _INDEX:
        _INDEX[id(files)] = Index(files)
    return _INDEX[id(files)]


IDENT = re.compile(r"[a-z_][a-z_0-9]{3,}")


def rag_iter(files: list[str], query: str, budget: float, rounds: int = 4, per_round: int = 40,
             max_df: int = 12) -> list[int]:
    """Multi-hop retrieval that follows identifiers, a code-aware retriever stronger than plain BM25. It searches
    only on rare identifiers (common code tokens drown BM25 on code). Each hop takes
    the ``per_round`` best new files for the current terms, then adds every rare identifier (in at most ``max_df``
    files) from those files to the terms. After the last hop, the rest of the budget is filled by rank."""
    ix = index_of(files)
    terms = {w for w in IDENT.findall(query.lower()) if ix.df(w) <= max_df} or set(E.TOKEN.findall(query.lower()))
    chosen: list[int] = []
    size = 0
    for r in range(rounds + 1):
        new = []
        for i in ix.rank(terms):
            if r < rounds and len(new) >= per_round:
                break
            if i in chosen or size + len(files[i]) > budget:
                continue
            new.append(i)
            size += len(files[i])
        chosen += new
        terms |= {w for i in new for w in IDENT.findall(files[i].lower()) if ix.df(w) <= max_df}
    return chosen


def context(cond: str, s: dict, files: list[str]) -> list[str]:
    budget = RAG_CHARS
    if cond == "zero":
        return []
    if cond == "rag":
        idx, size = [], 0
        for i in index_of(files).rank(E.TOKEN.findall(task_text(s).lower())):
            if size + len(files[i]) <= budget:
                idx.append(i)
                size += len(files[i])
        return [files[i] for i in sorted(idx)]
    if cond == "rag-iter":
        return [files[i] for i in sorted(rag_iter(files, task_text(s), budget))]
    if cond == "oracle":
        return [files[i] for i in sorted({p["file"] for p in s["pieces"]})]
    if cond in HAY:                                         # every piece, plus a growing share of the rest
        n = len(E.prefix(files, HAY[cond]))
        return [files[i] for i in sorted(set(range(n)) | {p["file"] for p in s["pieces"]})]
    return E.prefix(files, FRACTION[cond])


def subset(s: dict, k: int) -> list[int]:
    """Operation codes asked for when a task covers only k operations: spread over the levels, fixed per system."""
    if k >= N_OPS:
        return list(range(1, N_OPS + 1))
    rng = random.Random(f"{SEED}-{s['system']}-{k}")
    by = {lv: [i + 1 for i, l in enumerate(s['levels']) if l == lv] for lv in range(LEVELS)}
    out = []
    while len(out) < k:
        for lv in range(LEVELS):
            left = [o for o in by[lv] if o not in out]
            if left and len(out) < k:
                out.append(rng.choice(left))
    return sorted(out)


def prompt(cond: str, s: dict, ctx: list[str], ops: list[int] | None = None) -> str:
    head = ""
    if ctx:
        head = ("# The codebase\n\nBelow is the source code of a project written in Vesh, a programming language you "
                "have never seen. There is no documentation, no specification and no comment that explains it: the "
                "code is all there is. The files form one project: module-level names are shared across files, and "
                "the files are loaded in the order shown, so a later assignment to a module-level name replaces an "
                "earlier one.\n\n" + "\n".join(ctx) + "\n\n")
    scope = (f"every operation code from 1 to {N_OPS}" if not ops or len(ops) >= N_OPS else
             "the operation codes " + ", ".join(map(str, ops)) + " (other codes are not tested)")
    return head + f"""# Your task

{task_text(s)}

Write, in Vesh, a self-contained function `{s['entry']}(op, x)` that returns exactly what the project's function
returns, for {scope} and every integer `x`. Your program will run on its own, without
the codebase: define every helper function and constant it needs, and do not rely on any name defined in the codebase.

Use only Vesh, including Vesh's own names for built-in functions. Answer with exactly one ```vsh code block holding
the complete program. Do not include tests.
"""


# ---------------------------------------------------------------------------------------------------------- scoring

def score(code: str | None, s: dict, vocab, ops: list[int] | None = None) -> dict:
    if code is None:
        return {"ops_correct": 0, "fail": "no code block"}
    try:
        tree = vesh.parse_source(code, vocab)
    except (SyntaxError, RecursionError) as e:
        return {"ops_correct": 0, "fail": "syntax", "detail": str(e)[:300]}
    bad = strict_violations(tree, vocab)
    if bad:
        return {"ops_correct": 0, "fail": "foreign names", "detail": bad[:20]}
    tests = [f"assert {s['entry']}({op + 1}, {x}) == {w}" for op in range(N_OPS)
             for x, w in zip(s["xs"][op], s["want"][op])]
    res = run_python(ast.unparse(tree), tests, runtime=vesh.RUNTIME, timeout=60)
    if "results" not in res:
        return {"ops_correct": 0, "fail": "load" if "load_error" in res else "timeout", "detail": res}
    ok = [x is None for x in res["results"]]
    per_op = [all(ok[op * N_TESTS:(op + 1) * N_TESTS]) for op in range(N_OPS)]
    asked = ops or list(range(1, N_OPS + 1))
    return {"ops_correct": sum(per_op[o - 1] for o in asked), "per_op": per_op, "fail": None}


# -------------------------------------------------------------------------------------------------------------- run

def done(path: Path, cond: str, sample: int) -> set[str]:
    if not path.exists():
        return set()
    return {r["system"] for r in map(json.loads, path.read_text().splitlines())
            if r["cond"] == cond and r["sample"] == sample and not r.get("error")}


def run(a: argparse.Namespace) -> int:
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    from .api import APIError, SubQClient
    files, systems = load_built()
    _, vocab = E.load(LANG)
    if a.only:
        systems = [s for s in systems if s["system"] in a.only.split(",")]
    out = Path(a.out) if a.out else RESULTS
    jobs = [(s, k) for k in range(a.samples) for s in systems
            if not (a.resume and s["system"] in done(out, a.cond, k))]
    lock = threading.Lock()

    def one(job: tuple[dict, int]) -> dict:
        s, sample = job
        ctx = context(a.cond, s, files)
        ops = subset(s, a.ops)
        user = prompt(a.cond, s, ctx, ops)
        rec = {"cond": a.cond, "sample": sample, "system": s["system"], "ops": ops, "files": len(ctx),
               "chars": len(user),
               "pieces_in_context": sum(1 for p in s["pieces"] if p["vesh"].rstrip() in "\n".join(ctx)),
               "model": E.MODEL}
        if a.dry_run:
            return rec
        client = SubQClient(os.environ["SAVANT_API_KEY"], E.MODEL, timeout_s=2400, max_attempts=10, stream=True)
        try:
            comp = client.complete([{"role": "system", "content": E.SYSTEM}, {"role": "user", "content": user}],
                                   max_tokens=a.max_tokens, reasoning_effort="high", purpose=f"legacy-{a.cond}")
        except APIError as e:
            return rec | {"error": f"{type(e).__name__}: {e}"[:500]}
        reply = comp.message.get("content") or ""
        code = E.extract(reply, "vsh")
        rec.update(usage=comp.usage, latency_s=round(comp.latency_s, 1), finish_reason=comp.finish_reason,
                   reply=reply[-20000:], code=code)
        rec.update(score(code, s, vocab, ops))
        return rec

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=max(1, min(a.workers, len(jobs) or 1))) as ex:
        for rec in ex.map(one, jobs):
            if not a.dry_run:
                with lock, out.open("a") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(json.dumps({k: rec.get(k) for k in ("cond", "sample", "system", "files", "chars",
                                                      "pieces_in_context", "ops_correct", "fail", "error")}
                             | {"prompt_tokens": (rec.get("usage") or {}).get("prompt_tokens")}), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    r = sub.add_parser("run")
    r.add_argument("--cond", required=True, choices=CONDS)
    r.add_argument("--samples", type=int, default=1)
    r.add_argument("--workers", type=int, default=2)
    r.add_argument("--max-tokens", type=int, default=64000)
    r.add_argument("--only")
    r.add_argument("--ops", type=int, default=N_OPS, help="ask for only this many operations (spread over levels)")
    r.add_argument("--out", help="results file (default results/legacy.jsonl)")
    r.add_argument("--resume", action="store_true")
    r.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.cmd == "build":
        print(json.dumps(build()))
        return 0
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
