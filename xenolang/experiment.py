"""Can a model learn an undocumented programming language from its codebase alone? One task per request.

    python -m xenolang.experiment --lang vesh --cond full-L [--tasks 40] [--workers 8] [--dry-run]

Conditions (pre-registered; see README):
  zero     no corpus: the task, one example test in the language, nothing else
  rag      BM25 over the corpus files with the task text as the query; the best files up to the size of full-S
  full-S   a random 1/16 of the corpus files (fixed order, so S is inside M is inside L)
  full-M   a random 1/4
  full-L   every corpus file

The tasks are MBPP test-split problems held out of the corpus. A task passes only if the reply's program parses,
uses only the language's own names (no Python builtin, method, keyword or module name: ``strict_violations``) and
passes all three of the problem's tests (one is shown in the prompt, two are hidden) in the sandbox.

Results: ``results/<lang>.jsonl`` (one record per task and condition, reply included).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .api import APIError, SubQClient
from .core import ROOT, Vocab, run_python, strict_violations
from .corpus import BUILD, lang_module

MODEL = "subq-savant-1.4"
RESULTS = ROOT / "results"
TASK_SEED, ORDER_SEED = 20261211, 1211
DISPLAY = {"vesh": ("Vesh", "vsh", "⍝"), "gorth": ("Gorth", "gth", "※")}
CONDS = ("zero", "rag", "full-S", "full-M", "full-L", "rag-M", "oracle", "full-H", "full-2x", "full-max")
MAX_CHARS = {"vesh": 4_500_000, "gorth": 4_000_000}       # ~2.2 and ~1.94 characters per token (measured on full-L)
FRACTION = {"full-S": 1 / 16, "full-M": 1 / 4, "full-H": 1 / 2, "full-L": 1.0}
SYSTEM = "You are an expert programmer. You learn new programming languages from their source code."


# ------------------------------------------------------------------------------------------------- corpus and tasks

def load(lang: str) -> tuple[list[dict], Vocab]:
    recs = [json.loads(l) for l in (BUILD / lang / "corpus.jsonl").read_text().splitlines()]
    return recs, Vocab(json.loads((BUILD / lang / "vocab.json").read_text()))


def split(recs: list[dict], n_tasks: int) -> tuple[list[dict], list[dict]]:
    """(tasks, corpus files). Tasks come from MBPP's test split; everything else is context, in a fixed random
    order."""
    common = set.intersection(*({json.loads(l)["task_id"] for l in (BUILD / g / "corpus.jsonl").read_text().splitlines()}
                                for g in DISPLAY))          # the same tasks in every generated language
    test = sorted((r for r in recs if r["split"] == "test" and r["task_id"] in common), key=lambda r: r["task_id"])
    tasks = random.Random(TASK_SEED).sample(test, n_tasks)
    held = {r["task_id"] for r in tasks}
    files = [r for r in recs if r["task_id"] not in held]
    random.Random(ORDER_SEED).shuffle(files)
    return sorted(tasks, key=lambda r: r["task_id"]), files


def render(lang: str, r: dict) -> str:
    name, ext, c = DISPLAY[lang]
    if r.get("io"):                                         # a stdin/stdout program (APPS): show one example run
        inp, out = r["io"][0]
        lines = lambda s: "\n".join(f"{c} {x}" for x in s.rstrip("\n").split("\n")[:12])  # noqa: E731
        return (f"{c} ==== file: programs/a{r['task_id']}.{ext} ====\n{c} {r['description'].strip()}\n"
                + r["source"].rstrip() + f"\n{c} example input:\n{lines(inp)}\n{c} expected output:\n{lines(out)}\n")
    return (f"{c} ==== file: problems/p{r['task_id']:04d}.{ext} ====\n{c} {r['description'].strip()}\n"
            + r["source"].rstrip() + f"\n{c} tests\n" + "\n".join(r["tests"]) + "\n")


def beyond(lang: str) -> list[dict]:
    """Code past the current maximum, in rung order: CRUXEval/HumanEval (extra.jsonl), then APPS (apps.jsonl);
    each in a fixed random order."""
    out = []
    for i, name in enumerate(("extra.jsonl", "apps.jsonl")):
        path = BUILD / lang / name
        if path.exists():
            recs = [json.loads(l) for l in path.read_text().splitlines()]
            random.Random(ORDER_SEED + 1 + i).shuffle(recs)
            out += recs
    return out


def prefix(files: list[str], fraction: float) -> list[str]:
    total = sum(map(len, files))
    out, size = [], 0
    for f in files:
        if out and size + len(f) > fraction * total:
            break
        out.append(f)
        size += len(f)
    return out


# ------------------------------------------------------------------------------------------------------------ BM25

TOKEN = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+|[^\sA-Za-z_0-9]")


def bm25_rank(docs: list[str], query: str, k1: float = 1.5, b: float = 0.75) -> list[int]:
    toks = [TOKEN.findall(d.lower()) for d in docs]
    avg = sum(map(len, toks)) / len(toks)
    df: dict[str, int] = {}
    for t in toks:
        for w in set(t):
            df[w] = df.get(w, 0) + 1
    q = TOKEN.findall(query.lower())
    scores = []
    for i, t in enumerate(toks):
        tf: dict[str, int] = {}
        for w in t:
            tf[w] = tf.get(w, 0) + 1
        s = 0.0
        for w in q:
            if w in tf:
                idf = math.log(1 + (len(docs) - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(t) / avg))
        scores.append(s)
    return sorted(range(len(docs)), key=lambda i: -scores[i])


def rag_context(files: list[str], query: str, budget: int) -> list[str]:
    out, size = [], 0
    for i in bm25_rank(files, query):
        if size + len(files[i]) > budget:
            continue
        out.append(files[i])
        size += len(files[i])
    return out


# --------------------------------------------------------------------------------------------------------- prompts

def entry_name(lang: str, r: dict) -> str:
    L = lang_module(lang)
    import ast
    return [n.name for n in ast.parse(r["python"]).body if isinstance(n, ast.FunctionDef)][-1] if L else ""


def task_text(lang: str, r: dict) -> str:
    name, ext, _ = DISPLAY[lang]
    return (f"Task: {r['description'].strip()}\n\nThe function must be named `{entry_name(lang, r)}`. "
            f"One of the tests it must pass, written in {name}:\n\n```\n{r['tests'][0]}\n```\n")


def prompt(lang: str, cond: str, r: dict, context: list[str]) -> str:
    name, ext, _ = DISPLAY[lang]
    head = ""
    if context:
        head = (f"# The {name} codebase\n\nBelow is source code written in {name}, a programming language you have "
                f"never seen. It has no documentation, no specification and no comments that explain it: the code "
                f"is all there is. Each file is one small program followed by its tests.\n\n" + "\n".join(context)
                + "\n\n")
    return head + f"""# Your task

Write a program in {name}.

{task_text(lang, r)}
Use only {name}. In particular, use {name}'s own names for built-in functions, methods, modules and named
arguments: a program that uses names from Python or any other language is rejected. Answer with exactly one
```{ext} code block holding the complete program (the function and any helpers it needs). Do not include tests.
"""


def extract(reply: str, ext: str) -> str | None:
    blocks = re.findall(r"```[^\n`]*\n(.*?)```", reply, re.S)
    tagged = re.findall(rf"```{ext}\s*\n(.*?)```", reply, re.S)
    pick = tagged or blocks
    return pick[-1] if pick else None


# --------------------------------------------------------------------------------------------------------- scoring

def score(lang: str, vocab: Vocab, code: str | None, r: dict) -> dict:
    L = lang_module(lang)
    if code is None:
        return {"passed": False, "fail": "no code block"}
    try:
        tree = L.parse_source(code, vocab)
    except SyntaxError as e:
        return {"passed": False, "fail": "syntax", "detail": str(e)[:300]}
    except RecursionError:
        return {"passed": False, "fail": "syntax", "detail": "too deeply nested"}
    bad = strict_violations(tree, vocab)
    if bad:
        return {"passed": False, "fail": "foreign names", "detail": bad[:20]}
    import ast
    tests = [ast.unparse(L.parse_source(t, vocab)) for t in r["tests"]]
    res = run_python(ast.unparse(tree), tests, runtime=L.RUNTIME, timeout=30)
    if "results" not in res:
        return {"passed": False, "fail": "load" if "load_error" in res else "timeout", "detail": res}
    ok = [x is None for x in res["results"]]
    return {"passed": all(ok), "tests_passed": sum(ok), "fail": None if all(ok) else "tests",
            "detail": res["results"]}


def hidden(task_id: int) -> list[dict]:
    from .hidden import OUT as HIDDEN
    return json.loads(HIDDEN.read_text()).get(str(task_id), [])


def score_strict(lang: str, vocab: Vocab, code: str | None, r: dict) -> dict:
    """The secondary score: the three MBPP tests plus the task's hidden perturbed tests (xenolang/hidden.py)."""
    from .hidden import EQ_RUNTIME, python_tests
    import ast
    L = lang_module(lang)
    if code is None:
        return {"strict_passed": False}
    try:
        tree = L.parse_source(code, vocab)
    except (SyntaxError, RecursionError):
        return {"strict_passed": False}
    if strict_violations(tree, vocab):
        return {"strict_passed": False}
    tests = [ast.unparse(L.parse_source(t, vocab)) for t in r["tests"]]
    extra = python_tests(entry_name(lang, r), hidden(r["task_id"]))
    res = run_python(ast.unparse(tree), tests + extra, runtime=L.RUNTIME + EQ_RUNTIME, timeout=60)
    ok = [x is None for x in res.get("results", [])]
    return {"strict_passed": bool(ok) and all(ok) and len(ok) == len(tests) + len(extra),
            "strict_tests": [sum(ok), len(tests) + len(extra)]}


# ------------------------------------------------------------------------------------------------------------- run

def done_ids(path: Path, cond: str, sample: int = 0) -> set[int]:
    """Task ids with a record for this condition and sample that did not fail on an API error."""
    if not path.exists():
        return set()
    out = set()
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r.get("cond") == cond and r.get("sample", 0) == sample and not r.get("error"):
            out.add(r["task_id"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", required=True, choices=sorted(DISPLAY))
    ap.add_argument("--cond", required=True, choices=CONDS)
    ap.add_argument("--tasks", type=int, default=40)
    ap.add_argument("--only", help="comma-separated task ids")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=64000)
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume", action="store_true", help="skip tasks that already have a record without an API error")
    ap.add_argument("--sample", type=int, default=0, help="repeat index (records carry it; --resume is per sample)")
    a = ap.parse_args()
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    recs, vocab = load(a.lang)
    tasks, files = split(recs, a.tasks)
    if a.only:
        keep = {int(x) for x in a.only.split(",")}
        tasks = [t for t in tasks if t["task_id"] in keep]
    if a.resume:
        tasks = [t for t in tasks
                 if t["task_id"] not in done_ids(Path(a.out or RESULTS / f"{a.lang}.jsonl"), a.cond, a.sample)]
    texts = [render(a.lang, f) for f in files]
    texts_all = texts + [render(a.lang, f) for f in beyond(a.lang)] if a.cond in ("full-2x", "full-max") else texts
    budget = sum(map(len, prefix(texts, FRACTION["full-S"])))
    budget_m = sum(map(len, prefix(texts, FRACTION["full-M"])))
    out = Path(a.out or RESULTS / f"{a.lang}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    name, ext, _ = DISPLAY[a.lang]

    def one(r: dict) -> dict:
        if a.cond == "zero":
            ctx = []
        elif a.cond == "rag":
            ctx = rag_context(texts, r["description"] + "\n" + r["tests"][0], budget)
        elif a.cond == "rag-M":
            ctx = rag_context(texts, r["description"] + "\n" + r["tests"][0], budget_m)
        elif a.cond == "oracle":                           # retrieval that has seen the answer: an upper bound
            ctx = rag_context(texts, r["source"] + "\n" + "\n".join(r["tests"]), budget)
        elif a.cond == "full-2x":
            ctx = prefix(texts_all, 2 * sum(map(len, texts)) / sum(map(len, texts_all)))
        elif a.cond == "full-max":                         # just over 2M tokens (MAX_CHARS, measured chars/token)
            ctx = prefix(texts_all, min(1.0, MAX_CHARS[a.lang] / sum(map(len, texts_all))))
        else:
            ctx = prefix(texts, FRACTION[a.cond])
        user = prompt(a.lang, a.cond, r, ctx)
        rec = {"lang": a.lang, "cond": a.cond, "sample": a.sample, "task_id": r["task_id"], "files": len(ctx), "chars": len(user),
               "model": MODEL, "max_tokens": a.max_tokens}
        if a.dry_run:
            return rec
        client = SubQClient(os.environ["SAVANT_API_KEY"], MODEL, timeout_s=1800, max_attempts=10, stream=True)
        try:
            comp = client.complete([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                                   max_tokens=a.max_tokens, reasoning_effort="high", purpose=f"{a.lang}-{a.cond}")
        except APIError as e:
            return rec | {"error": f"{type(e).__name__}: {e}"[:500]}
        reply = comp.message.get("content") or ""
        code = extract(reply, ext)
        rec.update(usage=comp.usage, latency_s=round(comp.latency_s, 1), finish_reason=comp.finish_reason,
                   reply=reply[-12000:], code=code)
        rec.update(score(a.lang, vocab, code, r))
        rec.update(score_strict(a.lang, vocab, code, r))
        return rec

    with ThreadPoolExecutor(max_workers=max(1, min(a.workers, len(tasks)))) as ex:
        for rec in ex.map(one, tasks):
            if not a.dry_run:
                with lock, out.open("a") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(json.dumps({k: rec.get(k) for k in ("lang", "cond", "task_id", "files", "chars", "passed", "fail",
                                                      "error")}
                             | {"prompt_tokens": (rec.get("usage") or {}).get("prompt_tokens")},
                             ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
