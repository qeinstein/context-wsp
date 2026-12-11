"""The third language: Blood, a real systems language created in 2026 (github.com/jkindrix/blood).

    python -m xenolang.blood --cond full-L [--tasks 30] [--workers 4] [--dry-run]

Same design as experiment.py, with Blood's own repository as the codebase and Blood's own compiler as the judge.

Corpus: every ``.blood`` file under stdlib/, examples/, corpus/, tests/ and benchmarks/ of Blood at commit
``BLOOD_COMMIT`` (no Markdown documentation, no specification), in a fixed random order, capped at ``CAP_CHARS``.
``full-S`` / ``full-M`` / ``full-L`` take the first 1/16, 1/4 and all of it; ``rag`` takes BM25's best files up to the
size of ``full-S``; ``zero`` gives none.

Tasks: MBPP test-split problems whose three tests call one function with integers, strings and lists of integers and
expect an integer or a boolean (``eligible``); 30 are drawn with the experiment's seed. The prompt gives the exact
Blood signature and one example call; the model writes the function. Scoring appends our own ``main`` that calls the
function on all three tests (two never shown) and prints each result; the program is compiled and run with Blood's
compiler (the project's x86-64 seed, in a linux/amd64 container with LLVM 18) and passes only if every printed line
matches.

Results: ``results/blood.jsonl``. Records are saved unscored as each reply arrives; ``python -m xenolang.rescore``
compiles and scores them (one container batch).
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .api import APIError, SubQClient
from .core import ROOT, load_mbpp, split_of
from .experiment import FRACTION, done_ids, MODEL, ORDER_SEED, RESULTS, TASK_SEED, prefix, rag_context

BLOOD_DIR = ROOT / "external" / "blood"
BLOOD_COMMIT = "a74a408cc767dc1cd59c28c81d726daa945ac7b0"
CORPUS_DIRS = ("stdlib", "examples", "corpus", "tests", "benchmarks")
CAP_CHARS = 2_000_000
IMAGE = "localhost/blood-env"
SYSTEM = "You are an expert programmer. You learn new programming languages from their source code."
CONDS = ("zero", "rag", "full-S", "full-M", "full-L", "rag-M", "full-H", "full-2x", "full-max")
BLOOD_WORDS = {"str", "fn", "let", "mut", "type", "match", "self", "Self", "ref", "struct", "enum", "impl", "use", "mod",
               "loop", "in", "if", "else", "while", "for", "return", "true", "false", "effect", "handler", "perform",
               "resume", "pure", "trait", "where", "as", "const", "static", "pub", "linear", "affine", "region"}


# ------------------------------------------------------------------------------------------------------- the corpus

def corpus_texts() -> list[str]:
    paths = sorted(p for d in CORPUS_DIRS for p in (BLOOD_DIR / d).rglob("*.blood"))
    random.Random(ORDER_SEED).shuffle(paths)
    out, size = [], 0
    for p in paths:
        t = f"// ==== file: {p.relative_to(BLOOD_DIR)} ====\n" + p.read_text(errors="replace").rstrip() + "\n"
        if size + len(t) > CAP_CHARS:
            continue
        out.append(t)
        size += len(t)
    return out


def corpus_texts_all() -> list[str]:
    """The current maximum (``corpus_texts``) followed by every other ``.blood`` file in the repository (including the
    self-hosted compiler), in a fixed random order: the rungs above full-L are prefixes of this list."""
    base = corpus_texts()
    key = lambda t: t.split("file: ", 1)[1].split(" ====", 1)[0]  # noqa: E731
    seen = {key(t) for t in base}
    rest = sorted(p for p in BLOOD_DIR.rglob("*.blood") if ".git" not in p.parts)
    random.Random(ORDER_SEED + 1).shuffle(rest)
    more = []
    for p in rest:
        t = f"// ==== file: {p.relative_to(BLOOD_DIR)} ====\n" + p.read_text(errors="replace").rstrip() + "\n"
        if key(t) not in seen:
            more.append(t)
    return base + more


# -------------------------------------------------------------------------------------------------------- the tasks

def blood_type(v) -> str | None:
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int):
        return "i64"
    if isinstance(v, str):
        return "&str"
    if isinstance(v, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in v):
        return "&Vec<i64>"
    return None


def parse_test(t: str) -> tuple[str, list, object] | None:
    try:
        node = ast.parse(t).body[0]
    except SyntaxError:
        return None
    if not (isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare) and len(node.test.ops) == 1
            and isinstance(node.test.ops[0], ast.Eq) and isinstance(node.test.left, ast.Call)
            and isinstance(node.test.left.func, ast.Name) and not node.test.left.keywords):
        return None
    try:
        args = [ast.literal_eval(a) for a in node.test.left.args]
        want = ast.literal_eval(node.test.comparators[0])
    except ValueError:
        return None
    return node.test.left.func.id, args, want


def safe_param(p: str) -> str:
    """Blood reads a capitalised name as a type path and reserves its keywords: rename such parameters."""
    if p[0].isupper():
        p = p.lower() + "_"
    return p + "_" if p in BLOOD_WORDS else p


def eligible(r: dict) -> dict | None:
    tests = [parse_test(t) for t in r["test_list"]]
    if any(t is None for t in tests) or len({t[0] for t in tests}) != 1 or r.get("test_setup_code", "").strip():
        return None
    name = tests[0][0]
    types = [[blood_type(a) for a in t[1]] for t in tests]
    if any(None in ts for ts in types) or any(ts != types[0] for ts in types):
        return None
    rets = {("bool" if isinstance(t[2], bool) else "i64" if isinstance(t[2], int) else None) for t in tests}
    if len(rets) != 1 or None in rets or not types[0]:
        return None
    try:
        fdef = [n for n in ast.parse(r["code"]).body if isinstance(n, ast.FunctionDef) and n.name == name][0]
    except (SyntaxError, IndexError):
        return None
    params = [safe_param(a.arg) for a in fdef.args.args]
    if len(set(params)) != len(params):
        return None
    if len(params) != len(types[0]) or any(abs(x) >= 2 ** 62 for t in tests for x in [t[2]] + [
            y for a in t[1] for y in (a if isinstance(a, list) else [a]) if isinstance(y, int)]):
        return None
    sig = f"fn {name}(" + ", ".join(f"{p}: {ty}" for p, ty in zip(params, types[0])) + f") -> {rets.pop()}"
    return {"task_id": r["task_id"], "description": r["text"], "name": name, "signature": sig,
            "tests": [{"args": t[1], "want": t[2]} for t in tests]}


def tasks(n: int) -> list[dict]:
    pool = [e for r in load_mbpp() if split_of(r["task_id"]) == "test" and (e := eligible(r))]
    return sorted(random.Random(TASK_SEED).sample(sorted(pool, key=lambda e: e["task_id"]), n),
                  key=lambda e: e["task_id"])


def py_literal(v) -> str:
    return json.dumps(v) if not isinstance(v, bool) else ("true" if v else "false")


def example(t: dict) -> str:
    ex = t["tests"][0]
    return f"{t['name']}(" + ", ".join(py_literal(a) for a in ex["args"]) + f") returns {py_literal(ex['want'])}"


# ---------------------------------------------------------------------------------------------------------- harness

def blood_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t") + '"'


def harness(code: str, t: dict) -> tuple[str, list[str]]:
    """The model's code with its own main (if any) renamed, plus our main; and the expected output lines."""
    code = re.sub(r"\bfn\s+main\s*\(", "fn __model_main(", code)
    lines, want = ["fn main() -> i32 {"], []
    for i, ex in enumerate(t["tests"]):
        args = []
        for j, a in enumerate(ex["args"]):
            if isinstance(a, list):
                v = f"v{i}_{j}"
                lines.append(f"    let mut {v}: Vec<i64> = Vec.new();")
                lines += [f"    {v}.push({x} as i64);" for x in a]
                args.append(f"&{v}")
            elif isinstance(a, bool):
                args.append("true" if a else "false")
            elif isinstance(a, int):
                args.append(f"({a} as i64)")
            else:
                args.append(blood_str(a))
        call = f"{t['name']}({', '.join(args)})"
        if isinstance(ex["want"], bool):
            lines.append(f'    if {call} {{ println("true"); }} else {{ println("false"); }}')
            want.append("true" if ex["want"] else "false")
        else:
            lines.append(f"    println_i64({call});")
            want.append(str(ex["want"]))
    lines += ["    0", "}"]
    return code.rstrip() + "\n\n" + "\n".join(lines) + "\n", want


RUN_SH = r'''
set -u
cd /w
one() {
  b="${1%.blood}"
  timeout 180 /blood/bootstrap/seed build "$1" -o "$b.bin" > "$b.build" 2>&1; echo $? > "$b.brc"
  if [ -x "$b.bin" ]; then timeout 20 "./$b.bin" > "$b.out" 2> "$b.err"; echo $? > "$b.rc"; fi
}
export -f one 2>/dev/null || true
ls *.blood | xargs -P 4 -I{} bash -c 'one "$@"' _ {}
'''

CACHE = ROOT / "scratch" / "blood-cache.json"


def compile_and_run(programs: dict[str, str]) -> dict[str, dict]:
    """Build and run each program with Blood's compiler (4 at a time, in one container), cached by source hash.
    {id: {build_rc, build, rc, out}}."""
    import hashlib
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    key = {k: hashlib.sha256(src.encode()).hexdigest() for k, src in programs.items()}
    todo = {k: src for k, src in programs.items() if key[k] not in cache}
    if todo:
        work = ROOT / "scratch" / "blood-runs"
        work.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            d = Path(tmp)
            for k, src in todo.items():
                (d / f"{k}.blood").write_text(src)
            (d / "run.sh").write_text(RUN_SH)
            env = dict(os.environ, CONTAINERS_MACHINE_PROVIDER="applehv")
            subprocess.run(["podman", "run", "--rm", "--platform", "linux/amd64", "--network", "none",
                            "-v", f"{BLOOD_DIR}:/blood:ro", "-v", f"{d}:/w", "-e",
                            "BLOOD_RUST_RUNTIME=/blood/bootstrap/libblood_runtime_blood.a", IMAGE, "bash", "/w/run.sh"],
                           env=env, capture_output=True, text=True, timeout=1200 + 60 * len(todo))
            for k in todo:
                rd = lambda ext: (d / f"{k}.{ext}").read_text(errors="replace") if (d / f"{k}.{ext}").exists() else None  # noqa: E731
                cache[key[k]] = {"build_rc": int((rd("brc") or "-1").strip() or -1), "build": (rd("build") or "")[-1500:],
                                 "rc": int(rd("rc").strip()) if rd("rc") and rd("rc").strip() else None,
                                 "out": rd("out")}
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        tmpf = CACHE.with_suffix(".tmp")
        tmpf.write_text(json.dumps(cache))
        os.replace(tmpf, CACHE)
    return {k: cache[key[k]] for k in programs}


def extract(reply: str) -> str | None:
    blocks = re.findall(r"```[^\n`]*\n(.*?)```", reply, re.S)
    return blocks[-1] if blocks else None


def judge(run: dict, want: list[str], first: int | None = None) -> dict:
    """Pass iff the program built and its first ``first`` printed lines (all of ``want`` by default) match. Lines
    are printed in test order, so a crash on a later test cannot hide an earlier result."""
    want = want if first is None else want[:first]
    if run["build_rc"] != 0:
        return {"passed": False, "fail": "compile", "detail": run["build"][-800:]}
    if run["rc"] is None or run["out"] is None:
        return {"passed": False, "fail": "no binary"}
    got = [x.strip() for x in run["out"].strip().splitlines()]
    ok = [i < len(got) and got[i] == w for i, w in enumerate(want)]
    clean = run["rc"] == 0 or len(got) >= len(want)
    return {"passed": all(ok) and clean, "tests_passed": sum(ok),
            "fail": None if all(ok) and clean else ("runtime" if run["rc"] != 0 else "tests"),
            "detail": {"got": got[:10], "want": want[:10], "rc": run["rc"]}}


# -------------------------------------------------------------------------------------------------------- the run

def prompt(t: dict, ctx: list[str]) -> str:
    head = ""
    if ctx:
        head = ("# The Blood codebase\n\nBelow is source code written in Blood, a programming language you have "
                "probably never seen. You get no documentation and no specification, only the code: library, "
                "examples, programs and tests.\n\n" + "\n".join(ctx) + "\n\n")
    return head + f"""# Your task

Write a function in Blood.

Task: {t['description'].strip()}

Its signature must be exactly:

    {t['signature']}

For example, {example(t)} (the example is written in Python notation). We add our own `main` that calls the function
and prints the results, so do not write `main`. Answer with exactly one ```blood code block holding the function and
any helpers it needs.
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cond", required=True, choices=CONDS)
    ap.add_argument("--tasks", type=int, default=30)
    ap.add_argument("--only")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=64000)
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume", action="store_true", help="skip tasks that already have a record without an API error")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--check-reference", action="store_true", help="compile the harness against stub programs")
    a = ap.parse_args()
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    ts = tasks(a.tasks)
    if a.only:
        keep = {int(x) for x in a.only.split(",")}
        ts = [t for t in ts if t["task_id"] in keep]
    if a.resume:
        ts = [t for t in ts if t["task_id"] not in done_ids(Path(a.out or RESULTS / "blood.jsonl"), a.cond, a.sample)]
    texts = corpus_texts()
    texts_all = corpus_texts_all() if a.cond in ("full-2x", "full-max") else texts
    budget = sum(map(len, prefix(texts, FRACTION["full-S"])))
    budget_m = sum(map(len, prefix(texts, FRACTION["full-M"])))
    out = Path(a.out or RESULTS / "blood.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    recs: list[dict] = []
    lock = threading.Lock()

    def one(t: dict) -> dict:
        if a.cond == "zero":
            ctx = []
        elif a.cond == "rag":
            ctx = rag_context(texts, t["description"] + "\n" + t["signature"], budget)
        elif a.cond == "rag-M":
            ctx = rag_context(texts, t["description"] + "\n" + t["signature"], budget_m)
        elif a.cond == "full-H":
            ctx = prefix(texts, 0.5)
        elif a.cond == "full-2x":
            ctx = prefix(texts_all, 2 * sum(map(len, texts)) / sum(map(len, texts_all)))
        elif a.cond == "full-max":
            ctx = texts_all
        else:
            ctx = prefix(texts, FRACTION[a.cond])
        user = prompt(t, ctx)
        rec = {"lang": "blood", "cond": a.cond, "sample": a.sample, "task_id": t["task_id"], "files": len(ctx), "chars": len(user),
               "model": MODEL, "max_tokens": a.max_tokens, "signature": t["signature"]}
        if a.dry_run:
            return rec
        client = SubQClient(os.environ["SAVANT_API_KEY"], MODEL, timeout_s=1800, max_attempts=10, stream=True)
        try:
            comp = client.complete([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                                   max_tokens=a.max_tokens, reasoning_effort="high", purpose=f"blood-{a.cond}")
        except APIError as e:
            return rec | {"error": f"{type(e).__name__}: {e}"[:500]}
        reply = comp.message.get("content") or ""
        rec.update(usage=comp.usage, latency_s=round(comp.latency_s, 1), finish_reason=comp.finish_reason,
                   reply=reply[-12000:], code=extract(reply))
        return rec

    def one_saved(t: dict) -> dict:
        rec = one(t)
        if not a.dry_run:                                   # saved at once, unscored; xenolang.rescore compiles it
            with lock, out.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        return rec

    with ThreadPoolExecutor(max_workers=max(1, min(a.workers, len(ts)))) as ex:
        for rec in ex.map(one_saved, ts):
            recs.append(rec)
            print(json.dumps({k: rec.get(k) for k in ("cond", "task_id", "files", "chars", "error")}
                             | {"prompt_tokens": (rec.get("usage") or {}).get("prompt_tokens")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
