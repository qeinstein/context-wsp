"""Shared machinery for the generated languages: the Python subset, alien vocabularies, MBPP loading, type tracing
of subscript sites, and the sandboxed runner that executes a program written in a generated language.

A generated language is a pair ``(print_module, parse_source)``: ``print_module`` turns a Python AST (restricted to
:data:`STMTS` / :data:`EXPRS`) into source text in the language, and ``parse_source`` turns source text back into a
Python AST whose names, attributes and modules are already mapped back to Python and whose language-specific
semantics (1-based indexing, inclusive ranges, ...) are expressed as calls to runtime helpers. A corpus program is
kept only if Python -> language -> Python reproduces its behaviour on its MBPP tests.
"""
from __future__ import annotations

import ast
import builtins
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MBPP = ROOT / "data" / "mbpp.jsonl"

STMTS = (ast.FunctionDef, ast.Return, ast.Assign, ast.AugAssign, ast.If, ast.For, ast.While, ast.Expr, ast.Break,
         ast.Continue, ast.Pass, ast.Import, ast.ImportFrom, ast.Assert)
EXPRS = (ast.Starred, ast.BinOp, ast.BoolOp, ast.UnaryOp, ast.Compare, ast.Call, ast.Attribute, ast.Subscript, ast.Constant,
         ast.Name, ast.List, ast.Tuple, ast.Dict, ast.Set, ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.Lambda,
         ast.IfExp, ast.Slice, ast.keyword, ast.comprehension, ast.arguments, ast.arg, ast.alias)
CTX = (ast.Load, ast.Store, ast.operator, ast.boolop, ast.unaryop, ast.cmpop)
ALLOWED_MODULES = ("re", "math", "collections", "heapq", "itertools", "sys", "cmath", "operator", "bisect", "copy",
                   "string", "functools")
SAFE_BUILTINS = ("abs all any bin bool chr dict divmod enumerate filter float format frozenset hex int isinstance "
                 "iter len list map max min next oct ord pow print range repr reversed round set slice sorted str "
                 "sum tuple type zip ValueError TypeError IndexError KeyError ZeroDivisionError Exception "
                 "StopIteration True False None").split()


# ------------------------------------------------------------------------------------------------------------ subset

def in_subset(tree: ast.AST) -> str | None:
    """None if every node is supported, else the first unsupported construct."""
    for n in ast.walk(tree):
        if isinstance(n, ast.Module):
            continue
        if not isinstance(n, STMTS + EXPRS + CTX):
            return type(n).__name__
        if isinstance(n, ast.FunctionDef) and (n.decorator_list or n.args.vararg or n.args.kwarg or n.args.kwonlyargs
                                               or n.args.defaults or n.args.posonlyargs or n.returns):
            return "FunctionDef(extras)"
        if isinstance(n, ast.Lambda) and (n.args.vararg or n.args.kwarg or n.args.defaults or n.args.kwonlyargs):
            return "Lambda(extras)"
        if isinstance(n, ast.Starred) and not any(n is a for c in ast.walk(tree) if isinstance(c, ast.Call)
                                                  for a in c.args):
            return "Starred"                                # only *x as a call argument is supported
        if isinstance(n, ast.Call) and any(k.arg is None for k in n.keywords):
            return "**kwargs"
        if isinstance(n, ast.Constant) and isinstance(n.value, (bytes, complex)) or n.__class__ is ast.Constant and \
                n.value is Ellipsis:
            return "Constant(bytes/complex/...)"
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            mod = n.module if isinstance(n, ast.ImportFrom) else None
            for a in n.names:
                top = (mod or a.name).split(".")[0]
                if top not in ALLOWED_MODULES or a.asname or a.name == "*" or (mod and "." in mod):
                    return "Import(" + (mod or a.name) + ")"
        if isinstance(n, ast.comprehension) and n.is_async:
            return "async"
    return None


# -------------------------------------------------------------------------------------------------------- vocabulary

def alien_words(seed: int, count: int, onsets: str, nuclei: list[str], codas: str, avoid: set[str]) -> list[str]:
    rng = random.Random(seed)
    out: list[str] = []
    seen = set(avoid) | set(dir(builtins))
    while len(out) < count:
        w = "".join(rng.choice(onsets) + rng.choice(nuclei) + (rng.choice(codas) if rng.random() < 0.6 else "")
                    for _ in range(rng.choice([1, 2, 2, 3])))
        if 3 <= len(w) <= 9 and w not in seen and w.isidentifier():
            seen.add(w)
            out.append(w)
    return out


def vocabulary_terms(trees: list[ast.AST]) -> tuple[set[str], set[str], set[str]]:
    """(builtin names, attribute names, module names) used by the programs."""
    bnames, attrs, mods = set(), set(), set()
    for t in trees:
        defined = {n.id for n in ast.walk(t) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        defined |= {n.name for n in ast.walk(t) if isinstance(n, ast.FunctionDef)}
        defined |= {a.arg for n in ast.walk(t) if isinstance(n, (ast.FunctionDef, ast.Lambda)) for a in n.args.args}
        for n in ast.walk(t):
            if isinstance(n, ast.Name) and n.id in SAFE_BUILTINS and n.id not in defined:
                bnames.add(n.id)
            elif isinstance(n, ast.Attribute):
                attrs.add(n.attr)
            elif isinstance(n, ast.Import):
                mods |= {a.name for a in n.names}
            elif isinstance(n, ast.ImportFrom):
                mods.add(n.module)
                attrs |= {a.name for a in n.names}
    bnames -= {"True", "False", "None"}
    return bnames, attrs, mods


class Vocab:
    """Python name <-> alien word, for builtins, attributes/methods and modules (one table, no collisions)."""

    def __init__(self, to_alien: dict[str, str]):
        self.to_alien = dict(to_alien)
        self.to_py = {v: k for k, v in to_alien.items()}
        assert len(self.to_py) == len(self.to_alien)

    def a(self, name: str) -> str:
        return self.to_alien.get(name, name)

    def p(self, word: str) -> str:
        return self.to_py.get(word, word)

    def to_json(self) -> dict:
        return self.to_alien


def make_vocab(trees: list[ast.AST], seed: int, onsets: str, nuclei: list[str], codas: str,
               extra: tuple[str, ...] = (), base: Vocab | None = None) -> Vocab:
    """A new vocabulary, or ``base`` extended: every existing word is kept; only new terms get new words."""
    bnames, attrs, mods = vocabulary_terms(trees)
    attrs |= set(extra)
    if base is not None:
        idents = {n.id for t in trees for n in ast.walk(t) if isinstance(n, ast.Name)}
        idents |= {n.name for t in trees for n in ast.walk(t) if isinstance(n, ast.FunctionDef)}
        idents |= {a.arg for t in trees for n in ast.walk(t) if isinstance(n, (ast.FunctionDef, ast.Lambda))
                   for a in n.args.args}
        new = sorted((bnames | attrs | mods) - set(base.to_alien))
        words = alien_words(seed + 1, len(new), onsets, nuclei, codas, idents | set(base.to_py) | set(base.to_alien))
        return Vocab({**base.to_alien, **dict(zip(new, words))})
    idents = {n.id for t in trees for n in ast.walk(t) if isinstance(n, ast.Name)}
    idents |= {n.name for t in trees for n in ast.walk(t) if isinstance(n, ast.FunctionDef)}
    idents |= {a.arg for t in trees for n in ast.walk(t) if isinstance(n, (ast.FunctionDef, ast.Lambda))
               for a in n.args.args}
    terms = sorted(bnames | attrs | mods | set(SAFE_BUILTINS) - {"True", "False", "None"})
    words = alien_words(seed, len(terms), onsets, nuclei, codas, idents | set(terms))
    return Vocab(dict(zip(terms, words)))


# -------------------------------------------------------------------------------------------------------------- MBPP

def load_mbpp() -> list[dict]:
    rows = []
    for line in MBPP.read_text().splitlines():
        r = json.loads(line)
        r["code"] = r["code"].replace("\r\n", "\n").replace("\t", "    ")
        rows.append(r)
    return rows


def split_of(task_id: int) -> str:
    return "prompt" if task_id <= 10 else "test" if task_id <= 510 else "validation" if task_id <= 600 else "train"


# --------------------------------------------------------------------------------------------- subscript type tracing

class _Tag(ast.NodeTransformer):
    def __init__(self) -> None:
        self.n = 0

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        self.generic_visit(node)
        node.site = self.n                                  # type: ignore[attr-defined]
        self.n += 1
        return node


def tag_sites(tree: ast.Module) -> int:
    t = _Tag()
    t.visit(tree)
    return t.n


class _Instrument(ast.NodeTransformer):
    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        self.generic_visit(node)
        node.value = ast.Call(ast.Name("__xl_trace", ast.Load()), [ast.Constant(node.site), node.value], [])
        return node


def trace_subscripts(tree: ast.Module, tests: list[str], setup: str = "", timeout: float = 20) -> dict[int, str] | None:
    """Run the program's tests with every subscript site instrumented; return {site: 'map' | 'seq' | 'mixed'}.
    None if the tests fail. Runs in a subprocess (MBPP code is trusted but can loop)."""
    import copy
    t2 = _Instrument().visit(copy.deepcopy(tree))
    ast.fix_missing_locations(t2)
    src = ast.unparse(t2)
    harness = ("import collections.abc, json, sys\n_seen = {}\n"
               "def __xl_trace(site, v):\n"
               "    k = 'map' if isinstance(v, collections.abc.Mapping) else 'seq'\n"
               "    p = _seen.get(site)\n    _seen[site] = k if p in (None, k) else 'mixed'\n    return v\n"
               + setup + "\n" + src + "\n" + "\n".join(tests) + "\nsys.stdout.write(json.dumps(_seen))\n")
    with tempfile.TemporaryDirectory() as tmp:
        try:
            r = subprocess.run([sys.executable, "-I", "-c", harness], cwd=tmp, env={}, capture_output=True, text=True,
                               timeout=timeout)
        except subprocess.TimeoutExpired:
            return None
    if r.returncode != 0:
        return None
    return {int(k): v for k, v in json.loads(r.stdout or "{}").items()}


# ------------------------------------------------------------------------------------------------------ the sandbox

RUNNER = r'''
import ast, builtins, importlib, json, sys
payload = json.loads(sys.stdin.read())
allowed = set(payload["builtins"])
safe = {k: getattr(builtins, k) for k in allowed if hasattr(builtins, k)}
mods = set(payload["modules"])
def _imp(name, globals=None, locals=None, fromlist=(), level=0):
    if name.split(".")[0] not in mods:
        raise ImportError("module not available: " + name)
    return importlib.__import__(name, globals, locals, fromlist, level)
safe["__import__"] = _imp
ns = {"__builtins__": safe, "__name__": "xl"}
exec(compile(payload["runtime"], "<runtime>", "exec"), ns)
results = []
try:
    exec(compile(ast.parse(payload["program"]), "<program>", "exec"), ns)
except BaseException as e:
    print(json.dumps({"load_error": type(e).__name__ + ": " + str(e)[:300]})); sys.exit(0)
for t in payload["tests"]:
    try:
        exec(compile(ast.parse(t), "<test>", "exec"), ns)
        results.append(None)
    except AssertionError:
        results.append("assert")
    except BaseException as e:
        results.append(type(e).__name__ + ": " + str(e)[:200])
print(json.dumps({"results": results}))
'''


def run_python(program: str, tests: list[str], runtime: str = "", setup: str = "", timeout: float = 30) -> dict:
    """Execute Python source (already translated from a generated language) and Python test statements in an
    isolated interpreter with a restricted builtins table. Returns {"results": [None | error, ...]} or
    {"load_error": ...} / {"timeout": True}."""
    payload = json.dumps({"program": setup + "\n" + program, "tests": tests, "runtime": runtime,
                          "builtins": SAFE_BUILTINS + ["__build_class__"], "modules": list(ALLOWED_MODULES)})
    with tempfile.TemporaryDirectory() as tmp:
        try:
            r = subprocess.run([sys.executable, "-I", "-c", RUNNER], input=payload, cwd=tmp, env={},
                               capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"timeout": True}
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"load_error": (r.stderr or "no output").strip()[-300:]}


def mark(node: ast.AST, word: str, vocab: Vocab) -> ast.AST:
    """Tag a node built from a source word: was the word one of the language's own (alien) words?"""
    node._alien = word in vocab.to_py                      # type: ignore[attr-defined]
    return node


def strict_violations(tree: ast.Module, vocab: Vocab) -> list[str]:
    """Python names a program used directly instead of the language's words: a builtin or module that the program
    does not define itself, any attribute or method, any keyword-argument name, any imported module or name."""
    defined = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    defined |= {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    defined |= {a.arg for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.Lambda)) for a in n.args.args}
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in defined \
                and (n.id in SAFE_BUILTINS or n.id in ALLOWED_MODULES) and not getattr(n, "_alien", False):
            out.append(n.id)
        elif isinstance(n, ast.Attribute) and not getattr(n, "_alien", False) and n.attr in vocab.to_alien:
            out.append("." + n.attr)
        elif isinstance(n, ast.keyword) and not getattr(n, "_alien", False) and n.arg in vocab.to_alien:
            out.append(f"{n.arg}=")
        elif isinstance(n, (ast.Import, ast.ImportFrom)) and not getattr(n, "_alien", False):
            out.append("import")
    return sorted(set(out))


# ------------------------------------------------------------------------------------- extra corpora (the 2x rung)

CRUXEVAL = ROOT / "data" / "cruxeval.jsonl"
HUMANEVAL = ROOT / "data" / "humaneval.jsonl"


class _Clean(ast.NodeTransformer):
    """Drop type annotations, typing imports and docstrings (HumanEval prompts carry all three)."""

    def visit_FunctionDef(self, n: ast.FunctionDef) -> ast.AST:
        self.generic_visit(n)
        n.returns = None
        for a in n.args.args:
            a.annotation = None
        if n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant) \
                and isinstance(n.body[0].value.value, str):
            n.body = n.body[1:] or [ast.Pass()]
        return n

    def visit_ImportFrom(self, n: ast.ImportFrom):
        return None if n.module == "typing" else n

    def visit_Import(self, n: ast.Import):
        return None if all(a.name == "typing" for a in n.names) else n

    def visit_AnnAssign(self, n: ast.AnnAssign):
        return ast.Assign([n.target], n.value) if n.value is not None else None


def load_extra() -> list[dict]:
    """CRUXEval (799 functions, one input/output test each; MIT) and HumanEval (164 problems; MIT) in MBPP's record
    shape, with task ids 10000+ and 20000+. Used only for the corpus rung above the current maximum."""
    rows = []
    for i, line in enumerate(CRUXEVAL.read_text().splitlines()):
        r = json.loads(line)
        rows.append({"task_id": 10000 + i, "text": f"CRUXEval {r['id']}", "code": r["code"],
                     "test_list": [f"assert f({r['input']}) == {r['output']}"], "test_setup_code": ""})
    for i, line in enumerate(HUMANEVAL.read_text().splitlines()):
        r = json.loads(line)
        try:
            tree = _Clean().visit(ast.parse(r["prompt"] + r["canonical_solution"]))
            check = [n for n in ast.parse(r["test"]).body if isinstance(n, ast.FunctionDef) and n.name == "check"][0]
        except (SyntaxError, IndexError):
            continue
        ast.fix_missing_locations(tree)
        doc = ast.get_docstring([n for n in ast.parse(r["prompt"]).body if isinstance(n, ast.FunctionDef)
                                 and n.name == r["entry_point"]][0]) or r["entry_point"]
        tests = []
        for s in check.body:
            if isinstance(s, ast.Assert):
                s.msg = None
                src = ast.unparse(s).replace("candidate(", r["entry_point"] + "(")
                if "candidate" not in src:
                    tests.append(src)
        if tests:
            rows.append({"task_id": 20000 + i, "text": doc.strip().split("\n")[0][:200], "code": ast.unparse(tree),
                         "test_list": tests, "test_setup_code": ""})
    return rows


# -------------------------------------------------------------------------------------- stdin/stdout programs (APPS)

APPS = ROOT / "data" / "apps_train.jsonl"

RUNNER_IO = r'''
import ast, builtins, importlib, io, json, signal, sys
payload = json.loads(sys.stdin.read())
allowed = set(payload["builtins"])
safe = {k: getattr(builtins, k) for k in allowed if hasattr(builtins, k)}
mods = set(payload["modules"])
def _imp(name, globals=None, locals=None, fromlist=(), level=0):
    if name.split(".")[0] not in mods:
        raise ImportError("module not available: " + name)
    return importlib.__import__(name, globals, locals, fromlist, level)
safe["__import__"] = _imp
code = compile(ast.parse(payload["program"]), "<program>", "exec")
rt = compile(payload["runtime"], "<runtime>", "exec")
def alarm(*a):
    raise TimeoutError()
signal.signal(signal.SIGALRM, alarm)
outs = []
real_out, real_in = sys.stdout, sys.stdin
for inp in payload["inputs"]:
    ns = {"__builtins__": dict(safe), "__name__": "__main__"}
    buf = io.StringIO()
    sys.stdin, sys.stdout = io.StringIO(inp), buf
    err = None
    try:
        signal.alarm(4)
        exec(rt, ns)
        exec(code, ns)
    except SystemExit:
        pass
    except BaseException as e:
        err = type(e).__name__
    finally:
        signal.alarm(0)
        sys.stdin, sys.stdout = real_in, real_out
    outs.append({"out": buf.getvalue()[:20000], "err": err,
                 "dump": ns.get(payload["dump"]) if payload.get("dump") else None})
print(json.dumps(outs))
'''

IO_BUILTINS = ["input", "exit", "quit", "__build_class__"]


def run_stdio(program: str, inputs: list[str], runtime: str = "", timeout: float = 30,
              dump: str | None = None) -> list[dict] | None:
    """Run a stdin/stdout program once per input in an isolated interpreter; [{out, err, dump}] or None on failure.
    ``dump`` names a global whose value (JSON-serialisable) is returned after each run."""
    payload = json.dumps({"program": program, "inputs": inputs, "runtime": runtime, "dump": dump,
                          "builtins": SAFE_BUILTINS + IO_BUILTINS, "modules": list(ALLOWED_MODULES)})
    with tempfile.TemporaryDirectory() as tmp:
        try:
            r = subprocess.run([sys.executable, "-I", "-c", RUNNER_IO], input=payload, cwd=tmp, env={},
                               capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return None
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return None


def norm_out(s: str) -> list[str]:
    return [line.rstrip() for line in s.strip().splitlines()]


def load_apps(per_problem: int = 8, max_chars: int = 2500) -> list[dict]:
    """APPS train problems (MIT) with stdin/stdout tests: up to ``per_problem`` solutions each (shortest first, at
    most ``max_chars``), task ids 30000 + 10*problem + k. Records carry ``io`` (up to 3 input/output pairs)."""
    rows = []
    for line in APPS.read_text().splitlines():
        r = json.loads(line)
        if r.get("starter_code", "").strip():
            continue
        try:
            sols = json.loads(r["solutions"]) if r.get("solutions") else []
            io_ = json.loads(r["input_output"]) if r.get("input_output") else {}
        except ValueError:
            continue
        ins, outs = io_.get("inputs") or [], io_.get("outputs") or []
        join = lambda x: "\n".join(map(str, x)) + "\n" if isinstance(x, list) else x  # noqa: E731
        ins, outs = [join(x) for x in ins], [join(x) for x in outs]
        if io_.get("fn_name") or not ins or not all(isinstance(x, str) for x in ins + outs):
            continue
        pairs = [(i, o) for i, o in zip(ins, outs) if len(i) < 4000 and len(o) < 4000][:3]
        if not pairs:
            continue
        title = r["question"].strip().split("\n")[0][:160]
        sols = sorted((s.replace("\t", "    ") for s in sols if len(s) <= max_chars), key=len)
        for k, s in enumerate(sols[:per_problem]):
            rows.append({"task_id": 30000 + 10 * int(r["id"]) + k, "text": f"APPS {r['id']}: {title}", "code": s,
                         "io": pairs, "test_list": [], "test_setup_code": ""})
    return rows


TRACE_RUNTIME = """
import collections.abc as __xl_abc2
__xl_seen = {}
def __xl_trace(site, v):
    k = 'map' if isinstance(v, __xl_abc2.Mapping) else 'seq'
    p = __xl_seen.get(site)
    __xl_seen[site] = k if p in (None, k) else 'mixed'
    return v
"""


def trace_stdio(tree: ast.Module, inputs: list[str]) -> dict[int, str] | None:
    """Subscript site kinds for a stdin/stdout program, merged over its inputs (sites must be tagged)."""
    import copy
    t2 = _Instrument().visit(copy.deepcopy(tree))
    ast.fix_missing_locations(t2)
    res = run_stdio(ast.unparse(t2), inputs, runtime=TRACE_RUNTIME, dump="__xl_seen")
    if res is None or any(r["err"] for r in res):
        return None
    out: dict[int, str] = {}
    for r in res:
        for k, v in (r["dump"] or {}).items():
            k = int(k)
            out[k] = v if out.get(k) in (None, v) else "mixed"
    return out
