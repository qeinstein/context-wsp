"""Extra hidden tests: perturbed inputs, expected outputs from MBPP's reference solution.

    python -m xenolang.hidden            # writes data/hidden_tests.json

For each held-out task (both generated-language task sets and the Blood task set), up to ``PER_TASK`` new tests are
made by perturbing the arguments of the task's own tests and running the reference Python solution on them:
  * the shape of every argument is kept: list and string lengths do not change, and an integer equal to the length
    of another argument is kept (MBPP often passes ``n = len(arr)``), so inputs stay inside the task's domain;
  * other integers move to a nearby value with the same sign; list elements and characters are redrawn from the
    values and characters the original tests use;
  * a perturbed input is kept only if the reference solution returns (within 2 s, without error) a value of the same
    type as the original expected value, and the test is new.
Outputs that are floats are compared with ``math.isclose``. These tests are a secondary, stricter score; the primary
score remains MBPP's three tests (README).
"""
from __future__ import annotations

import ast
import json
import random
import subprocess
import sys
import tempfile

from .core import ROOT

PER_TASK = 10
SEED = 4242
OUT = ROOT / "data" / "hidden_tests.json"

EVAL = r'''
import json, sys, signal
d = json.loads(sys.stdin.read())
ns = {}
exec(d["code"], ns)
f = ns[d["name"]]
out = []
def alarm(*a):
    raise TimeoutError()
signal.signal(signal.SIGALRM, alarm)
for args in d["inputs"]:
    try:
        signal.alarm(2)
        v = f(*args)
        signal.alarm(0)
        if isinstance(v, dict):
            v, t = dict(v), "dict"
        else:
            t = type(v).__name__
        out.append({"ok": True, "r": repr(v), "t": t})
    except BaseException as e:
        signal.alarm(0)
        out.append({"ok": False})
print(json.dumps(out))
'''


def call_parts(test: str) -> tuple[str, list] | None:
    try:
        node = ast.parse(test).body[0]
        call = node.test.left if isinstance(node.test, ast.Compare) else node.test
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and not call.keywords):
            return None
        return call.func.id, [ast.literal_eval(a) for a in call.args]
    except (SyntaxError, ValueError, AttributeError, IndexError):
        return None


def perturb(v, rng: random.Random, pool: dict, lengths: set[int]):
    if isinstance(v, bool):
        return rng.choice([True, False])
    if isinstance(v, int):
        if v in lengths:
            return v
        if v == 0:
            return rng.choice([0, 1, 2])
        lo, hi = (1, max(2, 2 * v + 3)) if v > 0 else (min(-2, 2 * v - 3), -1)
        return rng.randint(lo, hi)
    if isinstance(v, float):
        return round(v * rng.uniform(0.5, 1.5), 3)
    if isinstance(v, str):
        chars = pool["chars"] or list("abc")
        return "".join(c if c in " ,.-_" else rng.choice(chars) for c in v)
    if isinstance(v, list):
        return [perturb(x, rng, pool, set()) for x in v]
    if isinstance(v, tuple):
        return tuple(perturb(x, rng, pool, set()) for x in v)
    return v


def to_json(v):
    """Tuples are not JSON; keep them distinguishable for reconstruction as Python literals."""
    return repr(v)


def eval_reference(code: str, name: str, inputs: list[list]) -> list[dict]:
    payload = json.dumps({"code": code, "name": name, "inputs": [[_jsonable(a) for a in args] for args in inputs]})
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run([sys.executable, "-I", "-c", EVAL_WRAP + EVAL], input=payload, cwd=tmp, env={},
                           capture_output=True, text=True, timeout=60 + 3 * len(inputs))
    return json.loads(r.stdout.strip().splitlines()[-1])


# arguments travel as tagged JSON so tuples survive
def _jsonable(v):
    if isinstance(v, tuple):
        return {"__t": [_jsonable(x) for x in v]}
    if isinstance(v, list):
        return [_jsonable(x) for x in v]
    return v


EVAL_WRAP = r'''
import json
def _un(v):
    if isinstance(v, dict) and "__t" in v:
        return tuple(_un(x) for x in v["__t"])
    if isinstance(v, list):
        return [_un(x) for x in v]
    return v
_loads = json.loads
def _patched(s, *a, **k):
    d = _loads(s, *a, **k)
    if isinstance(d, dict) and "inputs" in d:
        d["inputs"] = [[_un(x) for x in args] for args in d["inputs"]]
    return d
json.loads = _patched
'''


def make_tests(r: dict, name: str, rng: random.Random) -> list[dict]:
    originals = [p for p in (call_parts(t) for t in r["test_list"]) if p and p[0] == name]
    if not originals:
        return []
    chars = sorted({c for _, args in originals for a in args if isinstance(a, str) for c in a if c.isalnum()})
    pool = {"chars": chars}
    seen = {repr(args) for _, args in originals}
    want_types = set()
    for t in r["test_list"]:
        try:
            want_types.add(type(ast.literal_eval(ast.parse(t).body[0].test.comparators[0])).__name__)
        except Exception:  # noqa: BLE001
            pass
    cands = []
    for _ in range(PER_TASK * 6):
        _, args = rng.choice(originals)
        lengths = {len(a) for a in args if isinstance(a, (list, str, tuple))}
        new = [perturb(a, rng, pool, lengths) for a in args]
        if repr(new) not in seen:
            seen.add(repr(new))
            cands.append(new)
    res = eval_reference(r["code"], name, cands)
    out = []
    for args, o in zip(cands, res):
        if not o["ok"]:
            continue
        try:
            ast.literal_eval(o["r"])                       # the expected value must be a plain literal
        except (ValueError, SyntaxError):
            continue
        if not want_types or o["t"] in want_types or {o["t"], *want_types} <= {"int", "float", "bool"}:
            out.append({"args": repr(args)[1:-1] if args else "", "want": o["r"]})
        if len(out) == PER_TASK:
            break
    return out


def python_tests(name: str, hidden: list[dict]) -> list[str]:
    """Assertions in Python (run against the parsed program)."""
    return [f"assert __xl_eq({name}({h['args']}), {h['want']})" for h in hidden]


EQ_RUNTIME = '''
def __xl_eq(a, b):
    import math
    if isinstance(a, float) or isinstance(b, float):
        try:
            return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9)
        except TypeError:
            return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) == type(b) and len(a) == len(b) and all(__xl_eq(x, y) for x, y in zip(a, b))
    return a == b
'''


def main() -> int:
    from . import blood, experiment
    from .core import load_mbpp
    mb = {r["task_id"]: r for r in load_mbpp()}
    recs, _ = experiment.load("vesh")
    gen_tasks, _ = experiment.split(recs, 40)
    ids = {t["task_id"]: experiment.entry_name("vesh", t) for t in gen_tasks}
    ids.update({t["task_id"]: t["name"] for t in blood.tasks(30)})
    rng = random.Random(SEED)
    out = {}
    for tid in sorted(ids):
        out[str(tid)] = make_tests(mb[tid], ids[tid], rng)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    counts = [len(v) for v in out.values()]
    print(json.dumps({"tasks": len(out), "tests": sum(counts), "min": min(counts), "with_fewer_than_5":
                      sum(c < 5 for c in counts)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
