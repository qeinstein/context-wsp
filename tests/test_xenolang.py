from __future__ import annotations

import ast
import json

import pytest

from xenolang import blood, experiment, gorth, vesh
from xenolang.core import ROOT, Vocab, run_python, strict_violations

LANGS = {"vesh": vesh, "gorth": gorth}


def vocab(lang: str) -> Vocab:
    return Vocab(json.loads((ROOT / "corpora" / lang / "vocab.json").read_text()))


def run(lang: str, src: str, tests: list[str]) -> dict:
    L = LANGS[lang]
    tree = L.parse_source(src, vocab(lang))
    return run_python(ast.unparse(tree), tests, runtime=L.RUNTIME)


# --------------------------------------------------------------------------------------------- round trip, per program

PROGRAMS = [
    ("def f(a, i):\n    return a[i] + a[-1] + a[1:3][0] + len(a[::-1]) + sum(range(i, 5))\n",
     ["assert f([10, 20, 30, 40], 1) == 20 + 40 + 20 + 4 + sum(range(1, 5))"]),
    ("def f(d, k):\n    d[k] = d.get(k, 0) + 1\n    return d[k]\n", ["assert f({'x': 1}, 'x') == 2"]),
    ("def f(xs):\n    xs[0], xs[1] = xs[1], xs[0]\n    return xs\n", ["assert f([1, 2, 3]) == [2, 1, 3]"]),
    ("def f(n):\n    return [x * y for x in range(n) if x % 2 for y in range(x) if y > 0]\n",
     ["assert f(5) == [x * y for x in range(5) if x % 2 for y in range(x) if y > 0]"]),
    ("def f(s):\n    return sorted(s.split(), key=lambda w: (-len(w), w))\n",
     ["assert f('bb a ccc dd') == ['ccc', 'bb', 'dd', 'a']"]),
    ("import re\ndef f(s):\n    return bool(re.search('a+b', s)) and not s.startswith('x')\n",
     ["assert f('caab') is True", "assert f('xaab') is False"]),
    ("def f(n):\n    i = 0\n    while True:\n        i += 1\n        if i * i > n:\n            break\n    return i - 1 if n >= 0 else -1\n",
     ["assert f(17) == 4", "assert f(-3) == -1"]),
]


@pytest.mark.parametrize("lang", sorted(LANGS))
@pytest.mark.parametrize("src,tests", PROGRAMS)
def test_round_trip_preserves_behaviour(lang, src, tests):
    from xenolang.core import tag_sites, trace_subscripts
    L = LANGS[lang]
    v = vocab(lang)
    tree = ast.parse(src)
    combined = ast.Module(tree.body + [s for t in tests for s in ast.parse(t).body], [])
    tag_sites(combined)
    sites = trace_subscripts(combined, [])
    assert sites is not None
    text = L.print_module(ast.Module(tree.body, []), v, sites, L.defined_names(combined))
    assert "def " not in text and "return" not in text          # the language, not Python
    assert run(lang, text, tests) == {"results": [None] * len(tests)}


# ----------------------------------------------------------------------------------------------- language semantics

def test_vesh_symbols_lie_and_indexing_starts_at_one():
    v = vocab("vesh")
    w_len = v.a("len")
    src = f"rune f ⟨a ; b⟩\n  pal ⦅a ~ b ; a + b ; a - b ; a < b ; +a⦆\nenur\nrune g ⟨xs⟩\n  pal ⦅xs⟨1⟩ ; xs⟨0⟩ ; {w_len}!(xs)⦆\nenur\n"
    assert run("vesh", src, ["assert f(7, 3) == (10, 4, 1, True, -7)",
                             "assert g([5, 6, 7]) == (5, 7, 3)"])["results"] == [None, None]
    # reversed arguments and inclusive ranges
    src2 = f"rune h ⟨a ; b⟩\n  pal a + b\nenur\nrune r ⟨n⟩\n  pal {v.a('list')}!((1 ⇢ n))\nenur\n"
    assert run("vesh", src2, ["assert h(10, 3) == 7", "assert r(3) == [1, 2, 3]"])["results"] == [None, None]
    assert run("vesh", "rune k ⟨⟩\n  pal h!(3 ; 10)\nenur\nrune h ⟨a ; b⟩\n  pal a + b\nenur\n",
               ["assert k() == 7"])["results"] == [None]


def test_gorth_pushes_the_right_operand_first():
    src = "⟪ f a b ⟫ ⟦\n  b a ⊖ ⏎\n⟧ ≝\n⟪ g a b ⟫ ⟦\n  b a ≺ ⏎\n⟧ ≝\n"
    assert run("gorth", src, ["assert f(10, 3) == 7", "assert g(1, 2) is True"])["results"] == [None, None]


@pytest.mark.parametrize("lang,src", [("vesh", "rune f ⟨⟩\n  pal [1 ; 2\nenur\n"), ("vesh", "pal ~\n"),
                                      ("gorth", "1 ⊕ ⏎\n"), ("gorth", "⟪ f ⟫ ⟦ 1 ⟧ ≝\n")])
def test_malformed_programs_are_syntax_errors(lang, src):
    with pytest.raises(SyntaxError):
        LANGS[lang].parse_source(src, vocab(lang))


# --------------------------------------------------------------------------------------------- scoring and the sandbox

def test_python_names_are_rejected_and_alien_names_accepted():
    v = vocab("vesh")
    bad = vesh.parse_source("rune f ⟨x⟩\n  pal len!(x) ~ x::count!(1)\nenur\n", v)
    assert strict_violations(bad, v) == [".count", "len"]
    good = vesh.parse_source(f"rune f ⟨x⟩\n  pal {v.a('len')}!(x) ~ x::{v.a('count')}!(1)\nenur\n", v)
    assert strict_violations(good, v) == []
    shadow = vesh.parse_source("rune f ⟨len⟩\n  pal len\nenur\n", v)   # a parameter named like a builtin is fine
    assert strict_violations(shadow, v) == []
    g = vocab("gorth")
    assert strict_violations(gorth.parse_source("⟪ f x ⟫ ⟦ x len↑1 ⏎ ⟧ ≝\n", g), g) == ["len"]


def test_sandbox_has_no_files_network_or_unlisted_modules():
    for prog in ("open('/etc/hosts').read()", "import os", "import socket", "__import__('subprocess')"):
        res = run_python(prog, [])
        assert "load_error" in res, prog
    assert run_python("while True:\n    pass\n", [], timeout=2) == {"timeout": True}


def test_every_held_out_reference_solution_passes_the_scorer():
    for lang in LANGS:
        recs, v = experiment.load(lang)
        tasks, files = experiment.split(recs, 40)
        assert {t["task_id"] for t in tasks}.isdisjoint({f["task_id"] for f in files})
        assert all(experiment.score(lang, v, t["source"], t)["passed"] for t in tasks)


def test_scorer_fails_wrong_foreign_and_missing_code():
    recs, v = experiment.load("vesh")
    t = experiment.split(recs, 40)[0][0]
    assert experiment.score("vesh", v, None, t)["fail"] == "no code block"
    assert experiment.score("vesh", v, "rune ⟨\n", t)["fail"] == "syntax"
    name = experiment.entry_name("vesh", t)
    assert experiment.score("vesh", v, f"rune {name} ⟨x⟩\n  pal len!(x)\nenur\n", t)["fail"] == "foreign names"
    wrong = experiment.score("vesh", v, f"rune {name} ⟨list1⟩\n  pal 0\nenur\n", t)
    assert wrong["passed"] is False


def test_conditions_nest_and_rag_respects_its_budget():
    recs, _ = experiment.load("gorth")
    _, files = experiment.split(recs, 40)
    texts = [experiment.render("gorth", f) for f in files]
    s, m, l = (experiment.prefix(texts, experiment.FRACTION[c]) for c in ("full-S", "full-M", "full-L"))
    assert s == m[:len(s)] and m == l[:len(m)] and len(l) == len(texts)
    budget = sum(map(len, s))
    rag = experiment.rag_context(texts, "sort a list of tuples by the second element", budget)
    assert sum(map(len, rag)) <= budget and rag
    ranked = experiment.bm25_rank(["alpha beta", "gamma delta", "beta beta"], "beta")
    assert ranked[0] == 2 and ranked[-1] == 1


# ------------------------------------------------------------------------------------------------------------ Blood

def test_blood_tasks_and_harness():
    ts = blood.tasks(30)
    assert len(ts) == 30 and len({t["task_id"] for t in ts}) == 30
    for t in ts:
        assert t["signature"].startswith(f"fn {t['name']}(")
        assert all(not p.split(":")[0].strip()[0].isupper() for p in t["signature"][t["signature"].index("(") + 1:
                                                                                   t["signature"].index(")")].split(",") if p)
    t = [t for t in ts if t["task_id"] == 68][0]
    prog, want = blood.harness("fn is_Monotonic(a_: &Vec<i64>) -> bool { true }\nfn main() -> i32 { 1 }", t)
    assert "fn __model_main(" in prog and prog.count("fn main(") == 1
    assert want == ["true", "true", "false"] and "Vec.new()" in prog
    assert blood.judge({"build_rc": 0, "build": "", "rc": 0, "out": "true\ntrue\nfalse\n"}, want)["passed"]
    assert not blood.judge({"build_rc": 0, "build": "", "rc": 0, "out": "true\ntrue\ntrue\n"}, want)["passed"]
    assert blood.judge({"build_rc": 1, "build": "error", "rc": None, "out": None}, want)["fail"] == "compile"


# ------------------------------------------------------------------------------------------- hidden tests, statistics

def test_hidden_tests_exist_and_every_reference_solution_passes_them():
    hidden = json.loads((ROOT / "data" / "hidden_tests.json").read_text())
    for lang in LANGS:
        recs, v = experiment.load(lang)
        for t in experiment.split(recs, 40)[0]:
            assert len(hidden[str(t["task_id"])]) >= 5
            s = experiment.score_strict(lang, v, t["source"], t)
            assert s["strict_passed"], (lang, t["task_id"], s)
    recs, v = experiment.load("vesh")
    t = experiment.split(recs, 40)[0][0]
    name = experiment.entry_name("vesh", t)
    # a program that only reproduces the shown example passes the primary tests at most partly and never strict
    assert not experiment.score_strict("vesh", v, f"rune {name} ⟨list1⟩\n  pal 4\nenur\n", t)["strict_passed"]


def test_paired_statistics():
    import sys
    sys.path.insert(0, str(ROOT / "analysis"))
    import report
    assert report.paired({"a": [0.0] * 10})["p_two_sided"] == 1.0
    strong = report.paired({"a": [1.0] * 12})
    assert strong["p_two_sided"] < 0.001 and strong["mean_diff"] == 1.0 and strong["tasks_better"] == 12
    mixed = report.paired({"a": [1.0, -1.0] * 6})
    assert mixed["p_two_sided"] > 0.9 and abs(mixed["mean_diff"]) < 1e-12
    lo, hi = report.wilson(5, 10)
    assert 0.2 < lo < 0.5 < hi < 0.8


# ------------------------------------------------------------------------------------------- the extended ladder

def test_blood_rungs_nest_and_the_top_holds_every_file():
    L = blood.corpus_texts()
    allt = blood.corpus_texts_all()
    assert allt[:len(L)] == L
    names = [t.split("file: ", 1)[1].split(" ====", 1)[0] for t in allt]
    assert len(names) == len(set(names))
    assert len(allt) == sum(1 for p in blood.BLOOD_DIR.rglob("*.blood") if ".git" not in p.parts)
    two = experiment.prefix(allt, 2 * sum(map(len, L)) / sum(map(len, allt)))
    assert two[:len(L)] == L and 1.9 < sum(map(len, two)) / sum(map(len, L)) <= 2.0


def test_vocabulary_extension_keeps_every_existing_word():
    for lang in LANGS:
        v = vocab(lang)
        corpus_words = {w for r in experiment.load(lang)[0] for w in __import__("re").findall(r"[A-Za-z_]\w*", r["source"])}
        assert all(v.to_alien[k] == a for k, a in v.to_alien.items())
        # every alien word the frozen MBPP corpus uses still maps back to the same Python name
        assert len(set(v.to_alien.values())) == len(v.to_alien)
        assert {w for w in corpus_words if w in v.to_py}


@pytest.mark.parametrize("lang", sorted(LANGS))
def test_starred_arguments_and_comprehension_objects_round_trip(lang):
    from xenolang.core import tag_sites, trace_subscripts
    L = LANGS[lang]
    v = vocab(lang)
    src = "def f(xs):\n    return max(*xs) + [x * 2 for x in xs].count(4) + len([y for y in xs if y > 1])\n"
    tests = ["assert f([1, 2, 3]) == 3 + 1 + 2"]
    tree = ast.parse(src)
    combined = ast.Module(tree.body + [s for t in tests for s in ast.parse(t).body], [])
    tag_sites(combined)
    text = L.print_module(ast.Module(tree.body, []), v, trace_subscripts(combined, []), L.defined_names(combined))
    assert run(lang, text, tests) == {"results": [None]}


def test_stdio_runner_feeds_input_and_captures_output():
    from xenolang.core import run_stdio
    res = run_stdio("n = int(input())\nprint(n * 2)\nexit()\nprint('never')\n", ["21\n", "4\n"])
    assert [r["out"] for r in res] == ["42\n", "8\n"] and all(r["err"] is None for r in res)
    assert run_stdio("open('x')\n", ["\n"])[0]["err"] == "NameError"


# ------------------------------------------------------------------------------------------------ legacy migration

def test_legacy_reference_scores_full_and_corruption_is_caught():
    from xenolang import legacy as L
    if not (L.OUT / "systems.json").exists():
        pytest.skip("run `python -m xenolang.legacy build` first")
    _, systems = L.load_built()
    _, vocab = experiment.load("vesh")
    s = systems[0]
    ref = "".join(p["vesh"] for p in sorted(s["pieces"], key=lambda p: p["file"]))   # the project's own code, in order
    assert L.score(ref, s, vocab)["ops_correct"] == L.N_OPS
    stale = "".join(p["vesh"] for p in sorted(s["pieces"], key=lambda p: p["file"]) if p["kind"] != "patch")
    assert L.score(stale, s, vocab)["ops_correct"] < L.N_OPS         # missing a patch gives wrong answers
    assert L.score("rune nothing ⟨⟩\n  pal 0\nenur\n", s, vocab)["ops_correct"] == 0


def test_legacy_contexts_are_nested_and_oracle_is_complete():
    from xenolang import legacy as L
    if not (L.OUT / "files.json").exists():
        pytest.skip("run `python -m xenolang.legacy build` first")
    files, systems = L.load_built()
    s = systems[0]
    small, big = L.context("full-S", s, files), L.context("full-M", s, files)
    assert big[:len(small)] == small
    joined = "\n".join(L.context("oracle", s, files))
    assert all(p["vesh"].rstrip() in joined for p in s["pieces"])
    assert sum(map(len, L.context("rag-iter", s, files))) <= L.RAG_CHARS
