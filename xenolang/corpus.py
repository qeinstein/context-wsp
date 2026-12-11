"""Build a generated language's corpus from MBPP and verify every program by round trip.

    python -m xenolang.corpus --lang vesh      # or gorth

For each MBPP problem in the supported Python subset (no test setup code): trace which subscript sites index mappings,
translate the solution and its three tests into the language, parse that text back to Python with the language's
parser, and run the parsed tests against the parsed program with the language's runtime. Only problems whose
round-tripped tests all pass are kept, so every file in the corpus is a correct, runnable program in the language.

Writes ``corpora/<lang>/``: ``vocab.json``, ``corpus.jsonl`` (one record per problem: task_id, split, description,
source in the language, tests in the language, and the original Python for reference only), and ``report.json``.
"""
from __future__ import annotations

import argparse
import ast
import importlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .core import ROOT, in_subset, load_mbpp, make_vocab, run_python, split_of, tag_sites, trace_subscripts, Vocab

BUILD = ROOT / "corpora"


def lang_module(name: str):
    return importlib.import_module(f"xenolang.{name}")


def prepare(lang: str) -> tuple[list[dict], Vocab]:
    L = lang_module(lang)
    rows = []
    for r in load_mbpp():
        if r.get("test_setup_code", "").strip():
            continue
        try:
            tree = ast.parse(r["code"])
            tests = [ast.parse(t) for t in r["test_list"]]
        except SyntaxError:
            continue
        if in_subset(tree) is None and all(in_subset(t) is None for t in tests):
            rows.append(r)
    trees = [ast.parse(r["code"]) for r in rows] + [ast.parse(t) for r in rows for t in r["test_list"]]
    vocab = make_vocab(trees, L.SEED, L.ONSETS, L.NUCLEI, L.CODAS, extra=getattr(L, "KWARG_TERMS", ()))
    return rows, vocab


def one(args: tuple[str, dict, dict]) -> dict:
    lang, r, vocab_json = args
    L = lang_module(lang)
    vocab = Vocab(vocab_json)
    out = {"task_id": r["task_id"], "split": split_of(r["task_id"])}
    tree = ast.parse(r["code"])
    test_trees = [ast.parse(t) for t in r["test_list"]]
    combined = ast.Module(tree.body + [s for t in test_trees for s in t.body], [])
    tag_sites(combined)                                    # site ids shared by program and tests
    sites = trace_subscripts(combined, [])
    if sites is None:
        return out | {"drop": "python tests fail or time out"}
    defined = L.defined_names(combined)
    try:
        prog = L.print_module(ast.Module(tree.body, []), vocab, sites, defined)
        tests = [L.print_module(ast.Module(t.body, []), vocab, sites, defined).strip() for t in test_trees]
    except L.Unsupported as e:
        return out | {"drop": f"unsupported: {e}"}
    try:
        back = ast.unparse(L.parse_source(prog, vocab))
        back_tests = [ast.unparse(L.parse_source(t, vocab)) for t in tests]
    except SyntaxError as e:
        return out | {"drop": f"reparse: {e}", "source": prog}
    res = run_python(back, back_tests, runtime=L.RUNTIME)
    if res.get("results") != [None] * len(back_tests):
        return out | {"drop": f"round trip: {json.dumps(res)[:300]}", "source": prog, "back": back}
    return out | {"description": r["text"], "source": prog, "tests": tests, "python": r["code"],
                  "python_tests": r["test_list"]}


def build(lang: str, workers: int = 8) -> dict:
    rows, vocab = prepare(lang)
    d = BUILD / lang
    d.mkdir(parents=True, exist_ok=True)
    (d / "vocab.json").write_text(json.dumps(vocab.to_json(), indent=1, ensure_ascii=False) + "\n")
    with ProcessPoolExecutor(workers) as ex:
        recs = list(ex.map(one, [(lang, r, vocab.to_json()) for r in rows], chunksize=8))
    kept = [r for r in recs if "drop" not in r]
    with (d / "corpus.jsonl").open("w") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    drops: dict[str, int] = {}
    for r in recs:
        if "drop" in r:
            key = r["drop"].split(":")[0] + ":" + r["drop"].split(":")[1][:40] if ":" in r["drop"] else r["drop"]
            drops[key] = drops.get(key, 0) + 1
    report = {"lang": lang, "mbpp_in_subset": len(rows), "kept": len(kept),
              "chars": sum(len(r["source"]) + sum(map(len, r["tests"])) for r in kept),
              "drops": dict(sorted(drops.items(), key=lambda x: -x[1]))}
    (d / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    (d / "drops.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs if "drop" in r))
    return report


def build_extra(lang: str, workers: int = 8) -> dict:
    """The 2x rung: CRUXEval and HumanEval translated with the language's existing vocabulary, extended only by
    words for names MBPP never uses. ``corpus.jsonl`` is not touched; the result goes to ``extra.jsonl``."""
    from .core import load_extra
    L = lang_module(lang)
    d = BUILD / lang
    base = Vocab(json.loads((d / "vocab.json").read_text()))
    rows = []
    for r in load_extra():
        try:
            tree = ast.parse(r["code"])
            tests = [ast.parse(t) for t in r["test_list"]]
        except SyntaxError:
            continue
        if in_subset(tree) is None and all(in_subset(t) is None for t in tests):
            rows.append(r)
    mbpp_trees = [ast.parse(r["code"]) for r in prepare(lang)[0]]
    trees = [ast.parse(r["code"]) for r in rows] + [ast.parse(t) for r in rows for t in r["test_list"]]
    vocab = make_vocab(trees + mbpp_trees, L.SEED, L.ONSETS, L.NUCLEI, L.CODAS,
                       extra=getattr(L, "KWARG_TERMS", ()), base=base)
    assert all(vocab.to_alien[k] == v for k, v in base.to_alien.items())
    with ProcessPoolExecutor(workers) as ex:
        recs = list(ex.map(one, [(lang, r, vocab.to_json()) for r in rows], chunksize=8))
    kept = [dict(r, split="extra") for r in recs if "drop" not in r]
    (d / "vocab.json").write_text(json.dumps(vocab.to_json(), indent=1, ensure_ascii=False) + "\n")
    with (d / "extra.jsonl").open("w") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report = {"lang": lang, "extra_in_subset": len(rows), "kept": len(kept), "new_words": len(vocab.to_alien) -
              len(base.to_alien), "chars": sum(len(r["source"]) + sum(map(len, r["tests"])) for r in kept)}
    (d / "report_extra.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def one_stdio(args: tuple[str, dict, dict]) -> dict:
    from .core import norm_out, run_stdio, trace_stdio
    lang, r, vocab_json = args
    L = lang_module(lang)
    vocab = Vocab(vocab_json)
    out = {"task_id": r["task_id"], "split": "apps"}
    inputs = [i for i, _ in r["io"]]
    tree = ast.parse(r["code"])
    orig = run_stdio(r["code"], inputs)
    if orig is None or any(o["err"] for o in orig) or any(norm_out(o["out"]) != norm_out(w)
                                                          for o, (_, w) in zip(orig, r["io"])):
        return out | {"drop": "python solution fails its tests"}
    tag_sites(tree)
    sites = trace_stdio(tree, inputs)
    if sites is None:
        return out | {"drop": "trace failed"}
    try:
        prog = L.print_module(tree, vocab, sites, L.defined_names(tree))
    except L.Unsupported as e:
        return out | {"drop": f"unsupported: {e}"}
    try:
        back = ast.unparse(L.parse_source(prog, vocab))
    except (SyntaxError, AttributeError) as e:
        return out | {"drop": f"reparse: {e}"}
    res = run_stdio(back, inputs, runtime=L.RUNTIME)
    if res is None or any(x["err"] for x in res) or [x["out"] for x in res] != [o["out"] for o in orig]:
        return out | {"drop": "round trip"}
    return out | {"description": r["text"], "source": prog, "tests": [], "io": r["io"][:1], "python": r["code"]}


def build_apps(lang: str, workers: int = 8, target_chars: int = 4_600_000) -> dict:
    """The top rung: APPS stdin/stdout programs (verified on their own tests, then by round trip) appended until the
    whole corpus (MBPP + extra + APPS) reaches ``target_chars``. Vocabulary only grows. Writes ``apps.jsonl``."""
    from .core import load_apps
    L = lang_module(lang)
    d = BUILD / lang
    base = Vocab(json.loads((d / "vocab.json").read_text()))
    rows = []
    for r in load_apps():
        try:
            tree = ast.parse(r["code"])
        except (SyntaxError, ValueError):
            continue
        if in_subset(tree) is None:
            rows.append(r)
    import random as _r
    _r.Random(77).shuffle(rows)
    trees = [ast.parse(r["code"]) for r in rows]
    vocab = make_vocab(trees, L.SEED + 7, L.ONSETS, L.NUCLEI, L.CODAS, extra=getattr(L, "KWARG_TERMS", ()), base=base)
    assert all(vocab.to_alien[k] == v for k, v in base.to_alien.items())
    have = sum(len(json.loads(l)["source"]) for f in ("corpus.jsonl", "extra.jsonl")
               for l in (d / f).read_text().splitlines())
    kept: list[dict] = []
    drops: dict[str, int] = {}
    with ProcessPoolExecutor(workers) as ex:
        for rec in ex.map(one_stdio, [(lang, r, vocab.to_json()) for r in rows], chunksize=4):
            if "drop" in rec:
                key = rec["drop"].split(":")[0]
                drops[key] = drops.get(key, 0) + 1
            elif have + sum(len(k["source"]) for k in kept) < target_chars:
                kept.append(rec)
    (d / "vocab.json").write_text(json.dumps(vocab.to_json(), indent=1, ensure_ascii=False) + "\n")
    with (d / "apps.jsonl").open("w") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report = {"lang": lang, "candidates": len(rows), "kept": len(kept), "drops": drops,
              "chars_source": sum(len(k["source"]) for k in kept), "corpus_chars_before": have}
    (d / "report_apps.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--extra", action="store_true", help="build the 2x rung (extra.jsonl) instead")
    ap.add_argument("--apps", action="store_true", help="build the top rung (apps.jsonl) instead")
    a = ap.parse_args()
    fn = build_apps if a.apps else build_extra if a.extra else build
    print(json.dumps(fn(a.lang, a.workers), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
