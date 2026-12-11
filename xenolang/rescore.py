"""Recompute every score from the saved code: primary (MBPP's three tests) and strict (plus hidden tests).

    python -m xenolang.rescore            # run only when no experiment is writing to results/

Scoring is deterministic given the code in each record, so this can be re-run at any time; it rewrites
``results/<lang>.jsonl`` in place (through a temporary file). Blood programs are recompiled in one container batch:
once with the three MBPP tests (primary) and once with the hidden tests added (strict).
"""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path

from . import blood, experiment
from .experiment import RESULTS


def rewrite(path: Path, recs: list[dict]) -> None:
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs))
    os.replace(tmp, path)


def generated(lang: str) -> int:
    path = RESULTS / f"{lang}.jsonl"
    if not path.exists():
        return 0
    corpus, vocab = experiment.load(lang)
    tasks = {t["task_id"]: t for t in experiment.split(corpus, 40)[0]}
    recs = [json.loads(l) for l in path.read_text().splitlines()]
    for r in recs:
        r.setdefault("sample", 0)
        if r.get("error"):
            continue
        t = tasks[r["task_id"]]
        for k in ("passed", "tests_passed", "fail", "detail", "strict_passed", "strict_tests"):
            r.pop(k, None)
        r.update(experiment.score(lang, vocab, r.get("code"), t))
        r.update(experiment.score_strict(lang, vocab, r.get("code"), t))
    rewrite(path, recs)
    return len(recs)


def blood_all() -> int:
    path = RESULTS / "blood.jsonl"
    if not path.exists():
        return 0
    tasks = {t["task_id"]: t for t in blood.tasks(30)}
    hidden = json.loads((experiment.ROOT / "data" / "hidden_tests.json").read_text())
    recs = [json.loads(l) for l in path.read_text().splitlines()]
    progs, wants, nprimary = {}, {}, {}
    for i, r in enumerate(recs):
        r.setdefault("sample", 0)
        if r.get("error") or not r.get("code"):
            continue
        t = tasks[r["task_id"]]
        extra = [{"args": list(ast.literal_eval("(" + h["args"] + ",)")) if h["args"] else [],
                  "want": ast.literal_eval(h["want"])} for h in hidden.get(str(r["task_id"]), [])]
        progs[f"p{i}"], wants[f"p{i}"] = blood.harness(r["code"], dict(t, tests=t["tests"] + extra))
        nprimary[f"p{i}"] = len(t["tests"])
    runs = blood.compile_and_run(progs) if progs else {}
    for i, r in enumerate(recs):
        for k in ("passed", "tests_passed", "fail", "detail", "strict_passed", "strict_tests"):
            r.pop(k, None)
        if r.get("error"):
            r.update(passed=False, fail="api error", strict_passed=False)
        elif not r.get("code"):
            r.update(passed=False, fail="no code block", strict_passed=False)
        else:
            k = f"p{i}"
            r.update(blood.judge(runs[k], wants[k], first=nprimary[k]))
            s = blood.judge(runs[k], wants[k])
            r.update(strict_passed=s["passed"], strict_tests=[s.get("tests_passed", 0), len(wants[k])])
    rewrite(path, recs)
    return len(recs)


def main() -> int:
    print(json.dumps({"vesh": generated("vesh"), "gorth": generated("gorth"), "blood": blood_all()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
