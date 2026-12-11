"""Exploratory (not pre-registered): do tasks whose reference needs a vocabulary word absent from the 1/16 slice
get rescued by more context?

    python analysis/rare_words.py

A task "needs" a word if the language's reference solution uses an alien word (a translated builtin, method, module
or keyword name). Words seen in the 1/16 slice could be copied; the others can only come from a larger slice or be
guessed. Prints pass counts per rung for both groups of tasks.
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xenolang import experiment as E  # noqa: E402

RUNGS = ("zero", "rag", "full-S", "full-M", "full-H", "full-L", "full-2x", "full-max")


def main() -> int:
    out = {}
    for lang in ("vesh", "gorth"):
        recs, v = E.load(lang)
        tasks, files = E.split(recs, 40)
        small = E.prefix([E.render(lang, f) for f in files], 1 / 16)
        words = lambda s: set(re.findall(r"[A-Za-z_]\w*", s)) & set(v.to_py)  # noqa: E731
        seen = set().union(*(words(t) for t in small))
        missing = {t["task_id"]: sorted(words(t["source"]) - seen) for t in tasks}
        passed = defaultdict(list)
        for line in (ROOT / "results" / f"{lang}.jsonl").read_text().splitlines():
            r = json.loads(line)
            if not r.get("error") and "passed" in r:
                passed[(r["cond"], r["task_id"])].append(bool(r["passed"]))
        out[lang] = {}
        for group, ids in (("needs a word absent from 1/16", [t for t, m in missing.items() if m]),
                           ("every word appears in 1/16", [t for t, m in missing.items() if not m])):
            row = {}
            for c in RUNGS:
                xs = [x for t in ids for x in passed.get((c, t), [])]
                row[c] = f"{sum(xs)}/{len(xs)}"
            out[lang][group] = {"tasks": len(ids), "passed": row}
    print(json.dumps(out, indent=1))
    (ROOT / "results" / "rare_words.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
