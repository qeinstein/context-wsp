"""How many operations are answerable from each context: an operation counts only if its rule, the rule's
helpers, every constant they read, and the constant's final value (the last patch, if any) are all in the context.

    python analysis/legacy_coverage.py
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xenolang import legacy as L  # noqa: E402


def needs(s: dict) -> list[set[int]]:
    """For each operation, the files that must be in context to answer it."""
    by = {}
    last = {}
    for p in s["pieces"]:
        if p["kind"] in ("const", "patch"):
            by.setdefault(p["name"], []).append(p["file"])
            last[p["name"]] = max(last.get(p["name"], -1), p["file"])
        else:
            by[p["name"]] = [p["file"]]
    src = {p["name"]: p["src"] for p in s["pieces"] if p["kind"] in ("rule", "helper")}
    names = lambda code: {n.id for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Name)}  # noqa: E731
    out = []
    for r in s["rules"]:
        files, todo, seen = {by[r][0]}, [r], set()     # the entry is shown in the task
        while todo:
            f = todo.pop()
            for n in names(src[f]) - seen:
                seen.add(n)
                if n in src:
                    files.add(by[n][0])
                    todo.append(n)
                elif n in last:
                    files.add(last[n])                     # the value that counts; an earlier definition is optional
        out.append(files)
    return out


def main() -> int:
    files, systems = L.load_built()
    res = {}
    for cond in L.CONDS:
        row = []
        for s in systems:
            have = {i for i, f in enumerate(files)} if cond == "full" else None
            if have is None:
                ctx = set(L.context(cond, s, files))
                have = {i for i, f in enumerate(files) if f in ctx}
            row.append(sum(n <= have for n in needs(s)))
        res[cond] = {"answerable_ops": row, "mean_share": sum(row) / (len(row) * L.N_OPS)}
        print(cond, row, f"{res[cond]['mean_share']:.0%}")
    (ROOT / "results" / f"legacy_{L.SCALE}_coverage.json").write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
