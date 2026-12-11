"""Exploratory (not pre-registered): why Gorth falls at the top rung.

    python analysis/top_rung.py

Per rung: how often a Gorth answer fails on syntax, and how often it contains ⏎ (return a value). Per corpus part:
the share of programs containing ⏎, and the part's size. MBPP, CRUXEval and HumanEval are functions, which return;
APPS programs are stdin/stdout scripts, most of which never return, and they make up most of the top rung.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNGS = ("full-S", "full-M", "full-H", "full-L", "full-2x", "full-max")


def main() -> int:
    out = {"answers": {}, "corpus": {}}
    recs = [json.loads(l) for l in (ROOT / "results" / "gorth.jsonl").read_text().splitlines()]
    for c in RUNGS:
        rs = [r for r in recs if r.get("cond") == c and not r.get("error") and "passed" in r]
        out["answers"][c] = {
            "answers": len(rs),
            "passed": sum(bool(r["passed"]) for r in rs),
            "syntax_failures": sum(str(r.get("fail", "")).startswith("syntax") for r in rs),
            "contain_return": sum("⏎" in (r.get("code") or "") for r in rs),
        }
    for part in ("corpus", "extra", "apps"):
        rows = [json.loads(l) for l in (ROOT / "corpora" / "gorth" / f"{part}.jsonl").read_text().splitlines()]
        out["corpus"][part] = {"programs": len(rows), "characters": sum(len(r["source"]) for r in rows),
                               "contain_return": sum("⏎" in r["source"] for r in rows)}
    print(json.dumps(out, indent=1))
    (ROOT / "results" / "top_rung.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
