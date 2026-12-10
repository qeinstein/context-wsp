"""Turn-by-turn digests of LCH transcripts, for reading paired runs by hand (plan section 8, qualitative).

    python analysis/casebook.py RUN_ID [RUN_ID ...] [--chars 600] > casebook/<task>-<seed>-<sample>.md
    python analysis/casebook.py --candidates [--min-gap 0.3]     # pairs that differ by more than min-gap

A digest lists, per turn: the visible assistant text (reasoning blocks are summarized by length only), each tool call
with its code or argv, the head of each tool result, history events (truncation, compaction) and submissions. Read
streams the transcript line by line, so large transcripts are not loaded whole.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from make_figures import load_runs  # noqa: E402

RUN_DIRS = [ROOT / "runs", ROOT / "external" / "WeightBench" / "runs"]


def find(run_id: str) -> Path:
    for base in RUN_DIRS:
        if (base / run_id / "transcript.jsonl").exists():
            return base / run_id
    raise SystemExit(f"no transcript for {run_id}")


def clip(text: str, n: int) -> str:
    text = text.strip()
    return text if len(text) <= n else text[: n - 20] + f" … [+{len(text) - n + 20} chars]"


def digest(run_id: str, chars: int) -> str:
    d = find(run_id)
    res = json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else {}
    out = [f"## {run_id}", "", f"S_WB {res.get('s_wb')}, valid {res.get('valid')}, quarantined "
           f"{res.get('quarantined')}, wall {res.get('wall_s')} s, flags {res.get('audit_flags')}", ""]
    turn = 0
    with (d / "transcript.jsonl").open() as f:
        for line in f:
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                out.append(f"- (non-JSON line) {clip(line, 200)}")
                continue
            t, sub = ev.get("type"), ev.get("subtype")
            if t == "assistant":
                turn += 1
                out.append(f"### turn {turn}")
                for b in ev.get("message", {}).get("content", []):
                    if b.get("type") == "thinking":
                        out.append(f"- *(reasoning: {len(b.get('thinking') or '')} chars)*")
                    elif b.get("type") == "text" and b.get("text", "").strip():
                        out.append(f"- **says:** {clip(b['text'], chars)}")
                    elif b.get("type") == "tool_use":
                        inp = b.get("input", {})
                        body = inp.get("code") or " ".join(inp.get("argv", [])) or inp.get("summary", "")
                        out.append(f"- **{b.get('name')}:**\n\n```\n{clip(str(body), chars)}\n```")
            elif t == "user":
                for b in ev.get("message", {}).get("content", []):
                    if b.get("type") == "tool_result":
                        c = b.get("content")
                        c = c if isinstance(c, str) else json.dumps(c)
                        out.append(f"- result: `{clip(c, chars // 2)}`".replace("\n", " ⏎ "))
                    elif b.get("type") == "text":
                        out.append(f"- harness: {clip(b.get('text', ''), chars // 2)}".replace("\n", " ⏎ "))
            elif t == "system" and sub in ("lch_truncation", "lch_compaction", "lch_context_exhausted",
                                           "lch_submission", "lch_crash", "lch_compaction_failed", "lch_abort",
                                           "lch_ledger", "lch_delta_check"):
                out.append(f"- *[{sub}]* {clip(json.dumps({k: v for k, v in ev.items() if k not in ('type', 'subtype')}), 300)}")
    return "\n".join(out) + "\n"


def candidates(min_gap: float) -> list[str]:
    runs = load_runs(RUN_DIRS)
    idx = {(r["task"], r["seed"], r["level"], r["sample"], r["cond"]): r for r in runs}
    out = []
    for a, b in (("C5", "C3"), ("C3", "C2"), ("C3", "C8"), ("C5", "C6")):
        for (task, seed, level, sample, cond), ra in sorted(idx.items()):
            if cond != a:
                continue
            rb = idx.get((task, seed, level, sample, b))
            if rb and abs(ra["score"] - rb["score"]) > min_gap:
                out.append(f"{a}-{b}  {ra['score']:.2f} vs {rb['score']:.2f}  {ra['run_id']}  {rb['run_id']}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_ids", nargs="*")
    ap.add_argument("--chars", type=int, default=600)
    ap.add_argument("--candidates", action="store_true")
    ap.add_argument("--min-gap", type=float, default=0.3)
    a = ap.parse_args()
    if a.candidates:
        print("\n".join(candidates(a.min_gap)) or "no pairs above the gap yet")
        return 0
    for rid in a.run_ids:
        sys.stdout.write(digest(rid, a.chars) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
