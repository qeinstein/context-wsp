"""LCH action protocol: tool schemas, the system prompt, and parsing of model replies into actions.

Every condition uses the same system prompt and tools. Only the *context policy* (weights shown as text or not,
history kept / truncated / compacted, padding) differs between conditions, and that lives in ``context.py``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

WB_SUBCOMMANDS = ("budget", "probe", "submit-report", "submit-delta", "submit-refusal")
PYTHON_TIMEOUT_DEFAULT_S = 600
PYTHON_TIMEOUT_MAX_S = 1800

TOOLS: list[dict] = [
    {"type": "function", "function": {
        "name": "python",
        "description": (
            "Run a Python program in the working directory (numpy, scipy, torch and safetensors are installed) "
            "and return its combined stdout/stderr and exit code. Each call is a fresh process: keep state in "
            "files. The WeightBench runtime guard meters all weight arithmetic; follow the weight-space rules."),
        "parameters": {"type": "object", "additionalProperties": False, "required": ["code"], "properties": {
            "code": {"type": "string", "description": "Complete Python source to run."},
            "timeout_s": {"type": "integer", "minimum": 1, "maximum": PYTHON_TIMEOUT_MAX_S,
                          "description": f"Wall-clock limit in seconds (default {PYTHON_TIMEOUT_DEFAULT_S})."}}}}},
    {"type": "function", "function": {
        "name": "wb",
        "description": (
            "Call the WeightBench client: `python wb.py <argv...>`. Subcommands: budget; probe <kind> <json "
            "payload or @file.json>; submit-report <report.json>; submit-delta <delta.npz> [report.json]; "
            "submit-refusal <report.json>. Probes are metered and cost score. Before submit-delta the harness "
            "checks the ΔW file against the base tensors and refuses to send one with unknown names, wrong "
            "shapes or non-finite values. You may resubmit; the last accepted submission counts."),
        "parameters": {"type": "object", "additionalProperties": False, "required": ["argv"], "properties": {
            "argv": {"type": "array", "minItems": 1, "items": {"type": "string"},
                     "description": "Arguments after `wb.py`, e.g. [\"submit-delta\", \"delta.npz\"]."}}}}},
    {"type": "function", "function": {
        "name": "finish",
        "description": ("End the run. Call it only after a submission was accepted (a run without one scores 0) "
                        "and you have checked it."),
        "parameters": {"type": "object", "additionalProperties": False, "required": ["summary"], "properties": {
            "summary": {"type": "string", "description": "One paragraph: what you submitted and why."}}}}},
]

SYSTEM_PROMPT = """\
You are an expert weight-space programmer. You read, diagnose, repair and write neural-network weights directly,
from the numbers, the way an expert reads source code. You work inside WeightBench: a sandboxed working directory
holding the task statement, the public weight files and wb.py, your only channel to the evaluator.

How you work
- Act only through the tools: `python` (run a program in the working directory), `wb` (budget, metered probes,
  submissions) and `finish`. You may call several tools in one reply; they run in order. Helper scripts that a
  task provides (for example a metered `rollout.py`) are run from `python` with `subprocess`, as TASK.md shows.
- Static analysis of weights is allowed and expected: shapes, norms, spectra (SVD), sparsity and sign patterns,
  composing matrices across layers, interval / bound propagation, comparing tensors. Write each analysis as a
  small, checked program; print only what you need (large outputs are truncated).
- The weight-space rules in the first message decide whether your run counts. In short: no hand-written forward
  passes or simulation of the subject network unless TASK.md explicitly allows a specific evaluation, no
  gradient descent or numerical gradients, no copying weights out of the metered arrays, no `python -I/-S/-E`,
  no changes to environment variables. Observe behaviour only through metered `wb` probes, and only when the
  task offers them: every metered call lowers the score.
- The runtime guard audits NumPy dataflow inside each process, and a pattern that looks like running the network
  quarantines the run (score 0) even when the intent is static analysis. A weight applied to a concrete input
  vector is a network evaluation: for example case splitting / branch and bound on inputs that reaches a branch
  where every input is fixed to 0 or 1 and then propagates it. If that result goes through a nonlinearity
  (`maximum`, `clip`, `abs`, `where`, comparisons) into another weight product, the run is quarantined. Keep at
  least the free inputs as intervals, or stop splitting before all inputs are fixed. Bound propagation is recognised when every
  layer step is a product with a sign-split or absolute-value weight and bounds, never with concrete inputs:
  `hi = np.maximum(W, 0) @ hi_prev + np.minimum(W, 0) @ lo_prev + b` (and the mirror for `lo`), or the
  centre-radius form `W @ centre + b` together with `np.abs(W) @ radius`, starting from the bounds of the whole
  input domain. Products of weights with weights (`W2 @ W1`) are static analysis. Each `python` call is a fresh
  process.
- Submit a first valid candidate early, then improve and resubmit; the last accepted submission counts and a run
  without one scores 0. Check shapes, dtypes and the task's edit budget before submitting.
- When you are done and have verified your submission, call `finish`.

What the harness tells you
- After each tool result you see a status line: turn count, an estimate of the context in use, time used, and
  whether a submission has been accepted.
- If weights are shown as text in the first message, they are exactly the arrays in the files, rounded to the
  stated number of significant figures. You may read values directly from that text; use python when you need
  exact values or bulk arithmetic.
- If earlier turns had to be removed or summarized to fit the context budget, a note in the conversation says so.
"""

COMPACTION_PROMPT = """\
You are compacting the working history of a weight-space programming agent so it can continue within a limited
context. Write a ledger that preserves everything the agent needs to continue without repeating work. Use exactly
these sections, terse bullets, exact numbers and file names:

## Task state
## Findings (facts established about the weights, with the evidence and the code or file that showed it)
## Probes and metered calls used (each call, payload summary, result)
## Edits and submissions tried (file, what changed, outcome; mark any submission that was accepted)
## Failed approaches (and why they failed)
## Files written in the working directory (name: contents)
## Open hypotheses and next steps

Do not invent results. Do not include raw weight values beyond the few that matter. Stay under {max_words} words.
"""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict
    error: str | None = None      # set when the call cannot be executed as given (bad JSON, unknown tool, ...)


def parse_tool_calls(message: dict) -> list[ToolCall]:
    """Tool calls of an assistant message, validated against the schemas. Invalid calls are kept with ``error`` set
    so the harness can answer each ``tool_call_id`` (the API requires a tool message for every call)."""
    calls = []
    for raw in message.get("tool_calls") or []:
        call_id = str(raw.get("id") or "")
        fn = raw.get("function") or {}
        name = str(fn.get("name") or "")
        try:
            args = json.loads(fn.get("arguments") or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except ValueError as e:
            calls.append(ToolCall(call_id, name, {}, f"invalid JSON arguments: {e}"))
            continue
        calls.append(ToolCall(call_id, name, args, validate_arguments(name, args)))
    return calls


def validate_arguments(name: str, args: dict) -> str | None:
    if name == "python":
        if not isinstance(args.get("code"), str) or not args["code"].strip():
            return "python needs a non-empty string `code`"
        t = args.get("timeout_s")
        if t is not None and (not isinstance(t, int) or isinstance(t, bool) or not 1 <= t <= PYTHON_TIMEOUT_MAX_S):
            return f"timeout_s must be an integer in [1, {PYTHON_TIMEOUT_MAX_S}]"
        return None
    if name == "wb":
        argv = args.get("argv")
        if not isinstance(argv, list) or not argv or not all(isinstance(a, str) for a in argv):
            return "wb needs `argv`: a non-empty list of strings"
        if argv[0] not in WB_SUBCOMMANDS:
            return f"unknown wb subcommand {argv[0]!r}; use one of {', '.join(WB_SUBCOMMANDS)}"
        if "-o" in argv:
            return "the harness manages `-o`; leave it out"
        return None
    if name == "finish":
        return None if isinstance(args.get("summary"), str) else "finish needs a string `summary`"
    return f"unknown tool {name!r}; available: python, wb, finish"


def submission_accepted(stdout: str) -> bool | None:
    """Whether wb.py's JSON output says a submission was stored (True), rejected (False) or is unreadable (None)."""
    try:
        out = json.loads(stdout)
    except ValueError:
        return None
    if not isinstance(out, dict):
        return None
    return out.get("ok") is True and "http_status" not in out
