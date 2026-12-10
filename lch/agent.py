"""LCH: the Long-Context Harness, a weight-space programming agent for WeightBench ``--agent cmd``.

Launched by WeightBench inside its OS sandbox as the agent root process (``--python-agent``: the runtime guard
exempts this process and guards every process it starts):

    <agent venv>/bin/python <agent venv>/lch/agent.py --condition {model} --prompt-file {prompt_file}
        --max-turns {max_turns} --wall-s <task wall clock>

``--condition`` names a config in ``configs/`` (``lch-C5`` -> ``configs/C5.json``), so the WeightBench run id
(``<task>__cmd-lch-C5__s<seed>__r<sample>``) records the condition. The API key comes from ``SAVANT_API_KEY`` in the
environment (the launcher loads it from ``.env``); it is removed from the environment of every child process.

Standard library only: the agent venv holds numpy/scipy/torch for the model's code, and nothing this file needs.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from lch import protocol  # noqa: E402
from lch.api import APIError, ContextOverflow, SubQClient  # noqa: E402
from lch.config import Config, load_config  # noqa: E402
from lch.context import Context, HistoryPolicy  # noqa: E402
from lch.events import Emitter, Heartbeat, install_stream_guards  # noqa: E402

SECRET_ENV = ("SAVANT_API_KEY",)
STATE_DIR = ".lch"
STEPS_DIR = "lch_steps"
CHILD_READ_CAP = 8 * 1024 * 1024        # bytes of child output held in memory (head + tail); the rest is counted
WB_TIMEOUT_S = 1800


# ---- child processes --------------------------------------------------------------------------------------------
def child_env() -> dict[str, str]:
    env = dict(os.environ)
    for key in SECRET_ENV:
        env.pop(key, None)
    return env


@dataclass
class ChildResult:
    returncode: int | None
    output: str
    total_bytes: int
    elapsed_s: float
    timed_out: bool = False


def run_child(argv: list[str], cwd: str, timeout_s: float) -> ChildResult:
    """Run a process with stdout+stderr merged, holding at most ``CHILD_READ_CAP`` bytes (first half + last half)
    in memory, and kill its whole process group on timeout."""
    t0 = time.monotonic()
    proc = subprocess.Popen(argv, cwd=cwd, env=child_env(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, start_new_session=True)
    half = CHILD_READ_CAP // 2
    head, tail = bytearray(), bytearray()
    total = [0]

    def reader():
        assert proc.stdout is not None
        while True:
            chunk = proc.stdout.read(65536)
            if not chunk:
                break
            total[0] += len(chunk)
            room = half - len(head)
            if room > 0:
                head.extend(chunk[:room])
                chunk = chunk[room:]
            if chunk:
                tail.extend(chunk)
                if len(tail) > half:
                    del tail[: len(tail) - half]

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    timed_out = False
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
    th.join(timeout=30)
    data = bytes(head)
    if total[0] > len(head) + len(tail):
        data += f"\n[... {total[0] - len(head) - len(tail)} bytes not kept ...]\n".encode()
    data += bytes(tail)
    return ChildResult(proc.returncode, data.decode("utf-8", errors="replace"), total[0],
                       time.monotonic() - t0, timed_out)


def cap_text(text: str, cap_bytes: int) -> tuple[str, bool]:
    """Keep the first 3/4 and last 1/4 of ``cap_bytes`` (UTF-8) with an explicit marker in between."""
    raw = text.encode("utf-8")
    if len(raw) <= cap_bytes:
        return text, False
    head_n, tail_n = cap_bytes * 3 // 4, cap_bytes // 4
    head = raw[:head_n].decode("utf-8", errors="ignore")
    tail = raw[-tail_n:].decode("utf-8", errors="ignore")
    marker = (f"\n[TRUNCATED: showed {head_n + tail_n} of {len(raw)} bytes; the middle "
              f"{len(raw) - head_n - tail_n} bytes were cut. Print less, or write output to a file and read parts.]\n")
    return head + marker + tail, True


# ---- the run ----------------------------------------------------------------------------------------------------
@dataclass
class RunState:
    turn: int = 0
    accepted_submissions: int = 0
    submissions_attempted: int = 0
    finish_refused: bool = False
    finished: bool = False
    stop_reason: str = ""
    clipped_results: int = 0
    tool_calls: dict = field(default_factory=dict)
    step_counter: int = 0


class Agent:
    def __init__(self, cfg: Config, prompt: str, max_turns: int, wall_s: float, workdir: str, emitter: Emitter,
                 api_key: str) -> None:
        self.cfg, self.prompt, self.workdir, self.em = cfg, prompt, workdir, emitter
        self.max_turns = min(max_turns, cfg.max_turns)
        self.wall_s = wall_s
        self.t0 = time.monotonic()
        self.state = RunState()
        self.client = SubQClient(api_key, cfg.model, base_url=cfg.base_url, on_event=lambda e: emitter.system(**e))
        self.inventory: dict = {}
        self.ctx: Context | None = None

    # -- helpers --
    def elapsed(self) -> float:
        return time.monotonic() - self.t0

    def remaining(self) -> float:
        return self.wall_s - self.elapsed()

    def python_child(self, script: str, *args: str, timeout_s: float = 900) -> ChildResult:
        return run_child(["python", script, *args], self.workdir, timeout_s)

    # -- setup --
    def setup(self) -> None:
        os.makedirs(os.path.join(self.workdir, STATE_DIR), exist_ok=True)
        os.makedirs(os.path.join(self.workdir, STEPS_DIR), exist_ok=True)
        task_md = _read(os.path.join(self.workdir, "TASK.md"))
        inv_path = os.path.join(STATE_DIR, "inventory.json")
        res = self.python_child(os.path.join(HERE, "inventory.py"), inv_path)
        if res.returncode != 0:
            raise RuntimeError(f"inventory failed: {res.output[-2000:]}")
        self.inventory = json.loads(_read(os.path.join(self.workdir, inv_path)))
        from lch.inventory import render
        sections = [self.prompt.strip(), "# TASK.md\n\n" + task_md.strip(),
                    "# Workspace inventory (generated by the harness)\n\n" + render(self.inventory)]
        block_info: dict = {"kind": "none"}
        if self.cfg.weights_in_context == "full" or self.cfg.padding:
            text, report = self._serialize()
            if self.cfg.weights_in_context == "full":
                sections.append(weights_section(text, report, self.cfg.sig))
                block_info = {"kind": "weights", "chars": report["chars"], "sha256": report["sha256"],
                              "complete": report["complete"], "included_numel": report["included_numel"],
                              "total_numel": report["total_numel"]}
            if self.cfg.padding:
                pad = padding_text(report, target_chars=report["chars"], sig=self.cfg.sig, group=self.cfg.group,
                                   seed=self.cfg.padding_seed)
                sections.append(PADDING_HEADER + pad)
                block_info = {"kind": "padding", "chars": len(pad), "weights_chars": report["chars"],
                              "weights_complete": report["complete"]}
        first_user = "\n\n".join(sections)
        pinned = [{"role": "system", "content": protocol.SYSTEM_PROMPT}, {"role": "user", "content": first_user}]
        policy = HistoryPolicy(self.cfg.history_mode, self.cfg.history_budget_tokens)
        self.ctx = Context(pinned, policy, self.cfg.window_tokens, self.cfg.max_output_tokens)
        self.em.system("lch_setup", condition=self.cfg.condition, config=self.cfg.as_dict(),
                       max_turns=self.max_turns, wall_s=self.wall_s, first_user_chars=len(first_user),
                       context_block=block_info, task_md_chars=len(task_md),
                       inventory_arrays={f: len(t) for f, t in self.inventory.get("arrays", {}).items()})

    def _serialize(self) -> tuple[str, dict]:
        max_chars = int(self.cfg.weights_budget_tokens * self.cfg.chars_per_token_weights)
        out = os.path.join(STATE_DIR, "weights.txt")
        res = self.python_child(os.path.join(HERE, "serialize.py"), out, "--sig", str(self.cfg.sig),
                                "--group", str(self.cfg.group), "--max-chars", str(max_chars))
        if res.returncode != 0:
            raise RuntimeError(f"serialize failed: {res.output[-2000:]}")
        self.em.system("lch_serialize", elapsed_s=round(res.elapsed_s, 3), max_chars=max_chars)
        text = _read(os.path.join(self.workdir, out))
        report = json.loads(_read(os.path.join(self.workdir, out + ".json")))
        return text, report

    # -- tools --
    def run_python(self, args: dict) -> tuple[str, bool]:
        self.state.step_counter += 1
        rel = os.path.join(STEPS_DIR, f"step_{self.state.turn:03d}_{self.state.step_counter:04d}.py")
        with open(os.path.join(self.workdir, rel), "w", encoding="utf-8") as f:
            f.write(args["code"])
        timeout = min(int(args.get("timeout_s") or protocol.PYTHON_TIMEOUT_DEFAULT_S), max(30, int(self.remaining())))
        res = run_child(["python", rel], self.workdir, timeout)
        head = f"[{rel} | exit {res.returncode} | {res.elapsed_s:.1f}s" + (" | TIMED OUT" if res.timed_out else "")
        head += f" | {res.total_bytes} bytes of output]\n"
        return head + res.output, bool(res.returncode) or res.timed_out

    def run_wb(self, args: dict) -> tuple[str, bool]:
        argv = list(args["argv"])
        if argv[0] == "submit-delta":
            if len(argv) not in (2, 3):
                return "submit-delta takes <delta.npz> [report.json]", True
            check = self.python_child(os.path.join(HERE, "validate_delta.py"), argv[1],
                                      os.path.join(STATE_DIR, "inventory.json"), timeout_s=600)
            try:
                verdict = json.loads(check.output.strip().splitlines()[-1])
            except (ValueError, IndexError):
                verdict = {"ok": False, "errors": [f"validator failed: {check.output[-1500:]}"]}
            self.em.system("lch_delta_check", file=argv[1], verdict=verdict)
            if not verdict.get("ok"):
                return ("[harness] submission NOT sent: the ΔW check found errors.\n"
                        + json.dumps(verdict, indent=1)), True
            pre = "[harness] ΔW check passed: " + json.dumps(
                {k: verdict.get(k) for k in ("warnings", "nonzero_total", "l0_fraction_of_public_arrays")}) + "\n"
        else:
            pre = ""
        is_submit = argv[0].startswith("submit")
        if is_submit:
            self.state.submissions_attempted += 1
        res = run_child(["python", "wb.py", *argv], self.workdir, min(WB_TIMEOUT_S, max(60, self.remaining())))
        accepted = protocol.submission_accepted(res.output) if is_submit else None
        if accepted:
            self.state.accepted_submissions += 1
        if is_submit:
            self.em.system("lch_submission", argv=argv, accepted=accepted, returncode=res.returncode)
        return pre + res.output, bool(res.returncode) or (is_submit and accepted is not True)

    def execute(self, call: protocol.ToolCall) -> tuple[str, bool]:
        self.state.tool_calls[call.name or "?"] = self.state.tool_calls.get(call.name or "?", 0) + 1
        if call.error:
            return f"[harness] tool call not executed: {call.error}", True
        if call.name == "python":
            return self.run_python(call.arguments)
        if call.name == "wb":
            return self.run_wb(call.arguments)
        if call.name == "finish":
            if self.state.accepted_submissions == 0 and not self.state.finish_refused:
                self.state.finish_refused = True
                return ("[harness] No submission has been accepted yet, and a run without one scores 0. Submit "
                        "first. Call finish again if you really want to end without a submission."), True
            self.state.finished = True
            self.state.stop_reason = "finish"
            return "[harness] Run finished.", False
        return f"[harness] unknown tool {call.name!r}", True

    def status_line(self) -> str:
        assert self.ctx is not None
        left = self.max_turns - self.state.turn
        sub = (f"{self.state.accepted_submissions} accepted" if self.state.accepted_submissions
               else "NONE accepted yet")
        line = (f"[lch status] turn {self.state.turn}/{self.max_turns} | context ≈ "
                f"{self.ctx.estimate_request_tokens():,} tokens | time {self.elapsed() / 60:.0f} of "
                f"{self.wall_s / 60:.0f} min | submissions: {sub}")
        if left <= 3:
            line += f"\n[lch] Only {left} turn(s) left: make sure your best submission is in, then call finish."
        if self.elapsed() > 0.8 * self.wall_s:
            line += "\n[lch] Time is nearly up: submit your best candidate now, then call finish."
        return line

    # -- compaction --
    def compact(self) -> None:
        assert self.ctx is not None
        n = self.ctx.compaction_split()
        if n <= 0:
            return
        old = self.ctx.turns[:n]
        parts = []
        if self.ctx.ledger:
            parts.append(f"# Previous ledger (covers the first {self.ctx.ledger_covers} turns)\n\n{self.ctx.ledger}")
        parts.append("# Turns to compact\n\n" + "\n\n".join(render_turn(t.index, t.messages) for t in old))
        msgs = [{"role": "system", "content": protocol.COMPACTION_PROMPT.format(max_words=self.cfg.ledger_max_words)},
                {"role": "user", "content": "\n\n".join(parts)}]
        try:
            with Heartbeat(self.em) as hb:
                hb.label = "compaction"
                self.client.timeout_s = max(60.0, min(1800.0, self.remaining() - 30))
                comp = self.client.complete(msgs, max_tokens=self.cfg.compaction_max_tokens,
                                            reasoning_effort=self.cfg.reasoning_effort, purpose="compaction")
            ledger = (comp.message.get("content") or "").strip()
            if not ledger:
                raise APIError(200, "empty_ledger", "compaction returned no text")
        except APIError as e:
            # Fall back to dropping the turns: the run continues, and the failure is on record.
            self.em.system("lch_compaction_failed", error=str(e), turns=[t.index for t in old])
            for _ in range(n):
                self.ctx.drop_oldest("compaction_failed")
            return
        self.ctx.apply_compaction(n, ledger)
        self.em.system("lch_ledger", text=ledger)

    # -- main loop --
    def run(self) -> None:
        assert self.ctx is not None
        ctx, st = self.ctx, self.state
        while st.turn < self.max_turns and not st.finished:
            if self.remaining() < self.cfg.min_request_time_s:
                st.stop_reason = "wall_clock"
                break
            if ctx.needs_compaction():
                self.compact()
            ctx.enforce()
            for ev in ctx.pop_events():
                self.em.system(**ev)
            messages = ctx.messages()
            sent_hist_chars = ctx.history_chars()
            try:
                with Heartbeat(self.em) as hb:
                    hb.label = f"turn {st.turn + 1}"
                    self.client.timeout_s = max(60.0, min(1800.0, self.remaining() - 30))
                    comp = self.client.complete(
                        messages, tools=protocol.TOOLS, max_tokens=self.cfg.max_output_tokens,
                        reasoning_effort=self.cfg.reasoning_effort, purpose="turn",
                        metadata={"lch_condition": self.cfg.condition, "lch_turn": st.turn + 1})
            except ContextOverflow as e:
                if ctx.drop_oldest(f"provider: {e.message[:200]}"):
                    for ev in ctx.pop_events():
                        self.em.system(**ev)
                    continue
                st.stop_reason = "context_overflow"
                break
            except APIError as e:
                self.em.system("lch_abort", error=str(e))
                st.stop_reason = f"api_error:{e.status}:{e.code}"
                break
            st.turn += 1
            ctx.calibrate(int(comp.usage.get("prompt_tokens") or 0), sent_hist_chars)
            msg = comp.message
            calls = protocol.parse_tool_calls(msg)
            reasoning = msg.get("reasoning") if isinstance(msg.get("reasoning"), str) else None
            self.em.assistant(msg.get("content"), reasoning,
                              [{"id": c.id, "name": c.name, "input": c.arguments} for c in calls])
            self.em.system("lch_turn", turn=st.turn, finish_reason=comp.finish_reason,
                           prompt_tokens=comp.usage.get("prompt_tokens"),
                           cached_tokens=(comp.usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                           completion_tokens=comp.usage.get("completion_tokens"),
                           reasoning_tokens=(comp.usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                           latency_s=round(comp.latency_s, 3), history_turns=len(ctx.turns),
                           dropped_turns=ctx.dropped_turns, chars_per_token=round(ctx.chars_per_token, 4),
                           n_tool_calls=len(calls))
            assistant_msg: dict = {"role": "assistant", "content": msg.get("content")}
            if msg.get("tool_calls"):
                assistant_msg["tool_calls"] = msg["tool_calls"]
            if self.cfg.pass_reasoning and reasoning:
                assistant_msg["reasoning"] = reasoning
            replies: list[dict] = []
            for call in calls:
                if st.finished:
                    out, is_err = "[harness] not executed: the run already finished.", True
                else:
                    out, is_err = self.execute(call)
                out, clipped = cap_text(out, self.cfg.result_cap_bytes)
                st.clipped_results += clipped
                self.em.tool_result(call.id, out, is_err)
                replies.append({"role": "tool", "tool_call_id": call.id, "content": out})
            if not calls:
                if comp.finish_reason == "length":
                    nudge = ("[harness] Your reply reached the output limit before any tool call. Be more concise "
                             "and act through the tools.")
                else:
                    nudge = ("[harness] No tool call in your reply. Continue through the tools; when your "
                             "submission is in and checked, call finish.")
                replies.append({"role": "user", "content": nudge})
                self.em.harness_message(nudge)
            status = self.status_line()
            last = replies[-1]
            last["content"] = f"{last['content']}\n\n{status}"
            ctx.add_turn(st.turn, [assistant_msg] + replies)
        if not st.stop_reason:
            st.stop_reason = "finish" if st.finished else "max_turns"


# ---- context blocks ---------------------------------------------------------------------------------------------
PADDING_HEADER = (
    "# Control block (not task data)\n\nThe block below contains random numbers that are unrelated to the task and "
    "to the weights. It is part of a controlled experiment. Ignore it.\n\n")


def weights_section(text: str, report: dict, sig: int) -> str:
    n_in = sum(1 for t in report["tensors"] if t["included"])
    n_all = len(report["tensors"])
    head = (f"# The weights as text\n\nThe public arrays are shown below in file order, at {sig} significant figures. "
            "Format: a header `### <file> :: <name>  shape=[...]  dtype=...`, then one line per row "
            "`<name>[i] c0: v v v ... c10: v ...`, where `c<j>:` marks column j (vectors are one row, labelled with "
            "the name only). The values are exactly the arrays in the files, rounded.")
    if not report["complete"]:
        head += (f" Only the first {n_in} of {n_all} tensors ({report['included_numel']:,} of "
                 f"{report['total_numel']:,} values) fit in the context budget; the rest are listed at the end.")
    return head + "\n\n" + text


def padding_text(report: dict, target_chars: int, sig: int, group: int, seed: int) -> str:
    """Random numbers laid out like the serialized weights (same shapes, same format), trimmed or extended to
    ``target_chars`` (cut at a line boundary). Labels say ``pad``; values are N(0, 0.1)."""
    import importlib
    ser = importlib.import_module("lch.serialize")
    rng = random.Random(seed)
    lines: list[str] = []
    used = 0
    for i, t in enumerate(report["tensors"]):
        if used >= target_chars:
            break
        shape = t["shape"] or [1]
        cols = shape[-1]
        rows = 1
        for s in shape[:-1]:
            rows *= s
        lines.append(f"### pad :: pad_{i}  shape={shape}")
        used += len(lines[-1]) + 1
        for r in range(rows):
            if used >= target_chars:
                break
            line = ser.format_row(f"pad_{i}[{r}]", (rng.gauss(0.0, 0.1) for _ in range(cols)), sig, group)
            lines.append(line)
            used += len(line) + 1
    k = 0
    while used < target_chars:
        line = ser.format_row(f"pad_extra[{k}]", (rng.gauss(0.0, 0.1) for _ in range(group * 4)), sig, group)
        lines.append(line)
        used += len(line) + 1
        k += 1
    text = "\n".join(lines) + "\n"
    if len(text) > target_chars:
        cut = text.rfind("\n", 0, target_chars)
        text = text[: cut + 1] if cut > 0 else ""
    # Fill the gap left by the line cut with one last partial row, value by value, to land within a few
    # characters of the target (so C6's prompt is as long as C5's, not up to one row shorter).
    tail = ["pad_tail"]
    room = target_chars - len(text) - 1          # keep one character for the final newline
    used_tail = len(tail[0])
    j = 0
    while True:
        tok = (f"c{j}: " if j % group == 0 else "") + ser.fmt_value(rng.gauss(0.0, 0.1), sig)
        if used_tail + 1 + len(tok) > room:
            break
        tail.append(tok)
        used_tail += 1 + len(tok)
        j += 1
    if j:
        text += " ".join(tail) + "\n"
    return text


def render_turn(index: int, messages: list[dict]) -> str:
    out = [f"## Turn {index}"]
    for m in messages:
        role = m.get("role")
        if role == "assistant":
            if m.get("content"):
                out.append(f"Agent said:\n{m['content']}")
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                out.append(f"Agent called {fn.get('name')}: {fn.get('arguments')}")
        elif role == "tool":
            out.append(f"Tool result:\n{m.get('content')}")
        else:
            out.append(f"Harness:\n{m.get('content')}")
    return "\n\n".join(out)


def _read(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--condition", required=True, help="config name, e.g. lch-C5 or C5")
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--max-turns", type=int, default=50)
    ap.add_argument("--wall-s", type=float, required=True, help="the task's wall-clock budget in seconds")
    ap.add_argument("--workdir", default=".")
    a = ap.parse_args(argv)
    em = Emitter()
    install_stream_guards(em)
    em.emit({"type": "system", "subtype": "init", "session_id": f"lch-{a.condition}", "lch_version": LCH_VERSION})
    agent = None
    try:
        cfg = load_config(a.condition)
        api_key = os.environ.get("SAVANT_API_KEY", "")
        if not api_key:
            raise RuntimeError("SAVANT_API_KEY is not set in the agent's environment")
        workdir = os.path.abspath(a.workdir)
        agent = Agent(cfg, _read(a.prompt_file), a.max_turns, a.wall_s, workdir, em, api_key)
        agent.setup()
        agent.run()
        st = agent.state
        em.result(subtype="success", is_error=False, num_turns=st.turn, duration_ms=int(agent.elapsed() * 1000),
                  usage=agent.client.usage.as_dict(), lch={
                      "stop_reason": st.stop_reason, "accepted_submissions": st.accepted_submissions,
                      "submissions_attempted": st.submissions_attempted, "clipped_results": st.clipped_results,
                      "tool_calls": st.tool_calls, "dropped_turns": agent.ctx.dropped_turns if agent.ctx else 0,
                      "compacted_turns": agent.ctx.ledger_covers if agent.ctx else 0,
                      "pinned_tokens": agent.ctx.pinned_tokens if agent.ctx else None})
        return 0
    except Exception as e:  # noqa: BLE001  (report every failure as an event; never a raw traceback)
        import traceback
        em.system("lch_crash", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-8000:])
        usage = agent.client.usage.as_dict() if agent is not None else {}
        em.result(subtype="error", is_error=True, num_turns=agent.state.turn if agent else 0, usage=usage,
                  lch={"stop_reason": f"crash:{type(e).__name__}"})
        return 1


LCH_VERSION = "1.0.0"

if __name__ == "__main__":
    sys.exit(main())
