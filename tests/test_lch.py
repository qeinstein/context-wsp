"""Unit and integration tests for LCH. Run: external/WeightBench/.venv/bin/python -m pytest tests -q"""
from __future__ import annotations

import io
import json
import os
import re
import sys
import textwrap
import urllib.error
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lch import agent as agent_mod  # noqa: E402
from lch import protocol, serialize  # noqa: E402
from lch.api import APIError, ContextOverflow, SubQClient  # noqa: E402
from lch.config import Config, load_config  # noqa: E402
from lch.context import Context, HistoryPolicy, message_chars  # noqa: E402
from lch.events import Emitter, install_stream_guards  # noqa: E402
from lch.validate_delta import validate  # noqa: E402

ROW = re.compile(r"^(\S+) (.*)$")


def parse_serialized(text: str) -> dict[str, np.ndarray]:
    """Inverse of the serializer for tests: rebuild each included tensor from the text."""
    out: dict[str, np.ndarray] = {}
    cur = None
    for line in text.splitlines():
        if line.startswith("### omitted"):
            break
        if line.startswith("### "):
            m = re.match(r"### (\S+) :: (\S+)  shape=\[(.*?)\]  dtype=(\S+)", line)
            assert m, line
            shape = tuple(int(s) for s in m.group(3).split(",") if s.strip())
            cur = (m.group(2), shape, [])
            out[cur[0]] = None
            continue
        if not line.strip() or cur is None:
            continue
        name, shape, vals = cur
        if line.startswith(f"{name} = "):
            out[name] = np.array(float(line.split(" = ")[1]))
            continue
        if line == "(empty)":
            out[name] = np.zeros(shape)
            continue
        tokens = line.split(" ")[1:]
        vals.extend(float(t) for t in tokens if not re.fullmatch(r"c\d+:", t))
        if len(vals) == int(np.prod(shape)):
            out[name] = np.array(vals).reshape(shape)
    return out


# ---- serialize --------------------------------------------------------------------------------------------------
def test_serialize_roundtrip_within_rounding():
    rng = np.random.default_rng(0)
    arrays = {"W1": rng.normal(0, 0.3, (7, 23)).astype(np.float32), "b1": rng.normal(0, 1, 7).astype(np.float32),
              "T": rng.normal(0, 1, (2, 3, 4)).astype(np.float32), "s": np.array(1.5, np.float32),
              "z": np.zeros((0, 3), np.float32)}
    text, rep = serialize.serialize_arrays((("m.npz", k, v) for k, v in arrays.items()), sig=4, group=10)
    assert rep.complete and rep.total_numel == sum(v.size for v in arrays.values())
    back = parse_serialized(text)
    for k, v in arrays.items():
        np.testing.assert_allclose(back[k].astype(np.float64), v.astype(np.float64), rtol=6e-4, atol=1e-30)
    assert "W1[6] c0:" in text and " c10: " in text and " c20: " in text
    assert "T[1,2] c0:" in text


def test_serialize_budget_omits_whole_tensors_in_order():
    a = np.ones((50, 50), np.float32)
    b = np.ones((2, 2), np.float32)
    items = [("f.npz", "A", a), ("f.npz", "B", b)]
    full, _ = serialize.serialize_arrays(iter(items))
    small_budget = len(serialize.format_tensor("f.npz", "A", a, 4, 10)) - 1
    text, rep = serialize.serialize_arrays(iter(items), max_chars=small_budget)
    assert not rep.complete
    assert [t.included for t in rep.tensors] == [False, False]   # B is not slipped in after A was cut
    assert "omitted" in text and "f.npz :: A" in text and "f.npz :: B" in text
    assert rep.sha256 and len(text) == rep.chars and len(full) > len(text)


def test_fmt_value_edge_cases():
    assert serialize.fmt_value(-0.0, 4) == "0"
    assert serialize.fmt_value(float("nan"), 4) == "nan"
    assert serialize.fmt_value(1.23456e-7, 4) == "1.235e-07"
    assert serialize.fmt_value(-12345.6, 4) == "-1.235e+04"


def test_serialize_workdir_reads_npz_and_skips_hidden(tmp_path):
    np.savez(tmp_path / "mlp.npz", W1=np.eye(3, dtype=np.float32), b1=np.zeros(3, np.float32))
    (tmp_path / ".lch").mkdir()
    np.savez(tmp_path / ".lch" / "hidden.npz", X=np.ones(2))
    text, rep = serialize.serialize_workdir(str(tmp_path))
    assert rep.files == ["mlp.npz"] and [t.name for t in rep.tensors] == ["W1", "b1"]
    assert "W1[0] c0: 1 0 0" in text


# ---- protocol ---------------------------------------------------------------------------------------------------
def _tc(name, args, id_="c1"):
    return {"id": id_, "type": "function", "function": {"name": name, "arguments": args if isinstance(args, str)
                                                         else json.dumps(args)}}


def test_parse_tool_calls_validation():
    msg = {"tool_calls": [_tc("python", {"code": "print(1)"}), _tc("python", "{not json", "c2"),
                          _tc("wb", {"argv": ["rm", "-rf"]}, "c3"), _tc("wb", {"argv": ["budget", "-o", "x"]}, "c4"),
                          _tc("nope", {}, "c5"), _tc("finish", {"summary": "done"}, "c6"),
                          _tc("python", {"code": "x", "timeout_s": 99999}, "c7")]}
    calls = protocol.parse_tool_calls(msg)
    assert [c.error is None for c in calls] == [True, False, False, False, False, True, False]
    assert [c.id for c in calls] == ["c1", "c2", "c3", "c4", "c5", "c6", "c7"]


def test_submission_accepted():
    assert protocol.submission_accepted('{"ok": true, "note": "stored"}') is True
    assert protocol.submission_accepted('{"error": "bad", "http_status": 400}') is False
    assert protocol.submission_accepted("Traceback ...") is None


# ---- context ----------------------------------------------------------------------------------------------------
def _turn_msgs(i, size):
    return [{"role": "assistant", "content": None, "tool_calls": [_tc("python", {"code": "x" * size}, f"t{i}")]},
            {"role": "tool", "tool_call_id": f"t{i}", "content": "y" * size}]


def _assert_valid_sequence(msgs):
    """Every tool message answers a tool call of the latest assistant message before it; every call is answered."""
    pending: set[str] = set()
    for m in msgs:
        if m["role"] == "assistant":
            assert not pending, f"unanswered tool calls {pending}"
            pending = {tc["id"] for tc in m.get("tool_calls") or []}
        elif m["role"] == "tool":
            assert m["tool_call_id"] in pending, "orphan tool message"
            pending.discard(m["tool_call_id"])
    assert not pending


def _ctx(mode, budget=None):
    pinned = [{"role": "system", "content": "s" * 1000}, {"role": "user", "content": "u" * 9000}]
    ctx = Context(pinned, HistoryPolicy(mode, budget), window_tokens=200_000, max_output_tokens=10_000)
    ctx.chars_per_token = 4.0
    return ctx


def test_truncate_policy_drops_oldest_whole_turns():
    ctx = _ctx("truncate", 5000)
    for i in range(1, 21):
        ctx.add_turn(i, _turn_msgs(i, 2000))          # ~1k tokens per turn
        ctx.enforce()
        assert ctx.estimate_history_tokens() <= 5000 or len(ctx.turns) == 1
        _assert_valid_sequence(ctx.messages())
    assert ctx.turns[-1].index == 20 and ctx.dropped_turns > 0
    note = ctx.messages()[2]
    assert note["role"] == "user" and "removed" in note["content"]
    events = ctx.pop_events()
    assert events and all(e["subtype"] == "lch_truncation" for e in events)


def test_truncate_never_drops_newest_turn_even_if_oversized():
    ctx = _ctx("truncate", 1000)
    ctx.add_turn(1, _turn_msgs(1, 50_000))
    ctx.enforce()
    assert len(ctx.turns) == 1


def test_unbounded_keeps_everything_until_hard_limit():
    ctx = _ctx("unbounded")
    for i in range(1, 11):
        ctx.add_turn(i, _turn_msgs(i, 2000))
    ctx.enforce()
    assert len(ctx.turns) == 10 and ctx.dropped_turns == 0
    for i in range(11, 200):
        ctx.add_turn(i, _turn_msgs(i, 20_000))
        ctx.enforce()
        assert ctx.estimate_request_tokens() <= ctx.hard_limit_tokens() or len(ctx.turns) == 1
    assert ctx.dropped_turns > 0
    assert any(e["subtype"] == "lch_context_exhausted" for e in ctx.pop_events())
    _assert_valid_sequence(ctx.messages())


def test_compaction_split_and_apply():
    ctx = _ctx("compact", 4000)
    for i in range(1, 9):
        ctx.add_turn(i, _turn_msgs(i, 2000))
    assert ctx.needs_compaction()
    n = ctx.compaction_split()
    assert 1 <= n < 8
    ctx.apply_compaction(n, "LEDGER")
    assert ctx.ledger_covers == n and ctx.turns[0].index == n + 1
    msgs = ctx.messages()
    assert "LEDGER" in msgs[2]["content"]
    _assert_valid_sequence(msgs)
    ctx.apply_compaction(1, "LEDGER2")
    assert ctx.ledger_covers == n + 1


def test_calibration_sets_pinned_then_ratio():
    ctx = _ctx("unbounded")
    ctx.calibrate(2500, 0)
    assert ctx.pinned_tokens == 2500
    ctx.add_turn(1, _turn_msgs(1, 10_000))
    chars = ctx.history_chars()
    ctx.calibrate(2500 + chars // 3, chars)            # true ratio 3.0
    for _ in range(10):
        ctx.calibrate(2500 + chars // 3, chars)
    assert abs(ctx.chars_per_token - 3.0) < 0.01


def test_message_chars_counts_reasoning_and_tool_calls():
    m = {"role": "assistant", "content": "abc", "reasoning": "r" * 100, "tool_calls": [_tc("python", {"code": "x"})]}
    assert message_chars(m) > 100


# ---- events + WeightBench audit compatibility -------------------------------------------------------------------
def _audit_flags(transcript: Path) -> set[str]:
    from weightbench.harness.audit import transcript_flags
    return transcript_flags(transcript, None, "claude-stream-json")


def test_emitted_transcript_passes_weightbench_audit(tmp_path):
    buf = io.StringIO()
    em = Emitter(buf)
    em.emit({"type": "system", "subtype": "init", "session_id": "x"})
    em.system("lch_setup", config={"a": 1})
    em.assistant("I will check the norms.\nSecond line.", "reasoning text mentioning import jax should be ignored",
                 [{"id": "c1", "name": "python", "input": {"code": "import numpy as np\nz=np.load('mlp.npz')\n"
                                                                    "print(np.linalg.norm(z['W1']))"}}])
    em.tool_result("c1", "1.234\n", False)
    em.harness_message("[harness] nudge")
    em.result(num_turns=1, usage={"prompt_tokens": 1})
    path = tmp_path / "transcript.jsonl"
    path.write_text(buf.getvalue())
    assert all(json.loads(line) for line in buf.getvalue().splitlines())
    assert _audit_flags(path) == set()


def test_forward_pass_code_is_still_flagged(tmp_path):
    buf = io.StringIO()
    em = Emitter(buf)
    em.assistant(None, None, [{"id": "c1", "name": "python", "input": {
        "code": "h = np.maximum(W1 @ x + b1, 0)\nout = W2 @ h + b2\n"}}])
    path = tmp_path / "t.jsonl"
    path.write_text(buf.getvalue())
    assert "forward_pass_suspect" in _audit_flags(path)


def test_stderr_and_crash_become_events():
    buf = io.StringIO()
    em = Emitter(buf)
    old_err, old_hook = sys.stderr, sys.excepthook
    try:
        install_stream_guards(em)
        print("warning line one\npartial", file=sys.stderr, end="")
        sys.stderr.write(" done\n")
        try:
            raise ValueError("boom")
        except ValueError:
            sys.excepthook(*sys.exc_info())
    finally:
        sys.stderr, sys.excepthook = old_err, old_hook
    events = [json.loads(line) for line in buf.getvalue().splitlines()]
    assert [e["subtype"] for e in events] == ["lch_stderr", "lch_stderr", "lch_crash"]
    assert events[1]["line"] == "partial done"


# ---- API client -------------------------------------------------------------------------------------------------
class _Resp:
    def __init__(self, status, body, headers=None):
        self.status, self._body, self.headers = status, body.encode(), headers or {"x-request-id": "r1"}

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _opener(script):
    calls = []

    def opener(req, timeout):
        calls.append(json.loads(req.data))
        status, body = script.pop(0)
        if status == "neterr":
            raise urllib.error.URLError("reset")
        if status != 200:
            raise urllib.error.HTTPError(req.full_url, status, "err", {"x-request-id": "r2"}, io.BytesIO(body.encode()))
        return _Resp(status, body)
    return opener, calls


OK_BODY = json.dumps({"id": "x", "choices": [{"message": {"role": "assistant", "content": "hi"},
                                              "finish_reason": "stop"}],
                      "usage": {"prompt_tokens": 10, "completion_tokens": 2,
                                "prompt_tokens_details": {"cached_tokens": 4},
                                "completion_tokens_details": {"reasoning_tokens": 1}}})


def test_api_retries_then_succeeds():
    opener, calls = _opener([(429, '{"error":{"code":"rate_limit_exceeded","message":"slow"}}'), ("neterr", ""),
                             (200, OK_BODY)])
    events = []
    c = SubQClient("k", "m", opener=opener, sleep=lambda s: None, on_event=events.append)
    comp = c.complete([{"role": "user", "content": "x"}], max_tokens=5)
    assert comp.message["content"] == "hi" and comp.attempts == 3
    assert c.usage.cached_tokens == 4 and c.usage.reasoning_tokens == 1 and c.usage.requests == 1
    assert [e["subtype"] for e in events] == ["lch_api_error", "lch_api_error", "lch_api"]
    assert calls[0]["max_tokens"] == 5 and "temperature" not in calls[0]


def test_api_context_overflow_and_fatal_errors_are_not_retried():
    opener, calls = _opener([(400, '{"error":{"code":"context_length_exceeded","message":"too long"}}')])
    c = SubQClient("k", "m", opener=opener, sleep=lambda s: None)
    with pytest.raises(ContextOverflow):
        c.complete([{"role": "user", "content": "x"}])
    opener, calls = _opener([(401, '{"error":{"code":"invalid_api_key","message":"no"}}')])
    c = SubQClient("k", "m", opener=opener, sleep=lambda s: None)
    with pytest.raises(APIError) as ei:
        c.complete([{"role": "user", "content": "x"}])
    assert ei.value.status == 401 and len(calls) == 1


# ---- agent helpers ----------------------------------------------------------------------------------------------
def test_cap_text_marks_truncation():
    out, clipped = agent_mod.cap_text("a" * 1000, 100)
    assert clipped and "[TRUNCATED: showed 100 of 1000 bytes" in out
    out, clipped = agent_mod.cap_text("short", 100)
    assert out == "short" and not clipped


def test_run_child_timeout_and_output_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_mod, "CHILD_READ_CAP", 1000)
    res = agent_mod.run_child([sys.executable, "-c", "print('x'*5000)"], str(tmp_path), 30)
    assert res.returncode == 0 and res.total_bytes == 5001 and "bytes not kept" in res.output
    res = agent_mod.run_child([sys.executable, "-c", "import time; time.sleep(30)"], str(tmp_path), 1)
    assert res.timed_out and res.elapsed_s < 10


def test_child_env_strips_api_key(monkeypatch):
    monkeypatch.setenv("SAVANT_API_KEY", "secret")
    assert "SAVANT_API_KEY" not in agent_mod.child_env()


def test_padding_matches_length():
    rep = {"tensors": [{"shape": [30, 40]}, {"shape": [40]}]}
    for target in (500, 5000, 50_000):
        text = agent_mod.padding_text(rep, target, 4, 10, seed=1)
        assert target - 40 <= len(text) <= target
        assert "pad_0[0] c0:" in text


# ---- validate_delta ---------------------------------------------------------------------------------------------
def test_validate_delta(tmp_path):
    inv = {"arrays": {"mlp.npz": {"W1": {"shape": [3, 4], "numel": 12}, "b1": {"shape": [3], "numel": 3}}}}
    p = tmp_path / "d.npz"
    np.savez(p, W1=np.eye(3, 4, dtype=np.float32))
    v = validate(str(p), inv)
    assert v["ok"] and v["nonzero_total"] == 3 and abs(v["l0_fraction_of_public_arrays"] - 0.2) < 1e-9
    assert v["tensors"]["W1"]["rank"] == 3
    np.savez(p, W1=np.ones((4, 3), np.float32), X=np.ones(2), b1=np.array([np.nan, 0, 0]))
    v = validate(str(p), inv)
    assert not v["ok"] and len(v["errors"]) == 3
    np.savez(p, b1=np.zeros(3))
    v = validate(str(p), inv)
    assert v["ok"] and any("zero" in w for w in v["warnings"]) and any("float64" in w for w in v["warnings"])


# ---- config -----------------------------------------------------------------------------------------------------
def test_all_configs_load_and_are_consistent():
    names = sorted(p.stem for p in (ROOT / "lch" / "configs").glob("*.json"))
    assert {"C2", "C3", "C4", "C5", "C6", "C8"} <= set(names)
    cfgs = {n: load_config(n) for n in names}
    assert cfgs["C5"].weights_in_context == "full" and cfgs["C5"].history_mode == "unbounded"
    assert cfgs["C2"].history_budget_tokens == 32000 and cfgs["C8"].history_mode == "compact"
    # Everything except the context policy is identical across the main conditions.
    policy = {"condition", "weights_in_context", "padding", "history_mode", "history_budget_tokens"}
    base = {k: v for k, v in cfgs["C3"].as_dict().items() if k not in policy}
    for n in ("C2", "C4", "C5", "C6", "C8"):
        assert {k: v for k, v in cfgs[n].as_dict().items() if k not in policy} == base, n
    assert load_config("lch-C5") == cfgs["C5"]


def test_config_rejects_unknown_and_invalid(tmp_path):
    (tmp_path / "X.json").write_text('{"condition": "X", "histroy_mode": "unbounded"}')
    with pytest.raises(ValueError, match="unknown config keys"):
        load_config("X", str(tmp_path))
    with pytest.raises(ValueError):
        Config(condition="Y", history_mode="truncate")
    with pytest.raises(ValueError):
        Config(condition="Y", padding=True, weights_in_context="full")


# ---- the agent loop end to end (fake API, fake wb.py, real child processes) -------------------------------------
FAKE_WB = textwrap.dedent('''\
    import json, sys
    a = sys.argv[1:]
    if a[0] == "budget":
        print(json.dumps({"n_forward": 0}))
    elif a[0] == "submit-delta":
        print(json.dumps({"ok": True, "note": "submission stored; you may resubmit, the last one counts"}, indent=1))
    else:
        print(json.dumps({"error": "nope", "http_status": 400}))
''')


class FakeClient:
    """Scripted model: replies in order; records every request."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        from lch.api import Usage
        self.usage = Usage()
        self.timeout_s = 0

    def complete(self, messages, tools=None, max_tokens=0, reasoning_effort="", metadata=None, purpose="turn"):
        from lch.api import Completion
        self.requests.append((purpose, json.loads(json.dumps(messages))))
        msg = self.replies.pop(0)
        chars = sum(message_chars(m) for m in messages)
        usage = {"prompt_tokens": chars // 3, "completion_tokens": 10}
        self.usage.add(usage)
        return Completion(msg, "tool_calls" if msg.get("tool_calls") else "stop", usage, "rid", 0.01, 1)


def _make_workdir(tmp_path):
    wd = tmp_path / "work"
    wd.mkdir()
    np.savez(wd / "mlp.npz", W1=np.arange(12, dtype=np.float32).reshape(3, 4), b1=np.zeros(3, np.float32))
    (wd / "TASK.md").write_text("# Task\nPrune dead neurons.")
    (wd / "PROMPT.md").write_text("You are being evaluated on WeightBench.")
    (wd / "wb.py").write_text(FAKE_WB)
    return wd


def _run_agent(tmp_path, monkeypatch, cfg, replies):
    wd = _make_workdir(tmp_path)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    wrapper = bindir / "python"
    wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} \"$@\"\n")
    wrapper.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    buf = io.StringIO()
    em = Emitter(buf)
    ag = agent_mod.Agent(cfg, "You are being evaluated on WeightBench.", 10, 3600, str(wd), em, "k")
    fake = FakeClient(replies)
    ag.client = fake
    ag.setup()
    ag.run()
    events = [json.loads(line) for line in buf.getvalue().splitlines()]
    return ag, fake, events, wd


def test_agent_loop_end_to_end(tmp_path, monkeypatch):
    replies = [
        {"role": "assistant", "content": "Looking.", "reasoning": "rt1.secret", "tool_calls": [
            _tc("python", {"code": "import numpy as np\nz=np.load('mlp.npz')\nprint(z['W1'].shape)"}, "a1"),
            _tc("finish", {"summary": "early"}, "a2")]},
        {"role": "assistant", "content": None, "tool_calls": [
            _tc("python", {"code": "import numpy as np\nnp.savez('delta.npz', W1=np.zeros((3,4),np.float32))"},
                "b1"),
            _tc("wb", {"argv": ["submit-delta", "delta.npz"]}, "b2")]},
        {"role": "assistant", "content": "Bad shape attempt.", "tool_calls": [
            _tc("python", {"code": "import numpy as np\nnp.savez('bad.npz', W1=np.zeros((4,3),np.float32))"}, "c1"),
            _tc("wb", {"argv": ["submit-delta", "bad.npz"]}, "c2")]},
        {"role": "assistant", "content": "no tools here"},
        {"role": "assistant", "content": None, "tool_calls": [_tc("finish", {"summary": "done"}, "d1")]},
    ]
    cfg = Config(condition="T", weights_in_context="full")
    ag, fake, events, wd = _run_agent(tmp_path, monkeypatch, cfg, replies)
    st = ag.state
    assert st.finished and st.stop_reason == "finish" and st.turn == 5
    assert st.accepted_submissions == 1 and st.submissions_attempted == 1 and st.finish_refused
    # The weights are in the pinned prefix, identical on every request (prompt-cache friendly).
    firsts = [r[1][1]["content"] for r in fake.requests]
    assert all(f == firsts[0] for f in firsts) and "W1[2] c0: 8 9 10 11" in firsts[0]
    # Reasoning is passed back; every tool call is answered; status lines are present.
    second = fake.requests[1][1]
    assert second[2]["reasoning"] == "rt1.secret"
    _assert_valid_sequence(second)
    assert "[lch status] turn 1/10" in second[-1]["content"]
    texts = json.dumps(fake.requests[3][1])
    assert "submission NOT sent" in texts and "shape [4, 3] != base shape [3, 4]" in texts
    assert "No submission has been accepted yet" in json.dumps(fake.requests[1][1])
    assert "No tool call in your reply" in json.dumps(fake.requests[4][1])
    # Transcript: valid JSON events, ends with result, passes the real WeightBench audit.
    path = tmp_path / "transcript.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n")
    assert _audit_flags(path) == set()
    assert (wd / "lch_steps").is_dir() and len(list((wd / "lch_steps").glob("*.py"))) == 3


def test_agent_truncation_condition_keeps_prefix_and_drops_turns(tmp_path, monkeypatch):
    big = "print('x' * 120000)"
    replies = [{"role": "assistant", "content": None, "tool_calls": [_tc("python", {"code": big}, f"p{i}")]}
               for i in range(6)]
    replies.append({"role": "assistant", "content": None, "tool_calls": [_tc("finish", {"summary": "x"}, "f")]})
    replies.append({"role": "assistant", "content": None, "tool_calls": [_tc("finish", {"summary": "x"}, "g")]})
    cfg = Config(condition="T", history_mode="truncate", history_budget_tokens=40_000)
    ag, fake, events, wd = _run_agent(tmp_path, monkeypatch, cfg, replies)
    assert ag.ctx.dropped_turns > 0
    assert any(e.get("subtype") == "lch_truncation" for e in events)
    for _, msgs in fake.requests:
        _assert_valid_sequence(msgs)
    assert ag.state.clipped_results >= 1          # 120 KB of output per call is capped at 64 KB
    assert any("[TRUNCATED: showed" in m.get("content") or "" for m in fake.requests[1][1] if m["role"] == "tool")


def test_agent_padding_condition(tmp_path, monkeypatch):
    replies = [{"role": "assistant", "content": None, "tool_calls": [_tc("finish", {"summary": "x"}, "f")]},
               {"role": "assistant", "content": None, "tool_calls": [_tc("finish", {"summary": "x"}, "g")]}]
    cfg = Config(condition="T", padding=True)
    ag, fake, events, wd = _run_agent(tmp_path, monkeypatch, cfg, replies)
    first = fake.requests[0][1][1]["content"]
    assert "Control block" in first and "W1[2] c0:" not in first and "pad_0[0]" in first
    setup = next(e for e in events if e.get("subtype") == "lch_setup")
    blk = setup["context_block"]
    assert blk["kind"] == "padding" and blk["weights_chars"] - 40 <= blk["chars"] <= blk["weights_chars"]


# ---- the system prompt's guard note matches WeightBench's real runtime guard ------------------------------------

GUARD_LOAD = ("import numpy as np\nz = np.load('mlp.npz')\n"
              "layers = [(z['W1'], z['b1']), (z['W2'], z['b2']), (z['W3'], z['b3'])]\n")
GUARD_CASES = {
    # the two forms the prompt recommends: never a forward chain
    "sign_split": ("lo, hi = np.zeros(4), np.ones(4)\nfor W, b in layers:\n"
                   "    Wp, Wn = np.maximum(W, 0), np.minimum(W, 0)\n"
                   "    hi, lo = Wp @ hi + Wn @ lo + b, Wp @ lo + Wn @ hi + b\n"
                   "    hi, lo = np.maximum(hi, 0), np.maximum(lo, 0)\n", False),
    "centre_radius": ("c, r = np.full(4, .5), np.full(4, .5)\nfor W, b in layers:\n"
                      "    m = W @ c + b; d = np.abs(W) @ r\n"
                      "    lo, hi = np.maximum(m - d, 0), np.maximum(m + d, 0)\n"
                      "    c, r = (lo + hi) / 2, (hi - lo) / 2\n", False),
    # the pattern the prompt warns about (seen in a real quarantined run): fixing inputs, then propagating
    # a case split that has fixed every input: W1[:, idx] is the whole W1, so this evaluates the network on an input
    "case_split": ("W1, b1 = layers[0]; W2, b2 = layers[1]\nidx = np.arange(4); fixed = np.array([1., 0., 1., 1.])\n"
                   "base = b1 + W1[:, idx] @ fixed[idx]\nh1 = np.maximum(0, base)\n"
                   "c = W2 @ h1 + b2\n", True),
}


@pytest.mark.skipif(not (ROOT / "external" / "WeightBench" / "weightbench").exists(), reason="WeightBench not cloned")
@pytest.mark.parametrize("case", sorted(GUARD_CASES))
def test_prompt_guard_note_matches_runtime_guard(tmp_path, case):
    wb_root = ROOT / "external" / "WeightBench"
    wb_py = wb_root / ".venv" / "bin" / "python"
    public = tmp_path / "public"
    public.mkdir()
    rng = np.random.default_rng(0)
    np.savez(public / "mlp.npz", W1=rng.normal(size=(8, 4)).astype(np.float32), b1=rng.normal(size=8).astype(np.float32),
             W2=rng.normal(size=(6, 8)).astype(np.float32), b2=rng.normal(size=6).astype(np.float32),
             W3=rng.normal(size=(1, 6)).astype(np.float32), b3=np.zeros(1, np.float32))
    install = ("import sys\nfrom pathlib import Path\nfrom weightbench.harness import sandbox\n"
               "print(sandbox.install_guard(Path(sys.argv[1]), Path(sys.argv[2])))\n")
    import subprocess
    root = Path(subprocess.run([str(wb_py), "-c", install, str(tmp_path / "guard"), str(public)], cwd=wb_root,
                               capture_output=True, text=True, check=True).stdout.strip())
    env = {k: v for k, v in os.environ.items() if not k.startswith("WB_")}
    env.update(PYTHONPATH=str(root / "lib"), WB_TRACE_DIR=str(root / "trace"),
               WB_SHAPES=str(root / "lib" / "shapes.json"), OPENBLAS_NUM_THREADS="1")
    code, should_chain = GUARD_CASES[case]
    r = subprocess.run([str(wb_py), "-c", GUARD_LOAD + code], cwd=public, env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr
    chains = sum(json.loads(p.read_text()).get("forward_chains", 0) for p in (root / "trace").glob("*.json"))
    assert (chains > 0) == should_chain, (case, chains)
    assert ("every input is fixed" in protocol.SYSTEM_PROMPT) and ("np.maximum(W, 0) @ hi_prev" in
                                                                        protocol.SYSTEM_PROMPT)
