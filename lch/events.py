"""Transcript emitter: every byte LCH writes to stdout/stderr is one JSON event per line.

WeightBench stores the agent's stdout *and* stderr as ``transcript.jsonl`` and audits it as Claude stream-json
(``--agent-transcript-format claude-stream-json``): any line that is not a JSON object quarantines the run, and
``assistant`` events are what the audit reads (their ``text`` and ``tool_use`` input blocks). So:

- assistant turns are emitted as ``{"type": "assistant", "message": {"content": [...]}}`` with ``text`` blocks for
  the model's visible text, ``tool_use`` blocks for its tool calls (audited exactly like Claude Code's), and
  ``thinking`` blocks for its reasoning (kept for analysis; not read by the audit, as with Claude Code);
- tool results are ``user`` events with ``tool_result`` blocks;
- harness bookkeeping is ``system`` events with an ``lch_*`` subtype;
- the run ends with a ``result`` event (``num_turns``, ``usage``) that WeightBench copies into ``result.json``.

``sys.stderr`` is replaced by a writer that wraps each line in a ``system``/``lch_stderr`` event, and uncaught
exceptions are emitted as ``lch_crash`` events, so a Python warning or traceback can never break the transcript.
"""
from __future__ import annotations

import io
import json
import sys
import threading
import time
import traceback


class Emitter:
    def __init__(self, stream=None) -> None:
        self._stream = stream if stream is not None else sys.__stdout__
        self._lock = threading.Lock()
        self.t0 = time.time()

    def emit(self, event: dict) -> None:
        if not isinstance(event.get("type"), str):
            raise ValueError("event needs a string 'type'")
        line = json.dumps(event, ensure_ascii=False, default=str)
        if "\n" in line:      # json.dumps escapes newlines in strings; a raw newline here would be a bug
            raise ValueError("event serialized to more than one line")
        with self._lock:
            self._stream.write(line + "\n")
            self._stream.flush()

    def system(self, subtype: str, **fields) -> None:
        self.emit({"type": "system", "subtype": subtype, "t": round(time.time() - self.t0, 3), **fields})

    def assistant(self, text: str | None, reasoning: str | None, tool_calls: list[dict]) -> None:
        content: list[dict] = []
        if reasoning:
            content.append({"type": "thinking", "thinking": reasoning})
        if text:
            content.append({"type": "text", "text": text})
        for tc in tool_calls:
            content.append({"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": tc["input"]})
        self.emit({"type": "assistant", "message": {"role": "assistant", "content": content}})

    def tool_result(self, tool_use_id: str, content: str, is_error: bool) -> None:
        self.emit({"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": tool_use_id, "content": content, "is_error": is_error}]}})

    def harness_message(self, text: str) -> None:
        self.emit({"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": text}]}})

    def result(self, **fields) -> None:
        self.emit({"type": "result", "subtype": fields.pop("subtype", "success"), **fields})


class _StderrToEvents(io.TextIOBase):
    """File-like stderr replacement: buffers partial lines, emits each complete line as an event."""

    def __init__(self, emitter: Emitter) -> None:
        self._emitter = emitter
        self._buf = ""
        self._lock = threading.Lock()

    def writable(self) -> bool:
        return True

    def write(self, s: str) -> int:
        with self._lock:
            self._buf += s
            while "\n" in self._buf:
                line, self._buf = self._buf.split("\n", 1)
                if line.strip():
                    self._emitter.system("lch_stderr", line=line[:4000])
        return len(s)

    def flush(self) -> None:
        with self._lock:
            if self._buf.strip():
                self._emitter.system("lch_stderr", line=self._buf[:4000])
            self._buf = ""


def install_stream_guards(emitter: Emitter) -> None:
    """Route stderr and uncaught exceptions (main and worker threads) through the emitter."""
    sys.stderr = _StderrToEvents(emitter)

    def excepthook(exc_type, exc, tb):
        emitter.system("lch_crash", error=f"{exc_type.__name__}: {exc}",
                       traceback="".join(traceback.format_exception(exc_type, exc, tb))[-8000:])

    def thread_hook(args):
        excepthook(args.exc_type, args.exc_value, args.exc_traceback)

    sys.excepthook = excepthook
    threading.excepthook = thread_hook


class Heartbeat:
    """Emits ``lch_heartbeat`` every ``interval_s`` while a long request is in flight, so the transcript keeps
    growing (WeightBench kills an agent whose transcript is silent for ``WB_AGENT_STALL_S``, default 30 min)."""

    def __init__(self, emitter: Emitter, interval_s: float = 60.0) -> None:
        self._emitter, self._interval = emitter, interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.label = ""

    def __enter__(self) -> "Heartbeat":
        self._stop.clear()
        t0 = time.monotonic()

        def run():
            while not self._stop.wait(self._interval):
                self._emitter.system("lch_heartbeat", waiting=self.label, waited_s=round(time.monotonic() - t0, 1))

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
