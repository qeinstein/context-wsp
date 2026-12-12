"""SubQ (Savant) Chat Completions client: standard library only.

Inside WeightBench the agent reaches the API through the harness's allowlist CONNECT proxy; ``urllib`` picks the
proxy up from ``HTTPS_PROXY`` (set by the sandbox) and honours ``NO_PROXY`` for the localhost Weight API.

Retries: 5xx / 529 / network errors are retried up to ``max_attempts`` with capped exponential backoff and full
jitter (SubQ sends no ``Retry-After``). Rate limits (429: requests, input tokens per minute, or concurrent input
tokens across the account's requests) are retried on a separate time budget, ``rate_limit_wait_s`` of sleeping per
request, with equal jitter so waits stay long enough for the account's other requests to finish. Network errors and
streams cut before ``[DONE]`` are likewise retried on a time budget (``transient_wait_s``). 400 ``context_length_exceeded`` is raised as :class:`ContextOverflow` so the caller can shrink
the history; any other 4xx is raised as :class:`APIError` without retry (retrying a malformed request only burns
budget). Every attempt is reported through ``on_event`` so the transcript records request ids, latency and usage.

Streaming (``stream=True``, LCH >= 1.0.3): SubQ drops non-streamed requests that generate for more than about five
minutes ("Remote end closed connection without response"), and retrying regenerates the same long turn, so such a
turn can never complete. Streamed requests carry data the whole time. :func:`assemble_stream` rebuilds the
non-streamed response object from the SSE chunks (content, reasoning, tool calls, finish reason, usage); a stream that
ends before ``data: [DONE]`` failed (SubQ sends no error event after the first chunk) and is retried like a network
error. With streaming, ``reasoning`` is always plain text (non-streamed replies return it plain or as an opaque
``rt1.0.`` string).
"""
from __future__ import annotations

import json
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator

DEFAULT_BASE_URL = "https://api.subq.ai/v1"
RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})


class APIError(RuntimeError):
    def __init__(self, status: int | None, code: str | None, message: str, request_id: str | None = None):
        super().__init__(f"HTTP {status} {code or ''}: {message}".strip())
        self.status, self.code, self.message, self.request_id = status, code, message, request_id


class ContextOverflow(APIError):
    """The request exceeded the model's context window (400 context_length_exceeded)."""


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0
    requests: int = 0

    def add(self, usage: dict | None) -> None:
        usage = usage or {}
        self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self.completion_tokens += int(usage.get("completion_tokens") or 0)
        self.reasoning_tokens += int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        self.cached_tokens += int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        self.requests += 1

    def as_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class Completion:
    message: dict
    finish_reason: str | None
    usage: dict
    request_id: str | None
    latency_s: float
    attempts: int
    raw_id: str | None = None


@dataclass
class SubQClient:
    api_key: str
    model: str
    base_url: str = DEFAULT_BASE_URL
    timeout_s: float = 1800.0
    max_attempts: int = 8                 # non-429 failures
    backoff_base_s: float = 4.0
    backoff_cap_s: float = 120.0
    rate_limit_wait_s: float = 1200.0     # total sleep on 429s per request before giving up
    transient_wait_s: float = 1800.0      # total sleep on network errors / cut streams per request
    max_stream_s: float = 3600.0          # wall-clock cap on one streamed response (survives system sleep)
    on_event: Callable[[dict], None] | None = None
    usage: Usage = field(default_factory=Usage)
    sleep: Callable[[float], None] = time.sleep
    opener: Callable[..., object] | None = None
    stream: bool = False

    def _emit(self, event: dict) -> None:
        if self.on_event is not None:
            self.on_event(event)

    def _post(self, body: bytes) -> tuple[int, dict, str]:
        """Non-streamed: (status, headers, body text). Streamed: on 200 the text is the JSON of the reassembled
        response; an incomplete stream raises :class:`IncompleteStream` (handled as a network error)."""
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=body, method="POST", headers={
            "Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
            "Accept": "text/event-stream" if self.stream else "application/json"})
        open_ = self.opener or urllib.request.urlopen
        try:
            with open_(req, timeout=self.timeout_s) as resp:
                if self.stream and resp.status == 200:
                    return resp.status, dict(resp.headers), json.dumps(assemble_stream(_lines(resp, time.time() + self.max_stream_s)))
                return resp.status, dict(resp.headers), resp.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers or {}), e.read().decode("utf-8", errors="replace")

    def complete(self, messages: list[dict], *, tools: list[dict] | None = None, max_tokens: int = 32000,
                 reasoning_effort: str = "high", metadata: dict | None = None, purpose: str = "turn") -> Completion:
        payload: dict = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                         "reasoning_effort": reasoning_effort}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if self.stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}
        if metadata:
            payload["metadata"] = {str(k)[:64]: str(v)[:512] for k, v in list(metadata.items())[:16]}
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        last_error: APIError | None = None
        attempt = failures = rate_limited = transient = 0
        rate_slept = transient_slept = 0.0
        while True:
            attempt += 1
            t0 = time.monotonic()
            try:
                status, headers, text = self._post(body)
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, IncompleteStream) as e:
                status, headers, text = None, {}, f"{type(e).__name__}: {e}"
            latency = time.monotonic() - t0
            request_id = _header(headers, "x-request-id")
            if status == 200:
                try:
                    data = json.loads(text)
                    choice = data["choices"][0]
                    message = choice["message"]
                except (ValueError, KeyError, IndexError, TypeError) as e:
                    last_error = APIError(status, "malformed_response", f"{type(e).__name__}: {text[:300]}",
                                          request_id)
                else:
                    usage = data.get("usage") or {}
                    self.usage.add(usage)
                    self._emit({"subtype": "lch_api", "purpose": purpose, "attempt": attempt, "status": status,
                                "request_id": request_id, "latency_s": round(latency, 3), "usage": usage,
                                "finish_reason": choice.get("finish_reason"), "request_bytes": len(body)})
                    return Completion(message, choice.get("finish_reason"), usage, request_id, latency, attempt,
                                      data.get("id"))
            else:
                code, msg = _error_fields(text)
                err_cls = ContextOverflow if (status == 400 and code == "context_length_exceeded") else APIError
                last_error = err_cls(status, code, msg, request_id)
            retryable = (last_error.status is None or last_error.status in RETRYABLE_STATUS
                         or last_error.code == "malformed_response")
            self._emit({"subtype": "lch_api_error", "purpose": purpose, "attempt": attempt,
                        "status": last_error.status, "code": last_error.code,
                        "error_message": last_error.message[:500],   # not "message": transcript readers expect a dict
                        "request_id": request_id, "latency_s": round(latency, 3), "retryable": retryable,
                        "request_bytes": len(body)})
            if not retryable:
                raise last_error
            if last_error.status == 429:
                rate_limited += 1
                d = min(self.backoff_cap_s, self.backoff_base_s * 2 ** (rate_limited - 1))
                delay = d / 2 + random.uniform(0, d / 2)
                if rate_slept + delay > self.rate_limit_wait_s:
                    raise last_error
                rate_slept += delay
            elif last_error.status is None and last_error.code != "malformed_response":
                # connection dropped or stream cut before [DONE] (SubQ: a stream that fails after the first chunk
                # just closes): transient and frequent, so retried on a time budget, not a count
                transient += 1
                d = min(self.backoff_cap_s, self.backoff_base_s * 2 ** (transient - 1))
                delay = d / 2 + random.uniform(0, d / 2)
                if transient_slept + delay > self.transient_wait_s:
                    raise last_error
                transient_slept += delay
            else:
                failures += 1
                if failures >= self.max_attempts:
                    raise last_error
                delay = random.uniform(0, min(self.backoff_cap_s, self.backoff_base_s * 2 ** (failures - 1)))
            self.sleep(delay)


class IncompleteStream(Exception):
    """The stream ended (or broke) before ``data: [DONE]``."""


def _lines(resp, deadline: float = float("inf")) -> Iterator[str]:
    """SSE lines; a stream still open past ``deadline`` (wall clock, so time asleep counts) is treated as cut."""
    try:
        for raw in resp:
            if time.time() > deadline:
                raise IncompleteStream("stream exceeded its wall-clock limit")
            yield raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, ValueError) as e:
        raise IncompleteStream(f"{type(e).__name__}: {e}") from e


def assemble_stream(lines: Iterable[str]) -> dict:
    """Rebuild a non-streamed chat-completion response from SSE lines. Raises :class:`IncompleteStream` without
    ``data: [DONE]`` or when a chunk carries an error."""
    rid, finish, usage = None, None, None
    content: list[str] = []
    reasoning: list[str] = []
    calls: dict[int, dict] = {}
    done = False
    for line in lines:
        line = line.strip()
        if not line.startswith("data:"):
            continue                                   # blank separators and ": keepalive" comments
        data = line[5:].strip()
        if data == "[DONE]":
            done = True
            break
        try:
            chunk = json.loads(data)
        except ValueError as e:
            raise IncompleteStream(f"bad chunk: {data[:200]}") from e
        if chunk.get("error"):
            raise IncompleteStream(f"error chunk: {json.dumps(chunk['error'])[:300]}")
        rid = chunk.get("id") or rid
        usage = chunk.get("usage") or usage
        for ch in chunk.get("choices") or []:
            if ch.get("index", 0) != 0:
                continue
            finish = ch.get("finish_reason") or finish
            delta = ch.get("delta") or {}
            if delta.get("content"):
                content.append(delta["content"])
            if delta.get("reasoning"):
                reasoning.append(delta["reasoning"])
            for tc in delta.get("tool_calls") or []:
                slot = calls.setdefault(int(tc.get("index", 0)), {"id": None, "type": "function",
                                                                   "function": {"name": "", "arguments": ""}})
                slot["id"] = tc.get("id") or slot["id"]
                fn = tc.get("function") or {}
                slot["function"]["name"] += fn.get("name") or ""
                slot["function"]["arguments"] += fn.get("arguments") or ""
    if not done:
        raise IncompleteStream("stream ended before data: [DONE]")
    message: dict = {"role": "assistant", "content": "".join(content) or None}
    if reasoning:
        message["reasoning"] = "".join(reasoning)
    if calls:
        message["tool_calls"] = [calls[i] for i in sorted(calls)]
    return {"id": rid, "choices": [{"index": 0, "message": message, "finish_reason": finish}], "usage": usage or {}}


def _header(headers: dict, name: str) -> str | None:
    for k, v in headers.items():
        if k.lower() == name:
            return v
    return None


def _error_fields(text: str) -> tuple[str | None, str]:
    try:
        data = json.loads(text)
    except ValueError:
        return None, text[:500]
    err = data.get("error") if isinstance(data, dict) else None
    if isinstance(err, dict):
        return err.get("code") or err.get("type"), str(err.get("message") or "")[:500]
    return None, text[:500]
