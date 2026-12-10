"""SubQ Chat Completions client: standard library only, safe to run as the sandboxed agent root.

Inside WeightBench the agent reaches the API through the harness's allowlist CONNECT proxy; ``urllib`` picks the
proxy up from ``HTTPS_PROXY`` (set by the sandbox) and honours ``NO_PROXY`` for the localhost Weight API.

Retries: 429 / 5xx / 529 / network errors are retried with capped exponential backoff and full jitter (SubQ sends
no ``Retry-After``). 400 ``context_length_exceeded`` is raised as :class:`ContextOverflow` so the caller can shrink
the history; any other 4xx is raised as :class:`APIError` without retry (retrying a malformed request only burns
budget). Every attempt is reported through ``on_event`` so the transcript records request ids, latency and usage.
"""
from __future__ import annotations

import json
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable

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
    max_attempts: int = 8
    backoff_base_s: float = 4.0
    backoff_cap_s: float = 120.0
    on_event: Callable[[dict], None] | None = None
    usage: Usage = field(default_factory=Usage)
    sleep: Callable[[float], None] = time.sleep
    opener: Callable[..., object] | None = None

    def _emit(self, event: dict) -> None:
        if self.on_event is not None:
            self.on_event(event)

    def _post(self, body: bytes) -> tuple[int, dict, str]:
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=body, method="POST", headers={
            "Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
            "Accept": "application/json"})
        open_ = self.opener or urllib.request.urlopen
        try:
            with open_(req, timeout=self.timeout_s) as resp:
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
        if metadata:
            payload["metadata"] = {str(k)[:64]: str(v)[:512] for k, v in list(metadata.items())[:16]}
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        last_error: APIError | None = None
        for attempt in range(1, self.max_attempts + 1):
            t0 = time.monotonic()
            try:
                status, headers, text = self._post(body)
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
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
                        "status": last_error.status, "code": last_error.code, "message": last_error.message[:500],
                        "request_id": request_id, "latency_s": round(latency, 3), "retryable": retryable,
                        "request_bytes": len(body)})
            if not retryable or attempt == self.max_attempts:
                raise last_error
            delay = random.uniform(0, min(self.backoff_cap_s, self.backoff_base_s * 2 ** (attempt - 1)))
            self.sleep(delay)
        raise last_error  # pragma: no cover  (loop always returns or raises)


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
