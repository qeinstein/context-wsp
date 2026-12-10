"""Context policy: what the model sees on each turn.

The conversation is ``pinned + [note] + turns``:

- **pinned**: the system prompt and the first user message (WeightBench rules, TASK.md, the workspace inventory
  and, depending on the condition, the weights as text or an equal-length padding block). Never removed, so it is
  a stable prefix for the provider's prompt cache.
- **turns**: one per model reply: the assistant message (with its tool calls and its reasoning, passed back so the
  model keeps its own earlier thinking) followed by the tool results / harness messages that answer it. A turn is
  only ever kept or dropped as a whole, so every ``tool_call_id`` stays answered.
- **note**: a user message saying that earlier turns were removed (truncation) or holding the compaction ledger.

History policies (``budget`` counts tokens of the turns + note, not the pinned prefix):

- ``unbounded``: keep everything; only the model's hard window forces drops, and each forced drop is logged as a
  ``context_exhausted`` event.
- ``truncate``: FIFO. Before each request drop the oldest turns until the rest fits ``budget`` (OpenWSP-style).
- ``compact``: when the turns exceed ``budget``, the oldest turns (leaving the newest ones within ``budget / 2``)
  are summarized, together with any previous ledger, into a new ledger by a separate model call.

Token counts: SubQ publishes no tokenizer, so each request's exact ``prompt_tokens`` (from the API's usage) is
used to calibrate a characters-per-token ratio for the history; the pinned prefix's size is measured exactly by
the first request. Estimates are only used to decide drops; every request's real size is logged.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

DEFAULT_CHARS_PER_TOKEN = 3.2          # prior until the first calibration; prose + code is roughly 3-4 chars/token
MIN_CALIBRATION_CHARS = 4000           # below this the history is too small to calibrate the ratio
CONTEXT_SAFETY = 0.97                  # use at most this share of (window - max_tokens) for the request


def message_chars(msg: dict) -> int:
    """Characters the provider will tokenize for one message (content, reasoning, tool calls), plus overhead."""
    n = 16
    content = msg.get("content")
    if isinstance(content, str):
        n += len(content)
    elif isinstance(content, list):
        n += sum(len(json.dumps(part, ensure_ascii=False)) for part in content)
    if msg.get("reasoning"):
        n += len(str(msg["reasoning"]))
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        n += len(fn.get("name") or "") + len(fn.get("arguments") or "") + 24
    return n


@dataclass
class Turn:
    index: int                 # 1-based model-reply number
    messages: list[dict]
    chars: int = 0

    def recount(self) -> None:
        self.chars = sum(message_chars(m) for m in self.messages)


@dataclass
class HistoryPolicy:
    mode: str                  # unbounded | truncate | compact
    budget_tokens: int | None = None

    def __post_init__(self) -> None:
        if self.mode not in ("unbounded", "truncate", "compact"):
            raise ValueError(f"unknown history mode {self.mode!r}")
        if self.mode != "unbounded" and (not isinstance(self.budget_tokens, int) or self.budget_tokens < 1000):
            raise ValueError(f"history mode {self.mode} needs budget_tokens >= 1000")


@dataclass
class Context:
    pinned: list[dict]
    policy: HistoryPolicy
    window_tokens: int
    max_output_tokens: int
    turns: list[Turn] = field(default_factory=list)
    pinned_tokens: int | None = None          # exact, from the first request's usage
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN
    dropped_turns: int = 0
    ledger: str | None = None                 # compaction ledger (compact mode)
    ledger_covers: int = 0                    # number of turns summarized into the ledger
    events: list[dict] = field(default_factory=list)   # drops / compactions not yet emitted
    _pinned_chars: int = 0

    def __post_init__(self) -> None:
        self._pinned_chars = sum(message_chars(m) for m in self.pinned)

    # ---- building -----------------------------------------------------------------------------------------------
    def add_turn(self, index: int, messages: list[dict]) -> Turn:
        turn = Turn(index, list(messages))
        turn.recount()
        self.turns.append(turn)
        return turn

    def extend_last_turn(self, messages: list[dict]) -> None:
        if not self.turns:
            raise RuntimeError("no turn to extend")
        self.turns[-1].messages.extend(messages)
        self.turns[-1].recount()

    def note_message(self) -> dict | None:
        parts = []
        if self.dropped_turns:
            parts.append(f"[harness] {self.dropped_turns} earlier turn(s) of this session were removed to stay "
                         "within the context budget. The task statement above is unchanged; files you wrote are "
                         "still on disk.")
        if self.ledger:
            parts.append(f"[harness] {self.ledger_covers} earlier turn(s) of this session were compacted to stay "
                         f"within the context budget. Ledger of what happened in them:\n\n{self.ledger}")
        return {"role": "user", "content": "\n\n".join(parts)} if parts else None

    def messages(self) -> list[dict]:
        out = list(self.pinned)
        note = self.note_message()
        if note is not None:
            out.append(note)
        for turn in self.turns:
            out.extend(turn.messages)
        return out

    # ---- accounting ---------------------------------------------------------------------------------------------
    def history_chars(self) -> int:
        note = self.note_message()
        return sum(t.chars for t in self.turns) + (message_chars(note) if note else 0)

    def estimate_pinned_tokens(self) -> int:
        if self.pinned_tokens is not None:
            return self.pinned_tokens
        return int(self._pinned_chars / self.chars_per_token) + 1

    def estimate_history_tokens(self) -> int:
        return int(self.history_chars() / self.chars_per_token) + 1

    def estimate_request_tokens(self) -> int:
        return self.estimate_pinned_tokens() + self.estimate_history_tokens()

    def calibrate(self, prompt_tokens: int, sent_history_chars: int) -> None:
        """Update the pinned size (first request) and the history chars/token ratio from a request's usage."""
        if self.pinned_tokens is None and sent_history_chars == 0:
            self.pinned_tokens = prompt_tokens
            return
        if self.pinned_tokens is None:
            # Pinned size unknown and history present (cannot happen in the normal loop): keep the prior.
            return
        hist_tokens = prompt_tokens - self.pinned_tokens
        if sent_history_chars >= MIN_CALIBRATION_CHARS and hist_tokens > 0:
            observed = sent_history_chars / hist_tokens
            # Exponential smoothing; clamp to a sane range so one odd request cannot derail the estimate.
            self.chars_per_token = min(8.0, max(1.5, 0.5 * self.chars_per_token + 0.5 * observed))

    def hard_limit_tokens(self) -> int:
        return int((self.window_tokens - self.max_output_tokens) * CONTEXT_SAFETY)

    # ---- policy -------------------------------------------------------------------------------------------------
    def needs_compaction(self) -> bool:
        return (self.policy.mode == "compact" and len(self.turns) > 1
                and self.estimate_history_tokens() > self.policy.budget_tokens)

    def compaction_split(self) -> int:
        """Number of oldest turns to compact: keep the newest turns that fit in half the budget (at least one)."""
        keep_budget_chars = (self.policy.budget_tokens // 2) * self.chars_per_token
        kept_chars, keep = 0, 0
        for turn in reversed(self.turns):
            if keep >= 1 and kept_chars + turn.chars > keep_budget_chars:
                break
            kept_chars += turn.chars
            keep += 1
        return max(1, len(self.turns) - keep) if len(self.turns) > 1 else 0

    def apply_compaction(self, n_turns: int, ledger: str) -> None:
        if not 1 <= n_turns < len(self.turns) + 1:
            raise ValueError("invalid compaction size")
        covered = self.turns[:n_turns]
        self.turns = self.turns[n_turns:]
        self.ledger = ledger
        self.ledger_covers += len(covered)
        self.events.append({"subtype": "lch_compaction", "turns_compacted": [t.index for t in covered],
                            "ledger_chars": len(ledger), "ledger_covers": self.ledger_covers})

    def enforce(self) -> None:
        """Drop turns before a request as the policy and the hard window require. The newest turn is never
        dropped here (it holds the results the model must answer); see :meth:`drop_oldest` for overflow."""
        if self.policy.mode == "truncate":
            dropped = []
            while len(self.turns) > 1 and self.estimate_history_tokens() > self.policy.budget_tokens:
                dropped.append(self._drop_one())
            if dropped:
                self.events.append({"subtype": "lch_truncation", "turns_dropped": dropped,
                                    "dropped_total": self.dropped_turns,
                                    "history_tokens_est": self.estimate_history_tokens()})
        forced = []
        while len(self.turns) > 1 and self.estimate_request_tokens() > self.hard_limit_tokens():
            forced.append(self._drop_one())
        if forced:
            self.events.append({"subtype": "lch_context_exhausted", "turns_dropped": forced,
                                "dropped_total": self.dropped_turns,
                                "request_tokens_est": self.estimate_request_tokens(),
                                "hard_limit": self.hard_limit_tokens()})

    def drop_oldest(self, reason: str) -> bool:
        """Drop one turn after the provider rejected a request as too long. False if nothing can be dropped."""
        if len(self.turns) <= 1:
            return False
        idx = self._drop_one()
        self.events.append({"subtype": "lch_context_exhausted", "turns_dropped": [idx], "reason": reason,
                            "dropped_total": self.dropped_turns})
        return True

    def _drop_one(self) -> int:
        turn = self.turns.pop(0)
        self.dropped_turns += 1
        return turn.index

    def pop_events(self) -> list[dict]:
        out, self.events = self.events, []
        return out
