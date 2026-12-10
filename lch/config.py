"""Condition configs (``configs/<name>.json``): strict loading, defaults and validation.

A config file holds only the settings that differ from the defaults below; unknown keys are an error, so a typo
cannot silently fall back to a default. The loaded config is emitted in the transcript's ``lch_setup`` event.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields

CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs")


@dataclass(frozen=True)
class Config:
    condition: str
    model: str = "subq-savant-1.4"
    base_url: str = "https://api.subq.ai/v1"
    weights_in_context: str = "none"         # none | full
    padding: bool = False                    # C6: random numbers, as long as the serialized weights
    padding_seed: int = 0
    history_mode: str = "unbounded"          # unbounded | truncate | compact
    history_budget_tokens: int | None = None
    max_turns: int = 50
    max_output_tokens: int = 32000
    reasoning_effort: str = "high"
    window_tokens: int = 4_000_000
    weights_budget_tokens: int = 3_000_000   # leaves >= 1M of the window for the conversation
    chars_per_token_weights: float = 1.6     # E0.1: 1.62-1.64 chars/token at 4 s.f.; slightly conservative
    sig: int = 4
    group: int = 10
    result_cap_bytes: int = 65536
    pass_reasoning: bool = True
    ledger_max_words: int = 2500
    compaction_max_tokens: int = 16000
    min_request_time_s: float = 120.0        # stop issuing requests when less wall clock than this remains

    def __post_init__(self) -> None:
        if self.weights_in_context not in ("none", "full"):
            raise ValueError(f"weights_in_context must be none or full, not {self.weights_in_context!r}")
        if self.history_mode not in ("unbounded", "truncate", "compact"):
            raise ValueError(f"history_mode must be unbounded, truncate or compact, not {self.history_mode!r}")
        if self.history_mode != "unbounded" and not (isinstance(self.history_budget_tokens, int)
                                                    and self.history_budget_tokens >= 1000):
            raise ValueError("truncate / compact need an integer history_budget_tokens >= 1000")
        if self.padding and self.weights_in_context != "none":
            raise ValueError("padding is a control for the tools-only condition (weights_in_context none)")
        if self.reasoning_effort not in ("low", "high", "max"):
            raise ValueError("reasoning_effort must be low, high or max")
        for name in ("max_turns", "max_output_tokens", "window_tokens", "weights_budget_tokens", "sig", "group",
                     "result_cap_bytes", "ledger_max_words", "compaction_max_tokens"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.weights_budget_tokens + self.max_output_tokens >= self.window_tokens:
            raise ValueError("weights_budget_tokens + max_output_tokens must leave room in the window")
        if not 1.0 <= self.chars_per_token_weights <= 8.0:
            raise ValueError("chars_per_token_weights must be in [1, 8]")

    def as_dict(self) -> dict:
        return asdict(self)


def load_config(name: str, config_dir: str = CONFIG_DIR) -> Config:
    """``lch-C5``, ``C5`` or a path to a JSON file."""
    if name.endswith(".json") and os.path.exists(name):
        path = name
    else:
        short = name[4:] if name.startswith("lch-") else name
        path = os.path.join(config_dir, f"{short}.json")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: config must be a JSON object")
    known = {f.name for f in fields(Config)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"{path}: unknown config keys {unknown}")
    if "condition" not in data:
        raise ValueError(f"{path}: missing 'condition'")
    return Config(**data)
