"""E0: calibration of raw weights as context for SubQ Savant 1.4.

    python experiments/e0_calibration.py tokens   # E0.1 tokens per weight at 2/3/4/6 significant figures
    python experiments/e0_calibration.py recall   # E0.2 lookup / aggregation accuracy vs context length and depth

Results go to ``results/e0/``. Every request's usage, latency and request id is stored, so E0.4 (latency and prompt
caching vs length) is read from the same files.

E0.2 design (fixed before running): K synthetic tensors W0..W{K-1}, each 96 x 96 with N(0, 0.1) float32 entries
(the width of TR05-DEAD-002), serialized exactly as LCH serializes weights (``lch.serialize``, 4 significant
figures). Lengths: about 50K, 250K, 1M and 3M tokens. Per length: 50 lookups ("the value of W7[41,63]", scored
against the displayed string, exact match) and 20 aggregations over one row (10 x "column index of the largest
value", 10 x "number of negative entries"), asked 10 per request (7 requests), the matrices first and the questions
last so the matrix prefix is cached across requests. Query positions are uniform over the text, and each query's
relative depth (character offset of its row / text length) is recorded. No tools; reasoning effort high.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lch.api import APIError, SubQClient  # noqa: E402
from lch.serialize import fmt_value, serialize_arrays  # noqa: E402

OUT = ROOT / "results" / "e0"
MODEL = "subq-savant-1.4"
SIG = 4
WIDTH = 96
TPM_LIMIT = 4_500_000          # stay under SubQ's 5M input tokens/minute
CHARS_PER_TOKEN_EST = 1.54     # measured on DEAD-001 in the first sandbox run; refined by E0.1


class RateLimiter:
    """Client-side input-token budget per rolling minute (SubQ checks limits per request, before running it)."""

    def __init__(self, tpm: int) -> None:
        self.tpm, self.sent, self.lock = tpm, [], threading.Lock()

    def acquire(self, tokens: int) -> None:
        while True:
            with self.lock:
                now = time.time()
                self.sent = [(t, n) for t, n in self.sent if now - t < 60]
                if sum(n for _, n in self.sent) + tokens <= self.tpm or not self.sent:
                    self.sent.append((now, tokens))
                    return
                wait = 60 - (now - self.sent[0][0]) + 0.5
            time.sleep(max(1.0, wait))


def client(events: list) -> SubQClient:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    return SubQClient(os.environ["SAVANT_API_KEY"], MODEL, timeout_s=3600, max_attempts=10,
                      on_event=events.append)


# ---- E0.1 -------------------------------------------------------------------------------------------------------
def e01_tokens() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    events: list = []
    c = client(events)
    base = c.complete([{"role": "user", "content": "Reply with OK.\n\n"}], max_tokens=64, reasoning_effort="low",
                      purpose="e01_base").usage["prompt_tokens"]
    sources = {}
    wb_art = ROOT / "external" / "WeightBench" / "artifacts"
    z = np.load(wb_art / "TR05-DEAD-002" / "seed0" / "public" / "mlp.npz")
    sources["TR05-DEAD-002 mlp.npz"] = [("mlp.npz", k, z[k]) for k in z.files]
    rng = np.random.default_rng(0)
    sources["synthetic N(0,0.1) 96x96 x2"] = [("synthetic.npz", f"W{i}",
                                               rng.normal(0, 0.1, (WIDTH, WIDTH)).astype(np.float32))
                                              for i in range(2)]
    rows = []
    for label, items in sources.items():
        numel = sum(int(a.size) for _, _, a in items)
        for sig in (2, 3, 4, 6):
            text, rep = serialize_arrays(iter(items), sig=sig, group=10)
            comp = c.complete([{"role": "user", "content": "Reply with OK.\n\n" + text}], max_tokens=64,
                              reasoning_effort="low", purpose="e01")
            tokens = comp.usage["prompt_tokens"] - base
            rows.append({"source": label, "sig": sig, "numel": numel, "chars": rep.chars, "tokens": tokens,
                         "tokens_per_weight": tokens / numel, "chars_per_token": rep.chars / tokens})
            print(json.dumps(rows[-1]), flush=True)
    (OUT / "e01_tokens.json").write_text(json.dumps({"base_prompt_tokens": base, "rows": rows,
                                                    "api_events": events}, indent=1))


# ---- E0.2 -------------------------------------------------------------------------------------------------------
RECALL_PROMPT = """\
Below are {k} matrices written as text. Each matrix starts with a header line `### synthetic.npz :: <name>  \
shape=[rows, cols]  dtype=float32`; then each row is one line `<name>[i] c0: v v v ... c10: v ...`, where `c<j>:` \
marks column j. Values are written with 4 significant figures.

{text}

Answer the questions below by reading the values in the text above. Answer every question; do not skip any.
Reply with only a JSON object mapping each question id to its answer: for a value, the number exactly as it is \
written in the text (a string); for an index or a count, an integer.

{questions}"""


def build_recall_set(target_tokens: int, seed: int, chars_per_token: float) -> dict:
    rng = np.random.default_rng(seed)
    probe, _ = serialize_arrays(iter([("synthetic.npz", "W0", rng.normal(0, 0.1, (WIDTH, WIDTH)).astype(
        np.float32))]), sig=SIG)
    per_tensor = len(probe) / chars_per_token
    k = max(1, round(target_tokens / per_tensor))
    rng = np.random.default_rng(seed)
    arrays = [rng.normal(0, 0.1, (WIDTH, WIDTH)).astype(np.float32) for _ in range(k)]
    items = [("synthetic.npz", f"W{i}", a) for i, a in enumerate(arrays)]
    text, rep = serialize_arrays(iter(items), sig=SIG, group=10)
    # Displayed strings, exactly as in the text (object dtype: np.vectorize with a str output would size the
    # strings from the first value and truncate longer ones).
    shown = [np.array([[fmt_value(float(v), SIG) for v in row] for row in a.tolist()], dtype=object)
             for a in arrays]
    for t, a in enumerate(arrays):     # every displayed row must appear verbatim in the text
        for i in (0, WIDTH - 1):
            assert f"W{t}[{i}] c0: " + " ".join(shown[t][i, :10]) in text, (t, i)
    row_offset = {}
    for m in re.finditer(r"^(W\d+)\[(\d+)\] ", text, re.M):
        row_offset[(int(m.group(1)[1:]), int(m.group(2)))] = m.start()
    qrng = random.Random(seed + 1)
    questions = []
    for q in range(50):
        t, i, j = qrng.randrange(k), qrng.randrange(WIDTH), qrng.randrange(WIDTH)
        questions.append({"id": f"q{q + 1}", "kind": "lookup", "text": f"What is the value of W{t}[{i},{j}]?",
                          "answer": shown[t][i, j], "depth": row_offset[(t, i)] / len(text)})
    for q in range(20):
        t, i = qrng.randrange(k), qrng.randrange(WIDTH)
        vals = np.array([float(s) for s in shown[t][i]])
        if q < 10:
            questions.append({"id": f"a{q + 1}", "kind": "argmax", "answer": int(np.argmax(vals)),
                              "text": f"In row W{t}[{i}], what is the column index of the largest value?",
                              "depth": row_offset[(t, i)] / len(text)})
        else:
            questions.append({"id": f"a{q + 1}", "kind": "count_negative", "answer": int((vals < 0).sum()),
                              "text": f"How many entries of row W{t}[{i}] are negative?",
                              "depth": row_offset[(t, i)] / len(text)})
    return {"k": k, "text": text, "chars": rep.chars, "numel": k * WIDTH * WIDTH, "questions": questions}


def score(q: dict, given) -> bool:
    if given is None:
        return False
    if q["kind"] == "lookup":
        g = str(given).strip()
        if g == q["answer"]:
            return True
        try:
            return float(g) == float(q["answer"])
        except ValueError:
            return False
    try:
        return int(str(given).strip()) == q["answer"]
    except ValueError:
        return False


def parse_answers(content: str) -> dict:
    m = re.search(r"\{.*\}", content or "", re.S)
    if not m:
        return {}
    try:
        out = json.loads(m.group(0))
        return out if isinstance(out, dict) else {}
    except ValueError:
        return {}


def e02_recall(lengths: list[int], seed: int, jobs: int, chars_per_token: float) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    limiter = RateLimiter(TPM_LIMIT)
    out_path = OUT / "e02_recall.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.open():
            r = json.loads(line)
            done.add((r["target_tokens"], r["batch"]))
    lock = threading.Lock()

    def run_batch(target, data, b, batch):
        if (target, b) in done:
            return
        events: list = []
        c = client(events)
        qtext = "\n".join(f"{q['id']}: {q['text']}" for q in batch)
        prompt = RECALL_PROMPT.format(k=data["k"], text=data["text"], questions=qtext)
        limiter.acquire(int(len(prompt) / chars_per_token))
        rec = {"target_tokens": target, "batch": b, "k": data["k"], "numel": data["numel"], "chars": data["chars"]}
        try:
            comp = c.complete([{"role": "user", "content": prompt}], max_tokens=16000, reasoning_effort="high",
                              purpose="e02")
            answers = parse_answers(comp.message.get("content") or "")
            rec.update(prompt_tokens=comp.usage.get("prompt_tokens"), usage=comp.usage, latency_s=comp.latency_s,
                       request_id=comp.request_id, finish_reason=comp.finish_reason,
                       raw=(comp.message.get("content") or "")[:4000])
        except APIError as e:
            answers = {}
            rec.update(error=str(e))
        rec["results"] = [{**{k: v for k, v in q.items() if k != "text"}, "question": q["text"],
                           "given": answers.get(q["id"]), "correct": score(q, answers.get(q["id"]))}
                          for q in batch]
        rec["api_events"] = events
        with lock:
            with out_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        acc = sum(r["correct"] for r in rec["results"]) / len(batch)
        print(f"target={target} batch={b} acc={acc:.2f} tokens={rec.get('prompt_tokens')} "
              f"latency={rec.get('latency_s', 0):.0f}s {rec.get('error', '')}", flush=True)

    # One length at a time, freed before the next (low-memory machine); batches of a length may run concurrently.
    for target in lengths:
        if all((target, b) in done for b in range(7)):
            continue
        data = build_recall_set(target, seed, chars_per_token)
        qs = data["questions"]
        batches = [qs[i:i + 10] for i in range(0, 50, 10)] + [qs[50:60], qs[60:70]]
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(lambda t: run_batch(target, data, *t), enumerate(batches)))
        del data, qs, batches


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["tokens", "recall"])
    ap.add_argument("--lengths", default="50000,250000,1000000,3000000")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--chars-per-token", type=float, default=CHARS_PER_TOKEN_EST)
    a = ap.parse_args()
    if a.what == "tokens":
        e01_tokens()
    else:
        e02_recall([int(x) for x in a.lengths.split(",")], a.seed, a.jobs, a.chars_per_token)
    return 0


if __name__ == "__main__":
    sys.exit(main())
