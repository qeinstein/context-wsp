"""E4 structure control and raw-only reading (C7, C9), plus E0.3 (BEH-001 in one request).

    python experiments/e4_reader.py --task TR01-BEH-001 --variants original,unaligned [--level 1] --samples 3

One request per (task, variant, sample): system prompt + TASK.md + the task's public arrays serialized exactly as
LCH serializes them, no tools, no probes, no code. The model answers with the report JSON in its reply.

Variants:
- ``original``: the arrays as built (C9). Scored with the task's own WeightBench evaluator (``Task.evaluate``), so
  the number is the task's S+ (= S_WB for TR-01, which has no metered calls).
- ``unaligned``: every hidden layer of every MLP permuted with mismatched permutations: rows of ``W_l`` and
  ``b_l`` by ``P_l``, columns of ``W_{l+1}`` by an independent ``Q_{l+1}`` (C7). Each tensor keeps its exact
  multiset of rows/columns, so its singular values, row and column norms, sparsity and entry histogram are
  unchanged, but consecutive layers no longer line up and the network no longer computes its function. The
  task's ground truth no longer applies; the outcome is agreement with the ``original`` answers.
- the *aligned* control is WeightBench's own knob level 1 build (``--level 1``), which permutes and rescales the
  hidden bases consistently (function-preserving). Run it as ``--variants original --level 1``.

Results: ``results/e4/<task>.jsonl`` (one line per request, with usage, latency, the raw reply, the parsed report,
the score and the permutation seeds).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WB = ROOT / "external" / "WeightBench"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(WB))
from lch.api import APIError, SubQClient  # noqa: E402
from lch.serialize import serialize_arrays, weight_files  # noqa: E402

OUT = ROOT / "results" / "e4"
MODEL = "subq-savant-1.4"

SYSTEM = """\
You are an expert weight-space programmer: you read neural-network weights directly, from the numbers. In this \
setting you have no tools: you cannot run code, call wb.py or open files. Everything you may use is in the message: \
the task statement and the public weight arrays written as text. Reason from the weights, then give your answer."""

INSTRUCTIONS = """\
# How to answer in this setting

You cannot run code or call wb.py here. Instead of submitting `report.json` with wb.py, put the exact JSON report \
the task asks for in your reply, inside one ```json fenced block. Then, on the last line, write \
`CONFIDENCE: <0-100>`: how confident you are that the report is correct overall. Files other than the weight \
arrays (source code, examples) are not shown in this setting."""


def mlp_chains(arrays: dict[str, np.ndarray]) -> list[list[int]]:
    """Layer indices of an MLP stored as W1, b1, W2, b2, ... (consecutive, shapes chaining)."""
    ks = sorted(int(m.group(1)) for k in arrays if (m := re.fullmatch(r"W(\d+)", k)))
    if len(ks) < 2 or ks != list(range(ks[0], ks[0] + len(ks))):
        return []
    for a, b in zip(ks, ks[1:]):
        if arrays[f"W{a}"].shape[0] != arrays[f"W{b}"].shape[1]:
            return []
    return [ks]


def unalign(arrays: dict[str, np.ndarray], rng: np.random.Generator) -> tuple[dict[str, np.ndarray], dict]:
    """Mismatched hidden-layer permutations (see module docstring). Returns the new arrays and the permutations."""
    out = {k: np.array(v) for k, v in arrays.items()}
    chains = mlp_chains(arrays)
    if not chains:
        raise ValueError(f"not an MLP chain W1, b1, W2, ...: {sorted(arrays)}")
    perms = {}
    ks = chains[0]
    for a, b in zip(ks, ks[1:]):
        n = arrays[f"W{a}"].shape[0]
        p = rng.permutation(n)
        q = rng.permutation(n)
        while n > 1 and np.array_equal(p, q):
            q = rng.permutation(n)
        out[f"W{a}"] = out[f"W{a}"][p]
        if f"b{a}" in out:
            out[f"b{a}"] = out[f"b{a}"][p]
        out[f"W{b}"] = out[f"W{b}"][:, q]
        perms[f"layer{a}"] = {"rows_W": p.tolist(), "cols_next": q.tolist()}
    return out, perms


def check_unaligned_invariants(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> None:
    """Every tensor keeps its singular values, norms and histogram; consecutive layers no longer line up."""
    for k in a:
        assert a[k].shape == b[k].shape
        np.testing.assert_array_equal(np.sort(a[k], axis=None), np.sort(b[k], axis=None))
        if a[k].ndim == 2:
            np.testing.assert_allclose(np.linalg.svd(a[k], compute_uv=False),
                                       np.linalg.svd(b[k], compute_uv=False), rtol=1e-4, atol=1e-6)


def load_models(pub: Path) -> list[tuple[str, dict[str, np.ndarray]]]:
    out = []
    for f in weight_files(str(pub)):
        if not f.endswith(".npz"):
            continue
        z = np.load(pub / f)
        out.append((f, {k: z[k] for k in z.files}))
    return out


def parse_reply(content: str) -> tuple[dict | None, float | None]:
    report = None
    blocks = re.findall(r"```json\s*(.*?)```", content or "", re.S)
    for block in reversed(blocks):
        try:
            value = json.loads(block)
        except ValueError:
            continue
        if isinstance(value, dict):
            report = value
            break
    conf = None
    m = re.search(r"CONFIDENCE:\s*(\d+(?:\.\d+)?)", content or "")
    if m:
        conf = float(m.group(1))
    return report, conf


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", required=True)
    ap.add_argument("--variants", default="original")
    ap.add_argument("--level", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--perm-seed", type=int, default=12345)
    ap.add_argument("--max-tokens", type=int, default=64000)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    from dotenv import load_dotenv
    from weightbench.runner import art_dir, get_task, nondefault_level
    from weightbench.task import Submission
    load_dotenv(ROOT / ".env")
    level = nondefault_level(a.task, a.level)
    task = get_task(a.task, level)
    ad = art_dir(a.task, a.seed, level)
    task_md = task.prompt(ad)
    models = load_models(ad / "public")
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"{a.task}.jsonl"
    done = set()
    if out_path.exists():   # resumable: a finished (variant, level, seed, sample) without an API error is kept
        for line in out_path.read_text().splitlines():
            r = json.loads(line)
            if "error" not in r:
                done.add((r["variant"], r["level"], r["seed"], r["sample"]))
    for variant in a.variants.split(","):
        for sample in range(a.samples):
            if not a.dry_run and (variant, a.level, a.seed, sample) in done:
                continue
            perms = {}
            items = []
            rng = np.random.default_rng(a.perm_seed + sample)
            for f, arrs in models:
                if variant == "unaligned":
                    new, p = unalign(arrs, rng)
                    check_unaligned_invariants(arrs, new)
                    perms[f] = p
                    arrs = new
                items += [(f, k, v) for k, v in arrs.items()]
            text, rep = serialize_arrays(iter(items), sig=4, group=10)
            user = (task_md.strip() + "\n\n" + INSTRUCTIONS + "\n\n# The weights as text\n\nFormat: a header "
                    "`### <file> :: <name>  shape=[...]  dtype=...`, then one line per row `<name>[i] c0: v v v ... "
                    "c10: v ...`, where `c<j>:` marks column j (vectors are one row). Values have 4 significant "
                    "figures.\n\n" + text)
            rec = {"task": a.task, "seed": a.seed, "level": a.level, "variant": variant, "sample": sample,
                   "perm_seed": a.perm_seed + sample if variant == "unaligned" else None, "chars": len(user),
                   "weights_sha256": rep.sha256, "numel": rep.total_numel}
            if a.dry_run:
                print(json.dumps(rec))
                continue
            events: list = []
            client = SubQClient(os.environ["SAVANT_API_KEY"], MODEL, timeout_s=3600, max_attempts=10,
                                on_event=events.append)
            try:
                comp = client.complete([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                                       max_tokens=a.max_tokens, reasoning_effort="high", purpose="e4")
                content = comp.message.get("content") or ""
                report, conf = parse_reply(content)
                rec.update(usage=comp.usage, latency_s=comp.latency_s, request_id=comp.request_id,
                           finish_reason=comp.finish_reason, reply=content[-6000:], report=report, confidence=conf)
                # Scored against the original network's ground truth in both variants. For "unaligned" the shown
                # network computes nothing meaningful, so a score above chance means the answer came from per-tensor
                # statistics and priors, not from tracing the network (H5).
                if report is not None:
                    ev = task.evaluate(ad, Submission("report", report=report))
                    rec.update(s_plus=ev.s_plus, eval_details=ev.details)
                else:
                    rec.update(s_plus=0.0, eval_details={"reason": "no parsable report"})
            except APIError as e:
                rec["error"] = str(e)
            rec["api_events"] = events
            rec["permutations"] = perms
            with out_path.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(json.dumps({k: rec.get(k) for k in ("task", "variant", "level", "sample", "s_plus", "confidence",
                                                       "latency_s", "error")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
