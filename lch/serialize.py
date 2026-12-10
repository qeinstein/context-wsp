"""Serialize a task's public numeric arrays to text for the model's context.

Runs as a *guarded child process* inside the WeightBench sandbox (``python serialize.py OUT [options]``), so arrays
are loaded only through the runtime guard's metered loaders (``np.load``, ``safetensors``, ``torch.load``) and the
export is visible to the audit (``tolist`` is recorded as ``weight_export_bytes``, informational). It never opens a
weight file's bytes directly, which the guard would record as ``raw_weight_read``.

The same functions are imported offline by the experiment scripts (E0, E4), so the text a model sees in a
sandboxed run and in an offline experiment is byte-identical for the same arrays and options.

Format (one block per tensor, tensors in file order, files in sorted order)::

    ### mlp.npz :: W1  shape=[128, 16]  dtype=float32
    W1[0] c0: 0.1234 -0.5 ... c10: ...
    ...

Every row is labelled with its index and every ``group`` columns carry a ``c<j>:`` marker, so an entry can be
located without counting from the start of a long row. Values use ``%.<sig>g``. Tensors with more than two
dimensions are shown as rows over the last axis with the leading indices in the label (``W[2,3]``); vectors are
one row; scalars are ``name = value``. Whole tensors are included in order until the character budget would be
exceeded; the rest are listed as omitted, with their shapes, so the model knows what it has not been shown.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from dataclasses import asdict, dataclass, field
from typing import Iterable, Iterator

WEIGHT_SUFFIXES = (".npz", ".npy", ".safetensors", ".pt", ".pth")
FORMAT_VERSION = "lch-serialize/1"


@dataclass
class TensorInfo:
    file: str
    name: str
    shape: list[int]
    dtype: str
    numel: int
    included: bool = False
    chars: int = 0


@dataclass
class SerializeReport:
    format_version: str
    sig: int
    group: int
    max_chars: int | None
    files: list[str] = field(default_factory=list)
    tensors: list[TensorInfo] = field(default_factory=list)
    total_numel: int = 0
    included_numel: int = 0
    chars: int = 0
    sha256: str = ""
    complete: bool = True


def fmt_value(v: float, sig: int) -> str:
    """``%.<sig>g`` with a normalized zero (``-0`` -> ``0``); nan / inf spelled as Python does."""
    if v == 0.0:
        return "0"
    if math.isnan(v):
        return "nan"
    return f"{v:.{sig}g}"


def format_row(label: str, values: Iterable[float], sig: int, group: int) -> str:
    parts = [label]
    for j, v in enumerate(values):
        if j % group == 0:
            parts.append(f"c{j}:")
        parts.append(fmt_value(float(v), sig))
    return " ".join(parts)


def _rows(name: str, data: list, shape: tuple[int, ...]) -> Iterator[tuple[str, list]]:
    """(label, row values) over the last axis of a nested list with the given shape."""
    if len(shape) == 1:
        yield name, data
        return
    stack: list[tuple[tuple[int, ...], list]] = [((), data)]
    # Depth-first in index order: push children reversed so they pop in ascending order.
    while stack:
        idx, node = stack.pop()
        if len(idx) == len(shape) - 1:
            yield f"{name}[{','.join(map(str, idx))}]", node
            continue
        for i in range(len(node) - 1, -1, -1):
            stack.append((idx + (i,), node[i]))


def format_tensor(file: str, name: str, values, sig: int, group: int) -> str:
    """Text block for one tensor. ``values`` is anything with ``shape``, ``dtype`` and ``tolist()``."""
    shape = tuple(int(s) for s in values.shape)
    header = f"### {file} :: {name}  shape={list(shape)}  dtype={values.dtype}"
    data = values.tolist()
    if len(shape) == 0:
        return f"{header}\n{name} = {fmt_value(float(data), sig)}\n"
    if 0 in shape:
        return f"{header}\n(empty)\n"
    lines = [header]
    lines.extend(format_row(label, row, sig, group) for label, row in _rows(name, data, shape))
    return "\n".join(lines) + "\n"


def iter_arrays(path: str) -> Iterator[tuple[str, object]]:
    """(name, array) for every numeric array in a public file, in file order, via the metered loaders only."""
    suffix = os.path.splitext(path)[1].lower()
    if suffix in (".npz", ".npy"):
        import numpy as np
        loaded = np.load(path, allow_pickle=False)
        if suffix == ".npy":
            yield os.path.splitext(os.path.basename(path))[0], loaded
            return
        try:
            for key in loaded.files:
                yield key, loaded[key]
        finally:
            loaded.close()
    elif suffix == ".safetensors":
        from safetensors.numpy import load_file
        for key, arr in load_file(path).items():
            yield key, arr
    elif suffix in (".pt", ".pth"):
        import torch
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(obj, torch.Tensor):
            obj = {os.path.splitext(os.path.basename(path))[0]: obj}
        if not isinstance(obj, dict):
            return
        for key, t in _flatten_state(obj):
            if t.dtype in (torch.bfloat16, torch.float16):
                t = t.float()
            yield key, t.detach().numpy()


def _flatten_state(obj: dict, prefix: str = "") -> Iterator[tuple[str, object]]:
    import torch
    for key, value in obj.items():
        full = f"{prefix}{key}"
        if isinstance(value, torch.Tensor):
            yield full, value
        elif isinstance(value, dict):
            yield from _flatten_state(value, full + ".")


def weight_files(workdir: str) -> list[str]:
    """Public array files directly in ``workdir`` or its subdirectories (sorted, relative paths); hidden entries and
    the harness's own files are skipped."""
    out = []
    for root, dirs, files in os.walk(workdir):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        rel_root = os.path.relpath(root, workdir)
        for f in sorted(files):
            if f.startswith(".") or not f.lower().endswith(WEIGHT_SUFFIXES):
                continue
            out.append(f if rel_root == "." else os.path.join(rel_root, f))
    return sorted(out)


def serialize_arrays(items: Iterable[tuple[str, str, object]], sig: int = 4, group: int = 10,
                     max_chars: int | None = None) -> tuple[str, SerializeReport]:
    """Serialize ``(file, name, array)`` items. Whole tensors only: a tensor that would push the text past
    ``max_chars`` is omitted, and so is every later one (order is part of the format, so a later small tensor is
    not slipped in out of order)."""
    if sig < 1 or group < 1:
        raise ValueError("sig and group must be positive")
    report = SerializeReport(FORMAT_VERSION, sig, group, max_chars)
    blocks: list[str] = []
    used = 0
    budget_hit = False
    for file, name, arr in items:
        info = TensorInfo(file, name, [int(s) for s in arr.shape], str(arr.dtype), int(math.prod(arr.shape)))
        if file not in report.files:
            report.files.append(file)
        report.total_numel += info.numel
        if not budget_hit:
            block = format_tensor(file, name, arr, sig, group)
            if max_chars is not None and used + len(block) > max_chars:
                budget_hit = True
            else:
                blocks.append(block)
                used += len(block)
                info.included, info.chars = True, len(block)
                report.included_numel += info.numel
        report.tensors.append(info)
    omitted = [t for t in report.tensors if not t.included]
    if omitted:
        report.complete = False
        lines = ["### omitted (character budget): these tensors exist but are not shown here"]
        lines += [f"- {t.file} :: {t.name}  shape={t.shape}  dtype={t.dtype}" for t in omitted]
        blocks.append("\n".join(lines) + "\n")
    text = "\n".join(blocks)
    report.chars = len(text)
    report.sha256 = hashlib.sha256(text.encode()).hexdigest()
    return text, report


def serialize_workdir(workdir: str, sig: int = 4, group: int = 10,
                      max_chars: int | None = None) -> tuple[str, SerializeReport]:
    def items():
        for f in weight_files(workdir):
            for name, arr in iter_arrays(os.path.join(workdir, f)):
                yield f, name, arr
    return serialize_arrays(items(), sig, group, max_chars)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", help="text output path")
    ap.add_argument("--workdir", default=".")
    ap.add_argument("--sig", type=int, default=4)
    ap.add_argument("--group", type=int, default=10)
    ap.add_argument("--max-chars", type=int, default=None)
    ap.add_argument("--report", default=None, help="JSON report path (default: OUT + '.json')")
    a = ap.parse_args(argv)
    text, report = serialize_workdir(a.workdir, a.sig, a.group, a.max_chars)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(text)
    with open(a.report or a.out + ".json", "w", encoding="utf-8") as f:
        json.dump(asdict(report), f)
    print(json.dumps({"chars": report.chars, "sha256": report.sha256, "complete": report.complete,
                      "included_numel": report.included_numel, "total_numel": report.total_numel}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
