"""Workspace inventory, run as a guarded child process at the start of every LCH run (every condition).

Prints a JSON document: every visible file (relative path, bytes) and, for every public array file, each tensor's
name, shape, dtype, element count and summary statistics (min, max, mean, std, fraction of exact zeros). Arrays are
loaded only through the guard's metered loaders (see ``serialize.iter_arrays``); the statistics are elementwise
reductions, never matrix products, so they cannot form a forward-pass chain.

    python inventory.py OUT.json [--workdir .]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serialize import iter_arrays, weight_files  # noqa: E402  (sibling file; this runs as a standalone script)

SKIP = {"wb.py", "PROMPT.md"}


def tensor_stats(arr) -> dict:
    import numpy as np
    info = {"shape": [int(s) for s in arr.shape], "dtype": str(arr.dtype), "numel": int(arr.size)}
    if arr.size and np.issubdtype(arr.dtype, np.number):
        a = arr.astype(np.float64)        # astype keeps the metered subclass
        info.update(min=float(a.min()), max=float(a.max()), mean=float(a.mean()), std=float(a.std()),
                    frac_zero=float((a == 0).mean()))
    return info


def inventory(workdir: str) -> dict:
    files = []
    for root, dirs, names in os.walk(workdir):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "lch_steps")
        for n in sorted(names):
            if n.startswith("."):
                continue
            rel = os.path.relpath(os.path.join(root, n), workdir)
            if rel in SKIP:
                continue
            files.append({"path": rel, "bytes": os.path.getsize(os.path.join(root, n))})
    arrays = {}
    for f in weight_files(workdir):
        arrays[f] = {name: tensor_stats(arr) for name, arr in iter_arrays(os.path.join(workdir, f))}
    return {"files": files, "arrays": arrays}


def render(inv: dict) -> str:
    """Compact human-readable form for the model's first message."""
    lines = ["Files:"]
    lines += [f"- {f['path']} ({f['bytes']:,} bytes)" for f in inv["files"]]
    for f, tensors in inv["arrays"].items():
        total = sum(t["numel"] for t in tensors.values())
        lines.append(f"\nArrays in {f} ({len(tensors)} tensors, {total:,} values):")
        for name, t in tensors.items():
            stats = ""
            if "min" in t:
                stats = (f"  min={t['min']:.4g} max={t['max']:.4g} mean={t['mean']:.4g} std={t['std']:.4g} "
                         f"zeros={t['frac_zero']:.1%}")
            lines.append(f"- {name}: shape={t['shape']} dtype={t['dtype']}{stats}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--workdir", default=".")
    a = ap.parse_args(argv)
    inv = inventory(a.workdir)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(inv, f)
    print(json.dumps({"files": len(inv["files"]), "array_files": len(inv["arrays"])}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
