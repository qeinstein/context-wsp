"""Count the public numeric arrays of every built task (and level) and estimate their size as context.

    python experiments/count_weights.py [--tokens-per-weight 5.36]

Writes ``results/weights_per_task.json`` and prints a table. Token estimates use E0.1's measured 5.36 tokens per
weight at 4 significant figures (the LCH format); "fits" means the whole serialized set fits LCH's 3M-token weights
budget (``lch/config.py``), which leaves at least 1M tokens of the 4M window for the conversation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lch.serialize import iter_arrays, weight_files  # noqa: E402

ART = ROOT / "external" / "WeightBench" / "artifacts"
WEIGHTS_BUDGET = 3_000_000


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens-per-weight", type=float, default=5.36)
    a = ap.parse_args()
    rows = []
    for task_dir in sorted(p for p in ART.iterdir() if p.is_dir() and not p.name.startswith("_")):
        for build in sorted(task_dir.iterdir()):
            pub = build / "public"
            if not (build / ".built").exists() or not pub.is_dir():
                continue
            files = {}
            for f in weight_files(str(pub)):
                files[f] = {name: [int(s) for s in arr.shape] for name, arr in iter_arrays(str(pub / f))}
            numel = sum(int(np.prod(s)) for t in files.values() for s in t.values())
            tokens = numel * a.tokens_per_weight
            rows.append({"task": task_dir.name, "build": build.name, "numel": numel, "tokens_est": round(tokens),
                         "fits_weights_budget": tokens <= WEIGHTS_BUDGET, "files": files,
                         "other_files": sorted(p.name for p in pub.iterdir() if p.is_file()
                                               and p.name not in files)})
    out = ROOT / "results" / "weights_per_task.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    print(f"{'task':<20} {'build':<10} {'weights':>11} {'tokens':>12} fits")
    for r in rows:
        print(f"{r['task']:<20} {r['build']:<10} {r['numel']:>11,} {r['tokens_est']:>12,} "
              f"{'yes' if r['fits_weights_budget'] else 'NO'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
