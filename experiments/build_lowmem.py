"""Build WeightBench tasks on a small-memory machine (this study ran on 4 CPUs / 2.7 GB RAM, no swap).

    python experiments/build_lowmem.py --task TR01-BEH-001 [--seed 0] [--level L] [--procs 2] [--threads 2]

Some builders (TR01-BEH-*) hard-code ``--procs 6 --threads 8`` for their training workers, which the OOM killer
stops on this machine. This wrapper rewrites those two arguments before WeightBench launches the builder and
otherwise runs the normal ``weightbench build`` (same code path, same ``.built`` provenance marker). Each training
job carries its own seed and ``Pool.map`` keeps job order, so the worker count does not change which models are
trained; a different torch thread count can change floating-point reduction order, so the artifacts may differ in
low-order bits from a build with the default settings. Every condition in the study uses the same artifacts.
"""
from __future__ import annotations

import argparse
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--level", type=int, default=None)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    from weightbench import heavy

    original = heavy.run_heavy

    def capped(module, args, *rest, **kw):
        args = list(args)
        for flag, value in (("--procs", a.procs), ("--threads", a.threads)):
            if flag in args:
                i = args.index(flag)
                args[i + 1] = str(min(int(args[i + 1]), value))
        print(f"[build_lowmem] {module} {' '.join(args)}", file=sys.stderr, flush=True)
        return original(module, args, *rest, **kw)

    heavy.run_heavy = capped
    from weightbench.cli import main as wb_main
    argv = ["build", "--task", a.task, "--seed", str(a.seed)] + ([] if a.level is None else ["--level", str(a.level)])
    return wb_main(argv) or 0


if __name__ == "__main__":
    sys.exit(main())
