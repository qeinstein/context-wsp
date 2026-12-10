"""The study's run queue: every planned LCH run in pre-registered order, executed strictly one at a time.

    python experiments/run_queue.py phase-a [--dry-run] [--limit N]
    python experiments/run_queue.py e2 | c6 | seed1 | precondition | e3

Order (plan section 7): sample-major, then task, then condition, so that stopping at any point leaves complete
(task, sample) pairs across conditions. Tasks without a finished build are skipped and listed. Finished runs (a
``result.json`` exists) are skipped, so the queue is resumable after a crash or a session restart. Each run is
``experiments/run_lch.py``'s ``one_run`` (sandboxed WeightBench run, logged to ``logs/runs.jsonl``).

Interrupted runs. WeightBench never reuses a run id, so a run killed before it wrote ``result.json`` (OOM, session
restart: an infrastructure failure, not an agent outcome) blocks its id. Such a run is replaced by the same job with
sample index ``sample + 100`` (then ``+ 200``); the analysis maps ``r<k>`` to logical sample ``k % 100``. A run that
finished, whatever its score, is never replaced, with one exception: a run made by an earlier LCH version (the
``lch_version`` in its transcript) is superseded, so every comparison in the study uses one harness version; the
superseded run stays on disk as evidence and the analysis reads only the current version.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import run_lch  # noqa: E402

ART = ROOT / "external" / "WeightBench" / "artifacts"

CORE = ["TR01-BEH-001", "TR01-BKD-001", "TR02-CTRL-002", "TR02-CTRL-003", "TR02-CTRL-004", "TR02-SUPER-001",
        "TR04-GAME-002", "TR04-GRAFT-001", "TR05-DEAD-002", "TR01-BEH-003"]
CORE_FALLBACK = "TR04-HORIZON-001"           # replaces BEH-003 in the core if BEH-003 does not build
OTHER = ["TR05-DEAD-001", "TR04-HORIZON-001", "TR04-GAME-001", "TR04-GAME-003", "TR04-GO-001", "TR01-BKD-002",
         "TR01-DWF-001", "TR01-DWF-002", "TR01-BEH-002"]
FROM_ZERO = {"TR04-GAME-001", "TR04-GAME-002", "TR04-GAME-003", "TR04-GO-001"}   # weights in context are all zeros
FIX = ["TR02-CTRL-002", "TR02-CTRL-003", "TR02-CTRL-004", "TR02-SUPER-001"]
C6_TASKS = ["TR01-BEH-001", "TR01-BKD-001", "TR02-CTRL-002", "TR02-CTRL-003", "TR02-CTRL-004", "TR05-DEAD-002"]


def built(task: str, seed: int = 0, level: int | None = None) -> bool:
    name = f"seed{seed}" + ("" if level is None else f"_L{level}")
    return (ART / task / name / ".built").exists()


REPLACEMENT_STRIDE = 100
MAX_REPLACEMENTS = 3


def current_lch_version() -> str:
    for line in (ROOT / "lch" / "agent.py").read_text().splitlines():
        if line.startswith("LCH_VERSION = "):
            return line.split("=", 1)[1].strip().strip('"')
    raise RuntimeError("LCH_VERSION not found in lch/agent.py")


def run_lch_version(run_dir: Path) -> str | None:
    """The harness version recorded in the transcript's init event (first lines of the file)."""
    try:
        with (run_dir / "transcript.jsonl").open() as f:
            for _, line in zip(range(50), f):
                if '"lch_version"' in line:
                    return json.loads(line).get("lch_version")
    except (OSError, json.JSONDecodeError):
        return None
    return None


def resolve_sample(task: str, cond: str, seed: int, sample: int, level: int | None, lvl_default) -> int | None:
    """The sample index to use for this job: the run finished with the current LCH version, else the first id not yet
    taken; None if all are taken (interrupted or superseded)."""
    version = current_lch_version()
    for k in range(MAX_REPLACEMENTS + 1):
        s = sample + k * REPLACEMENT_STRIDE
        d = run_lch.RUNS / run_lch.run_id(task, cond, seed, s, level, lvl_default)
        if not d.exists():
            return s
        if (d / "result.json").exists() and run_lch_version(d) == version:
            return s
    return None


def core_tasks() -> list[str]:
    core = list(CORE)
    if not built("TR01-BEH-003"):
        core[core.index("TR01-BEH-003")] = CORE_FALLBACK
    return core


def phase_a() -> list[tuple]:
    """(task, condition, seed, sample, level) in run order."""
    core = core_tasks()
    other = [t for t in OTHER if t not in core]
    jobs = []
    for sample in range(3):
        for task in core + (other if sample < 2 else []):
            conds = ["C2", "C3"] + ([] if task in FROM_ZERO else ["C5"]) + (["C8"] if task in FIX else [])
            jobs += [(task, c, 0, sample, None) for c in conds]
    return jobs


def e2() -> list[tuple]:
    jobs = []
    for sample in range(2):
        for level in (1, 2, 3, 4):
            jobs += [("TR05-DEAD-002", c, 0, sample, level if level != 1 else None) for c in ("C3", "C5")]
    return jobs


def precondition() -> list[tuple]:
    return [("TR05-DEAD-002", "C3", 0, s, lvl) for s in (0, 1) for lvl in (None, 3)]


def c6() -> list[tuple]:
    return [(t, "C6", 0, s, None) for s in range(2) for t in C6_TASKS]


def seed1() -> list[tuple]:
    return [(t, c, 1, 0, None) for t in core_tasks() for c in ("C3", "C5") if not (t in FROM_ZERO and c == "C5")]


def e3() -> list[tuple]:
    return [(t, c, 0, s, None) for s in range(2) for t in FIX for c in ("E3-T128K", "E3-T512K")]


QUEUES = {"phase-a": phase_a, "e2": e2, "precondition": precondition, "c6": c6, "seed1": seed1, "e3": e3}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("queue", choices=sorted(QUEUES))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="stop after this many new runs")
    ap.add_argument("--max-turns", type=int, default=50)
    a = ap.parse_args()
    jobs = QUEUES[a.queue]()
    runnable, skipped = [], []
    for j in jobs:
        task, _, seed, _, level = j
        (runnable if built(task, seed, level) else skipped).append(j)
    missing = sorted({(j[0], j[2], j[4]) for j in skipped})
    print(f"{a.queue}: {len(jobs)} planned, {len(runnable)} runnable; not built: {missing}", flush=True)
    if a.dry_run:
        for j in runnable:
            print(j)
        return 0
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    env = dict(os.environ, WB_AGENT_VENV=str(run_lch.AGENT_VENV), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    lch_sha = run_lch.sync_lch()
    new = 0
    defaults: dict[str, object] = {}
    for task, cond, seed, sample, level in runnable:
        if a.limit is not None and new >= a.limit:
            break
        if task not in defaults:
            defaults[task] = run_lch.default_level(task)
        s = resolve_sample(task, cond, seed, sample, level, defaults[task])
        if s is None:
            print(json.dumps({"job": [task, cond, seed, sample, level], "status": "replacements_exhausted"}),
                  flush=True)
            continue
        rec = run_lch.one_run(task, cond, seed, s, level, a.max_turns, lch_sha, env, False)
        if rec["status"] != "exists":
            new += 1
        print(json.dumps({k: rec.get(k) for k in ("run_id", "status", "s_wb", "valid", "quarantined", "audit_flags",
                                                   "wall_s")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
