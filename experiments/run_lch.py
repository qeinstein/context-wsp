"""Launch LCH runs through WeightBench (sandboxed, ledgered, audited), in parallel, resumable.

    python experiments/run_lch.py --tasks TR05-DEAD-001 --conditions C3,C5 --samples 0-2 [--seed 0]
        [--level L] [--jobs 3] [--max-turns 50] [--dry-run]

For each (task, condition, seed, sample[, level]) it runs::

    weightbench run --task T --agent cmd --model lch-<C> --seed S --sample R [--level L] --max-turns N
        --python-agent --agent-transcript-format claude-stream-json --allow-host api.subq.ai
        --agent-cmd "<agent venv>/bin/python <agent venv>/lch/agent.py --condition {model} ..."

- ``SAVANT_API_KEY`` is loaded from the repo's ``.env`` with python-dotenv and inherited by the sandboxed agent.
- LCH is copied into ``$WB_AGENT_VENV/lch`` first (the agent venv is the only directory besides the workdir that
  the sandbox can read); the copy's SHA-256 is recorded with every run.
- A run whose id already has a ``result.json`` is skipped (WeightBench never reuses a run id).
- One line per finished run is appended to ``logs/runs.jsonl``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WB_ROOT = ROOT / "external" / "WeightBench"
WB_PY = WB_ROOT / ".venv" / "bin" / "python"
AGENT_VENV = Path(os.environ.get("WB_AGENT_VENV", Path.home() / "wb-agent-venv"))
RUNS = WB_ROOT / "runs"
LOG = ROOT / "logs" / "runs.jsonl"
_LOG_LOCK = threading.Lock()   # runs may finish concurrently (experiments/run_queue.py --jobs)


def sync_lch() -> str:
    """Copy lch/*.py and lch/configs/*.json into the agent venv; return the SHA-256 of the copied tree."""
    src, dst = ROOT / "lch", AGENT_VENV / "lch"
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "configs").mkdir(parents=True)
    h = hashlib.sha256()
    for f in sorted(src.glob("*.py")) + sorted((src / "configs").glob("*.json")):
        rel = f.relative_to(src)
        data = f.read_bytes()
        (dst / rel).write_bytes(data)
        h.update(str(rel).encode() + b"\0" + data + b"\0")
    return h.hexdigest()


def task_wall_s(task: str, level: int | None) -> int:
    code = ("import sys; from weightbench.runner import get_task; "
            "t = get_task(sys.argv[1], None if sys.argv[2] == 'none' else int(sys.argv[2])); "
            "print(t.budget.wall_clock_s)")
    out = subprocess.run([str(WB_PY), "-c", code, task, "none" if level is None else str(level)],
                         cwd=WB_ROOT, capture_output=True, text=True, check=True)
    return int(out.stdout.strip())


def run_id(task: str, condition: str, seed: int, sample: int, level: int | None, default_level: int | None) -> str:
    rid = f"{task}__cmd-lch-{condition}__s{seed}__r{sample}"
    if level is not None and level != default_level:
        rid += f"__L{level}"
    return rid


def default_level(task: str) -> int | None:
    code = "import sys; from weightbench.runner import get_task; print(get_task(sys.argv[1]).knob_level)"
    out = subprocess.run([str(WB_PY), "-c", code, task], cwd=WB_ROOT, capture_output=True, text=True, check=True)
    v = out.stdout.strip()
    return None if v == "None" else int(v)


def one_run(task, condition, seed, sample, level, max_turns, lch_sha, env, dry_run) -> dict:
    lvl_default = default_level(task)
    rid = run_id(task, condition, seed, sample, level, lvl_default)
    result_path = RUNS / rid / "result.json"
    rec = {"run_id": rid, "task": task, "condition": condition, "seed": seed, "sample": sample, "level": level,
           "lch_sha256": lch_sha, "max_turns": max_turns}
    if result_path.exists():
        return {**rec, "status": "exists"}
    wall = task_wall_s(task, level)
    agent_cmd = (f"{AGENT_VENV}/bin/python {AGENT_VENV}/lch/agent.py --condition {{model}} "
                 f"--prompt-file {{prompt_file}} --max-turns {{max_turns}} --wall-s {wall}")
    cmd = [str(WB_ROOT / ".venv" / "bin" / "weightbench"), "run", "--task", task, "--agent", "cmd",
           "--model", f"lch-{condition}", "--seed", str(seed), "--sample", str(sample), "--max-turns",
           str(max_turns), "--python-agent", "--agent-transcript-format", "claude-stream-json",
           "--allow-host", "api.subq.ai", "--agent-cmd", agent_cmd]
    if level is not None:
        cmd += ["--level", str(level)]
    if dry_run:
        return {**rec, "status": "dry_run", "cmd": cmd}
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=WB_ROOT, env=env, capture_output=True, text=True)
    rec.update(status="done" if proc.returncode == 0 else "failed", returncode=proc.returncode,
               wall_s=round(time.time() - t0, 1), finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    if result_path.exists():
        res = json.loads(result_path.read_text())
        rec.update({k: res.get(k) for k in ("s_wb", "s_plus", "valid", "quarantined", "audit_flags", "usage")})
    else:
        rec["stderr_tail"] = (proc.stderr or proc.stdout)[-3000:]
    with _LOG_LOCK, LOG.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def parse_range(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--conditions", required=True)
    ap.add_argument("--samples", default="0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--level", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=1, help="parallel runs (keep 1 on a small-memory machine)")
    ap.add_argument("--max-turns", type=int, default=50)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    if not os.environ.get("SAVANT_API_KEY"):
        print("SAVANT_API_KEY missing from .env", file=sys.stderr)
        return 2
    env = dict(os.environ, WB_AGENT_VENV=str(AGENT_VENV), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    LOG.parent.mkdir(exist_ok=True)
    lch_sha = sync_lch()
    jobs = [(t, c, a.seed, s, a.level) for t in a.tasks.split(",") for c in a.conditions.split(",")
            for s in parse_range(a.samples)]
    print(f"{len(jobs)} runs, lch {lch_sha[:12]}", flush=True)
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        futs = [pool.submit(one_run, *j, a.max_turns, lch_sha, env, a.dry_run) for j in jobs]
        for fut in as_completed(futs):
            r = fut.result()
            print(json.dumps({k: r.get(k) for k in ("run_id", "status", "s_wb", "valid", "quarantined",
                                                     "audit_flags", "wall_s")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
