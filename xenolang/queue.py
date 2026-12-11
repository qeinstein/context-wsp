"""Run every (language, condition, sample) with a bounded number of requests in flight.

    python -m xenolang.queue [--samples 3] [--procs 6] [--workers 2]

The API rejects too many concurrent requests (HTTP 429 "Concurrent requests limit exceeded"), which wastes them, so
at most ``procs`` runner processes with ``workers`` threads each run at once. Every job uses ``--resume``, so a pass
only does what is missing or failed on an API error; passes repeat until a pass changes nothing. Jobs for the rungs
above the current maximum wait until their corpora exist. A job that another (older) process is already running is
skipped in that pass.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time

from .core import ROOT

GEN_CONDS = ("zero", "rag", "full-S", "full-M", "full-H", "full-L", "full-2x", "full-max", "rag-M", "oracle")
BLOOD_CONDS = ("zero", "rag", "full-S", "full-M", "full-H", "full-L", "full-2x", "full-max", "rag-M")


def ready(lang: str, cond: str) -> bool:
    if lang == "blood" or cond not in ("full-2x", "full-max"):
        return True
    return (ROOT / "corpora" / lang / "report_apps.json").exists()


def running(lang: str, cond: str, sample: int) -> bool:
    pat = (f"xenolang.blood --cond {cond} " if lang == "blood" else f"xenolang.experiment --lang {lang} --cond {cond} ")
    out = subprocess.run(["pgrep", "-fl", "xenolang"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if pat in line + " " and ("--sample" not in line and sample == 0 or f"--sample {sample}" in line) \
                and "xenolang.queue" not in line:
            return True
    return False


def command(lang: str, cond: str, sample: int, workers: int) -> list[str]:
    base = [sys.executable, "-m", "xenolang.blood" if lang == "blood" else "xenolang.experiment"]
    if lang != "blood":
        base += ["--lang", lang]
    return base + ["--cond", cond, "--sample", str(sample), "--workers", str(workers), "--resume"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--passes", type=int, default=4)
    a = ap.parse_args()
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    jobs = [(lang, cond, s) for s in range(a.samples) for lang in ("vesh", "gorth", "blood")
            for cond in (BLOOD_CONDS if lang == "blood" else GEN_CONDS)]
    for p in range(a.passes):
        pending = list(jobs)
        active: list[tuple[subprocess.Popen, tuple]] = []
        deferred = []
        while pending or active:
            active = [(proc, j) for proc, j in active if proc.poll() is None]
            while pending and len(active) < a.procs:
                j = pending.pop(0)
                if not ready(j[0], j[1]) or running(*j):
                    deferred.append(j)
                    continue
                log = open(logs / f"q-{j[0]}-{j[1]}-s{j[2]}.log", "a")
                proc = subprocess.Popen(command(*j, a.workers), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                active.append((proc, j))
                print(f"[pass {p}] start {j}", flush=True)
            time.sleep(10)
        print(f"[pass {p}] done; deferred {len(deferred)}", flush=True)
        if deferred:
            time.sleep(300)                                 # wait for corpora / older processes, then retry
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
