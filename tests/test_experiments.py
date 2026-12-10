"""Tests for experiment code whose correctness the results depend on."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT))

import e4_reader  # noqa: E402


def _mlp(rng):
    return {"W1": rng.normal(size=(8, 5)), "b1": rng.normal(size=8), "W2": rng.normal(size=(6, 8)),
            "b2": rng.normal(size=6), "W3": rng.normal(size=(3, 6)), "b3": rng.normal(size=3)}


def _forward(m, x):
    h = np.maximum(m["W1"] @ x + m["b1"], 0)
    h = np.maximum(m["W2"] @ h + m["b2"], 0)
    return m["W3"] @ h + m["b3"]


def test_unalign_preserves_tensor_statistics_and_breaks_function():
    rng = np.random.default_rng(0)
    m = _mlp(rng)
    u, perms = e4_reader.unalign(m, np.random.default_rng(1))
    e4_reader.check_unaligned_invariants(m, u)
    for k in m:
        if m[k].ndim == 2:   # row and column norm multisets are unchanged
            np.testing.assert_allclose(np.sort(np.linalg.norm(m[k], axis=1)), np.sort(np.linalg.norm(u[k], axis=1)))
            np.testing.assert_allclose(np.sort(np.linalg.norm(m[k], axis=0)), np.sort(np.linalg.norm(u[k], axis=0)))
    xs = rng.normal(size=(5, 50))
    diffs = [np.abs(_forward(m, x) - _forward(u, x)).max() for x in xs.T]
    assert max(diffs) > 1e-3                     # the function changed
    assert set(perms) == {"layer1", "layer2"}


def test_aligned_permutation_preserves_function():
    """Control for the test above: with Q_{l+1} = P_l the same permutation is function-preserving."""
    rng = np.random.default_rng(0)
    m = _mlp(rng)
    a = {k: v.copy() for k, v in m.items()}
    for l, nxt in ((1, 2), (2, 3)):
        p = rng.permutation(m[f"W{l}"].shape[0])
        a[f"W{l}"], a[f"b{l}"] = a[f"W{l}"][p], a[f"b{l}"][p]
        a[f"W{nxt}"] = a[f"W{nxt}"][:, p]
    x = rng.normal(size=5)
    np.testing.assert_allclose(_forward(m, x), _forward(a, x), rtol=1e-10)


def test_mlp_chain_detection():
    rng = np.random.default_rng(0)
    assert e4_reader.mlp_chains(_mlp(rng)) == [[1, 2, 3]]
    assert e4_reader.mlp_chains({"W1": np.zeros((3, 2)), "W3": np.zeros((2, 3))}) == []
    assert e4_reader.mlp_chains({"W1": np.zeros((3, 2)), "W2": np.zeros((2, 4))}) == []


def test_parse_reply():
    rep, conf = e4_reader.parse_reply('thinking\n```json\n{"m0": "breakout"}\n```\nCONFIDENCE: 72')
    assert rep == {"m0": "breakout"} and conf == 72.0
    assert e4_reader.parse_reply("no json") == (None, None)


# ---- run queue: concurrency limit, memory gate, every job runs once ----------------------------------------------

def _fake_queue(monkeypatch, tmp_path, mem_mb):
    import threading
    import time as _time

    import run_queue
    jobs = [("T-A", "C3", 0, s, None) for s in range(5)]
    state = {"running": 0, "peak": 0, "ran": []}
    lock = threading.Lock()

    def one_run(task, cond, seed, sample, level, *rest):
        with lock:
            state["running"] += 1
            state["peak"] = max(state["peak"], state["running"])
        _time.sleep(0.2)
        with lock:
            state["running"] -= 1
            state["ran"].append(sample)
        return {"run_id": f"{task}-{sample}", "status": "done"}

    monkeypatch.setitem(run_queue.QUEUES, "fake", lambda: jobs)
    monkeypatch.setattr(run_queue, "built", lambda *a: True)
    monkeypatch.setattr(run_queue, "resolve_sample", lambda task, cond, seed, sample, level, d: sample)
    monkeypatch.setattr(run_queue, "mem_available_mb", lambda: mem_mb)
    monkeypatch.setattr(run_queue.run_lch, "one_run", one_run)
    monkeypatch.setattr(run_queue.run_lch, "sync_lch", lambda: "sha")
    monkeypatch.setattr(run_queue.run_lch, "default_level", lambda t: None)
    monkeypatch.setattr(run_queue.run_lch, "RUNS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_queue.py", "fake", "--jobs", "2", "--start-gap-s", "0"])
    assert run_queue.main() == 0
    return state


def test_queue_overlaps_up_to_jobs_when_memory_allows(monkeypatch, tmp_path):
    state = _fake_queue(monkeypatch, tmp_path, mem_mb=2000)
    assert sorted(state["ran"]) == list(range(5)) and state["peak"] == 2


def test_queue_runs_one_at_a_time_when_memory_is_low(monkeypatch, tmp_path):
    state = _fake_queue(monkeypatch, tmp_path, mem_mb=1000)    # 1000 - 450 < 700: never a second run
    assert sorted(state["ran"]) == list(range(5)) and state["peak"] == 1


def test_darwin_available_mb_parses_vm_stat():
    import run_queue
    out = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
           "Pages free:                                    10344.\n"
           "Pages active:                                 315154.\n"
           "Pages inactive:                               314295.\n"
           "Pages speculative:                              1996.\n"
           "Pages wired down:                             156667.\n"
           "Pages purgeable:                                5472.\n"
           '"Translation faults":                     1513440239.\n')
    assert run_queue._darwin_available_mb(out) == (10344 + 314295 + 1996 + 5472) * 16384 / 2**20
    with pytest.raises(RuntimeError):
        run_queue._darwin_available_mb(out.replace("Pages purgeable", "Pages other"))


def test_mem_available_mb_on_this_host():
    import run_queue
    mb = run_queue.mem_available_mb()
    assert 0 < mb < 1 << 24
