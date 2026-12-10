"""Tests for experiment code whose correctness the results depend on."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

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
