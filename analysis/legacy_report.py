"""Tables, statistics and figures for the legacy-migration experiment (xenolang/legacy.py).

    python analysis/legacy_report.py

Reads results/legacy_500k.jsonl (the main grid) and results/legacy_2m.jsonl (the length sweep at 2.2M tokens) and
writes results/legacy_report.md, results/legacy_summary.json, figures/legacy.png and figures/legacy_length.png.
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("XL_SCALE", "500k")
from xenolang import legacy as L  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures"
ORDER = ("zero", "rag", "rag-iter", "full-S", "full-M", "full-H", "full", "oracle")
LABEL = {"zero": "no code", "rag": "BM25 retrieval\n~140K tokens", "rag-iter": "multi-hop retrieval\n~140K tokens",
         "full-S": "1/16 of the\ncodebase", "full-M": "1/4", "full-H": "1/2", "full": "whole codebase\n571K tokens",
         "oracle": "perfect retrieval\n(cheating)"}
T = {"surface": "#fcfcfb", "ink": "#1f1f1e", "ink2": "#5f5e57", "grid": "#e4e3dd", "main": "#2a78d6",
     "rag": "#eb6834", "muted": "#a8a79f", "oracle": "#6250d6"}


def load(path: Path) -> dict[tuple[str, str, int], dict]:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if not r.get("error") and "ops_correct" in r:
                out[(r["cond"], r["system"], r["sample"])] = r          # the last record wins
    return out


def per_system(data: dict, cond: str) -> dict[str, float]:
    """Mean share of operations correct per system, averaged over samples."""
    acc = defaultdict(list)
    for (c, s, _), r in data.items():
        if c == cond:
            acc[s].append(r["ops_correct"] / len(r.get("ops") or range(L.N_OPS)))
    return {s: sum(v) / len(v) for s, v in acc.items()}


def boot(xs: list[float], n: int = 10000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def paired(data: dict, a: str, b: str) -> dict:
    pa, pb = per_system(data, a), per_system(data, b)
    common = sorted(set(pa) & set(pb))
    if not common:
        return {}
    d = [pa[s] - pb[s] for s in common]
    obs = abs(sum(d))
    nz = [x for x in d if x]
    if len(nz) <= 18:                                       # exact sign-flip test
        from itertools import product
        hits = sum(abs(sum(x * s for x, s in zip(nz, signs))) >= obs - 1e-12
                   for signs in product((1, -1), repeat=len(nz)))
        p = hits / 2 ** len(nz)
    else:
        rng = random.Random(1)
        hits = sum(abs(sum(x * rng.choice((1, -1)) for x in nz)) >= obs - 1e-12 for _ in range(20000))
        p = hits / 20000
    return {"systems": len(common), "mean_diff": sum(d) / len(d), "ci95": boot(d), "p_two_sided": p,
            "better": sum(x > 0 for x in d), "worse": sum(x < 0 for x in d)}


def levels(data: dict, cond: str, systems: dict) -> list[float | None]:
    hit, tot = [0] * L.LEVELS, [0] * L.LEVELS
    for (c, s, _), r in data.items():
        if c == cond and r.get("per_op"):
            for op in r.get("ops") or range(1, L.N_OPS + 1):
                lv = systems[s]["levels"][op - 1]
                tot[lv] += 1
                hit[lv] += bool(r["per_op"][op - 1])
    return [h / t if t else None for h, t in zip(hit, tot)]


def style(ax) -> None:
    ax.set_facecolor(T["surface"])
    ax.grid(True, axis="y", color=T["grid"], lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(T["grid"])
    ax.tick_params(colors=T["ink2"], labelsize=8)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))


def main_figure(tab: dict, cov: dict, path: Path) -> None:
    conds = [c for c in ORDER if c in tab]
    color = {"zero": T["muted"], "rag": T["rag"], "rag-iter": T["rag"], "full-S": T["muted"], "full-M": T["muted"],
             "full-H": T["muted"], "full": T["main"], "oracle": T["oracle"]}
    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=170)
    fig.patch.set_facecolor(T["surface"])
    style(ax)
    xs = range(len(conds))
    for x, c in zip(xs, conds):
        v = tab[c]
        ax.bar(x, v["mean"], 0.62, color=color[c], edgecolor=T["surface"], linewidth=1.5,
               hatch="//" if c == "rag-iter" else None)
        ax.errorbar(x, v["mean"], yerr=[[v["mean"] - v["ci95"][0]], [v["ci95"][1] - v["mean"]]], color=T["ink2"],
                    capsize=3, lw=1)
        ax.annotate(f"{v['mean']:.0%}", (x, v["ci95"][1]), textcoords="offset points", xytext=(0, 4), ha="center",
                    fontsize=9, color=T["ink"], fontweight="bold" if c == "full" else None)
        if c in cov:
            ax.plot([x - 0.31, x + 0.31], [cov[c]] * 2, color=T["ink"], lw=1.2, ls=(0, (3, 2)))
    ax.plot([], [], color=T["ink"], lw=1.2, ls=(0, (3, 2)), label="ceiling: share of operations whose every piece "
            "is in the context")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([LABEL[c] for c in conds], fontsize=8, color=T["ink"])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("operations reimplemented exactly", color=T["ink2"])
    ax.set_title("Reimplementing a system scattered across a 571K-token codebase in a language nobody knows "
                 "(Savant 1.4)", color=T["ink"], fontsize=11, loc="left")
    leg = ax.legend(frameon=False, fontsize=8, loc="upper left")
    for t in leg.get_texts():
        t.set_color(T["ink"])
    fig.tight_layout()
    fig.savefig(path, facecolor=T["surface"], bbox_inches="tight")
    plt.close(fig)


def length_figure(sweep: list[tuple[str, int, float, float, float]], path: Path, grid: tuple | None = None) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=170)
    fig.patch.set_facecolor(T["surface"])
    style(ax)
    xs = [p[1] for p in sweep]
    ax.plot(xs, [p[2] for p in sweep], color=T["main"], lw=2, marker="o", ms=8, mec=T["surface"], mew=2, zorder=3)
    ax.fill_between(xs, [p[3] for p in sweep], [p[4] for p in sweep], color=T["main"], alpha=0.12, lw=0)
    for name, x, m, _, _ in sweep:
        ax.annotate(f"{m:.0%}", (x, m), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9,
                    color=T["ink"])
    ax.plot([], [], color=T["main"], lw=2, marker="o", ms=7, label="sweep: 2.2M build, 1 run per system")
    if grid is not None:                                    # the main grid's whole-codebase result, for comparison
        gx, gm, glo, ghi = grid
        ax.errorbar(gx, gm, yerr=[[gm - glo], [ghi - gm]], color=T["ink"], marker="s", ms=7, mec=T["surface"],
                    capsize=3, lw=1, zorder=4, ls="none", label="main grid: whole 571K codebase, 3 runs per system")
        ax.annotate(f"{gm:.0%}", (gx, gm), textcoords="offset points", xytext=(14, -4), ha="left", fontsize=9,
                    color=T["ink"])
    leg = ax.legend(frameon=False, fontsize=8, loc="lower left")
    for tx in leg.get_texts():
        tx.set_color(T["ink"])
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{x / 1e6:.1f}M" if x >= 1e6 else f"{round(x / 1000)}K" for x in xs])
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("prompt tokens (all 60 pieces always present; only the surrounding code grows)", color=T["ink2"])
    ax.set_ylabel("operations reimplemented exactly", color=T["ink2"])
    ax.set_title("How far exact recall of 60 scattered facts holds in one request", color=T["ink"], fontsize=11,
                 loc="left")
    fig.tight_layout()
    fig.savefig(path, facecolor=T["surface"], bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    _, systems = L.load_built()
    sysd = {s["system"]: s for s in systems}
    data = load(RES / "legacy_500k.jsonl")
    cov_path = RES / "legacy_500k_coverage.json"
    cov = {c: v["mean_share"] for c, v in json.loads(cov_path.read_text()).items()} if cov_path.exists() else {}
    tab = {}
    for c in ORDER:
        ps = per_system(data, c)
        if ps:
            vals = list(ps.values())
            tokens = sorted((r.get("usage") or {}).get("prompt_tokens") or 0 for k, r in data.items() if k[0] == c)
            tab[c] = {"systems": len(ps), "runs": sum(1 for k in data if k[0] == c), "mean": sum(vals) / len(vals),
                      "ci95": boot(vals), "ceiling": cov.get(c), "median_prompt_tokens": tokens[len(tokens) // 2],
                      "by_level": levels(data, c, sysd),
                      "no_answer": sum(1 for k, r in data.items() if k[0] == c and r.get("fail") == "no code block")}
    pairs = [("full", "rag-iter"), ("full", "rag"), ("full", "full-H"), ("full", "oracle"), ("rag-iter", "rag")]
    comps = {f"{a} vs {b}": paired(data, a, b) for a, b in pairs}
    # The length sweep, from the 2.2M-token build: every piece present, more surrounding code.
    sweep_data = load(RES / "legacy_2m.jsonl")
    sweep = []
    for c in ("oracle", "hay-S", "hay-M", "hay-H", "full"):
        ps = per_system(sweep_data, c)
        if ps:
            tok = sorted((r.get("usage") or {}).get("prompt_tokens") or 0 for k, r in sweep_data.items() if k[0] == c)
            vals = list(ps.values())
            lo, hi = boot(vals)
            sweep.append((c, tok[len(tok) // 2], sum(vals) / len(vals), lo, hi))
    summary = {"grid_571k": tab, "comparisons": comps,
               "length_sweep": [{"cond": c, "prompt_tokens": t, "mean": m, "ci95": [lo, hi],
                                 "systems": len(per_system(sweep_data, c))} for c, t, m, lo, hi in sweep]}
    (RES / "legacy_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    lines = ["# Legacy migration: results", "",
             "Share of the 30 operations reimplemented exactly (all 3 tests), averaged per system over samples; "
             "bootstrap 95% CI over systems. Ceiling = share of operations whose every piece is in the context. No answer = "
             "runs with no code block (all were cut off at the 64K-token output limit while reasoning).", "",
             "| condition | systems | runs | mean | 95% CI | ceiling | level 0–4 | median prompt tokens | no answer |",
             "|---|---|---|---|---|---|---|---|---|"]
    for c, v in tab.items():
        lv = " / ".join("–" if x is None else f"{x:.0%}" for x in v["by_level"])
        ceil = "–" if v["ceiling"] is None else f"{v['ceiling']:.0%}"
        lines.append(f"| {c} | {v['systems']} | {v['runs']} | {v['mean']:.0%} | {v['ci95'][0]:.0%}–{v['ci95'][1]:.0%}"
                     f" | {ceil} | {lv} | {v['median_prompt_tokens']:,} | {v['no_answer']} |")
    lines += ["", "Paired by system (exact sign-flip test; bootstrap CI of the mean difference):", "",
              "| comparison | systems | mean diff | 95% CI | p | better/worse |", "|---|---|---|---|---|---|"]
    for k, v in comps.items():
        if v:
            lines.append(f"| {k} | {v['systems']} | {v['mean_diff']:+.0%} | {v['ci95'][0]:+.0%} to {v['ci95'][1]:+.0%} "
                         f"| {v['p_two_sided']:.4f} | {v['better']}/{v['worse']} |")
    lines += ["", "Length sweep (2.2M-token build; every piece present, only the surrounding code grows):", "",
              "| condition | prompt tokens | systems | mean | 95% CI |", "|---|---|---|---|---|"]
    for x in summary["length_sweep"]:
        lines.append(f"| {x['cond']} | {x['prompt_tokens']:,} | {x['systems']} | {x['mean']:.0%} | "
                     f"{x['ci95'][0]:.0%}–{x['ci95'][1]:.0%} |")
    (RES / "legacy_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    FIG.mkdir(exist_ok=True)
    if tab:
        main_figure(tab, cov, FIG / "legacy.png")
    if sweep:
        g = tab.get("full")
        grid = (g["median_prompt_tokens"], g["mean"], *g["ci95"]) if g else None
        length_figure(sweep, FIG / "legacy_length.png", grid)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
