"""Every table and figure of the study, regenerated from the raw evidence in one command.

    python analysis/make_figures.py [--runs DIR ...] [--out analysis/out] [--boot 10000]

Inputs (read-only):
  * WeightBench run directories (``result.json`` + the last ``result`` event of ``transcript.jsonl``), by default
    ``runs/`` in this repo (the evidence copied for publication) and ``external/WeightBench/runs``; a run id found in
    both is read once, from the first directory given.
  * ``results/e0/e02_recall.jsonl`` (E0.2), ``results/e4/*.jsonl`` (C7/C9), ``results/weights_per_task.json``.

Scoring rules (plan section 8): the score of a run is ``s_wb``; a quarantined or invalid run, or one that wrote no
submission, scores 0. Debug runs (sample >= 900) are excluded. A replacement run (sample + 100k, written only when
the original was killed before finishing) stands in for logical sample ``sample % 100``. Paired differences match
(task, seed, level, logical sample) across conditions. Confidence intervals: hierarchical bootstrap, resampling tasks
and then samples within each task, of the macro mean (mean over tasks of the per-task mean difference).

Outputs in ``--out``: ``summary.json`` (every number quoted in RESULTS.md), ``tables.md`` and ``fig1_recall.png``,
``fig2_e1_deltas.png``, ``fig3_ladder.png``, ``fig4_controls.png`` (only figures with data are drawn).
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUN_RE = re.compile(r"^(?P<task>TR\d\d-[A-Z]+-\d{3})__cmd-lch-(?P<cond>[A-Z0-9-]+)__s(?P<seed>\d+)__r(?P<sample>\d+)"
                    r"(?:__L(?P<level>\d+))?$")
TRACK = {"TR01": "READ", "TR02": "FIX", "TR04": "WRITE", "TR05": "SYSTEMS"}
FROM_ZERO = {"TR04-GAME-001", "TR04-GAME-002", "TR04-GAME-003", "TR04-GO-001"}
TOKENS_PER_WEIGHT = 5.36              # E0.1, 4 significant figures
WEIGHTS_BUDGET_TOKENS = 3_000_000     # lch/config.py weights_budget_tokens
DEAD002_DEFAULT_LEVEL = 1

# Reference palette (dataviz skill, light mode); fixed slot per entity, never re-ordered by rank.
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
SLOT = ["#257de0", "#f47230", "#00b894"]
COND_COLOR = {"C3": SLOT[0], "C5": SLOT[1], "C6": SLOT[2]}
COND_LABEL = {"C2": "tools, truncate 32K", "C3": "tools, full history", "C4": "weights pinned, truncate 32K",
              "C5": "weights + tools, full history", "C6": "padding + tools, full history",
              "C8": "tools, compact 32K", "E3-T128K": "tools, truncate 128K", "E3-T512K": "tools, truncate 512K"}


# ----------------------------------------------------------------------------------------------------- loading


def last_result_event(transcript: Path) -> dict:
    """The final ``result`` event of a transcript, read from the file's tail (transcripts can be large)."""
    if not transcript.exists():
        return {}
    with transcript.open("rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 65536))
        tail = f.read().decode("utf-8", "replace").splitlines()
    for line in reversed(tail):
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "result":
            return ev
    return {}


def lch_version_of(transcript: Path) -> str | None:
    try:
        with transcript.open() as f:
            for _, line in zip(range(50), f):
                if '"lch_version"' in line:
                    return json.loads(line).get("lch_version")
    except (OSError, json.JSONDecodeError):
        return None
    return None


def current_lch_version() -> str:
    for line in (ROOT / "lch" / "agent.py").read_text().splitlines():
        if line.startswith("LCH_VERSION = "):
            return line.split("=", 1)[1].strip().strip('"')
    raise RuntimeError("LCH_VERSION not found")


def load_runs(dirs: list[Path], include_debug: bool = False, version: str | None = None) -> list[dict]:
    """Finished runs made by LCH ``version`` (default: the current one). One run per (task, cond, seed, level, logical
    sample): if a replacement also finished, the lowest sample index is kept."""
    version = version or current_lch_version()
    seen: set[str] = set()
    keys: set[tuple] = set()
    runs = []
    for base in dirs:
        if not base.is_dir():
            continue
        for d in sorted(base.iterdir()):
            m = RUN_RE.match(d.name)
            if not m or d.name in seen or not (d / "result.json").exists():
                continue
            sample = int(m["sample"])
            if sample >= 900 and not include_debug:
                continue
            seen.add(d.name)
            if lch_version_of(d / "transcript.jsonl") != version:
                continue
            key = (m["task"], m["cond"], int(m["seed"]), m["level"], sample % 100)
            if key in keys:
                continue
            keys.add(key)
            res = json.loads((d / "result.json").read_text())
            ev = last_result_event(d / "transcript.jsonl")
            ok = bool(res.get("valid")) and not res.get("quarantined")
            usage = (ev.get("usage") or (res.get("usage") or {}).get("usage") or {})
            lch = ev.get("lch") or {}
            runs.append({
                "run_id": d.name, "task": m["task"], "track": TRACK.get(m["task"][:4], "?"), "cond": m["cond"],
                "seed": int(m["seed"]), "sample": sample % 100, "replacement": sample >= 100,
                "level": int(m["level"]) if m["level"] else None,
                "score": float(res.get("s_wb") or 0.0) if ok else 0.0, "s_plus": res.get("s_plus"),
                "valid": bool(res.get("valid")), "quarantined": bool(res.get("quarantined")),
                "audit_flags": res.get("audit_flags") or [], "stalled": bool(res.get("stalled")),
                "wall_s": res.get("wall_s"), "turns": ev.get("num_turns"),
                "prompt_tokens": usage.get("prompt_tokens"), "cached_tokens": usage.get("cached_tokens"),
                "completion_tokens": usage.get("completion_tokens"), "requests": usage.get("requests"),
                "stop_reason": lch.get("stop_reason"), "accepted": lch.get("accepted_submissions"),
                "clipped": lch.get("clipped_results"), "dropped_turns": lch.get("dropped_turns"),
                "compacted_turns": lch.get("compacted_turns"), "pinned_tokens": lch.get("pinned_tokens"),
                "context_exhausted": lch.get("context_exhausted"),
            })
    return runs


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# ------------------------------------------------------------------------------------------------- statistics


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def hier_bootstrap(per_task: dict[str, list[float]], boot: int, rng: np.random.Generator) -> dict:
    """Macro mean of per-task means with a two-level bootstrap CI (tasks, then samples within task)."""
    tasks = [t for t, v in per_task.items() if v]
    if not tasks:
        return {"mean": None, "lo": None, "hi": None, "n_tasks": 0, "n_pairs": 0}
    arrays = [np.asarray(per_task[t], float) for t in tasks]
    point = float(np.mean([a.mean() for a in arrays]))
    stats = np.empty(boot)
    for b in range(boot):
        pick = rng.integers(0, len(arrays), len(arrays))
        stats[b] = np.mean([arrays[i][rng.integers(0, len(arrays[i]), len(arrays[i]))].mean() for i in pick])
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {"mean": point, "lo": float(lo), "hi": float(hi), "n_tasks": len(arrays),
            "n_pairs": int(sum(len(a) for a in arrays))}


def sample_bootstrap(values: list[float], boot: int, rng: np.random.Generator) -> tuple[float, float]:
    a = np.asarray(values, float)
    if len(a) < 2:
        return (float("nan"), float("nan"))
    means = a[rng.integers(0, len(a), (boot, len(a)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def paired(runs: list[dict], a: str, b: str, level_filter=lambda lvl: lvl is None) -> dict[str, list[float]]:
    """Per-task lists of score(a) - score(b) over matched (task, seed, level, sample)."""
    idx = {(r["cond"], r["task"], r["seed"], r["level"], r["sample"]): r["score"] for r in runs
           if level_filter(r["level"])}
    out: dict[str, list[float]] = defaultdict(list)
    for (cond, task, seed, level, sample), sa in sorted(idx.items()):
        if cond != a:
            continue
        sb = idx.get((b, task, seed, level, sample))
        if sb is not None:
            out[task].append(sa - sb)
    return dict(out)


# --------------------------------------------------------------------------------------------------- figures


def style(ax, *, xgrid=False):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=8, length=3)
    ax.grid(axis="x" if xgrid else "y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def new_fig(w, h, plt):
    fig = plt.figure(figsize=(w, h), dpi=200, facecolor=SURFACE)
    return fig


def fig_recall(recall: list[dict], out: Path, plt) -> dict:
    by = defaultdict(lambda: [0, 0])
    lat = defaultdict(list)
    for r in recall:
        for q in r.get("results", []):
            k = q["kind"]
            by[(k, r["target_tokens"])][0] += int(bool(q["correct"]))
            by[(k, r["target_tokens"])][1] += 1
            by[("all", r["target_tokens"])][0] += int(bool(q["correct"]))
            by[("all", r["target_tokens"])][1] += 1
        lat[r["target_tokens"]].append(r.get("latency_s"))
    lengths = sorted({int(t) for _, t in by})
    summary = {f"{k}@{t}": {"correct": c, "n": n, "acc": c / n, "ci": wilson(c, n)} for (k, t), (c, n) in by.items()}
    summary.update({f"latency_median_s@{t}": float(np.median([x for x in v if x])) for t, v in lat.items()})
    if not lengths:
        return summary
    kinds = [("lookup", "Value lookup"), ("argmax", "Row argmax"), ("count_negative", "Count negatives in row")]
    fig = new_fig(5.2, 3.3, plt)
    ax = fig.add_subplot(111)
    style(ax)
    xs = np.arange(len(lengths))
    for i, (k, label) in enumerate(kinds):
        pts = [(j, by[(k, t)]) for j, t in enumerate(lengths) if by[(k, t)][1]]
        if not pts:
            continue
        x = np.array([j for j, _ in pts]) + (i - 1) * 0.08
        acc = np.array([c / n for _, (c, n) in pts])
        ci = np.array([wilson(c, n) for _, (c, n) in pts])
        ax.errorbar(x, acc, yerr=[acc - ci[:, 0], ci[:, 1] - acc], color=SLOT[i], lw=2, marker="o", ms=5,
                    capsize=0, elinewidth=1, label=f"{label}", mec=SURFACE, mew=1.5)
    ax.set_xticks(xs, [f"{t // 1000}K" if t < 1_000_000 else f"{t / 1e6:g}M" for t in lengths])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Prompt length (tokens of serialized float matrices)", fontsize=8, color=INK2)
    ax.set_ylabel("Accuracy", fontsize=8, color=INK2)
    ax.set_title("E0.2  Savant answering questions about raw weights, no tools", fontsize=9, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=7, loc="lower left", labelcolor=INK)
    fig.text(0.01, 0.01, "Bars: 95% Wilson intervals. 50 lookups + 10 argmax + 10 counts per length.",
             fontsize=6, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "fig1_recall.png", facecolor=SURFACE)
    plt.close(fig)
    return summary


def fig_deltas(panels: list[tuple[str, dict[str, list[float]]]], out: Path, plt, boot, rng) -> None:
    panels = [(t, d) for t, d in panels if d]
    if not panels:
        return
    tasks = sorted({t for _, d in panels for t in d}, key=lambda t: (t[:4], t))
    fig = new_fig(2.4 * len(panels) + 1.4, 0.26 * len(tasks) + 1.2, plt)
    for p, (title, d) in enumerate(panels):
        ax = fig.add_subplot(1, len(panels), p + 1)
        style(ax, xgrid=True)
        for i, t in enumerate(tasks):
            if t not in d:
                continue
            v = d[t]
            m = float(np.mean(v))
            lo, hi = sample_bootstrap(v, boot, rng)
            if not math.isnan(lo):
                ax.plot([lo, hi], [i, i], color=SLOT[0], lw=1.2, alpha=0.6)
            ax.plot(m, i, "o", color=SLOT[0], ms=5, mec=SURFACE, mew=1.2)
            ax.text(1.08, i, f"n={len(v)}", fontsize=6, color=INK2, va="center")
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(len(tasks) - 0.5, -0.5)
        ax.set_yticks(range(len(tasks)), [t.split("-", 1)[1] if p == 0 else "" for t in tasks])
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.set_xlabel("Paired difference in S_WB", fontsize=7, color=INK2)
    fig.suptitle("E1  Paired per-task differences (dot: mean; bar: 95% bootstrap over samples)", fontsize=9,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "fig2_e1_deltas.png", facecolor=SURFACE)
    plt.close(fig)


def fig_ladder(runs: list[dict], weights: dict, out: Path, plt) -> dict:
    pts = defaultdict(list)
    for r in runs:
        if r["task"] == "TR05-DEAD-002" and r["seed"] == 0 and r["cond"] in ("C3", "C5"):
            lvl = r["level"] if r["level"] is not None else DEAD002_DEFAULT_LEVEL
            pts[(r["cond"], lvl)].append(r["score"])
    summary = {f"{c}@L{l}": {"mean": float(np.mean(v)), "n": len(v), "scores": v} for (c, l), v in pts.items()}
    if not pts:
        return summary
    levels = sorted({lvl for _, lvl in pts})
    size = {lvl: weights.get(("TR05-DEAD-002", lvl)) for lvl in levels}
    if any(v is None for v in size.values()):
        missing = [lvl for lvl, v in size.items() if v is None]
        summary["missing_weight_counts"] = missing
        levels = [lvl for lvl in levels if size[lvl] is not None]
    if not levels:
        return summary
    fig = new_fig(5.2, 3.3, plt)
    ax = fig.add_subplot(111)
    style(ax)
    ax.set_xscale("log")
    for cond in ("C3", "C5"):
        xs = [size[lvl] for lvl in levels if pts.get((cond, lvl))]
        ms = [float(np.mean(pts[(cond, lvl)])) for lvl in levels if pts.get((cond, lvl))]
        if not xs:
            continue
        for lvl in levels:
            for s in pts.get((cond, lvl), []):
                ax.plot(size[lvl], s, "o", color=COND_COLOR[cond], ms=3, alpha=0.35, mew=0)
        ax.plot(xs, ms, "-o", color=COND_COLOR[cond], lw=2, ms=6, mec=SURFACE, mew=1.5, label=COND_LABEL[cond])
    fit = WEIGHTS_BUDGET_TOKENS / TOKENS_PER_WEIGHT
    ax.axvline(fit, color=INK2, lw=1, ls="--")
    ax.text(fit * 1.05, 0.04, "weights stop fitting\nthe 3M-token budget", fontsize=6, color=INK2)
    for lvl in levels:
        ax.text(size[lvl], 1.07, f"L{lvl}", fontsize=6, color=INK2, ha="center")
    ax.set_ylim(-0.03, 1.12)
    from matplotlib.ticker import FuncFormatter, NullFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}K"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(min(size.values()) / 2, max(fit, max(size.values())) * 2)
    ax.set_xlabel("Weights in the network (public arrays)", fontsize=8, color=INK2)
    ax.set_ylabel("S_WB", fontsize=8, color=INK2)
    ax.set_title("E2  TR05-DEAD-002 size ladder", fontsize=9, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=7, loc="lower left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out / "fig3_ladder.png", facecolor=SURFACE)
    plt.close(fig)
    return summary


def fig_controls(runs: list[dict], e4: list[dict], out: Path, plt) -> dict:
    dil = defaultdict(list)
    for r in runs:
        if r["cond"] in ("C3", "C5", "C6") and r["seed"] == 0 and r["level"] is None:
            dil[(r["task"], r["cond"])].append(r["score"])
    c6_tasks = sorted({t for (t, c) in dil if c == "C6"})
    struct = defaultdict(list)
    for r in e4:
        if "error" in r or r.get("s_plus") is None:
            continue
        variant = "aligned" if (r["variant"] == "original" and r.get("level") is not None) else r["variant"]
        struct[(r["task"], variant)].append(float(r["s_plus"]))
    s_tasks = sorted({t for t, _ in struct})
    summary = {"dilution": {f"{t}/{c}": {"mean": float(np.mean(v)), "n": len(v)} for (t, c), v in dil.items()
                            if t in c6_tasks},
               "structure": {f"{t}/{v}": {"mean": float(np.mean(s)), "n": len(s), "scores": s}
                             for (t, v), s in struct.items()}}
    if not c6_tasks and not s_tasks:
        return summary
    n = int(bool(c6_tasks)) + int(bool(s_tasks))
    fig = new_fig(4.0 * n, 3.4, plt)
    k = 1
    for tasks, series, data, title, ylabel in (
            (c6_tasks, [("C3", "tools only"), ("C5", "tools + weights"), ("C6", "tools + padding")], dil,
             "Dilution control (H4)", "Mean S_WB"),
            (s_tasks, [("original", "original (C9)"), ("aligned", "aligned permutation"),
                       ("unaligned", "unaligned permutation (C7)")], struct,
             "Structure control (H5), raw-only, one request", "Mean score vs. ground truth")):
        if not tasks:
            continue
        ax = fig.add_subplot(1, n, k)
        k += 1
        style(ax)
        w = 0.8 / len(series)
        for i, (key, label) in enumerate(series):
            xs, ys = [], []
            for j, t in enumerate(tasks):
                v = data.get((t, key))
                if v:
                    xs.append(j + (i - (len(series) - 1) / 2) * w)
                    ys.append(float(np.mean(v)))
            ax.bar(xs, ys, width=w - 0.03, color=SLOT[i], label=label, edgecolor=SURFACE, linewidth=1)
        ax.set_xticks(range(len(tasks)), [t.split("-", 1)[1] for t in tasks], fontsize=7, rotation=30, ha="right")
        ax.set_ylim(0, 1.0)
        ax.set_ylabel(ylabel, fontsize=8, color=INK2)
        ax.set_title(title, fontsize=9, color=INK, loc="left", pad=22)
        ax.legend(frameon=False, fontsize=6.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(series),
                  labelcolor=INK, handlelength=1, columnspacing=1)
    fig.tight_layout()
    fig.savefig(out / "fig4_controls.png", facecolor=SURFACE)
    plt.close(fig)
    return summary


# ----------------------------------------------------------------------------------------------------- tables


def fmt(x, nd=2):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def condition_table(runs: list[dict]) -> tuple[str, dict]:
    by = defaultdict(list)
    for r in runs:
        by[r["cond"]].append(r)
    rows, summ = [], {}
    for c in sorted(by):
        rs = by[c]
        def med(key):
            v = [r[key] for r in rs if r.get(key) is not None]
            return float(np.median(v)) if v else None
        s = {"runs": len(rs), "mean_score": float(np.mean([r["score"] for r in rs])),
             "quarantine_rate": float(np.mean([r["quarantined"] for r in rs])),
             "invalid_rate": float(np.mean([not r["valid"] for r in rs])),
             "no_submission": sum(1 for r in rs if r.get("accepted") == 0),
             "replacements": sum(1 for r in rs if r["replacement"]),
             "median_turns": med("turns"), "median_prompt_tokens": med("prompt_tokens"),
             "median_wall_s": med("wall_s"), "clipped_results": sum(r.get("clipped") or 0 for r in rs),
             "runs_with_dropped_turns": sum(1 for r in rs if (r.get("dropped_turns") or 0) > 0),
             "runs_with_compaction": sum(1 for r in rs if (r.get("compacted_turns") or 0) > 0)}
        summ[c] = s
        rows.append(f"| {c} | {COND_LABEL.get(c, c)} | {s['runs']} | {fmt(s['mean_score'])} | "
                    f"{fmt(100 * s['quarantine_rate'], 0)}% | {s['no_submission']} | {fmt(s['median_turns'], 0)} | "
                    f"{fmt((s['median_prompt_tokens'] or 0) / 1e3, 0)}K | {fmt((s['median_wall_s'] or 0) / 60, 1)} | "
                    f"{s['clipped_results']} | {s['runs_with_dropped_turns']} | {s['runs_with_compaction']} |")
    head = ("| Cond | Setting | Runs | Mean S_WB | Quarantined | No submission | Median turns | Median input "
            "tokens (total) | Median minutes | Clipped results | Runs with dropped turns | Runs compacted |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|---|")
    return head + "\n" + "\n".join(rows), summ


def task_table(runs: list[dict], conds: list[str]) -> str:
    by = defaultdict(list)
    for r in runs:
        if r["seed"] == 0 and r["level"] is None:
            by[(r["task"], r["cond"])].append(r["score"])
    tasks = sorted({t for t, _ in by}, key=lambda t: (t[:4], t))
    head = "| Task | Track | " + " | ".join(conds) + " |\n|---|---|" + "---|" * len(conds)
    rows = []
    for t in tasks:
        cells = []
        for c in conds:
            v = by.get((t, c))
            cells.append(f"{np.mean(v):.2f} (n={len(v)})" if v else "–")
        rows.append(f"| {t} | {TRACK.get(t[:4], '?')} | " + " | ".join(cells) + " |")
    return head + "\n" + "\n".join(rows)


# ------------------------------------------------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="*", default=[str(ROOT / "runs"), str(ROOT / "external/WeightBench/runs")])
    ap.add_argument("--out", default=str(ROOT / "analysis" / "out"))
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--include-debug", action="store_true", help="also read debug runs (sample >= 900); testing only")
    ap.add_argument("--lch-version", default=None, help="harness version to analyse (default: the current lch/agent.py)")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2})
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    runs = load_runs([Path(p) for p in a.runs], a.include_debug, a.lch_version)
    recall = load_jsonl(ROOT / "results/e0/e02_recall.jsonl")
    e4 = [r for p in sorted((ROOT / "results/e4").glob("*.jsonl")) for r in load_jsonl(p)]
    weights = {}
    wpath = ROOT / "results/weights_per_task.json"
    if wpath.exists():
        for w in json.loads(wpath.read_text()):
            m = re.match(r"seed0(?:_L(\d+))?$", w.get("build", ""))
            if m:
                lvl = int(m[1]) if m[1] else (DEAD002_DEFAULT_LEVEL if w["task"] == "TR05-DEAD-002" else None)
                weights[(w["task"], lvl)] = w["numel"]

    summary: dict = {"n_runs": len(runs)}
    summary["e02"] = fig_recall(recall, out, plt)

    tests = [("H1: C5 − C3 (raw weights)", "C5", "C3", lambda t: t not in FROM_ZERO),
             ("H3: C3 − C2 (history vs truncation)", "C3", "C2", lambda t: True),
             ("H3: C3 − C8 (history vs compaction)", "C3", "C8", lambda t: True),
             ("H4: C6 − C3 (padding vs tools only)", "C6", "C3", lambda t: True),
             ("H4: C5 − C6 (weights vs padding)", "C5", "C6", lambda t: True)]
    hyp, panels = {}, []
    for name, x, y, keep in tests:
        d = {t: v for t, v in paired([r for r in runs if r["seed"] == 0], x, y).items() if keep(t)}
        res = hier_bootstrap(d, a.boot, rng)
        by_track = {}
        for tr in sorted({TRACK[t[:4]] for t in d}):
            by_track[tr] = hier_bootstrap({t: v for t, v in d.items() if TRACK[t[:4]] == tr}, a.boot, rng)
        hyp[name] = {**res, "by_track": by_track, "per_task": {t: float(np.mean(v)) for t, v in d.items()}}
        if x in ("C5", "C3") and y in ("C3", "C2", "C8"):
            panels.append((name.split(": ", 1)[1], d))
    s1 = {t: v for t, v in paired([r for r in runs if r["seed"] == 1], "C5", "C3").items() if t not in FROM_ZERO}
    hyp["H1 (seed 1): C5 − C3"] = hier_bootstrap(s1, a.boot, rng)
    summary["hypotheses"] = hyp
    fig_deltas(panels, out, plt, a.boot, rng)
    summary["e2"] = fig_ladder(runs, weights, out, plt)
    summary["e4"] = fig_controls(runs, e4, out, plt)

    ctab, csum = condition_table(runs)
    summary["conditions"] = csum
    flagged = [{"run_id": r["run_id"], "flags": r["audit_flags"], "quarantined": r["quarantined"]} for r in runs
               if r["quarantined"] or r["audit_flags"]]
    summary["flagged_runs"] = flagged
    lines = ["# Tables (generated by analysis/make_figures.py; do not edit)", "",
             f"Runs analysed: {len(runs)}" + (" (debug runs included: testing only)." if a.include_debug else
                                             " (debug runs excluded)."), "", "## Conditions", "", ctab, "",
             "## Hypothesis tests (seed 0, paired; macro mean over tasks, 95% hierarchical bootstrap CI)", "",
             "| Test | Mean difference | 95% CI | Tasks | Pairs |", "|---|---|---|---|---|"]
    for name, h in hyp.items():
        lines.append(f"| {name} | {fmt(h['mean'])} | [{fmt(h['lo'])}, {fmt(h['hi'])}] | {h['n_tasks']} | "
                     f"{h['n_pairs']} |")
        for tr, ht in (h.get("by_track") or {}).items():
            lines.append(f"| &nbsp;&nbsp;{tr} | {fmt(ht['mean'])} | [{fmt(ht['lo'])}, {fmt(ht['hi'])}] | "
                         f"{ht['n_tasks']} | {ht['n_pairs']} |")
    lines += ["", "## Per task (seed 0, default level): mean S_WB", "",
              task_table(runs, ["C2", "C3", "C5", "C8", "C6", "C4"]), ""]
    if summary["e02"]:
        lines += ["## E0.2 recall", "", "| Question | Length | Correct | Accuracy | 95% CI |", "|---|---|---|---|---|"]
        for key, v in sorted(summary["e02"].items(), key=lambda kv: kv[0]):
            if isinstance(v, dict):
                lines.append(f"| {key.split('@')[0]} | {key.split('@')[1]} | {v['correct']}/{v['n']} | "
                             f"{v['acc']:.2f} | [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}] |")
        lines.append("")
    if flagged:
        lines += ["## Flagged or quarantined runs", ""] + [f"- {f['run_id']}: {f['flags']}" for f in flagged] + [""]
    (out / "tables.md").write_text("\n".join(lines))
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"{len(runs)} runs; wrote {out}/tables.md, summary.json and "
          f"{', '.join(sorted(p.name for p in out.glob('fig*.png')))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
