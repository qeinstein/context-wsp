"""Statistics and figure for the experiment: every number in the README comes from here.

    python analysis/report.py

Reads results/{vesh,gorth,blood}.jsonl (after ``python -m xenolang.rescore``). Records with an API error are
excluded (they are re-run, not scored). For each language and condition: pass rate over all task-samples with a
Wilson 95% interval, for the primary score (MBPP's three tests) and the strict score (plus hidden tests).

Paired comparisons (same tasks): per task, the pass rate averaged over its samples; the difference between two
conditions is tested with a two-sided paired permutation test (random sign flips of the per-task differences, 200,000
draws, exact when there are few non-zero differences), with a bootstrap 95% interval over tasks. "Pooled" stratifies
by language (tasks are the units; signs flip per task).

Leakage check: for each generated-language task, the most similar corpus problem by MBPP description (with MBPP's
boilerplate "Write a (python) function to" removed) and by reference solution (difflib ratio). A task has a near twin
when either ratio is >= 0.9; the key comparisons are repeated without those tasks.

Writes results/summary.json, results/report.md, results/figure.png (light) and figure_dark.png.
"""
from __future__ import annotations

import difflib
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RES = ROOT / "results"
LANGS = ("vesh", "gorth", "blood")
ORDER = ("zero", "rag", "oracle", "full-S", "rag-M", "full-M", "full-H", "full-L", "full-2x", "full-max")
# The first four are the pre-registered comparisons; the rest are secondary (the extended ladder came later).
PAIRS = [("full-L", "rag"), ("full-L", "rag-M"), ("full-L", "oracle"), ("full-L", "full-S"), ("full-L", "full-M"),
         ("full-M", "full-S"), ("rag", "full-S"), ("rag-M", "full-M"), ("full-S", "zero"),
         ("full-H", "full-L"), ("full-2x", "full-L"), ("full-max", "full-L"), ("full-max", "full-S"),
         ("full-max", "rag")]


def load() -> dict[str, list[dict]]:
    """Scored records without API errors; if a (condition, sample, task) was recorded twice, the first one counts."""
    out = {}
    for lang in LANGS:
        p = RES / f"{lang}.jsonl"
        seen, keep = set(), []
        for r in (json.loads(l) for l in p.read_text().splitlines()) if p.exists() else []:
            key = (r["cond"], r.get("sample", 0), r["task_id"])
            if r.get("error") or "passed" not in r or key in seen:
                continue
            seen.add(key)
            keep.append(r)
        out[lang] = keep
    return out


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def per_task(recs: list[dict], cond: str, key: str) -> dict[int, float]:
    acc: dict[int, list[bool]] = defaultdict(list)
    for r in recs:
        if r["cond"] == cond and key in r:
            acc[r["task_id"]].append(bool(r[key]))
    return {t: sum(v) / len(v) for t, v in acc.items()}


def paired(diffs_by_lang: dict[str, list[float]], draws: int = 200_000, seed: int = 7) -> dict:
    diffs = [d for v in diffs_by_lang.values() for d in v]
    n = len(diffs)
    if n == 0:
        return {"n_tasks": 0}
    obs = sum(diffs) / n
    nz = [d for d in diffs if d != 0]
    rng = random.Random(seed)
    if len(nz) <= 18:                                       # exact: every sign pattern of the non-zero differences
        total = 0
        hits = 0
        for mask in range(1 << len(nz)):
            s = sum(d if (mask >> i) & 1 else -d for i, d in enumerate(nz))
            total += 1
            hits += abs(s) >= abs(sum(nz)) - 1e-12
        p = hits / total if nz else 1.0
    else:
        s0 = abs(sum(nz))
        hits = sum(abs(sum(d if rng.random() < 0.5 else -d for d in nz)) >= s0 - 1e-12 for _ in range(draws))
        p = (hits + 1) / (draws + 1)
    boots = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(5000))
    return {"n_tasks": n, "mean_diff": obs, "ci95": [boots[124], boots[4874]], "p_two_sided": p,
            "tasks_better": sum(d > 0 for d in diffs), "tasks_worse": sum(d < 0 for d in diffs)}


def compare(data: dict[str, list[dict]], a: str, b: str, key: str, exclude: dict[str, set[int]] | None = None) -> dict:
    by_lang = {}
    out = {}
    for lang, recs in data.items():
        pa, pb = per_task(recs, a, key), per_task(recs, b, key)
        common = sorted(set(pa) & set(pb) - (exclude or {}).get(lang, set()))
        if common:
            by_lang[lang] = [pa[t] - pb[t] for t in common]
            out[lang] = paired({lang: by_lang[lang]})
    out["pooled"] = paired(by_lang)
    return out


BOILER = __import__("re").compile(r"^\s*write\s+an?\s+(python\s+)?function\s+(to|that|which)\s+", __import__("re").I)


def leakage() -> dict[str, dict]:
    from xenolang import experiment
    flags = {}
    norm = lambda s: BOILER.sub("", s).strip().lower()  # noqa: E731
    for lang in ("vesh", "gorth"):
        recs, _ = experiment.load(lang)
        tasks, files = experiment.split(recs, 40)
        for t in tasks:
            best_d = max(files, key=lambda f: difflib.SequenceMatcher(None, norm(t["description"]),
                                                                     norm(f["description"])).ratio())
            rd = difflib.SequenceMatcher(None, norm(t["description"]), norm(best_d["description"])).ratio()
            best_c = max(files, key=lambda f: difflib.SequenceMatcher(None, t["python"], f["python"]).ratio())
            rc = difflib.SequenceMatcher(None, t["python"], best_c["python"]).ratio()
            flags.setdefault(str(t["task_id"]), {"desc_ratio": round(rd, 3), "desc_twin": best_d["task_id"],
                                                 "code_ratio": round(rc, 3), "code_twin": best_c["task_id"],
                                                 "near_twin": rd >= 0.9 or rc >= 0.9})
    return flags


def table(data: dict[str, list[dict]], key: str) -> dict:
    out = {}
    for lang, recs in data.items():
        for cond in ORDER:
            rs = [r for r in recs if r["cond"] == cond and key in r]
            if not rs:
                continue
            k = sum(bool(r[key]) for r in rs)
            toks = sorted((r.get("usage") or {}).get("prompt_tokens") or 0 for r in rs)
            out.setdefault(lang, {})[cond] = {
                "passed": k, "runs": len(rs), "rate": k / len(rs), "ci95": wilson(k, len(rs)),
                "tasks": len({r["task_id"] for r in rs}), "samples": len({r.get("sample", 0) for r in rs}),
                "median_prompt_tokens": toks[len(toks) // 2],
                "fail_reasons": dict(sorted(_count(r.get("fail") for r in rs if not r[key]).items()))}
    return out


def _count(xs) -> dict:
    d: dict = {}
    for x in xs:
        d[str(x)] = d.get(str(x), 0) + 1
    return d


def figure(tab: dict, path: Path, dark: bool) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = {"surface": "#1a1a19", "ink": "#f0efec", "ink2": "#c3c2b7", "grid": "#33332f",
         "series": ["#3987e5", "#d95926", "#199e70"]} if dark else \
        {"surface": "#fcfcfb", "ink": "#1f1f1e", "ink2": "#5f5e57", "grid": "#e4e3dd",
         "series": ["#2a78d6", "#eb6834", "#1baf7a"]}
    fig, ax = plt.subplots(figsize=(8.4, 4.8), dpi=160)
    fig.patch.set_facecolor(t["surface"])
    ax.set_facecolor(t["surface"])
    for color, lang in zip(t["series"], LANGS):
        if lang not in tab:
            continue
        pts = [(tab[lang][c]["median_prompt_tokens"] or 1, tab[lang][c]["rate"], c)
               for c in ("full-S", "full-M", "full-H", "full-L", "full-2x", "full-max") if c in tab[lang]]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, lw=2, marker="o", ms=8,
                    mec=t["surface"], mew=2, label=f"{lang.capitalize()}: codebase, 1/16 → ≥2M tokens", zorder=3)
        for c, m in (("rag", "D"), ("rag-M", "s"), ("oracle", "^")):
            if c in tab[lang]:
                x = tab[lang][c]["median_prompt_tokens"] or 1
                ax.plot([x], [tab[lang][c]["rate"]], color=color, marker=m, ms=7, lw=0, mfc=t["surface"], mew=2,
                        zorder=4)
        if "zero" in tab[lang]:
            ax.plot([600], [tab[lang]["zero"]["rate"]], color=color, marker="x", ms=8, mew=2, lw=0, zorder=4)
    for m, lab in (("D", "retrieval (BM25), size of S"), ("s", "retrieval, size of M"),
                   ("^", "oracle retrieval, size of S"), ("x", "no code")):
        ax.plot([], [], color=t["ink2"], marker=m, lw=0, mfc=t["surface"] if m != "x" else t["ink2"], mew=2,
                label=lab)
    ax.set_xscale("log")
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("Prompt tokens per request", color=t["ink2"])
    ax.set_ylabel("Tasks passed", color=t["ink2"])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(True, axis="y", color=t["grid"], lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(t["grid"])
    ax.tick_params(colors=t["ink2"], labelsize=9)
    ax.set_title("Writing code in a language learned only from its codebase", color=t["ink"], fontsize=11,
                 loc="left")
    leg = ax.legend(frameon=False, fontsize=8, loc="lower right")
    for x in leg.get_texts():
        x.set_color(t["ink"])
    fig.tight_layout()
    fig.savefig(path, facecolor=t["surface"])
    plt.close(fig)


def main() -> int:
    data = load()
    leak = leakage()
    twins = {lang: {int(k) for k, v in leak.items() if v["near_twin"]} for lang in ("vesh", "gorth")}
    summary = {"primary": table(data, "passed"), "strict": table(data, "strict_passed"),
               "comparisons": {key: {f"{a} vs {b}": compare(data, a, b, key) for a, b in PAIRS}
                               for key in ("passed", "strict_passed")},
               "comparisons_without_near_twins": {f"{a} vs {b}": compare(data, a, b, "passed", twins)
                                                  for a, b in PAIRS[:4]},
               "leakage": leak}
    (RES / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    lines = ["# Results", "", "Primary score (MBPP's three tests). Rate over task-samples, Wilson 95% interval.", "",
             "Strict adds the hidden perturbed tests (generated languages and Blood alike).", "",
             "| language | condition | passed | rate | 95% CI | strict rate | median prompt tokens |",
             "|---|---|---|---|---|---|---|"]
    for lang, conds in summary["primary"].items():
        for c, v in conds.items():
            st = summary["strict"].get(lang, {}).get(c)
            lines.append(f"| {lang} | {c} | {v['passed']}/{v['runs']} | {v['rate']:.0%} | "
                         f"{v['ci95'][0]:.0%}–{v['ci95'][1]:.0%} | {st['rate']:.0%} | "
                         f"{v['median_prompt_tokens']:,} |" if st else
                         f"| {lang} | {c} | {v['passed']}/{v['runs']} | {v['rate']:.0%} | "
                         f"{v['ci95'][0]:.0%}–{v['ci95'][1]:.0%} | – | {v['median_prompt_tokens']:,} |")
    lines += ["", "Paired comparisons (per-task pass rate difference; permutation p, bootstrap CI).", "",
              "| comparison | score | scope | tasks | mean diff | 95% CI | p | better/worse |",
              "|---|---|---|---|---|---|---|---|"]
    for key, comps in summary["comparisons"].items():
        for name, res in comps.items():
            for scope, v in res.items():
                if v.get("n_tasks"):
                    lines.append(f"| {name} | {key} | {scope} | {v['n_tasks']} | {v['mean_diff']:+.3f} | "
                                 f"{v['ci95'][0]:+.3f} to {v['ci95'][1]:+.3f} | {v['p_two_sided']:.4f} | "
                                 f"{v['tasks_better']}/{v['tasks_worse']} |")
    (RES / "report.md").write_text("\n".join(lines) + "\n")
    figure(summary["primary"], RES / "figure.png", dark=False)
    figure(summary["primary"], RES / "figure_dark.png", dark=True)
    print("\n".join(lines))
    print("near twins:", {k: v for k, v in leak.items() if v["near_twin"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
