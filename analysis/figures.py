"""Figures for the write-up and the thread (PNG, light theme; charts also in dark).

    python analysis/figures.py            # after analysis/report.py (reads results/summary.json)

  figures/ladder.png      pass rate by amount of code, one panel per language, with the retrieval baselines
  figures/retrieval.png   same-size comparisons: retrieval vs random code vs the whole codebase
  figures/languages.png   one MBPP function in Python, Vesh and Gorth (HTML rendered by headless Chrome)
  figures/example.png     a task and Savant's passing answer from the largest context
"""
from __future__ import annotations

import html
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RES = ROOT / "results"
FIG = ROOT / "figures"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
LANGS = ("vesh", "gorth", "blood")
LADDER = ("zero", "full-S", "full-M", "full-H", "full-L", "full-2x", "full-max")
LABEL = {"zero": "none", "full-S": "1/16", "full-M": "1/4", "full-H": "1/2", "full-L": "1×", "full-2x": "2×",
         "full-max": "max"}
THEME = {
    "light": {"surface": "#fcfcfb", "ink": "#1f1f1e", "ink2": "#5f5e57", "grid": "#e4e3dd",
              "main": "#2a78d6", "rag": "#eb6834", "rag2": "#a8461c", "oracle": "#6250d6", "muted": "#a8a79f"},
    "dark": {"surface": "#1a1a19", "ink": "#f0efec", "ink2": "#c3c2b7", "grid": "#33332f",
             "main": "#3987e5", "rag": "#d95926", "rag2": "#f29a70", "oracle": "#9085e9", "muted": "#6f6e67"},
}


def style(ax, t) -> None:
    ax.set_facecolor(t["surface"])
    ax.grid(True, axis="y", color=t["grid"], lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(t["grid"])
    ax.tick_params(colors=t["ink2"], labelsize=9)


def ktok(n: int) -> str:
    return f"{n / 1e6:.2f}M" if n >= 1e6 else f"{n / 1e3:.0f}K" if n >= 1e3 else str(n)


def ladder(summary: dict, theme: str, path: Path) -> None:
    t = THEME[theme]
    tab = summary["primary"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), dpi=170, sharey=True)
    fig.patch.set_facecolor(t["surface"])
    for ax, lang in zip(axes, LANGS):
        style(ax, t)
        rows = tab.get(lang, {})
        xs = [i for i, c in enumerate(LADDER) if c in rows]
        ys = [rows[LADDER[i]]["rate"] for i in xs]
        lo = [rows[LADDER[i]]["rate"] - rows[LADDER[i]]["ci95"][0] for i in xs]
        hi = [rows[LADDER[i]]["ci95"][1] - rows[LADDER[i]]["rate"] for i in xs]
        ax.errorbar(xs, ys, yerr=[lo, hi], color=t["main"], lw=2, marker="o", ms=7, mec=t["surface"], mew=1.5,
                    capsize=3, elinewidth=1, label="the codebase (random share, nested)", zorder=3)
        for i, y in zip(xs, ys):
            ax.annotate(f"{y:.0%}", (i, y), textcoords="offset points", xytext=(-14, 4), ha="center", fontsize=8,
                        color=t["ink"])
        for cond, at, color, marker, lab in (("rag", "full-S", t["rag"], "D", "BM25 retrieval, size of 1/16"),
                                              ("rag-M", "full-M", t["rag2"], "s", "BM25 retrieval, size of 1/4"),
                                              ("oracle", "full-S", t["oracle"], "^",
                                               "oracle retrieval (saw the answer), size of 1/16")):
            if cond in rows and at in LADDER:
                ax.plot([LADDER.index(at) + 0.18], [rows[cond]["rate"]], color=color, marker=marker, ms=7, lw=0,
                        mfc=t["surface"], mew=2, label=lab, zorder=4)
        ticks = [f"{LABEL[c]}\n{ktok(rows[c]['median_prompt_tokens'])}" if c in rows else LABEL[c] for c in LADDER]
        ax.set_xticks(range(len(LADDER)))
        ax.set_xticklabels(ticks, fontsize=8)
        ax.set_ylim(-0.04, 1.08)
        ax.set_title(lang.capitalize(), color=t["ink"], fontsize=11, loc="left")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[0].set_ylabel("tasks passed (3 MBPP tests)", color=t["ink2"])
    fig.supxlabel("share of the codebase in the prompt, and prompt tokens", color=t["ink2"], fontsize=9)
    h, lab = axes[0].get_legend_handles_labels()
    leg = fig.legend(h, lab, frameon=False, fontsize=8, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    for x in leg.get_texts():
        x.set_color(t["ink"])
    fig.suptitle("Writing code in a language learned only from its codebase (Savant 1.4)", color=t["ink"],
                 fontsize=12, x=0.01, ha="left", y=1.07)
    fig.tight_layout()
    fig.savefig(path, facecolor=t["surface"], bbox_inches="tight")
    plt.close(fig)


def retrieval(summary: dict, theme: str, path: Path) -> None:
    t = THEME[theme]
    tab = summary["primary"]
    groups = [("full-S", "1/16, random", t["muted"]), ("rag", "1/16, BM25", t["rag"]),
              ("oracle", "1/16, oracle", t["oracle"]), ("rag-M", "1/4, BM25", t["rag2"]),
              ("full-L", "1×, whole", t["main"]), ("full-max", "≥2M tokens", t["main"])]
    fig, ax = plt.subplots(figsize=(11, 4.4), dpi=170)
    fig.patch.set_facecolor(t["surface"])
    style(ax, t)
    width = 0.13
    for gi, (cond, lab, color) in enumerate(groups):
        xs, ys = [], []
        for li, lang in enumerate(LANGS):
            if cond in tab.get(lang, {}):
                xs.append(li + (gi - (len(groups) - 1) / 2) * (width + 0.01))
                ys.append(tab[lang][cond]["rate"])
        hatch = "//" if cond == "full-max" else None
        bars = ax.bar(xs, ys, width, color=color, label=lab, hatch=hatch, edgecolor=t["surface"], linewidth=1.5)
        for b, y in zip(bars, ys):
            ax.annotate(f"{y:.0%}", (b.get_x() + b.get_width() / 2, y), textcoords="offset points", xytext=(0, 3),
                        ha="center", fontsize=7, color=t["ink"])
    ax.set_xticks(range(len(LANGS)))
    ax.set_xticklabels([x.capitalize() for x in LANGS], color=t["ink"])
    ax.set_ylim(0, 1.1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel("tasks passed", color=t["ink2"])
    ax.set_title("Retrieval vs the whole codebase (no oracle for Blood: no reference solutions in Blood)", color=t["ink"], fontsize=12, loc="left")
    leg = ax.legend(frameon=False, fontsize=8, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    for x in leg.get_texts():
        x.set_color(t["ink"])
    fig.tight_layout()
    fig.savefig(path, facecolor=t["surface"], bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------- code cards

CSS = """
body{margin:0;background:#fcfcfb;font-family:-apple-system,'Helvetica Neue',Arial,sans-serif;color:#1f1f1e}
.wrap{padding:36px 40px}
h1{font-size:26px;margin:0 0 6px;font-weight:650}
.sub{color:#5f5e57;font-size:16px;margin:0 0 22px}
.cols{display:flex;gap:18px}
.col{flex:1;min-width:0;background:#f3f2ee;border-radius:10px;padding:16px 18px}
.col h2{font-size:14px;margin:0 0 10px;color:#5f5e57;font-weight:600;letter-spacing:.02em;text-transform:uppercase}
pre{margin:0;font-family:Menlo,'SF Mono','Apple Symbols','STIXGeneral','Arial Unicode MS',monospace;font-size:15px;line-height:1.5;white-space:pre-wrap;
    word-break:break-word}
.note{color:#5f5e57;font-size:14px;margin-top:16px}
.ok{color:#0f7b3e;font-weight:650}
"""


def card(body: str, path: Path, width: int = 1600, height: int = 900) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "card.html"
        f.write_text(f"<!doctype html><meta charset='utf-8'><style>{CSS}</style><body>{body}</body>")
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                        f"--window-size={width},{height}", f"--screenshot={path}", f.as_uri()],
                       capture_output=True, timeout=120, check=False)


def languages_card(path: Path) -> None:
    from xenolang import experiment
    vesh = {r["task_id"]: r for r in experiment.load("vesh")[0]}
    gorth = {r["task_id"]: r for r in experiment.load("gorth")[0]}
    tid = 63 if 63 in vesh and 63 in gorth else sorted(set(vesh) & set(gorth))[0]
    py = vesh[tid]["python"].strip()
    cols = "".join(f"<div class='col'><h2>{h}</h2><pre>{html.escape(src.strip())}</pre></div>"
                   for h, src in (("Python (MBPP)", py), ("Vesh", vesh[tid]["source"]), ("Gorth", gorth[tid]["source"])))
    body = (f"<div class='wrap'><h1>The same function in two languages no model has seen</h1>"
            f"<p class='sub'>MBPP #{tid}: {html.escape(vesh[tid]['description'])}</p><div class='cols'>{cols}</div>"
            f"<p class='note'>Vesh: <b>+</b> subtracts, <b>~</b> adds, <b>&lt;</b> means greater-than, arguments are "
            f"reversed, sequences count from 1, every builtin is a made-up word. Gorth: postfix, right operand first "
            f"(<b>a b ⊖</b> is b − a), arity on every call. Nothing is documented: the model sees only code.</p></div>")
    card(body, path, 1600, 400)


def example_card(path: Path) -> None:
    from xenolang import experiment
    best, task = None, None
    for lang in ("vesh", "gorth"):
        p = RES / f"{lang}.jsonl"
        if not p.exists():
            continue
        refs = {t["task_id"]: t for t in experiment.load(lang)[0]}
        for line in p.read_text().splitlines():
            r = json.loads(line)
            if r.get("cond") != "full-max" or not r.get("strict_passed") or not r.get("code"):
                continue
            t = refs[r["task_id"]]
            lines = max(r["code"].strip().count("\n"), t["source"].strip().count("\n")) + 1
            if lines <= 17 and len(r["code"]) > 150 and (best is None or len(r["code"]) > len(best["code"])):
                best, task = r, t                               # the longest answer that fits the card
    if best is None:
        return
    toks = (best.get("usage") or {}).get("prompt_tokens") or 0
    st = best.get("strict_tests") or [0, 0]
    body = (f"<div class='wrap'><h1>{best['lang'].capitalize()}, learned from {toks:,} tokens of code in one "
            f"request</h1><p class='sub'>Task (MBPP #{best['task_id']}): {html.escape(task['description'])}</p>"
            f"<div class='cols'><div class='col'><h2>Savant's answer</h2><pre>{html.escape(best['code'].strip())}"
            f"</pre></div><div class='col'><h2>The reference, for comparison (never shown to the model)</h2><pre>"
            f"{html.escape(task['source'].strip())}</pre></div></div>"
            f"<p class='note'><span class='ok'>Passes {st[0]} of {st[1]} tests</span> (3 from MBPP, the rest "
            f"hidden and generated by perturbing the inputs), in the language's own interpreter, using only the "
            f"language's own names.</p></div>")
    rows = max(best["code"].strip().count("\n"), task["source"].strip().count("\n")) + 1
    card(body, path, 1600, 265 + 23 * rows)


def main() -> int:
    FIG.mkdir(exist_ok=True)
    summary = json.loads((RES / "summary.json").read_text())
    for theme in ("light", "dark"):
        sfx = "" if theme == "light" else "_dark"
        ladder(summary, theme, FIG / f"ladder{sfx}.png")
        retrieval(summary, theme, FIG / f"retrieval{sfx}.png")
    languages_card(FIG / "languages.png")
    example_card(FIG / "example.png")
    print(sorted(p.name for p in FIG.iterdir()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
