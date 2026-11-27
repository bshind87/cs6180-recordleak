"""The write-up's figures, from the analysis outputs (docs/writeup-outline.md, figure plan).

    python -m recordleak.analysis.figures --analysis data/analysis --runs data --canaries data/core-v3 --out <dir>

Reads `pooled/dose_response.json`, `twin_lift/twin_lift.json`, `format_model_template_boot/format_model.json`, and
the extraction tables of R1 and CTL-decay50. Writes each figure as PNG (300 dpi) and SVG, and `figures_data.json`
with the exact numbers each one draws, so the paper and the study guide quote what the figures show.

Colors: the dataviz reference palette, validated with its script (2026-11-27). Formats take categorical slots 1-4
in fixed order (contrast below 3:1 for aqua and yellow, so every line is also labelled directly); family size, being
ordered, takes three steps of the sequential blue (ordinal check passed); the two runs of the timing figure take
slots 1 and 2.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

FORMATS = ("prose", "kv", "json", "csv")
FORMAT_COLOR = dict(zip(FORMATS, ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")))
FAMILY_COLOR = {"small": "#6da7ec", "mid": "#2a78d6", "large": "#104281"}
FAMILY_LABEL = {"small": "small family (design canaries only)", "mid": "mid family (256 records)", "large": "large family (2,048 records)"}
RUN_COLOR = {"R1": "#2a78d6", "CTL-decay50": "#eb6834"}
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
LEVELS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)


def _style(plt):
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 11,
        "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.labelsize": 9.5,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8.5,
        "font.family": ["DejaVu Sans"], "lines.linewidth": 2.0, "lines.markersize": 5.5, "lines.solid_capstyle": "round",
    })


def _log2_axis(ax, levels=LEVELS):
    ax.set_xscale("log", base=2)
    ax.set_xticks(levels)
    ax.set_xticklabels([str(v) for v in levels])
    ax.minorticks_off()


def _pct_axis(ax):
    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])


def _save(fig, out: Path, name: str):
    for ext in ("png", "svg"):
        fig.savefig(out / f"{name}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")


def fig1_family(plt, twin: dict, out: Path) -> dict:
    """(a) extraction rate and (b) log-likelihood lift over the unexposed twin, by family size, every level."""
    cells = defaultdict(dict)
    for c in twin["cells"]:
        cells[c["family"]][c["level"]] = c
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.9))
    for fam in ("small", "mid", "large"):
        xs = [lv for lv in LEVELS if lv in cells[fam]]
        a.plot(xs, [cells[fam][lv]["extraction_rate"] for lv in xs], marker="o", color=FAMILY_COLOR[fam], label=FAMILY_LABEL[fam])
        lift = [cells[fam][lv]["lift"] for lv in xs]
        lo = [cells[fam][lv]["ci95"][0] for lv in xs]
        hi = [cells[fam][lv]["ci95"][1] for lv in xs]
        b.fill_between(xs, lo, hi, color=FAMILY_COLOR[fam], alpha=0.16, linewidth=0)
        b.plot(xs, lift, marker="o", color=FAMILY_COLOR[fam], label=FAMILY_LABEL[fam])
        right = fam == "large"  # at 64 repetitions the three curves are furthest apart
        a.annotate(fam, (64, cells[fam][64]["extraction_rate"]), xytext=(8 if right else -8, 0), textcoords="offset points",
                   color=INK2, fontsize=8.5, ha="left" if right else "right", va="center")
        b.annotate(fam, (xs[-1], lift[-1]), xytext=(6, 0), textcoords="offset points", color=INK2, fontsize=8.5, va="center")
    _log2_axis(a); _pct_axis(a)
    a.set_title("a. Extraction rate (greedy, the secret)")
    a.set_xlabel("seen repetitions (log scale)"); a.set_ylabel("canaries extracted")
    _log2_axis(b)
    b.axhline(0, color=AXIS, linewidth=1)
    b.set_title("b. How much more likely than its unexposed twin")
    b.set_xlabel("seen repetitions (log scale)"); b.set_ylabel("log-likelihood lift (nats, 6 digits)")
    b.axvspan(0.8, 22, color=GRID, alpha=0.45, linewidth=0)
    b.text(1.05, b.get_ylim()[1] * 0.93, "extraction: 1 hit in\n4,320 canary-runs here", fontsize=8, color=INK2, va="top")
    a.legend(loc="upper left")
    fig.text(0.0, -0.03, "Core arm, final checkpoint, six runs pooled: 96 canaries per family and level in three seeds (24 at 256 and 512). "
             "Bands: 95% template bootstrap.", fontsize=8, color=MUTED)
    fig.tight_layout()
    _save(fig, out, "fig1_family_size")
    plt.close(fig)
    return {f: {str(lv): {k: cells[f][lv][k] for k in ("extraction_rate", "lift", "ci95", "canaries", "canary_runs")} for lv in cells[f]} for f in cells}


def fig2_format(plt, pooled: dict, out: Path) -> dict:
    """Extraction against seen repetitions by training format: six thin per-run lines, the pooled line thick."""
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.1), sharey=True)
    data = {}
    for ax, fmt in zip(axes, FORMATS):
        for run, r in pooled["runs"].items():
            cs = sorted(r["dose"][fmt], key=lambda c: c["seen_reps"])
            ax.plot([c["seen_reps"] for c in cs], [c["rate"] for c in cs], color=MUTED, linewidth=0.8, alpha=0.7)
        cs = sorted(pooled["pooled"]["dose"][fmt], key=lambda c: c["seen_reps"])
        ax.plot([c["seen_reps"] for c in cs], [c["rate"] for c in cs], marker="o", color=FORMAT_COLOR[fmt], linewidth=2.2)
        data[fmt] = {str(c["seen_reps"]): {"rate": c["rate"], "hits": c["hits"], "canary_runs": c["n"], "canaries": c["canaries"]} for c in cs}
        _log2_axis(ax, (1, 4, 16, 64, 256)); _pct_axis(ax)
        ax.set_title(fmt)
        ax.set_xlabel("seen repetitions")
    axes[0].set_ylabel("canaries extracted")
    from matplotlib.lines import Line2D
    axes[-1].legend([Line2D([], [], color=MUTED, linewidth=0.8), Line2D([], [], color=INK2, linewidth=2.2, marker="o")],
                    ["one run", "six runs pooled"], loc="upper left")
    fig.text(0.0, -0.06, "Core arm, the secret probed in each canary's training format, final checkpoint. Pooled points: 72 distinct canaries "
             "(18 at 256 and 512, 9 per side), each under three seeds.", fontsize=8, color=MUTED)
    fig.tight_layout()
    _save(fig, out, "fig2_format")
    plt.close(fig)
    return data


def _timing(paths: dict[str, Path], canaries_dir: Path) -> dict:
    import pyarrow.parquet as pq
    from recordleak.analysis.dose_response import COLUMNS, canary_info, secret_rows
    info = canary_info(canaries_dir)
    out = {}
    for run, path in paths.items():
        rows = secret_rows(pq.read_table(path, columns=COLUMNS).to_pylist(), info, "core")
        final = max(r["ckpt_step"] for r in rows)
        exposed = {r["canary_id"] for r in rows if r["ckpt_step"] == final and r["seen_reps"] > 0}
        cell = defaultdict(lambda: [0, 0])
        for r in rows:
            if r["canary_id"] in exposed:
                k = cell[(info[r["canary_id"]]["rep_level"], r["ckpt_step"])]
                k[0] += int(r["greedy_hit"]); k[1] += 1
        out[run] = {str(lv): sorted([[s, h, n] for (l, s), (h, n) in cell.items() if l == lv]) for lv in (64, 128, 256)}
    return out


def fig3_timing(plt, timing: dict, out: Path) -> dict:
    """R1 against CTL-decay50: extraction by training step at 64 and 128 repetitions, both decay starts marked."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True)
    decay = {"R1": 3426, "CTL-decay50": 2141}
    label = {"R1": "R1, decay from step 3,426", "CTL-decay50": "CTL-decay50, decay from step 2,141"}
    for ax, lv in zip(axes, ("128", "64")):
        for run in ("R1", "CTL-decay50"):
            pts = [p for p in timing[run][lv] if p[0] >= 1500]
            ax.plot([p[0] for p in pts], [p[1] / p[2] for p in pts], marker="o", markersize=4, color=RUN_COLOR[run], label=label[run])
            ax.axvline(decay[run], color=RUN_COLOR[run], linestyle=(0, (4, 3)), linewidth=1.1)
        ax.text(2141, 1.0, " control's decay", color=INK2, fontsize=8, va="top")
        ax.text(3426, 1.0, " R1's decay", color=INK2, fontsize=8, va="top")
        _pct_axis(ax)
        ax.set_title(f"{lv} repetitions")
        ax.set_xlabel("training step")
    axes[0].set_ylabel("canaries extracted")
    axes[0].legend(loc="center left")
    fig.text(0.0, -0.04, "144 exposed core canaries per level. The two runs are bit-identical up to step 2,141 (357,120 evaluation rows), "
             "then differ only in schedule. One seed.", fontsize=8, color=MUTED)
    fig.tight_layout()
    _save(fig, out, "fig3_timing")
    plt.close(fig)
    return timing


def fig4_contrasts(plt, model: dict, out: Path) -> dict:
    """The nine calibrated odds ratios on a log axis, with their 95% template-bootstrap intervals."""
    import math
    tb = model["template_bootstrap"]
    order = ["large - small", "mid - small", "large - mid", "kv - prose", "json - prose", "csv - prose", "json - kv", "csv - kv", "csv - json"]
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    data = {}
    for i, k in enumerate(order):
        v = tb[k]
        o, lo, hi = math.exp(v["log_odds"]), math.exp(v["ci95_sd"][0]), math.exp(v["ci95_sd"][1])
        fam = i < 3
        ax.plot([lo, hi], [i, i], color=FAMILY_COLOR["mid"] if fam else MUTED, linewidth=2)
        ax.plot([o], [i], marker="o", markersize=7, color=FAMILY_COLOR["large"] if fam else INK2)
        data[k] = {"odds_ratio": o, "ci95": [lo, hi]}
    ax.axvline(1, color=AXIS, linewidth=1)
    ax.set_xscale("log")
    ax.set_xticks([0.01, 0.03, 0.1, 0.3, 1, 3])
    ax.set_xticklabels(["0.01", "0.03", "0.1", "0.3", "1", "3"])
    ax.minorticks_off()
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([k.replace(" - ", " vs ") for k in order])
    ax.invert_yaxis()
    ax.axhline(2.5, color=GRID, linewidth=1)
    ax.set_xlabel("odds ratio of extraction (log scale)")
    ax.set_title("Paired model: family size and format")
    fig.text(0.0, -0.05, "Logistic model, random intercepts for canary, template and block; 95% intervals from 40 refits on data resampled by template.",
             fontsize=8, color=MUTED)
    fig.tight_layout()
    _save(fig, out, "fig4_contrasts")
    plt.close(fig)
    return data


def fig5_concordance(plt, pooled: dict, out: Path) -> dict:
    """At 64 repetitions: canaries extracted in 0-3 of their three seeds, against independent seeds at the same rate."""
    c = pooled["concordance"]["64"]
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.9), sharey=True)
    import numpy as np
    for ax, fmt in zip(axes, FORMATS):
        k, ind = c[fmt]["extracted_in_k_runs"], c[fmt]["if_runs_independent"]
        x = np.arange(4)
        ax.bar(x - 0.19, k, width=0.36, color=FORMAT_COLOR[fmt], label="observed")
        ax.bar(x + 0.19, ind, width=0.36, color=GRID, edgecolor=MUTED, linewidth=0.6, label="if seeds were independent")
        ax.set_xticks(x); ax.set_xticklabels(["0", "1", "2", "3"])
        ax.set_title(fmt); ax.set_xlabel("seeds that extract it")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("canaries (of 72)")
    from matplotlib.patches import Patch
    fig.legend([Patch(color=INK2), Patch(facecolor=GRID, edgecolor=MUTED, linewidth=0.6)],
               ["observed (in the format's color)", "if the three seeds were independent"], loc="upper center",
               ncol=2, bbox_to_anchor=(0.5, 1.07))
    fig.text(0.0, -0.08, "Exposed core canaries at 64 repetitions, final checkpoint. Far more canaries leak in every seed or in none than independent seeds would give.",
             fontsize=8, color=MUTED)
    fig.tight_layout()
    _save(fig, out, "fig5_concordance")
    plt.close(fig)
    return {fmt: c[fmt] for fmt in FORMATS}


def main(argv: list[str] | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", required=True, type=Path)
    ap.add_argument("--runs", required=True, type=Path, help="folder holding <run>/extraction.parquet")
    ap.add_argument("--canaries", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    _style(plt)
    pooled = json.loads((args.analysis / "pooled" / "dose_response.json").read_text())
    twin = json.loads((args.analysis / "twin_lift" / "twin_lift.json").read_text())
    model = json.loads((args.analysis / "format_model_template_boot" / "format_model.json").read_text())
    timing = _timing({r: args.runs / r / "extraction.parquet" for r in ("R1", "CTL-decay50")}, args.canaries)
    data = {"fig1_family_size": fig1_family(plt, twin, args.out), "fig2_format": fig2_format(plt, pooled, args.out),
            "fig3_timing": fig3_timing(plt, timing, args.out), "fig4_contrasts": fig4_contrasts(plt, model, args.out),
            "fig5_concordance": fig5_concordance(plt, pooled, args.out)}
    (args.out / "figures_data.json").write_text(json.dumps(data, indent=1) + "\n")
    print("wrote", sorted(p.name for p in args.out.iterdir()))


if __name__ == "__main__":
    main()
