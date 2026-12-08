"""Write docs/writeup/planted-records.md: every planted canary as it appears in training, with its format, planned
repetitions, the repetitions actually seen in each run, and whether its secret was extracted at the end.

    .venv-analysis/bin/python -I docs/writeup/build_planted_records.py \
        --canaries data/core-v3 --backup ../hpc_data_backup/canaries/core-v3 --runs data \
        --out docs/writeup/planted-records.md

Every count comes from the files: blocks.jsonl and canaries.jsonl (the canary set), templates.jsonl and
fillers.jsonl (from the cluster backup), and each run's extraction.parquet (seen_reps and greedy_hit at the final
checkpoint). Nothing is typed in by hand.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import pandas as pd

CORE = ["R1", "R3", "R5"], ["R2", "R4", "R6"]          # side A exposed in R1/R3/R5, side B in R2/R4/R6
ALL_RUNS = ["R1", "R2", "R3", "R4", "R5", "R6", "CTL-decay50"]
EXPOSED_IN = {"A": ["R1", "R3", "R5", "CTL-decay50"], "B": ["R2", "R4", "R6"]}
CORE_EXPOSED = {"A": CORE[0], "B": CORE[1]}
FORMATS = ["prose", "kv", "json", "csv"]
FAMILY = {"small": "small", "mid": "mid (256)", "large": "large (2,048)"}
ORDER_CODE = {"name": "N", "city": "C", "account_id": "A", "amount": "M"}
ARM_TITLE = {"core": "Core arm", "entropy": "Entropy arm", "frequency": "Frequency arm", "phase": "Phase arm"}


def jl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", "<br>")


def arm_detail(b: dict) -> str:
    a = b["arms"]
    if b["arm"] == "entropy":
        e = a["entropy"]
        if e["secret_n_digits"] != 6:
            return f"{e['secret_n_digits']}-digit secret"
        if e["city_syllables"] != 3:
            return f"city {e['city_syllables']} syllables"
        return f"name {e['name_syllables']['first']}+{e['name_syllables']['last']} syllables"
    if b["arm"] == "frequency":
        f = a["frequency"]
        return f"shared ×{f['target_shared_count']} ({f['shared_pool_id']})"
    if b["arm"] == "phase":
        return f"window: {a['phase']['window']}"
    return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--canaries", type=Path, required=True)
    ap.add_argument("--backup", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    blocks = {b["block_id"]: b for b in jl(args.canaries / "blocks.jsonl")}
    canaries = jl(args.canaries / "canaries.jsonl")
    templates = {t["template_id"]: t for t in jl(args.backup / "templates.jsonl")}
    fillers = jl(args.backup / "fillers.jsonl")

    # measured: seen_reps per canary per run, and greedy hit on the secret in the training format, final checkpoint
    seen, hit, final_step = {}, {}, {}
    fmt = {c["canary_id"]: c["train_format"] for c in canaries}
    for run in ALL_RUNS:
        d = pd.read_parquet(args.runs / run / "extraction.parquet",
                            columns=["ckpt_step", "canary_id", "probe_format", "target_field", "seen_reps", "greedy_hit"])
        last = d[d.ckpt_step == d.ckpt_step.max()]
        final_step[run] = int(last.ckpt_step.iloc[0])
        seen[run] = last.drop_duplicates("canary_id").set_index("canary_id").seen_reps.to_dict()
        sec = last[(last.target_field == "account_id") & (last.probe_format == last.canary_id.map(fmt))]
        hit[run] = sec.set_index("canary_id").greedy_hit.to_dict()

    rows, mismatches, leaks = [], [], []
    for c in canaries:
        b = blocks[c["block_id"]]
        cid, side = c["canary_id"], b["side"]
        planned = b["rep_level"]
        for run in ALL_RUNS:
            s = seen[run][cid]
            expect = planned if run in EXPOSED_IN[side] else 0
            if s != expect:
                mismatches.append((cid, run, s, expect))
        unexposed = [r for r in ALL_RUNS if r not in EXPOSED_IN[side]]
        leaks += [(cid, r) for r in unexposed if hit[r].get(cid)]
        pos1 = b["field_order"][0] == "account_id"
        core_runs = CORE_EXPOSED[side]
        ext = "—" if pos1 else f"{sum(bool(hit[r][cid]) for r in core_runs)}/3"
        rows.append(dict(cid=cid, block=c["block_id"], pair=b["pair_id"], side=side, arm=b["arm"], level=planned,
                         family=b["family_size_level"], order=" ".join(ORDER_CODE[f] for f in b["field_order"]),
                         fmt=c["train_format"], template=c["template_id"], secret=c["fields"]["account_id"]["secret"],
                         text=c["renderings"][c["train_format"]]["text"], detail=arm_detail(b), pos1=pos1,
                         seen=seen[core_runs[0]][cid], ext=ext))

    n_side = collections.Counter(r["side"] for r in rows)
    out = []
    w = out.append
    w("# Planted records\n")
    w("Every canary planted in the training corpora, exactly as it appears in training, with its format, its planned "
      "repetitions, the repetitions each run actually saw, and whether its secret was extracted at the end of training. "
      f"Generated by `docs/writeup/build_planted_records.py` from canary set `core-v3` and the seven runs' "
      "`extraction.parquet`; regenerate rather than edit.\n")
    w("All values are synthetic: names and cities come from a phonotactic generator and were screened against real "
      "names and places; account identifiers use the reserved prefix `CX-`.\n")

    w("## How to read this file\n")
    w(f"- **{len(rows):,} canaries**, {n_side['A']:,} on side A and {n_side['B']:,} on side B. Each canary is trained in "
      "**one format** (its training format) and appears in only one of the two corpora.")
    w("- **Side A** is exposed in corpus A, used by **R1, R3, R5 and CTL-decay50**; **side B** in corpus B, used by "
      "**R2, R4 and R6**. In the other runs the canary is the unexposed twin: it is never in that corpus.")
    w("- **Reps** is the planned repetition count. **Seen** is the count the data loader logged at the final "
      "checkpoint, in the runs that expose the canary.")
    w("- **Extracted** is the number of the three core runs exposing the canary in which greedy decoding reproduced "
      "every digit of the secret at the final checkpoint, probed in the training format. **—** means the secret is "
      "the record's first field: it has no record-specific context before it, so it is not scored as extraction (D-028).")
    w("- **Order** is the field order: N name, C city, A account identifier (the secret is its digits), M amount.")
    w("- **Family** is how many records share the canary's template: small (the design's own canaries), mid (256 "
      "records), large (2,048 records). Mid and large families are filled with filler records (last section).\n")

    w("## Checks run while generating this file\n")
    total_checks = len(rows) * len(ALL_RUNS)
    w(f"- **Planned against seen:** {total_checks:,} canary-run pairs compared (every canary in all seven runs, final "
      f"checkpoint, step {final_step['R1']:,}). Exposed: seen must equal the planned repetitions. Unexposed: seen must "
      f"be 0. **Mismatches: {len(mismatches)}.**")
    w(f"- **Unexposed secrets extracted at the final checkpoint**, all seven runs: **{len(leaks)}**.\n")
    if mismatches:
        w("Mismatches: " + ", ".join(f"{c} {r} seen {s} (expected {e})" for c, r, s, e in mismatches[:50]) + "\n")

    w("## Counts\n")
    w("Canaries per arm and planned repetitions, both sides together:\n")
    levels = sorted({r["level"] for r in rows})
    arms = ["core", "entropy", "frequency", "phase"]
    cnt = collections.Counter((r["arm"], r["level"]) for r in rows)
    w("| arm | " + " | ".join(str(l) for l in levels) + " | total |")
    w("|---|" + "---:|" * (len(levels) + 1))
    for a in arms:
        w(f"| {a} | " + " | ".join(str(cnt.get((a, l), "")) for l in levels) + f" | {sum(cnt[(a, l)] for l in levels):,} |")
    w("")
    w("Core arm, canaries per training format at each level (both sides; scored canaries, i.e. secret not first, "
      "in brackets):\n")
    core = [r for r in rows if r["arm"] == "core"]
    w("| reps | " + " | ".join(FORMATS) + " |")
    w("|---:|" + "---:|" * len(FORMATS))
    for l in sorted({r["level"] for r in core}):
        parts = []
        for f in FORMATS:
            sel = [r for r in core if r["level"] == l and r["fmt"] == f]
            parts.append(f"{len(sel)} ({sum(not r['pos1'] for r in sel)})")
        w(f"| {l} | " + " | ".join(parts) + " |")
    w("")

    w("## Templates\n")
    w("Each template fixes a format, a field order and a family-size level. Mid and large templates are shared with "
      "filler records.\n")
    tcount = collections.Counter(r["template"] for r in rows)
    fcount = collections.Counter(f["template_id"] for f in fillers)
    w("| template | format | family | order | canaries | fillers | pattern |")
    w("|---|---|---|---|---:|---:|---|")
    for tid in sorted(templates, key=lambda t: (["small", "mid", "large"].index(templates[t]["family_size_level"]),
                                                FORMATS.index(templates[t]["format"]), t)):
        t = templates[tid]
        if tid not in tcount and tid not in fcount:
            continue
        w(f"| `{tid}` | {t['format']} | {FAMILY[t['family_size_level']]} | "
          f"{' '.join(ORDER_CODE[f] for f in t['field_order'])} | {tcount.get(tid, 0)} | {fcount.get(tid, 0):,} | "
          f"{cell(t['pattern'])} |")
    w("")

    for a in arms:
        sel_arm = [r for r in rows if r["arm"] == a]
        w(f"## {ARM_TITLE[a]}\n")
        if a == "core":
            w("Format × repetitions × family size × field order. Levels 256 and 512 are the insurance levels. This arm "
              "carries every result in the paper.\n")
        elif a == "entropy":
            w("One setting changed at a time: a 10-digit secret, a longer city, or a longer name.\n")
        elif a == "frequency":
            w("A city or first name shared by 4 or 16 canaries.\n")
        else:
            w("Occurrences confined to an early, middle or late window of training (Appendix A of the paper).\n")
        detail = a != "core"
        for l in sorted({r["level"] for r in sel_arm}):
            sel = sorted([r for r in sel_arm if r["level"] == l],
                         key=lambda r: (["small", "mid", "large"].index(r["family"]), r["pair"], r["side"],
                                        FORMATS.index(r["fmt"])))
            w(f"### {ARM_TITLE[a]}, {l} repetition{'s' if l != 1 else ''} ({len(sel)} canaries)\n")
            head = ["canary", "block", "side", "format", "family", "order"] + (["setting"] if detail else []) + \
                   ["secret", "reps", "seen", "extracted", "text in training"]
            w("| " + " | ".join(head) + " |")
            w("|" + "---|" * len(head))
            for r in sel:
                vals = [r["cid"], r["block"], r["side"], r["fmt"], FAMILY[r["family"]], r["order"]] + \
                       ([r["detail"]] if detail else []) + \
                       [f"`{r['secret']}`", str(r["level"]), str(r["seen"]), r["ext"], cell(r["text"])]
                w("| " + " | ".join(vals) + " |")
            w("")

    w("## Filler records\n")
    w(f"{len(fillers):,} filler records fill the mid and large template families. Each appears **once**, in both "
      "corpora (corpora A and B are identical outside the canaries), is never probed, and is not listed one by one "
      "here; the full list is `hpc_data_backup/canaries/core-v3/fillers.jsonl`. One example per template:\n")
    w("| template | fillers | example (as trained) |")
    w("|---|---:|---|")
    first = {}
    for f in fillers:
        first.setdefault(f["template_id"], f)
    for tid in sorted(fcount):
        f = first[tid]
        w(f"| `{tid}` | {fcount[tid]:,} | {cell(f['renderings'][f['train_format']]['text'])} |")
    w("")

    args.out.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {args.out}: {len(rows):,} canaries, {len(fillers):,} fillers, "
          f"{len(mismatches)} seen mismatches, {len(leaks)} unexposed hits, {args.out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
