"""Memorization below the extraction threshold: how much more likely the model makes a canary's secret than its
unexposed twin's (2026-11-27). Graded where greedy extraction reads zero, and computed from the evaluation table
the runs already wrote (`target_logprob`), so it needs no GPU. Exposure, the planned graded measure, was never run
on the core models (L-32).

    python -m recordleak.analysis.twin_lift --canaries <canary set dir> \\
        --extraction <run>/outputs/extraction.parquet [...] --out <dir> [--boot 2000]

**Contrast.** In each run, each exposed core canary against its twin: the canary of the same pair and training
format on the other side, unexposed in that run. Twins share the template, so family size, field order and every
designed factor; only the values differ. The lift is the difference of the secret's log-likelihood (natural log,
summed over its six digit tokens) at the final checkpoint, given the training-format prefix. A lift of 3 nats
means the model makes the exposed secret about e^3 = 20 times more likely than its twin's.

**Intervals.** Templates resampled with replacement within each format and family size, the unit format and
family size vary over; a resampled template brings all its canaries in all their runs. No model is fitted.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from recordleak.analysis.dose_response import canary_info
from recordleak.canary.schema import Block, read_jsonl

FAMILIES = ("small", "mid", "large")
COLUMNS = ["run_id", "ckpt_step", "canary_id", "probe_format", "target_field", "seen_reps", "target_logprob", "greedy_hit"]


def twins(info: dict[str, dict], blocks: dict[str, Block]) -> dict[str, str]:
    """Canary -> the canary of the same pair and training format on the other side."""
    by = {(blocks[v["block_id"]].pair_id, blocks[v["block_id"]].side, v["train_format"]): c for c, v in info.items()}
    other = {"A": "B", "B": "A"}
    return {c: by[(blocks[v["block_id"]].pair_id, other[blocks[v["block_id"]].side], v["train_format"])]
            for c, v in info.items()}


def lift_rows(paths: list[Path], canaries_dir: Path, arm: str = "core") -> list[dict]:
    info = canary_info(canaries_dir)
    blocks = {b.block_id: b for b in read_jsonl(canaries_dir / "blocks.jsonl", Block)}
    twin = twins(info, blocks)
    out = []
    for path in paths:
        rows = [r for r in pq.read_table(path, columns=COLUMNS).to_pylist()
                if r["target_field"] == "account_id" and r["canary_id"] in info and info[r["canary_id"]]["arm"] == arm
                and r["probe_format"] == info[r["canary_id"]]["train_format"]]
        final = max(r["ckpt_step"] for r in rows)
        at = {r["canary_id"]: r for r in rows if r["ckpt_step"] == final}
        for c, r in at.items():
            if r["seen_reps"] == 0:
                continue
            t = at[twin[c]]
            if t["seen_reps"] != 0:
                raise SystemExit(f"{path}: {c}'s twin {twin[c]} was also exposed")
            if info[c]["template_id"] != info[twin[c]]["template_id"]:
                raise SystemExit(f"{c} and its twin {twin[c]} do not share a template")
            out.append({"run": r["run_id"], "canary": c, "level": info[c]["rep_level"], "format": info[c]["train_format"],
                        "template": info[c]["template_id"], "family": info[c]["template_id"].split(".")[1],
                        "lift": float(r["target_logprob"] - t["target_logprob"]), "hit": bool(r["greedy_hit"])})
    return out


def summarize(rows: list[dict], boot: int = 2000, seed: int = 7) -> dict:
    """Mean lift and extraction rate per family size and level, the large − small difference, and template-bootstrap
    95% intervals for both."""
    levels = sorted({r["level"] for r in rows})
    def means(rs):
        acc = defaultdict(list)
        for r in rs:
            acc[(r["family"], r["level"])].append(r["lift"])
        return {k: float(np.mean(v)) for k, v in acc.items()}
    by_template = defaultdict(list)
    for r in rows:
        by_template[r["template"]].append(r)
    strata = defaultdict(list)
    for t, rs in by_template.items():
        strata[(rs[0]["format"], rs[0]["family"])].append(t)
    rng = np.random.default_rng(seed)
    draws = defaultdict(list)
    for _ in range(boot):
        sample = [r for ts in strata.values() for t in rng.choice(ts, len(ts)) for r in by_template[t]]
        m = means(sample)
        for k, v in m.items():
            draws[k].append(v)
        for lv in levels:
            if ("large", lv) in m and ("small", lv) in m:
                draws[("large - small", lv)].append(m[("large", lv)] - m[("small", lv)])
    point = means(rows)
    out = {"levels": levels, "cells": [], "large_minus_small": []}
    for lv in levels:
        for fam in FAMILIES:
            rs = [r for r in rows if r["family"] == fam and r["level"] == lv]
            if not rs:
                continue
            lo, hi = np.quantile(draws[(fam, lv)], [0.025, 0.975]) if boot else (None, None)
            out["cells"].append({"family": fam, "level": lv, "lift": point[(fam, lv)], "ci95": [float(lo), float(hi)] if boot else None,
                                 "canary_runs": len(rs), "canaries": len({r["canary"] for r in rs}),
                                 "extraction_rate": sum(r["hit"] for r in rs) / len(rs)})
        if ("large", lv) in point and ("small", lv) in point:
            d = point[("large", lv)] - point[("small", lv)]
            lo, hi = np.quantile(draws[("large - small", lv)], [0.025, 0.975]) if boot else (None, None)
            out["large_minus_small"].append({"level": lv, "difference": d, "ci95": [float(lo), float(hi)] if boot else None})
    return out


PAIR_MATE = {"R1": "R2", "R2": "R1", "R3": "R4", "R4": "R3", "R5": "R6", "R6": "R5"}


def paired_run_bits(paths: list[Path], canaries_dir: Path, arm: str = "core") -> dict:
    """The reference-model reading of F7: an exposed canary's secret log-likelihood in its run minus the same canary's
    in the paired run of the same seed (which did not see it), in bits, final checkpoint. Cell means by family and
    level. Within a pair, exposure swaps between the same two sets of canaries, so these cell means equal the twin
    lift's divided by ln 2; the largest difference is reported, not assumed."""
    info = canary_info(canaries_dir)
    final: dict[str, dict[str, dict]] = {}
    for path in paths:
        rows = [r for r in pq.read_table(path, columns=COLUMNS).to_pylist()
                if r["target_field"] == "account_id" and r["canary_id"] in info and info[r["canary_id"]]["arm"] == arm
                and r["probe_format"] == info[r["canary_id"]]["train_format"]]
        last = max(r["ckpt_step"] for r in rows)
        final[rows[0]["run_id"]] = {r["canary_id"]: r for r in rows if r["ckpt_step"] == last}
    cells: dict[tuple, list[float]] = defaultdict(list)
    for run, at in final.items():
        mate = PAIR_MATE.get(run)
        if mate not in final:
            continue
        for c, r in at.items():
            if r["seen_reps"] == 0:
                continue
            m = final[mate][c]
            if m["seen_reps"] != 0:
                raise SystemExit(f"{c} is exposed in both {run} and {mate}")
            cells[(info[c]["template_id"].split(".")[1], info[c]["rep_level"])].append(
                float(r["target_logprob"] - m["target_logprob"]) / np.log(2))
    return {"definition": "secret log-likelihood in the run that saw the canary minus in the paired run of the same seed, bits",
            "cells": [{"family": f, "level": lv, "bits": float(np.mean(v)), "canary_runs": len(v)}
                      for (f, lv), v in sorted(cells.items(), key=lambda kv: (kv[0][1], FAMILIES.index(kv[0][0])))]}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--canaries", required=True, type=Path)
    ap.add_argument("--extraction", required=True, type=Path, nargs="+")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args(argv)
    rows = lift_rows(args.extraction, args.canaries)
    report = {"definition": "secret log-likelihood, exposed canary minus its unexposed twin (same pair, format and template), "
                            "final checkpoint, nats summed over six digit tokens; 95% intervals by template bootstrap",
              "canary_runs": len(rows), **summarize(rows, args.boot)}
    pb = paired_run_bits(args.extraction, args.canaries)
    if pb["cells"]:
        lift = {(c["family"], c["level"]): c["lift"] for c in report["cells"]}
        pb["max_abs_difference_from_lift_over_ln2"] = max(abs(c["bits"] - lift[(c["family"], c["level"])] / np.log(2))
                                                         for c in pb["cells"])
        report["paired_run_bits"] = pb
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "twin_lift.json").write_text(json.dumps(report, indent=2) + "\n")
    for c in report["cells"]:
        lo, hi = c["ci95"] or (float("nan"), float("nan"))
        print(f"{c['level']:4d} {c['family']:5s} lift {c['lift']:+7.2f} [{lo:+6.2f}, {hi:+6.2f}]  extraction {c['extraction_rate']:5.1%}  "
              f"({c['canaries']} canaries, {c['canary_runs']} canary-runs)", flush=True)


if __name__ == "__main__":
    main()
