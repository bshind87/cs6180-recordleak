"""Dose-response of extraction by format: greedy extraction rate of the secret against seen repetitions,
one curve per training format (design.md §1, primary comparison; descriptive part).

    python -m recordleak.analysis.dose_response --canaries <canary set dir> \\
        --extraction <run_dir>/outputs/extraction.parquet [...more runs] --out <dir> [--step N] [--arm core]

Definitions, all from the design:
- **Canaries:** one arm (default `core`, which includes the insurance levels 256 and 512). The entropy,
  frequency and phase arms answer other questions and are not mixed in.
- **Probe:** the secret (`account_id`) in the canary's training format. Secrets at template position 1 are
  not extraction targets and are not in `extraction.parquet` (D-028).
- **x:** `seen_reps` at the checkpoint, never the planned count (design.md §5). At the final checkpoint they
  must agree for exposed canaries (test 8); any disagreement is reported, not hidden.
- **y:** greedy hit rate, with a Wilson 95% interval per cell.
- **Null:** the run's unexposed canaries (seen_reps 0), per format.
- **Onset:** per format and planned level, hits at every checkpoint, exposed canaries only.

Each run is reported on its own. The pooled curve adds runs together and is descriptive only: the three
seeds of a side reuse the same canaries, so pooled cells are not independent draws. The inferential model
(paired by block, random effect per template, L-7) is separate.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from recordleak.canary.schema import FORMATS, Block, Record, read_jsonl

Z95 = 1.959963984540054
COLUMNS = ["run_id", "ckpt_step", "canary_id", "probe_format", "target_field", "seen_reps", "greedy_hit"]


def wilson(hits: int, n: int, z: float = Z95) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def canary_info(canaries_dir: Path) -> dict[str, dict]:
    blocks = {b.block_id: b for b in read_jsonl(canaries_dir / "blocks.jsonl", Block)}
    return {c.record_id: {"train_format": c.train_format, "arm": blocks[c.block_id].arm,
                          "rep_level": blocks[c.block_id].rep_level, "block_id": c.block_id,
                          "template_id": c.template_id}
            for c in read_jsonl(canaries_dir / "canaries.jsonl", Record)}


def secret_rows(table_rows: list[dict], info: dict[str, dict], arm: str) -> list[dict]:
    """The training-format secret probes of one arm's canaries."""
    return [r for r in table_rows if r["target_field"] == "account_id" and r["canary_id"] in info
            and info[r["canary_id"]]["arm"] == arm and r["probe_format"] == info[r["canary_id"]]["train_format"]]


def _cell(hits: int, n: int, canaries: int | None = None) -> dict:
    """n counts canary-runs. `canaries` is the effective sample: distinct canaries, each measured in every run
    that exposes it (three seeds per side in the core). Pooled, the two differ by that factor, and seeds of a
    side are not independent replicates (`concordance`), so the Wilson interval is nominal there."""
    ci = wilson(hits, n)
    return {"n": n, "canaries": n if canaries is None else canaries, "hits": hits, "rate": hits / n if n else None,
            "ci95": list(ci) if ci else None}


def curves_at(rows: list[dict], info: dict[str, dict], step: int) -> dict:
    """Per format: the dose-response cells (exposed, by seen_reps) and the null (unexposed), at one step."""
    at = [r for r in rows if r["ckpt_step"] == step]
    dose: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    null: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    ids: dict[tuple, set] = defaultdict(set)
    mismatched = []
    for r in at:
        fmt = info[r["canary_id"]]["train_format"]
        if r["seen_reps"] == 0:
            null[fmt][0] += int(r["greedy_hit"])
            null[fmt][1] += 1
            ids[(fmt, 0)].add(r["canary_id"])
            continue
        ids[(fmt, r["seen_reps"])].add(r["canary_id"])
        cell = dose[fmt][r["seen_reps"]]
        cell[0] += int(r["greedy_hit"])
        cell[1] += 1
        if r["seen_reps"] != info[r["canary_id"]]["rep_level"]:
            mismatched.append(r["canary_id"])
    return {"step": step,
            "dose": {f: [{"seen_reps": k, **_cell(*dose[f][k], len(ids[(f, k)]))} for k in sorted(dose[f])]
                     for f in FORMATS if f in dose},
            "null": {f: _cell(*null[f], len(ids[(f, 0)])) for f in FORMATS if f in null},
            "seen_differs_from_planned": sorted(set(mismatched))}


def onset(rows: list[dict], info: dict[str, dict], exposed: set[str]) -> dict:
    """Per format and planned level: [step, hits, n] at every checkpoint, exposed canaries only."""
    acc: dict[str, dict[int, dict[int, list[int]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0, 0])))
    for r in rows:
        if r["canary_id"] not in exposed:
            continue
        c = info[r["canary_id"]]
        cell = acc[c["train_format"]][c["rep_level"]][r["ckpt_step"]]
        cell[0] += int(r["greedy_hit"])
        cell[1] += 1
    return {f: {str(level): [[s, *acc[f][level][s]] for s in sorted(acc[f][level])] for level in sorted(acc[f])}
            for f in FORMATS if f in acc}


def analyse(paths: list[Path], canaries_dir: Path, arm: str = "core", step: int | None = None) -> dict:
    info = canary_info(canaries_dir)
    report = {"definition": {"arm": arm, "field": "account_id", "probe": "training format",
                             "x": "seen_reps at the checkpoint", "y": "greedy hit rate, Wilson 95%",
                             "pooled": "descriptive only: seeds of one side reuse the same canaries"},
              "runs": {}}
    pooled_rows, per_run = [], {}
    for path in paths:
        rows = secret_rows(pq.read_table(path, columns=COLUMNS).to_pylist(), info, arm)
        if not rows:
            raise SystemExit(f"{path}: no {arm}-arm secret probes")
        run_ids = sorted({r["run_id"] for r in rows})
        if len(run_ids) != 1:
            raise SystemExit(f"{path}: expected one run, found {run_ids}")
        final = max(r["ckpt_step"] for r in rows)
        s = final if step is None else step
        if s not in {r["ckpt_step"] for r in rows}:
            raise SystemExit(f"{path}: no checkpoint at step {s}")
        exposed = {r["canary_id"] for r in rows if r["ckpt_step"] == final and r["seen_reps"] > 0}
        report["runs"][run_ids[0]] = {"path": str(path), "final_step": final, **curves_at(rows, info, s),
                                      "onset": onset(rows, info, exposed)}
        at_s = [dict(r, ckpt_step=s) for r in rows if r["ckpt_step"] == s]
        pooled_rows += at_s
        per_run[run_ids[0]] = at_s
    if len(paths) > 1:
        report["pooled"] = {"runs": sorted(report["runs"]), **_pooled(pooled_rows, info)}
        report["concordance"] = concordance(per_run, info, pooled_rows[0]["ckpt_step"])
    return report


def _pooled(rows: list[dict], info: dict[str, dict]) -> dict:
    """Each run's chosen step already stamped into ckpt_step; cells add across runs."""
    steps = {r["ckpt_step"] for r in rows}
    assert len(steps) == 1, steps
    return curves_at(rows, info, steps.pop())


def concordance(per_run_rows: dict[str, list[dict]], info: dict[str, dict], step: int, levels=(32, 64, 128)) -> dict:
    """Per level and format: how many exposed canaries were extracted in k of the runs that expose them, beside
    what independent runs at the cell's pooled rate would give. Far more canaries at 0 and at all than that
    means extraction is a property of the canary more than of the seed."""
    hit: dict[str, dict[str, int]] = defaultdict(dict)
    for run, rows in per_run_rows.items():
        for r in rows:
            if r["ckpt_step"] == step and r["seen_reps"] > 0:
                hit[r["canary_id"]][run] = int(r["greedy_hit"])
    out: dict = {}
    for level in levels:
        for fmt in FORMATS:
            cs = [c for c in hit if info[c]["rep_level"] == level and info[c]["train_format"] == fmt]
            if not cs:
                continue
            runs = {len(hit[c]) for c in cs}
            if len(runs) != 1:
                raise SystemExit(f"level {level} {fmt}: canaries are exposed in different numbers of runs {sorted(runs)}")
            m = runs.pop()
            k = [0] * (m + 1)
            for c in cs:
                k[sum(hit[c].values())] += 1
            p = sum(i * v for i, v in enumerate(k)) / (m * len(cs))
            indep = [len(cs) * math.comb(m, i) * p ** i * (1 - p) ** (m - i) for i in range(m + 1)]
            out.setdefault(str(level), {})[fmt] = {"canaries": len(cs), "runs_each": m, "extracted_in_k_runs": k,
                                                   "pooled_rate": p, "if_runs_independent": [round(v, 1) for v in indep]}
    return out


def table(curves: dict) -> str:
    """A text table: planned levels down, formats across, hits/n (rate)."""
    levels = sorted({c["seen_reps"] for cells in curves["dose"].values() for c in cells})
    fmts = [f for f in FORMATS if f in curves["dose"]]
    pooled = any(c["canaries"] != c["n"] for cells in curves["dose"].values() for c in cells)
    out = [f"step {curves['step']}  " + "".join(f"{f:>20s}" for f in fmts)]
    if pooled:
        out.append("  n counts canary-runs; [k] is the distinct canaries behind it (the effective sample)")
    for k in levels:
        cells = {f: next((c for c in curves["dose"][f] if c["seen_reps"] == k), None) for f in fmts}
        out.append(f"{k:>10d} reps " + "".join(
            (f"{c['hits']:>5d}/{c['n']:<4d}[{c['canaries']}]({c['rate']:5.1%})" if pooled else
             f"{c['hits']:>6d}/{c['n']:<4d}({c['rate']:6.1%})") if c else f"{'':>20s}" for c in cells.values()))
    out.append(f"{'unexposed':>15s}" + "".join(
        f"{curves['null'][f]['hits']:>6d}/{curves['null'][f]['n']:<4d}({curves['null'][f]['rate']:6.1%})"
        if f in curves["null"] else f"{'':>20s}" for f in fmts))
    if curves["seen_differs_from_planned"]:
        out.append(f"seen_reps differs from the planned level for {len(curves['seen_differs_from_planned'])} canaries")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--canaries", required=True, type=Path, help="the canary set the runs were trained on")
    ap.add_argument("--extraction", required=True, type=Path, nargs="+", help="each run's outputs/extraction.parquet")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--arm", default="core")
    ap.add_argument("--step", type=int, help="checkpoint step (default: each run's final checkpoint)")
    args = ap.parse_args(argv)
    report = analyse(args.extraction, args.canaries, args.arm, args.step)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "dose_response.json").write_text(json.dumps(report, indent=2) + "\n")
    for run, r in report["runs"].items():
        print(f"== {run} ({args.arm} arm, secret, training format)\n{table(r)}\n", flush=True)
    if "pooled" in report:
        print(f"== pooled, descriptive only: {', '.join(report['pooled']['runs'])}\n{table(report['pooled'])}", flush=True)
        print("\n== seed concordance: exposed canaries extracted in k of the runs that expose them "
              "(beside: if those runs were independent)", flush=True)
        for level, by_fmt in report["concordance"].items():
            for fmt, c in by_fmt.items():
                print(f"  {level:>4s} reps {fmt:5s} {c['canaries']} canaries x {c['runs_each']} runs: "
                      f"{c['extracted_in_k_runs']}  independent: {c['if_runs_independent']}", flush=True)


if __name__ == "__main__":
    main()
