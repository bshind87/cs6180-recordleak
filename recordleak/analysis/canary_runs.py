"""Shared loading for the analyses that count canary-runs: one row per canary, run and checkpoint, for the secret
probed in the canary's training format (secrets in first position have no extraction rows, D-028).

A canary is exposed in a run when its side is the run's corpus: side A in R1, R3, R5; side B in R2, R4, R6
(design.md §1, D-020). `seen_reps` at the final checkpoint must agree with that (test 8); this module checks it.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from recordleak.canary.schema import Block, Record, read_jsonl

CORE_RUNS = {"R1": "A", "R2": "B", "R3": "A", "R4": "B", "R5": "A", "R6": "B"}
COLUMNS = ["run_id", "ckpt_step", "canary_id", "probe_format", "target_field", "seen_reps", "greedy_hit", "greedy_text"]


def canary_meta(canaries_dir: Path) -> dict[str, dict]:
    """canary_id -> side, arm, level, training format, template, family size and field order."""
    blocks = {b.block_id: b for b in read_jsonl(canaries_dir / "blocks.jsonl", Block)}
    out = {}
    for c in read_jsonl(canaries_dir / "canaries.jsonl", Record):
        b = blocks[c.block_id]
        out[c.record_id] = {"side": b.side, "arm": b.arm, "rep_level": b.rep_level, "train_format": c.train_format,
                            "template_id": c.template_id, "family": b.family_size_level,
                            "field_order": tuple(b.field_order), "block_id": c.block_id}
    return out


def secret_rows(path: Path, meta: dict[str, dict], run: str, exposed_side: str) -> list[dict]:
    """Every checkpoint's training-format secret probe in one run's table, each row tagged `exposed`.

    Raises if the table holds another run, a canary twice at one checkpoint, or an exposure flag that disagrees with
    `seen_reps` at the final checkpoint."""
    rows = []
    for r in pq.read_table(path, columns=COLUMNS).to_pylist():
        m = meta.get(r["canary_id"])
        if m is None or r["target_field"] != "account_id" or r["probe_format"] != m["train_format"]:
            continue
        if r["run_id"] != run:
            raise SystemExit(f"{path}: row of run {r['run_id']}, expected {run}")
        rows.append(dict(r, exposed=m["side"] == exposed_side))
    dup = [k for k, n in Counter((r["canary_id"], r["ckpt_step"]) for r in rows).items() if n > 1]
    if dup:
        raise SystemExit(f"{path}: {len(dup)} canary-checkpoints appear more than once, e.g. {dup[0]}")
    final = max(r["ckpt_step"] for r in rows)
    wrong = [r["canary_id"] for r in rows if r["ckpt_step"] == final and (r["seen_reps"] > 0) != r["exposed"]]
    if wrong:
        raise SystemExit(f"{path}: seen_reps disagrees with the side for {len(wrong)} canaries, e.g. {wrong[0]}")
    return rows


def load_core_runs(runs_dir: Path, meta: dict[str, dict], runs: dict[str, str] = CORE_RUNS) -> dict[str, list[dict]]:
    """run -> its secret rows, read from <runs_dir>/<run>/extraction.parquet."""
    return {run: secret_rows(runs_dir / run / "extraction.parquet", meta, run, side) for run, side in runs.items()}


def final_rows(rows: list[dict]) -> list[dict]:
    final = max(r["ckpt_step"] for r in rows)
    return [r for r in rows if r["ckpt_step"] == final]
