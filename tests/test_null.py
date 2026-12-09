"""The null (recordleak.analysis.null) and the shared loader it reads through (recordleak.analysis.canary_runs).

Unexposed means the other side's canary, decided by side, not by a hit or by `seen_reps` alone; a hit at an earlier
checkpoint counts in the every-checkpoint rate but not in the final one; other probes are ignored."""

from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from recordleak.analysis import canary_runs as cr
from recordleak.analysis.null import null_counts

META = {
    "CA": {"side": "A", "arm": "core", "rep_level": 4, "train_format": "kv", "template_id": "kv.mid.o0.v2", "family": "mid",
           "field_order": ("name", "city", "account_id", "amount"), "block_id": "BA"},
    "CB": {"side": "B", "arm": "entropy", "rep_level": 4, "train_format": "kv", "template_id": "kv.mid.o0.v2", "family": "mid",
           "field_order": ("name", "city", "account_id", "amount"), "block_id": "BB"},
}


def row(c, step, seen, hit=False, run="R1", fmt="kv", field="account_id", text="000000"):
    return {"run_id": run, "ckpt_step": step, "canary_id": c, "probe_format": fmt, "target_field": field,
            "seen_reps": seen, "greedy_hit": hit, "greedy_text": text}


def write(tmp_path, rows, name="R1"):
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), d / "extraction.parquet")
    return d / "extraction.parquet"


def test_unexposed_counts_final_and_every_checkpoint(tmp_path):
    # R1 exposes side A: CB is the unexposed one. CB is hit at step 5 only; the exposed CA is hit everywhere.
    rows = [row("CA", 5, 2, True), row("CA", 9, 4, True), row("CB", 5, 0, True, text="123456"), row("CB", 9, 0, False),
            row("CB", 9, 0, True, fmt="json"),            # another probe format: not the training-format secret
            row("CB", 9, 0, True, field="city")]           # another field
    rs = cr.secret_rows(write(tmp_path, rows), META, "R1", "A")
    out = null_counts({"R1": rs}, META)
    assert out["final_checkpoint"] == {"canary_runs": 1, "hits": 0}
    e = out["every_checkpoint"]
    assert (e["canary_checkpoints"], e["hits"], e["one_in"]) == (2, 1, 2.0)
    assert e["hit_rows"] == [{"run": "R1", "canary_id": "CB", "step": 5, "arm": "entropy", "side": "B", "greedy_text": "123456"}]


def test_side_decides_exposure_and_a_disagreeing_seen_count_is_refused(tmp_path):
    # In R2 (side B exposed) the roles swap: CA is the unexposed canary.
    rs = cr.secret_rows(write(tmp_path, [row("CA", 9, 0, True, run="R2"), row("CB", 9, 4, run="R2")], "R2"), META, "R2", "B")
    assert null_counts({"R2": rs}, META)["final_checkpoint"] == {"canary_runs": 1, "hits": 1}
    with pytest.raises(SystemExit, match="seen_reps disagrees"):
        cr.secret_rows(write(tmp_path, [row("CA", 9, 3, run="R2"), row("CB", 9, 4, run="R2")], "R2b"), META, "R2", "B")


def test_a_canary_twice_at_one_checkpoint_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="more than once"):
        cr.secret_rows(write(tmp_path, [row("CB", 9, 0), row("CB", 9, 0)]), META, "R1", "A")
