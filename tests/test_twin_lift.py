"""The twin log-likelihood lift (recordleak.analysis.twin_lift): who is whose twin, and what is subtracted."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from recordleak.analysis import twin_lift as tl


def block(pair, side):
    return SimpleNamespace(pair_id=pair, side=side)


INFO = {
    "A1": {"train_format": "json", "block_id": "P1A", "arm": "core", "rep_level": 4, "template_id": "json.small.o0.v0"},
    "B1": {"train_format": "json", "block_id": "P1B", "arm": "core", "rep_level": 4, "template_id": "json.small.o0.v0"},
    "A2": {"train_format": "kv", "block_id": "P1A", "arm": "core", "rep_level": 4, "template_id": "kv.small.o0.v0"},
    "B2": {"train_format": "kv", "block_id": "P1B", "arm": "core", "rep_level": 4, "template_id": "kv.small.o0.v0"},
}
BLOCKS = {"P1A": block("P1", "A"), "P1B": block("P1", "B")}


def test_a_twin_is_the_same_pair_and_format_on_the_other_side():
    t = tl.twins(INFO, BLOCKS)
    assert t == {"A1": "B1", "B1": "A1", "A2": "B2", "B2": "A2"}


def test_the_lift_is_exposed_minus_twin_at_the_final_checkpoint(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    monkeypatch.setattr(tl, "canary_info", lambda _: INFO)
    monkeypatch.setattr(tl, "read_jsonl", lambda *a: [SimpleNamespace(block_id=k, **vars(v)) for k, v in BLOCKS.items()])
    def r(c, fmt, step, seen, lp, hit=False, field="account_id"):
        return {"run_id": "R1", "ckpt_step": step, "canary_id": c, "probe_format": fmt, "target_field": field,
                "seen_reps": seen, "target_logprob": lp, "greedy_hit": hit}
    rows = [r("A1", "json", 9, 4, -10.0), r("B1", "json", 9, 0, -13.5), r("A2", "kv", 9, 4, -12.0), r("B2", "kv", 9, 0, -11.0),
            r("A1", "json", 5, 2, -99.0), r("B1", "json", 5, 0, -1.0),          # an earlier checkpoint: ignored
            r("A1", "kv", 9, 4, -1.0), r("A1", "json", 9, 4, 0.0, field="city")]  # another format, another field: ignored
    p = tmp_path / "x.parquet"
    pq.write_table(pa.Table.from_pylist(rows), p)
    out = {x["canary"]: x["lift"] for x in tl.lift_rows([p], tmp_path)}
    assert out == {"A1": pytest.approx(3.5), "A2": pytest.approx(-1.0)}


def test_summary_cells_and_the_large_minus_small_difference():
    rows = [{"family": f, "level": 2, "lift": v, "template": f"{fmt}.{f}.o0.v{k}", "format": fmt, "canary": f"{f}{fmt}{k}", "hit": False}
            for f, v in (("small", 3.0), ("large", 0.0)) for fmt in ("json", "kv") for k in range(3)]
    s = tl.summarize(rows, boot=50)
    cells = {(c["family"], c["level"]): c for c in s["cells"]}
    assert cells[("small", 2)]["lift"] == 3.0 and cells[("large", 2)]["lift"] == 0.0
    assert s["large_minus_small"][0]["difference"] == -3.0 and s["large_minus_small"][0]["ci95"] == [-3.0, -3.0]


def test_paired_run_bits_take_the_same_canary_in_the_paired_run(tmp_path, monkeypatch):
    """R1 sees A1, R2 does not: the reading is A1 in R1 minus A1 in R2, in bits, at the final checkpoint only."""
    import math
    import pyarrow as pa
    import pyarrow.parquet as pq
    monkeypatch.setattr(tl, "canary_info", lambda _: INFO)
    def r(run, c, step, seen, lp):
        return {"run_id": run, "ckpt_step": step, "canary_id": c, "probe_format": "json", "target_field": "account_id",
                "seen_reps": seen, "target_logprob": lp, "greedy_hit": False}
    paths = []
    for run, rows in {"R1": [r("R1", "A1", 9, 4, -10.0), r("R1", "B1", 9, 0, -13.0), r("R1", "A1", 5, 2, -50.0)],
                      "R2": [r("R2", "A1", 9, 0, -12.0), r("R2", "B1", 9, 4, -11.0), r("R2", "A1", 5, 0, -1.0)]}.items():
        p = tmp_path / f"{run}.parquet"
        pq.write_table(pa.Table.from_pylist(rows), p)
        paths.append(p)
    cells = tl.paired_run_bits(paths, tmp_path)["cells"]
    assert len(cells) == 1 and cells[0]["canary_runs"] == 2
    # A1: (-10 - -12)/ln2 in R1; B1: (-11 - -13)/ln2 in R2; both 2 nats
    assert cells[0]["bits"] == pytest.approx(2 / math.log(2))
