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
