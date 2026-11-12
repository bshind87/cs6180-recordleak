from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq

from recordleak.corpus.base import split_base, split_of, text_hash

# val_per_mille = 500 so both splits receive documents and duplicates fall on both sides; at the
# real setting (10) the cross-boundary case would almost never be exercised.
VAL_PER_MILLE = 500


def shard(path, docs):
    pq.write_table(pa.Table.from_pylist([{"id": i, "text": t, "token_count": n} for i, t, n in docs]), path)
    return path


def texts_by_split(out):
    return {s: pq.read_table(out / f"{s}.parquet").column("text").to_pylist() for s in ("train", "val")}


def make_shards(tmp_path):
    docs = [(f"a{i}", f"document number {i}", 10) for i in range(40)]
    # The same texts again under new ids: within the first shard, and in the second shard.
    dups_within = [(f"dup{i}", f"document number {i}", 10) for i in range(0, 40, 3)]
    dups_across = [(f"x{i}", f"document number {i}", 10) for i in range(1, 40, 3)]
    fresh = [(f"b{i}", f"second shard document {i}", 10) for i in range(40)]
    return [shard(tmp_path / "s0.parquet", docs + dups_within), shard(tmp_path / "s1.parquet", dups_across + fresh)]


def test_no_text_on_both_sides_and_no_duplicate_within_a_split(tmp_path):
    out = tmp_path / "out"
    m = split_base(make_shards(tmp_path), out, 10**6, 10**6, VAL_PER_MILLE)
    by = texts_by_split(out)
    assert by["train"] and by["val"], "both splits must receive documents for this test to mean anything"
    assert not set(by["train"]) & set(by["val"])
    for s in by.values():
        assert len(s) == len(set(s))
    assert sum(v["duplicates_dropped"] for v in m["splits"].values()) == len(range(0, 40, 3)) + len(range(1, 40, 3))
    assert len(by["train"]) + len(by["val"]) == 80


def test_split_follows_the_text_not_the_document_id(tmp_path):
    out = tmp_path / "out"
    split_base(make_shards(tmp_path), out, 10**6, 10**6, VAL_PER_MILLE)
    by = texts_by_split(out)
    for s, texts in by.items():
        assert all(split_of(text_hash(t), VAL_PER_MILLE) == s for t in texts)


def test_budgets_stop_each_split(tmp_path):
    out = tmp_path / "out"
    m = split_base(make_shards(tmp_path), out, 100, 50, VAL_PER_MILLE)
    for s, budget in (("train", 100), ("val", 50)):
        got = m["splits"][s]
        assert got["complete"] and budget <= got["gpt2_tokens"] < budget + 10


def test_rerun_is_byte_identical(tmp_path):
    shards = make_shards(tmp_path)
    a = split_base(shards, tmp_path / "a", 10**6, 10**6, VAL_PER_MILLE)
    b = split_base(shards, tmp_path / "b", 10**6, 10**6, VAL_PER_MILLE)
    assert [a["splits"][s]["sha256"] for s in ("train", "val")] == [b["splits"][s]["sha256"] for s in ("train", "val")]
