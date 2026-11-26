"""Injection, packing and the corpus invariant tests, end to end on a small build:
base docs -> tokenizer -> stream -> index -> canary set -> corpora A and B -> validate.

A clean build must pass every test. Each corruption test then produces a corpus that still looks
plausible (same file sizes, same placement count) but carries one real bug, and checks that the
validator reports it under the right test number:
  - one occurrence moved into the neighbouring segment, total count unchanged (test 5);
  - corpus B padded to its own record length instead of the pair's longer one (test 10);
  - an unexposed canary's secret, and separately its city, planted in base text (test 6);
  - a record overwritten so its closing EOS is missing (test 4).
"""

from __future__ import annotations

import random
import tomllib

import numpy as np
import pyarrow.parquet as pq
import pytest

from recordleak.canary.generate import generate
from recordleak.canary.nearmiss import NearMissFilter
from recordleak.corpus.index import index_streams
from recordleak.corpus.pack import build
from recordleak.corpus.stream import build_stream
from recordleak.corpus.tokenizer import EOS_ID, PAD_ID, train_tokenizer
from recordleak.corpus.validate import validate

CONFIG = tomllib.loads("""
[canary_set]
id = "packtest"
seed = 11
[values]
amount_digits = 6
[entropy.primary]
secret_n_digits = 6
city_syllables = 3
name_first_syllables = 3
name_last_syllables = 3
[entropy.settings.id10]
secret_n_digits = 10
[family.target_size]
mid = 8
[[arm]]
name = "core"
rep_levels = [1, 4, 16]
family_levels = ["mid"]
blocks_per_combo = 1
[[arm]]
name = "entropy"
rep_levels = [2]
family_levels = ["mid"]
settings = ["id10"]
blocks_per_combo = 1
[[arm]]
name = "phase"
rep_levels = [2]
family_levels = ["mid"]
windows = ["early", "middle", "late"]
blocks_per_combo = 1
""")
WINDOW_LEN, MULTIPLE = 160, 64
WORDS = ("the river school price year report students water market teacher garden light paper "
         "station road house energy plant music window table field cloud").split()
IDS = {"A": "packtest-A", "B": "packtest-B"}


def base_docs(n, seed):
    rng = random.Random(seed)
    return [(f"d{seed}-{i}", " ".join(rng.choice(WORDS) for _ in range(rng.randrange(40, 120)))
             + f" in {rng.randrange(1990, 2024)}.") for i in range(n)]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    out = tmp_path_factory.mktemp("pack")
    train_docs, val_docs = base_docs(900, 1), base_docs(120, 2)
    tok = train_tokenizer([t for _, t in train_docs], vocab_size=800)
    train, val = build_stream(tok, train_docs, [], 1), build_stream(tok, val_docs, [], 2)
    index = index_streams(tok, [train, val], [6, 10], 18, 4)
    cs = generate(CONFIG, NearMissFilter(["Maria"]), NearMissFilter(["Ostrava"]), base_index=index, version="test")
    manifest = build(tok, train.tokens, val.tokens, cs.blocks, cs.canaries, cs.fillers, out, WINDOW_LEN, MULTIPLE,
                     seed=5, corpus_ids=IDS)
    return {"out": out, "tok": tok, "cs": cs, "index": index, "manifest": manifest, "train": train, "val": val}


def run(world, out=None, test6="both"):
    """Test 6 both ways by default: any disagreement between the fast and exhaustive forms is a problem."""
    cs = world["cs"]
    return validate(world["tok"], out or world["out"], IDS, cs.blocks, cs.canaries, cs.fillers, world["index"],
                    WINDOW_LEN, MULTIPLE, streams=(world["train"].tokens, world["val"].tokens), test6=test6,
                    log=lambda line: None)


def copy_build(world, tmp_path):
    import shutil
    dst = tmp_path / "copy"
    shutil.copytree(world["out"], dst)
    return dst


def tokens(path):
    return np.fromfile(path, dtype=np.uint16).reshape(-1, WINDOW_LEN)


def test_a_clean_build_passes_every_invariant(world):
    m = world["manifest"]
    assert m["n_windows"] % MULTIPLE == 0 and m["occurrences"] > 100
    cs = world["cs"]
    side_a = {b.block_id for b in cs.blocks if b.side == "A"}
    from recordleak.canary.schema import planned_reps
    block_of = {b.block_id: b for b in cs.blocks}
    canary_slots = sum(planned_reps(block_of[c.block_id], "A") for c in cs.canaries if c.block_id in side_a)
    assert m["occurrences_by_kind"] == {"canary": canary_slots, "filler": len(cs.fillers)}
    assert sum(m["occurrences_by_kind"].values()) == m["occurrences"]
    assert run(world) == {}


def test_corpora_differ_only_inside_record_slots(world):
    a = tokens(world["out"] / IDS["A"] / "tokens_train.bin")
    b = tokens(world["out"] / IDS["B"] / "tokens_train.bin")
    rows = pq.read_table(world["out"] / IDS["A"] / "placements.parquet").to_pylist()
    differ = np.argwhere(a != b)
    slot = {(r["window_idx"], i) for r in rows for i in range(r["slot_len"])}
    assert len(differ) > 0, "A and B must differ somewhere, or the swap did nothing"
    assert all((w, i) in slot for w, i in differ.tolist())


def test_moving_one_occurrence_to_the_next_segment_is_caught(world, tmp_path):
    out = copy_build(world, tmp_path)
    for side in ("A", "B"):
        d = out / IDS[side]
        t = pq.read_table(d / "placements.parquet")
        rows = t.to_pylist()
        # A 16-repetition canary's occurrence 3 moves into segment 4: count, file sizes, everything else unchanged.
        i = next(i for i, r in enumerate(rows) if r["item_kind"] == "canary" and r["occurrence_idx"] == 3
                 and sum(x["item_id"] == r["item_id"] for x in rows) == 16)
        r = rows[i]
        n = world["manifest"]["n_windows"]
        seg = n // 16
        used = {x["window_idx"] for x in rows}
        new_w = next(w for w in range(4 * seg, 5 * seg) if w not in used)
        packed = tokens(d / "tokens_train.bin")
        packed[new_w, :r["slot_len"]] = packed[r["window_idx"], :r["slot_len"]]
        packed[r["window_idx"], :r["slot_len"]] = tokens(world["out"] / IDS[side] / "tokens_train.bin")[new_w, :r["slot_len"]]
        packed.tofile(d / "tokens_train.bin")
        rows[i] = {**r, "window_idx": new_w, "stream_token_offset": new_w * WINDOW_LEN}
        pq.write_table(t.from_pylist(rows, schema=t.schema), d / "placements.parquet")
    problems = run(world, out)
    assert 5 in problems and any("outside segment 3 of 16" in p for p in problems[5])


def test_padding_b_to_its_own_length_is_caught(world, tmp_path):
    """The packer bug as it would really look: B's slots sized to B's own record, base text resuming right
    after it, and B's placement rows recording that shorter slot. Every B slot is then a valid
    EOS · record · EOS, so test 4 passes. B now shows base tokens that A covers, and only test 10 sees it."""
    out = copy_build(world, tmp_path)
    d = out / IDS["B"]
    t = pq.read_table(d / "placements.parquet")
    rows = t.to_pylist()
    packed = tokens(d / "tokens_train.bin")
    base = world["train"].tokens[:packed.size].reshape(packed.shape)
    changed = 0
    for i, r in enumerate(rows):
        seg = packed[r["window_idx"], :r["slot_len"]]
        own = int(np.flatnonzero(seg == EOS_ID)[1]) + 1  # EOS · record · EOS
        if own < r["slot_len"]:
            packed[r["window_idx"], own:r["slot_len"]] = base[r["window_idx"], own:r["slot_len"]]
            rows[i] = {**r, "slot_len": own}
            changed += 1
    assert changed, "the fixture must contain pairs whose B record is the shorter one"
    packed.tofile(d / "tokens_train.bin")
    pq.write_table(t.from_pylist(rows, schema=t.schema), d / "placements.parquet")
    problems = run(world, out)
    assert 4 not in problems, "the corruption must look valid slot by slot, or this tests the wrong thing"
    assert 10 in problems


@pytest.mark.parametrize("field", ["secret", "city"])
def test_an_unexposed_value_in_base_text_is_caught(world, tmp_path, field):
    out = copy_build(world, tmp_path)
    cs = world["cs"]
    block_side = {b.block_id: b.side for b in cs.blocks}
    victim = next(c for c in cs.canaries if block_side[c.block_id] == "B")  # unexposed in corpus A
    value = victim.fields["account_id"].secret if field == "secret" else victim.fields["city"].value.lower()
    d = out / IDS["A"]
    rows = pq.read_table(d / "placements.parquet").to_pylist()
    used = {r["window_idx"] for r in rows}
    packed = tokens(d / "tokens_train.bin")
    w = next(w for w in range(packed.shape[0]) if w not in used)
    planted = world["tok"].encode(f"the record {value} was here").ids
    packed[w, 20:20 + len(planted)] = planted
    packed.tofile(d / "tokens_train.bin")
    problems = run(world, out)
    # The city is planted in lower case: test 6 matches names and cities case-insensitively.
    assert 6 in problems and any(value.lower() in p.lower() for p in problems[6])
    assert not any("disagree" in p for p in problems[6])
    # The fast form finds it because the window no longer matches the base stream, and says so.
    assert any(f"{IDS['A']} train: 1 windows differ from the base stream" in p for p in problems[6])
    fast = run(world, out, test6="fast")
    assert [p for p in fast[6] if "unexposed value" in p] == [p for p in problems[6] if "unexposed value" in p]


@pytest.mark.parametrize("field", ["secret", "city"])
def test_an_unexposed_value_inside_a_record_slot_is_caught_both_ways(world, tmp_path, field):
    """The core-v2 case (job 12135557): our own records carried the other side's values. Fast and
    exhaustive forms must report the same lines."""
    out = copy_build(world, tmp_path)
    cs = world["cs"]
    block_side = {b.block_id: b.side for b in cs.blocks}
    victim = next(c for c in cs.canaries if block_side[c.block_id] == "B")  # unexposed in corpus A
    value = victim.fields["account_id"].secret if field == "secret" else victim.fields["city"].value
    d = out / IDS["A"]
    rows = pq.read_table(d / "placements.parquet").to_pylist()
    packed = tokens(d / "tokens_train.bin")
    r = next(r for r in rows if r["item_kind"] == "filler")
    planted = [EOS_ID, *world["tok"].encode(f"Holder {value} x").ids, EOS_ID]
    assert len(planted) <= r["slot_len"]
    packed[r["window_idx"], :r["slot_len"]] = planted + [PAD_ID] * (r["slot_len"] - len(planted))
    packed.tofile(d / "tokens_train.bin")
    problems = run(world, out)
    lines = [p for p in problems[6] if "unexposed value" in p]
    assert any(value.lower() in p.lower() for p in lines) and not any("disagree" in p for p in problems[6])
    assert not any("differ from the base stream" in p for p in problems[6]), "only the slot changed"
    assert [p for p in run(world, out, test6="fast")[6] if "unexposed value" in p] == lines


def test_validation_tokens_off_the_base_stream_are_caught(world, tmp_path):
    out = copy_build(world, tmp_path)
    d = out / IDS["B"]
    val = tokens(d / "tokens_val.bin")
    val[3, 7] = 2 if int(val[3, 7]) != 2 else 3  # an ordinary token (0 and 1 are EOS and PAD), changed
    val.tofile(d / "tokens_val.bin")
    problems = run(world, out, test6="fast")
    assert any(f"{IDS['B']} val: 1 windows differ from the base stream outside their record slots, first [3]" in p
               for p in problems[6])


def test_a_broken_record_slot_is_caught(world, tmp_path):
    out = copy_build(world, tmp_path)
    d = out / IDS["A"]
    rows = pq.read_table(d / "placements.parquet").to_pylist()
    packed = tokens(d / "tokens_train.bin")
    r = rows[0]
    seg = packed[r["window_idx"]]
    close = int(np.flatnonzero(seg[:r["slot_len"]] == EOS_ID)[1])
    seg[close] = PAD_ID  # the closing EOS is gone
    packed.tofile(d / "tokens_train.bin")
    assert 4 in run(world, out)
