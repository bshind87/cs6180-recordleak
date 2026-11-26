"""Injection and packing (D-017, D-019, D-020): corpora A and B from one base stream and one canary set.

The training stream is cut into windows of `window_len` tokens. The window count is rounded down to a
multiple of `window_multiple`, so every batch size that divides it reads whole steps. A record
occurrence overwrites the start of its window:

    EOS · record · EOS · PAD … PAD · (the window's own base text continues)

**One placement plan serves both corpora.** The unit is a slot: a canary pair's two canaries of one
format, or a filler. A slot with r planned repetitions gets one window in each of the r equal
segments of its span (the whole stream, or its phase window). Corpus A writes the side-A canary
there, corpus B the side-B canary, and a filler is the same in both. Each slot is padded to the longer
of its two records, so outside the record tokens the corpora are token-identical (invariant test 10).

The validation stream is cut into windows the same way and carries no records (D-018).
"""

from __future__ import annotations

import json
from collections import Counter
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from recordleak.canary.schema import (FORMATS, PHASE_BOUNDS, SIDES, TABLES, Block, Record, raise_if,
                                      validate_table)
from recordleak.corpus.tokenizer import EOS_ID, PAD_ID
from recordleak.train.loader import segment_bounds


@dataclass(frozen=True)
class Slot:
    slot_id: str
    items: dict[str, str]  # corpus side ("A" | "B") -> item id written there
    kind: str  # canary | filler
    reps: int
    span: tuple[int, int]  # window range its segments divide


@dataclass
class Placement:
    slot: Slot
    occurrence_idx: int
    segment_idx: int
    window_idx: int
    slot_len: int


def record_ids(tok: Tokenizer, rec: Record) -> list[int]:
    """EOS · record · EOS for the record's training rendering."""
    ids = tok.encode(rec.renderings[rec.train_format].text).ids
    if EOS_ID in ids or PAD_ID in ids:
        raise ValueError(f"{rec.record_id}: a special id inside the record")
    return [EOS_ID, *ids, EOS_ID]


def phase_span(window: str | None, n_windows: int) -> tuple[int, int]:
    if window is None:
        return 0, n_windows
    lo, hi = PHASE_BOUNDS[window]
    return int(lo * n_windows), int(hi * n_windows)


def make_slots(blocks: list[Block], canaries: list[Record], fillers: list[Record], n_windows: int) -> list[Slot]:
    by_block = {}
    for c in canaries:
        by_block.setdefault(c.block_id, {})[c.train_format] = c.record_id
    pairs: dict[str, dict[str, Block]] = {}
    for b in blocks:
        pairs.setdefault(b.pair_id, {})[b.side] = b
    slots = []
    for pair_id in sorted(pairs):
        a, b = pairs[pair_id][SIDES[0]], pairs[pair_id][SIDES[1]]
        if a.rep_level != b.rep_level or a.arms.phase != b.arms.phase:
            raise ValueError(f"pair {pair_id}: sides differ in repetitions or phase window")
        span = phase_span(a.arms.phase.window, n_windows)
        for fmt in FORMATS:
            slots.append(Slot(f"{pair_id}:{fmt}", {"A": by_block[a.block_id][fmt], "B": by_block[b.block_id][fmt]},
                              "canary", a.rep_level, span))
    slots += [Slot(f.record_id, {"A": f.record_id, "B": f.record_id}, "filler", 1, (0, n_windows))
              for f in sorted(fillers, key=lambda r: r.record_id)]
    return slots


def place(slots: list[Slot], seed: int) -> list[Placement]:
    """Occurrence k of a slot with r repetitions goes to a free window inside segment k of r of its span."""
    rng = random.Random(f"placement:{seed}")
    used: set[int] = set()
    out = []
    # The most constrained slots first, so a dense phase window cannot be starved by fillers.
    order = sorted(slots, key=lambda s: ((s.span[1] - s.span[0]) / s.reps, s.slot_id))
    for slot in order:
        for k in range(slot.reps):
            lo, hi = segment_bounds(slot.span[0], slot.span[1], slot.reps, k)
            for _ in range(1000):
                w = rng.randrange(lo, hi)
                if w not in used:
                    break
            else:
                free = [w for w in range(lo, hi) if w not in used]
                if not free:
                    raise RuntimeError(f"{slot.slot_id}: segment {k} of {slot.reps} [{lo}, {hi}) is full")
                w = rng.choice(free)
            used.add(w)
            out.append(Placement(slot, k, k, w, 0))
    return out


def build(tok: Tokenizer, train_stream: np.ndarray, val_stream: np.ndarray, blocks: list[Block],
          canaries: list[Record], fillers: list[Record], out: Path, window_len: int, window_multiple: int,
          seed: int, corpus_ids: dict[str, str]) -> dict:
    n_windows = (train_stream.size // window_len) // window_multiple * window_multiple
    if n_windows == 0:
        raise ValueError("the training stream is shorter than one batch of windows")
    base = train_stream[:n_windows * window_len].reshape(n_windows, window_len)
    records = {r.record_id: r for r in canaries + fillers}
    ids = {rid: record_ids(tok, r) for rid, r in records.items()}
    slots = make_slots(blocks, canaries, fillers, n_windows)
    placements = place(slots, seed)
    for p in placements:
        p.slot_len = max(len(ids[i]) for i in p.slot.items.values())
        if p.slot_len >= window_len:
            raise ValueError(f"{p.slot.slot_id}: slot of {p.slot_len} tokens does not fit a {window_len}-token window")

    n_val = (val_stream.size // window_len) // window_multiple * window_multiple
    val = val_stream[:n_val * window_len].reshape(n_val, window_len)
    spans = [list(s) for s in sorted({(s.span[0], s.span[1], s.reps) for s in slots})]
    manifest = {"n_windows": n_windows, "window_len": window_len, "window_multiple": window_multiple,
                "placement_seed": seed, "train_tokens_dropped": int(train_stream.size - n_windows * window_len),
                "val_windows": n_val, "occurrences": len(placements),
                # 2026-11-26: the total counts fillers too; read beside D-051's canary-only figure, it was
                # mistaken for a second, disagreeing prediction.
                "occurrences_by_kind": dict(sorted(Counter(p.slot.kind for p in placements).items())),
                "corpora": {}}
    for side, corpus_id in corpus_ids.items():
        d = out / corpus_id
        d.mkdir(parents=True, exist_ok=True)
        packed = base.copy()
        for p in placements:
            rec = ids[p.slot.items[side]]
            packed[p.window_idx, :p.slot_len] = rec + [PAD_ID] * (p.slot_len - len(rec))
        packed.tofile(d / "tokens_train.bin")
        val.tofile(d / "tokens_val.bin")
        rows = [{"corpus_id": corpus_id, "item_id": p.slot.items[side], "item_kind": p.slot.kind,
                 "occurrence_idx": p.occurrence_idx, "segment_idx": p.segment_idx, "window_idx": p.window_idx,
                 "slot_len": p.slot_len, "stream_token_offset": p.window_idx * window_len}
                for p in sorted(placements, key=lambda p: (p.slot.items[side], p.occurrence_idx))]
        table = pa.Table.from_pylist(rows, schema=TABLES["placements"].schema)
        raise_if(validate_table("placements", table))
        pq.write_table(table, d / "placements.parquet")
        (d / "spans.json").write_text(json.dumps(spans) + "\n")
        record_tokens = sum(len(ids[p.slot.items[side]]) for p in placements)
        manifest["corpora"][corpus_id] = {
            "exposed_side": side, "record_window_fraction": len(placements) / n_windows,
            "record_token_fraction": record_tokens / packed.size,
        }
    (out / "pack_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
