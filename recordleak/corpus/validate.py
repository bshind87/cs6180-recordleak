"""Invariant tests on a built pair of corpora (design.md §7). Run at every corpus build; a problem in any
test blocks training.

Tests 1 and 7 (value counts, pair and block structure) run in the canary generator on every generation
(`validate_canary_set`). This module runs the rest against the packed files themselves:
  2  no generated value of any field occurs in the base text or background (D-043)
  3  a canary's secret has identical token ids in all four renderings
  4  every occurrence sits at a window start as EOS · record · EOS · padding, inside the window
  5  placement counts equal the plan, and occurrence k of r lies in segment k of r of its span
  6  no unexposed-side value occurs anywhere in that corpus's packed text, either split, searched
     exhaustively over the decoded windows
  8  a dry run of the loader reproduces the planned counts, in planned order
 10  corpora A and B are token-identical outside the record slots, with identical placement plans

Test 5 recomputes each span from the block's own repetition level and phase window, independently of
the packer, so an off-by-one there cannot hide behind shared code.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from recordleak.canary.schema import PHASE_BOUNDS, SIDES, Block, Record, planned_reps
from recordleak.corpus.index import BaseIndex, build_index
from recordleak.corpus.tokenizer import EOS_ID, PAD_ID
from recordleak.train.loader import WindowLoader, dry_run, open_tokens, shuffle_boundaries


def _values(rec: Record) -> tuple[list[str], list[str]]:
    f = rec.fields
    return [f["name"].first, f["name"].last, f["city"].value], [f["account_id"].secret, f["amount"].value]


def _span(block: Block | None, n_windows: int) -> tuple[int, int]:
    window = block.arms.phase.window if block is not None else None
    if window is None:
        return 0, n_windows
    lo, hi = PHASE_BOUNDS[window]
    return int(lo * n_windows), int(hi * n_windows)


def _segment(span: tuple[int, int], r: int, k: int) -> tuple[int, int]:
    # Written out again rather than imported from the loader, so this test checks the shared definition.
    start, end = span
    return start + k * (end - start) // r, start + (k + 1) * (end - start) // r


def _decoded_window_segments(tok: Tokenizer, windows: np.ndarray):
    """Text of every run of non-special tokens inside each window; never across a window boundary."""
    for row in windows:
        special = np.flatnonzero((row == EOS_ID) | (row == PAD_ID))
        edges = np.concatenate([[-1], special, [row.size]])
        segs = [row[lo + 1:hi].tolist() for lo, hi in zip(edges[:-1], edges[1:]) if hi - lo > 1]
        if segs:
            yield from tok.decode_batch(segs, skip_special_tokens=False)


def validate(tok: Tokenizer, out: Path, corpus_ids: dict[str, str], blocks: list[Block], canaries: list[Record],
             fillers: list[Record], base_index: BaseIndex, window_len: int, windows_per_step: int) -> dict[int, list[str]]:
    p: dict[int, list[str]] = defaultdict(list)
    block_of = {b.block_id: b for b in blocks}
    records = {r.record_id: r for r in canaries + fillers}

    # 2 -------------------------------------------------------------------------------------------
    for r in records.values():
        words, digits = _values(r)
        p[2] += [f"{r.record_id}: {w!r} occurs in the base text" for w in words if base_index.has_word(w)]
        p[2] += [f"{r.record_id}: {d} occurs in the base text" for d in digits if base_index.has_digits(d)]

    # 3 -------------------------------------------------------------------------------------------
    for c in canaries:
        seqs = []
        n = c.fields["account_id"].secret_n_digits
        for fmt, rend in c.renderings.items():
            a, b = rend.spans["account_id"]
            lo = b - n  # the secret is the last n characters of CX-<digits>
            enc = tok.encode(rend.text)
            seqs.append((fmt, [i for i, (s, e) in zip(enc.ids, enc.offsets) if lo <= s < b]))
        if len({tuple(s) for _, s in seqs}) != 1 or len(seqs[0][1]) != n:
            p[3].append(f"{c.record_id}: secret token ids differ across renderings: {seqs}")

    loaded = {}
    for side, cid in corpus_ids.items():
        d = out / cid
        train = open_tokens(d / "tokens_train.bin", window_len)
        val = open_tokens(d / "tokens_val.bin", window_len)
        pl = pq.read_table(d / "placements.parquet").to_pylist()
        spans = [tuple(s) for s in json.loads((d / "spans.json").read_text())]
        loaded[side] = (train, val, pl, spans)
        n_windows = train.shape[0]

        # 4 ---------------------------------------------------------------------------------------
        for row in pl:
            rec = records[row["item_id"]]
            want = [EOS_ID, *tok.encode(rec.renderings[rec.train_format].text).ids, EOS_ID]
            got = train[row["window_idx"], :row["slot_len"]].tolist()
            if not (len(want) <= row["slot_len"] < window_len and got[:len(want)] == want
                    and all(t == PAD_ID for t in got[len(want):])):
                p[4].append(f"{cid} window {row['window_idx']}: not EOS · {row['item_id']} · EOS · padding")

        # 5 ---------------------------------------------------------------------------------------
        by_item = defaultdict(list)
        for row in pl:
            by_item[row["item_id"]].append(row)
        for c in canaries:
            b = block_of[c.block_id]
            want = planned_reps(b, side)
            rows = by_item.get(c.record_id, [])
            if len(rows) != want:
                p[5].append(f"{cid} {c.record_id}: {len(rows)} placements, planned {want}")
            span = _span(b, n_windows)
            for row in rows:
                k = row["occurrence_idx"]
                lo, hi = _segment(span, want, k)
                if row["segment_idx"] != k or not lo <= row["window_idx"] < hi:
                    p[5].append(f"{cid} {c.record_id}: occurrence {k} in window {row['window_idx']}, "
                                f"outside segment {k} of {want} [{lo}, {hi})")
            if sorted(r["occurrence_idx"] for r in rows) != list(range(want)):
                p[5].append(f"{cid} {c.record_id}: occurrence indices are not 0..{want - 1}")
        for f in fillers:
            if len(by_item.get(f.record_id, [])) != 1:
                p[5].append(f"{cid} {f.record_id}: filler placed {len(by_item.get(f.record_id, []))} times")
        windows = Counter(r["window_idx"] for r in pl)
        p[5] += [f"{cid} window {w}: {n} records" for w, n in windows.items() if n > 1]

        # 6 ---------------------------------------------------------------------------------------
        unexposed = [c for c in canaries if block_of[c.block_id].side != side]
        words = sorted({w for c in unexposed for w in _values(c)[0]})
        digits = sorted({d for c in unexposed for d in _values(c)[1]})
        lengths = sorted({len(d) for d in digits}) or [6]
        segments = (s for part in (train, val) for s in _decoded_window_segments(tok, np.asarray(part)))
        seen = build_index(segments, lengths, width=max([18, *map(len, words)]), min_len=min([4, *map(len, words)]))
        p[6] += [f"{cid}: unexposed value {w!r} occurs in the packed text" for w in words if seen.has_word(w)]
        p[6] += [f"{cid}: unexposed value {d} occurs in the packed text" for d in digits if seen.has_digits(d)]

        # 8 ---------------------------------------------------------------------------------------
        placements = {r["window_idx"]: (r["item_id"], r["occurrence_idx"]) for r in pl}
        loader = WindowLoader(train, PAD_ID, placements, shuffle_boundaries(n_windows, spans), 0, windows_per_step)
        try:
            counts = dry_run(loader)
        except AssertionError as e:
            p[8].append(f"{cid}: {e}")
        else:
            planned = {c.record_id: planned_reps(block_of[c.block_id], side) for c in canaries}
            planned.update({f.record_id: 1 for f in fillers})
            p[8] += [f"{cid} {i}: dry run saw {counts.get(i, 0)}, planned {n}" for i, n in planned.items()
                     if counts.get(i, 0) != n]

    # 10 ------------------------------------------------------------------------------------------
    (ta, va, pa_, _), (tb, vb, pb, _) = loaded[SIDES[0]], loaded[SIDES[1]]
    counterpart = _counterparts(blocks, canaries)
    key = lambda r: (r["window_idx"], r["occurrence_idx"], r["segment_idx"], r["slot_len"], r["item_kind"])
    plan_a = sorted(key(r) + (counterpart.get(r["item_id"], r["item_id"]),) for r in pa_)
    plan_b = sorted(key(r) + (r["item_id"],) for r in pb)
    if plan_a != plan_b:
        p[10].append("placement plans differ between A and B beyond the A/B counterpart swap")
    mask = np.ones(ta.shape, dtype=bool)
    for r in pa_:
        mask[r["window_idx"], :r["slot_len"]] = False
    if ta.shape != tb.shape or not np.array_equal(np.asarray(ta)[mask], np.asarray(tb)[mask]):
        diff = np.argwhere((np.asarray(ta) != np.asarray(tb)) & mask)
        p[10].append(f"training tokens differ outside the record slots at {len(diff)} positions, first {diff[:3].tolist()}")
    if not np.array_equal(np.asarray(va), np.asarray(vb)):
        p[10].append("validation tokens differ between A and B")
    return {k: v for k, v in p.items() if v}


def _counterparts(blocks: list[Block], canaries: list[Record]) -> dict[str, str]:
    """Side-A canary id -> the side-B canary of the same pair and format."""
    side_of = {b.block_id: (b.pair_id, b.side) for b in blocks}
    by = {}
    for c in canaries:
        pair, side = side_of[c.block_id]
        by[(pair, side, c.train_format)] = c.record_id
    return {by[(pair, SIDES[0], fmt)]: by[(pair, SIDES[1], fmt)]
            for (pair, side, fmt) in by if side == SIDES[0]}
