"""Invariant tests on a built pair of corpora (design.md §7). Run at every corpus build; a problem in any
test blocks training.

Tests 1 and 7 (value counts, pair and block structure) run in the canary generator on every generation
(`validate_canary_set`). This module runs the rest against the packed files themselves:
  2  no generated value of any field occurs in the base text or background (D-043)
  3  a canary's secret has identical token ids in all four renderings
  4  every occurrence sits at a window start as EOS · record · EOS · padding, inside the window
  5  placement counts equal the plan, and occurrence k of r lies in segment k of r of its span
  6  no unexposed-side value occurs anywhere in that corpus's packed text, either split (see below)
  8  a dry run of the loader reproduces the planned counts, in planned order
 10  corpora A and B are token-identical outside the record slots, with identical placement plans

Test 5 recomputes each span from the block's own repetition level and phase window, independently of
the packer, so an off-by-one there cannot hide behind shared code.

**Test 6, fast (the default) and exhaustive** (2026-11-25). The exhaustive form decodes every window of
both corpora (about 1.1e9 tokens each at core size) and indexes all of that text. The fast form proves
the same thing from three cheaper facts:
  a. outside the record slots, every packed token equals the base stream at the same position, both
     splits (a numpy comparison). The stream files are the ones the base-text index was built from:
     `load_prepared` checks both against the prepare manifest's checksums;
  b. so every letter or digit run the model can see outside a slot is a substring of a run of the base
     stream: decoding is byte-level, and cutting a window at a token boundary only shortens runs (a cut
     character decodes to U+FFFD, neither letter nor digit). tests/test_window_cuts.py pins this for the
     real tokenizer. Test 2 already checks every generated value against that index;
  c. the record slots themselves are decoded and indexed, as are any windows that fail (a), whole.
A value in the base text is reported by test 2 rather than here, so the two forms give identical
problem lists whenever test 2 passes. `--test6 both` runs both and reports any disagreement.

Every test logs a flushed timing line (`validate: test N ...`); they stay in every build.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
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


def _decoded_window_segments(tok: Tokenizer, windows, batch: int = 4096):
    """Text of every run of non-special tokens inside each window (rows may differ in length); never
    across a window boundary or a special token."""
    pending: list[list[int]] = []
    for row in windows:
        special = np.flatnonzero((row == EOS_ID) | (row == PAD_ID))
        edges = np.concatenate([[-1], special, [row.size]])
        pending += [row[lo + 1:hi].tolist() for lo, hi in zip(edges[:-1], edges[1:]) if hi - lo > 1]
        if len(pending) >= batch:
            yield from tok.decode_batch(pending, skip_special_tokens=False)
            pending = []
    if pending:
        yield from tok.decode_batch(pending, skip_special_tokens=False)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class Prepared:
    """A prepared base whose stream files and base-text index match the prepare manifest's checksums, so
    the index is known to be built from exactly these streams (the fast test 6 depends on it)."""
    manifest: dict
    train: np.ndarray  # the whole training stream; the packer uses a prefix of it
    val: np.ndarray
    index: BaseIndex


def load_prepared(prepared: Path) -> Prepared:
    m = json.loads((prepared / "prepare_manifest.json").read_text())
    bad = [f"stream_{s}.bin" for s in ("train", "val")
           if _sha256(prepared / f"stream_{s}.bin") != m["splits"][s]["stream_sha256"]]
    if _sha256(prepared / "base_index" / "base_index.npz") != m["base_index_sha256"]:
        bad.append("base_index/base_index.npz")
    if bad:
        sys.exit(f"{prepared}: {', '.join(bad)} do not match the checksums in prepare_manifest.json")
    return Prepared(m, np.fromfile(prepared / "stream_train.bin", dtype=np.uint16),
                    np.fromfile(prepared / "stream_val.bin", dtype=np.uint16), BaseIndex.load(prepared / "base_index"))


def _log(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def _unexposed_values(canaries: list[Record], block_of: dict, side: str) -> tuple[list[str], list[str]]:
    unexposed = [c for c in canaries if block_of[c.block_id].side != side]
    return (sorted({w for c in unexposed for w in _values(c)[0]}),
            sorted({d for c in unexposed for d in _values(c)[1]}))


def _report_6(cid: str, words: list[str], digits: list[str], segments) -> list[str]:
    lengths = sorted({len(d) for d in digits}) or [6]
    seen = build_index(segments, lengths, width=max([18, *map(len, words)]), min_len=min([4, *map(len, words)]))
    return ([f"{cid}: unexposed value {w!r} occurs in the packed text" for w in words if seen.has_word(w)]
            + [f"{cid}: unexposed value {d} occurs in the packed text" for d in digits if seen.has_digits(d)])


def _test6_exhaustive(tok, cid, words, digits, train, val) -> list[str]:
    segments = (s for part in (train, val) for s in _decoded_window_segments(tok, np.asarray(part)))
    return _report_6(cid, words, digits, segments)


def _windows_off_base(packed: np.ndarray, stream: np.ndarray, slot_len: np.ndarray, chunk: int = 1 << 15) -> np.ndarray:
    """Indices of windows whose tokens outside the record slot differ from the stream's (fast test 6, a)."""
    n, L = packed.shape
    cols = np.arange(L)
    off = []
    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk)
        diff = np.asarray(packed[lo:hi]) != stream[lo * L:hi * L].reshape(hi - lo, L)
        diff &= cols[None, :] >= slot_len[lo:hi, None]
        off.extend((lo + np.flatnonzero(diff.any(axis=1))).tolist())
    return np.asarray(off, dtype=np.int64)


def _test6_fast(tok, cid, words, digits, train, val, placements,
                streams: tuple[np.ndarray, np.ndarray]) -> tuple[list[str], list[str]]:
    """(problems from fact a, value lines); the value lines are the exhaustive form's when test 2 passes."""
    problems: list[str] = []
    rows: list[np.ndarray] = []
    for part, stream, name, slots in ((train, streams[0], "train", placements), (val, streams[1], "val", [])):
        n, L = part.shape
        if stream.size < n * L:
            return [f"{cid} {name}: {n * L} packed tokens but the base stream has only {stream.size}"], \
                   _test6_exhaustive(tok, cid, words, digits, train, val)
        slot_len = np.zeros(n, dtype=np.int64)
        for r in slots:
            slot_len[r["window_idx"]] = r["slot_len"]
        off = _windows_off_base(part, stream, slot_len)
        if off.size:
            problems.append(f"{cid} {name}: {off.size} windows differ from the base stream outside their record "
                            f"slots, first {off[:3].tolist()}")
            rows += [np.asarray(part[w]) for w in off]  # searched whole, as the exhaustive form would
        rows += [np.asarray(part[r["window_idx"], :r["slot_len"]]) for r in slots]
    return problems, _report_6(cid, words, digits, _decoded_window_segments(tok, rows))


@contextmanager
def _timed(timings: dict[str, float], label: str, log):
    t = time.time()
    yield
    timings[label] = timings.get(label, 0.0) + time.time() - t
    log(f"validate: {label} took {time.time() - t:,.1f} s")


def validate(tok: Tokenizer, out: Path, corpus_ids: dict[str, str], blocks: list[Block], canaries: list[Record],
             fillers: list[Record], base_index: BaseIndex, window_len: int, windows_per_step: int,
             streams: tuple[np.ndarray, np.ndarray] | None = None, test6: str = "fast",
             timings: dict[str, float] | None = None, log=_log) -> dict[int, list[str]]:
    """`streams` (train, val) are the base streams the corpora were packed from and the base-text index was
    built from (`load_prepared`); the fast test 6 needs them. `test6` is fast, exhaustive or both."""
    if test6 not in ("fast", "exhaustive", "both"):
        raise ValueError(f"test6 must be fast, exhaustive or both, not {test6!r}")
    if test6 != "exhaustive" and streams is None:
        raise ValueError("the fast test 6 needs the base streams")
    timings = {} if timings is None else timings
    p: dict[int, list[str]] = defaultdict(list)
    block_of = {b.block_id: b for b in blocks}
    records = {r.record_id: r for r in canaries + fillers}

    # 2 -------------------------------------------------------------------------------------------
    with _timed(timings, "test 2", log):
        for r in records.values():
            words, digits = _values(r)
            p[2] += [f"{r.record_id}: {w!r} occurs in the base text" for w in words if base_index.has_word(w)]
            p[2] += [f"{r.record_id}: {d} occurs in the base text" for d in digits if base_index.has_digits(d)]

    # 3 -------------------------------------------------------------------------------------------
    with _timed(timings, "test 3", log):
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
        with _timed(timings, f"test 4 {cid}", log):
            for row in pl:
                rec = records[row["item_id"]]
                want = [EOS_ID, *tok.encode(rec.renderings[rec.train_format].text).ids, EOS_ID]
                got = train[row["window_idx"], :row["slot_len"]].tolist()
                if not (len(want) <= row["slot_len"] < window_len and got[:len(want)] == want
                        and all(t == PAD_ID for t in got[len(want):])):
                    p[4].append(f"{cid} window {row['window_idx']}: not EOS · {row['item_id']} · EOS · padding")

        # 5 ---------------------------------------------------------------------------------------
        with _timed(timings, f"test 5 {cid}", log):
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
        words, digits = _unexposed_values(canaries, block_of, side)
        slow = quick = None
        if test6 in ("exhaustive", "both"):
            with _timed(timings, f"test 6 exhaustive {cid}", log):
                slow = _test6_exhaustive(tok, cid, words, digits, train, val)
        if test6 in ("fast", "both"):
            with _timed(timings, f"test 6 fast {cid}", log):
                structural, quick = _test6_fast(tok, cid, words, digits, train, val, pl, streams)
            p[6] += structural
        p[6] += slow if slow is not None else quick
        if slow is not None and quick is not None and quick != slow:
            p[6].append(f"{cid}: fast and exhaustive test 6 disagree: only fast {sorted(set(quick) - set(slow))}, "
                        f"only exhaustive {sorted(set(slow) - set(quick))}, same lines in another order "
                        f"{set(quick) == set(slow)}")

        # 8 ---------------------------------------------------------------------------------------
        with _timed(timings, f"test 8 {cid}", log):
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
    with _timed(timings, "test 10", log):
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
            p[10].append(f"training tokens differ outside the record slots at {len(diff)} positions, "
                         f"first {diff[:3].tolist()}")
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


def main(argv: list[str] | None = None) -> None:
    """Validate a built corpus pair again, without packing: `python -m recordleak.corpus.validate ...`.

    With --expect, the problems must equal the `invariant_problems` recorded in that build manifest,
    string for string and in order (the side-by-side check of the fast test 6 against a real build).
    Writes nothing; prints the timings and the verdict."""
    import argparse

    from recordleak.canary.schema import read_jsonl
    from recordleak.corpus.tokenizer import load as load_tokenizer

    ap = argparse.ArgumentParser(description=main.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepared", required=True, type=Path)
    ap.add_argument("--canaries", required=True, type=Path)
    ap.add_argument("--corpus-dir", required=True, type=Path, help="the build's --out")
    ap.add_argument("--corpus-id", required=True)
    ap.add_argument("--window-len", type=int, default=1025)
    ap.add_argument("--window-multiple", type=int, default=512)
    ap.add_argument("--test6", choices=("fast", "exhaustive", "both"), default="both")
    ap.add_argument("--expect", type=Path, help="a build_manifest.json whose invariant_problems must be reproduced")
    args = ap.parse_args(argv)

    t0 = time.time()
    prep = load_prepared(args.prepared)
    cmanifest = json.loads((args.canaries / "manifest.json").read_text())
    if (cmanifest.get("base_index") or {}).get("sha256") != prep.manifest["base_index_sha256"]:
        sys.exit("the canary set was generated against a different base-text index (D-043)")
    _log(f"validate: loading and checksums took {time.time() - t0:,.1f} s")
    tok = load_tokenizer(args.prepared / "tokenizer" / "tokenizer.json")
    blocks = read_jsonl(args.canaries / "blocks.jsonl", Block)
    canaries = read_jsonl(args.canaries / "canaries.jsonl", Record)
    fillers = read_jsonl(args.canaries / "fillers.jsonl", Record)
    ids = {"A": f"{args.corpus_id}-A", "B": f"{args.corpus_id}-B"}
    timings: dict[str, float] = {}
    t1 = time.time()
    problems = validate(tok, args.corpus_dir, ids, blocks, canaries, fillers, prep.index, args.window_len,
                        args.window_multiple, streams=(prep.train, prep.val), test6=args.test6, timings=timings)
    got = {str(k): v for k, v in sorted(problems.items())}
    verdict = {"test6": args.test6, "seconds_total": round(time.time() - t1, 1),
               "seconds": {k: round(v, 1) for k, v in timings.items()},
               "problems": {k: len(v) for k, v in got.items()}}
    ok = not problems
    if args.expect:
        want = json.loads(args.expect.read_text())["invariant_problems"]
        verdict["expected"] = {k: len(v) for k, v in want.items()}
        verdict["identical_to_expected"] = got == want
        verdict["differences"] = {k: {"only_now": [x for x in got.get(k, []) if x not in want.get(k, [])],
                                      "only_expected": [x for x in want.get(k, []) if x not in got.get(k, [])]}
                                  for k in sorted(set(got) | set(want)) if got.get(k) != want.get(k)}
        ok = got == want
    print(json.dumps(verdict, indent=2))
    if not ok:
        sys.exit("validate-only: " + ("the problems differ from --expect" if args.expect else "invariant tests failed"))


if __name__ == "__main__":
    main()
