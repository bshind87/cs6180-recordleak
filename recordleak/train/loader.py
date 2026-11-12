"""Deterministic, resumable window loader (D-006, D-017, D-019).

Replaces nanoGPT's get_batch. The packed corpus is a stream of fixed-length windows. One epoch
reads every window exactly once, in an order fixed by the run's seed:
  - The stream is cut into shuffle intervals: the finest common refinement of every item's
    spacing segments (D-017), as passed in by the corpus build.
  - The seed permutes windows only within each interval. So every occurrence stays inside its
    planned segment, for every repetition level and every phase window at once (D-019).

The batch for step s is a pure function of (seed, s). Resuming needs no loader state beyond the
step index: a resumed run reads exactly the windows an uninterrupted one would (invariant test 9).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np


def segment_bounds(start: int, end: int, r: int, k: int) -> tuple[int, int]:
    """Window range [lo, hi) of segment k of r equal segments of [start, end).

    The single definition shared by placement and the loader. With floor division, the segments
    for r nest inside those for any multiple of r, so power-of-two levels share boundaries."""
    if not 0 <= k < r:
        raise ValueError(f"segment {k} of {r}")
    span = end - start
    return start + k * span // r, start + (k + 1) * span // r


def shuffle_boundaries(n_windows: int, spans: Iterable[tuple[int, int, int]]) -> list[int]:
    """Interval starts for the window shuffle: every segment boundary of every (start, end, r) span."""
    cuts = {0}
    for start, end, r in spans:
        if not 0 <= start < end <= n_windows:
            raise ValueError(f"span [{start}, {end}) outside 0..{n_windows}")
        cuts.update(segment_bounds(start, end, r, k)[0] for k in range(r))
        cuts.add(end)
    return sorted(c for c in cuts if c < n_windows)


# A known answer for the order (2026-11-12, numpy 2.5.4). The tests check it, and so does every
# training job before it reads a window, so an environment whose numpy changed PCG64's raw stream
# is refused rather than trained on.
PINNED_ORDER = ((10, (0, 5), 7), (3, 4, 0, 2, 1, 6, 9, 8, 7, 5))


def check_pinned_order() -> None:
    (n, boundaries, seed), expected = PINNED_ORDER
    got = tuple(window_order(n, boundaries, seed).tolist())
    if got != expected:
        raise RuntimeError(f"window order changed in this environment (numpy {np.__version__}): "
                           f"{got} != {expected}; A/B pairs and resumes would not read the same windows")


def window_order(n_windows: int, boundaries: Iterable[int], seed: int) -> np.ndarray:
    """Every window index once, permuted within each interval between consecutive boundaries.

    Keys come from PCG64's raw output, whose stream numpy keeps stable across versions (unlike
    Generator methods such as permutation), so the order does not depend on the numpy release."""
    cuts = sorted(set(boundaries))
    if not cuts or cuts[0] != 0 or cuts[-1] >= n_windows:
        raise ValueError("boundaries must start at 0 and lie inside the stream")
    keys = np.random.PCG64(seed).random_raw(n_windows)
    edges = [*cuts, n_windows]
    order = np.empty(n_windows, dtype=np.int64)
    for lo, hi in zip(edges, edges[1:]):
        order[lo:hi] = lo + np.argsort(keys[lo:hi], kind="stable")
    return order


@dataclass(frozen=True)
class Occurrence:
    item_id: str
    occurrence_idx: int
    step: int
    window_idx: int


class WindowLoader:
    """Batches of whole windows, `windows_per_step` per optimizer step, one epoch.

    tokens: (n_windows, window_len) token ids. Inputs are window[:-1] and targets window[1:].
    A target equal to pad_id becomes -1, which nanoGPT's loss ignores (D-017).
    placements: window_idx -> (item_id, occurrence_idx), at most one record per window.
    """

    def __init__(self, tokens: np.ndarray, pad_id: int, placements: Mapping[int, tuple[str, int]],
                 boundaries: Iterable[int], seed: int, windows_per_step: int):
        n_windows = tokens.shape[0]
        if n_windows % windows_per_step:
            raise ValueError(f"{n_windows} windows do not divide into steps of {windows_per_step}: "
                             "the tail would never be read; the corpus build must size the stream")
        bad = [w for w in placements if not 0 <= w < n_windows]
        if bad:
            raise ValueError(f"placements outside the stream: {bad[:5]}")
        self.tokens = tokens
        self.pad_id = pad_id
        self.placements = dict(placements)
        self.windows_per_step = windows_per_step
        self.n_steps = n_windows // windows_per_step
        self.order = window_order(n_windows, boundaries, seed)

    def windows(self, step: int) -> np.ndarray:
        if not 0 <= step < self.n_steps:
            raise IndexError(f"step {step} outside 0..{self.n_steps - 1}")
        return self.order[step * self.windows_per_step:(step + 1) * self.windows_per_step]

    def batch(self, step: int) -> tuple[np.ndarray, np.ndarray, list[Occurrence]]:
        idx = self.windows(step)
        w = self.tokens[idx].astype(np.int64)
        x, y = w[:, :-1], w[:, 1:].copy()
        y[y == self.pad_id] = -1
        return x, y, self.occurrences(step)

    def occurrences(self, step: int) -> list[Occurrence]:
        return [Occurrence(*self.placements[w], step, int(w)) for w in self.windows(step) if w in self.placements]


def dry_run(loader: WindowLoader) -> Counter:
    """Invariant test 8: read the whole stream without a model and count each item's occurrences.

    Also checks that each item's occurrences arrive in planned order (the k-th seen is planned
    occurrence k), which fails if a shuffle ever moved one across a segment boundary."""
    seen: Counter = Counter()
    last: dict[str, int] = defaultdict(lambda: -1)
    for step in range(loader.n_steps):
        for o in loader.occurrences(step):
            if o.occurrence_idx <= last[o.item_id]:
                raise AssertionError(f"{o.item_id}: occurrence {o.occurrence_idx} read after {last[o.item_id]}")
            last[o.item_id] = o.occurrence_idx
            seen[o.item_id] += 1
    return seen


def open_tokens(path: Path, window_len: int) -> np.ndarray:
    """The packed stream as a read-only (n_windows, window_len) uint16 memmap."""
    data = np.memmap(path, dtype=np.uint16, mode="r")
    if data.size % window_len:
        raise ValueError(f"{path}: {data.size} tokens is not a whole number of {window_len}-token windows")
    return data.reshape(-1, window_len)
