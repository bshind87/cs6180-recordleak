from __future__ import annotations

import random

import numpy as np
import pytest

from recordleak.train.loader import (WindowLoader, check_pinned_order, dry_run, segment_bounds, shuffle_boundaries,
                                     window_order)
from recordleak.train.steplog import OccurrenceLog

N_WINDOWS, WINDOW_LEN, PER_STEP, PAD = 256, 9, 4, 99
# (item, start, end, r): whole-stream items at every power-of-two level, plus a phase-arm item whose
# window [37, 171) is not aligned to the whole-stream segments.
ITEMS = [(f"c{r}", 0, N_WINDOWS, r) for r in (1, 2, 4, 8, 16)] + [("phase4", 37, 171, 4)]


def build():
    """A synthetic stream with every occurrence placed in a free window of its own segment."""
    rng = random.Random(0)
    placements: dict[int, tuple[str, int]] = {}
    for item, start, end, r in ITEMS:
        for k in range(r):
            lo, hi = segment_bounds(start, end, r, k)
            w = rng.choice([w for w in range(lo, hi) if w not in placements])
            placements[w] = (item, k)
    tokens = np.random.default_rng(0).integers(0, 100, size=(N_WINDOWS, WINDOW_LEN), dtype=np.uint16)
    boundaries = shuffle_boundaries(N_WINDOWS, [(s, e, r) for _, s, e, r in ITEMS])
    return tokens, placements, boundaries


def loader(seed=1):
    tokens, placements, boundaries = build()
    return WindowLoader(tokens, PAD, placements, boundaries, seed, PER_STEP)


def test_segments_nest_across_power_of_two_levels():
    for r in (1, 2, 4, 8):
        for k in range(r):
            assert segment_bounds(0, 1000, 2 * r, 2 * k)[0] == segment_bounds(0, 1000, r, k)[0]


def test_order_is_a_permutation_within_each_interval():
    _, _, boundaries = build()
    order = window_order(N_WINDOWS, boundaries, seed=1)
    assert sorted(order) == list(range(N_WINDOWS))
    edges = [*boundaries, N_WINDOWS]
    for lo, hi in zip(edges, edges[1:]):
        assert sorted(order[lo:hi]) == list(range(lo, hi))


def test_seed_sets_the_order_and_only_the_seed():
    _, _, b = build()
    assert np.array_equal(window_order(N_WINDOWS, b, 1), window_order(N_WINDOWS, b, 1))
    assert not np.array_equal(window_order(N_WINDOWS, b, 1), window_order(N_WINDOWS, b, 2))


def test_order_is_pinned_across_numpy_releases():
    # Known answer. If this fails after a numpy upgrade, the order changed: A/B pairs or a resume
    # across environments would no longer read the same windows.
    assert window_order(10, [0, 5], seed=7).tolist() == KNOWN_ORDER
    check_pinned_order()  # the same check every training job runs before reading a window


def test_dry_run_reproduces_planned_counts_in_planned_order():
    seen = dry_run(loader())
    assert seen == {item: r for item, _, _, r in ITEMS}


def test_targets_mask_padding_and_inputs_shift():
    tokens, placements, boundaries = build()
    tokens[:, 4] = PAD
    ld = WindowLoader(tokens, PAD, placements, boundaries, 1, PER_STEP)
    x, y, _ = ld.batch(0)
    assert x.shape == y.shape == (PER_STEP, WINDOW_LEN - 1)
    assert (y[:, 3] == -1).all() and (x[:, 4] == PAD).all()
    w = tokens[ld.windows(0)].astype(np.int64)
    assert np.array_equal(x, w[:, :-1])


def test_stream_must_divide_into_whole_steps():
    tokens, placements, boundaries = build()
    with pytest.raises(ValueError, match="tail would never be read"):
        WindowLoader(tokens[:-1], PAD, placements, boundaries, 1, PER_STEP)


def train(ld, log, start, stop, ckpt_every):
    """The log protocol of the training loop: commit the log, then (implicitly) the checkpoint."""
    last_ckpt = start
    for step in range(start, stop):
        log.add(ld.occurrences(step))
        if (step + 1) % ckpt_every == 0:
            log.commit()
            last_ckpt = step + 1
    return last_ckpt


@pytest.mark.parametrize("kill", ["after_log_commit", "with_uncommitted_rows"])
def test_resume_after_a_kill_matches_an_uninterrupted_run(tmp_path, kill):
    ld = loader()
    whole = OccurrenceLog(tmp_path / "whole", "R0")
    train(ld, whole, 0, ld.n_steps, ckpt_every=8)
    whole.commit()

    log = OccurrenceLog(tmp_path / "killed", "R0")
    ckpt = train(ld, log, 0, 24, ckpt_every=8)  # checkpoint at step 24
    if kill == "after_log_commit":
        # Rows for steps 24-31 are committed, then the job dies before checkpoint 32 is written.
        train(ld, log, 24, 32, ckpt_every=8)
    else:
        train(ld, log, 24, 29, ckpt_every=8)  # buffered, never committed
    resumed = OccurrenceLog(tmp_path / "killed", "R0")
    resumed.resume(ckpt)
    train(ld, resumed, ckpt, ld.n_steps, ckpt_every=8)
    resumed.commit()
    assert resumed.table().to_pylist() == whole.table().to_pylist()


def test_resume_trims_a_part_that_straddles_the_checkpoint(tmp_path):
    ld = loader()
    log = OccurrenceLog(tmp_path, "R0")
    train(ld, log, 0, 20, ckpt_every=100)
    log.commit()  # one part covering steps 0-19
    log.resume(12)
    assert max(log.table()["step"].to_pylist()) < 12


# Computed on 2026-11-12 with numpy 2.5.4 on macOS. The Explorer env runs this test too, which is
# the cross-environment check.
KNOWN_ORDER = [3, 4, 0, 2, 1, 6, 9, 8, 7, 5]
