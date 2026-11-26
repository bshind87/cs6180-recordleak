"""The exposure-cost measurement on real checkpoints (recordleak.eval.exposure_trained, 2026-11-26).

BM measured an untrained core-size model; bm_trained measured R0b, a tenth of the core's size, on its most
repeated canaries, which prune hardest. Neither is a checkpoint's real cost. The sample mode must therefore
be uniform over every 6-digit canary (not biased to the repeated ones) and reproducible, and its estimate
must be the sample mean times the population, labelled as such.
"""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import pytest

from recordleak.eval.exposure_trained import FULL_TREE_6, sample_rows, summarize_rows


def _rows(n):
    # (probe, secret, rep_level, exposed): half exposed, rep levels skewed like the core layout
    return [(SimpleNamespace(canary_id=f"C{i:05d}"), f"{i:06d}", (1, 4, 16, 256)[i % 4], i % 2 == 0) for i in range(n)]


def test_the_sample_is_uniform_reproducible_and_in_canary_order():
    rows = _rows(4000)
    a, b = sample_rows(rows, 400, seed=3), sample_rows(rows, 400, seed=3)
    assert a == b and [r[0].canary_id for r in a] == sorted(r[0].canary_id for r in a)
    assert sample_rows(rows, 400, seed=4) != a
    # Not biased to the most repeated: every rep level and both sides appear near their population share.
    reps, sides = Counter(r[2] for r in a), Counter(r[3] for r in a)
    assert all(70 <= reps[k] <= 130 for k in (1, 4, 16, 256)) and 160 <= sides[True] <= 240


def test_a_sample_larger_than_the_population_is_refused():
    with pytest.raises(SystemExit, match="only 10 6-digit canaries"):
        sample_rows(_rows(10), 11)


def test_the_estimate_is_the_sample_mean_times_the_population():
    def row(exposed, seconds, expansions):
        r = {"rank": 5, "exposure_bits": 1.0, "seconds": seconds, "expansions": expansions}
        return {"exposed": exposed, "bf16": dict(r), "fp32": dict(r, seconds=seconds * 2)}
    rows = [row(True, 0.1, FULL_TREE_6 // 10), row(False, 0.7, FULL_TREE_6 - 1), row(False, 0.4, FULL_TREE_6 // 2)]
    s = summarize_rows(rows, ["bf16", "fp32"], population=5000)
    assert s["all"]["seconds_mean"]["bf16"] == pytest.approx(0.4)
    assert s["all"]["estimated_seconds_per_checkpoint"] == pytest.approx({"bf16": 2000.0, "fp32": 4000.0})
    assert s["exposed"]["n"] == 1 and s["unexposed"]["n"] == 2
    # Without a uniform sample there is no population estimate: the most-repeated set would understate it.
    assert "all" not in summarize_rows(rows, ["bf16", "fp32"], population=None)
