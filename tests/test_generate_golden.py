"""The generator's output must not change unless a change means to change it.

GOLDEN was recorded on 2026-11-25 with the generator and near-miss filter as they generated core-v2, before
the filter's comparison windows were cached. Any later change to the generator, the filter, the templates or
the rendering must reproduce it byte for byte, or it changes what the model trains on. A change that is
meant to alter the output must say so: record a new GOLDEN in the same commit, with the reason, under a new
canary set id for any real set.
"""

from __future__ import annotations

import random

import pytest

from golden_generate import golden, synthetic_list
from recordleak.canary import nearmiss
from recordleak.canary.namegen import WordGenerator

GOLDEN = {
    "blocks": "99898d4c939dcd5e317d5dbe5af2a27dcf60aa3a4806ec90bcfa117cbf5707b8",
    "templates": "a60431baa93faef8332e2b8a3e45f825ba6408efb8c7ed44ede63d1374745fc7",
    "pools": "a587dabff36d2263175994c9521d7da8aa9370df744026f41483f9757498340c",
    "canaries": "021187b262bd220f5940f15d337ba2ff354d848f2b493498c4b54cdf890c75ae",
    "fillers": "996516be7091a13022fe1c4e9448ec17dca25910c828022824d52139bc3f26ad",
    "draw_stats": "f21b162288e2766eed4d847bfe11cd0d8bc58a985853ee55a2aead8d3ee69b59",
    "counts": "104 canaries, 1300 fillers, 4 pools",
}


def test_the_golden_canary_set_is_byte_identical(tmp_path):
    assert golden(tmp_path) == GOLDEN


def _reference_edit_distance(f, c):
    """The window built fresh on every call, as before the cache."""
    lo = int(len(c) * (1 - nearmiss.MAX_NORMALIZED_DISTANCE)) - 1
    hi = int(len(c) / (1 - nearmiss.MAX_NORMALIZED_DISTANCE)) + 1
    pool = [e for n in range(max(lo, 1), hi + 1) for e in f._by_len.get(n, ())]
    if not pool:
        return None
    hit = nearmiss._rf_process.extractOne(c, pool, scorer=nearmiss._rf_lev.normalized_distance,
                                          score_cutoff=nearmiss.MAX_NORMALIZED_DISTANCE)
    return ("edit_distance", hit[0]) if hit else None


@pytest.mark.skipif(nearmiss._rf_process is None, reason="rapidfuzz not installed")
def test_the_cached_windows_give_the_same_verdict_and_entry():
    """Rule and matched entry, for candidates of every length the generator makes, short and long lists."""
    gen, rng = WordGenerator(), random.Random(5)
    f = nearmiss.NearMissFilter(synthetic_list(2, 12_000))
    for syllables in (2, 3, 4, 5):
        for _ in range(300):
            c = nearmiss.normalize(gen.draw(rng, syllables))
            got = f._edit_distance(c)
            assert (None if got is None else (got.rule, got.entry)) == _reference_edit_distance(f, c), c


def test_progress_lines_change_nothing_and_reach_the_end(tmp_path):
    """A line per record, and the output still byte-identical: progress reads counters, never the RNG."""
    lines = []
    assert golden(tmp_path, progress_every=1, log=lines.append) == GOLDEN
    total = int(GOLDEN["counts"].split()[0]) + int(GOLDEN["counts"].split()[2])
    assert len(lines) == total and lines[-1].startswith(f"generate: {total:,}/{total:,} records (fillers)")
    assert "word draws per accepted word" in lines[-1] and "s to go" in lines[-1]
