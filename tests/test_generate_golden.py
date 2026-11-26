"""The generator's output must not change unless a change means to change it.

GOLDEN was first recorded on 2026-11-25 with the generator and near-miss filter as they generated core-v2,
before the filter's comparison windows were cached, and re-recorded the same day for D-052 (no generated
value inside another), from an Explorer run, the path that generates core-v3. Both edit-distance paths
(rapidfuzz and the pure-Python fallback) reproduce it. Any later change to the generator, the filter, the templates or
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
    # D-052 (no value inside another), recorded from Explorer, suite 12147690 at 33e3a90, rapidfuzz path;
    # the laptop produced the same. The first change is filler F000910 ("Boslora" lay inside "Bosloras");
    # blocks, templates, pools, canaries and the fillers before it are unchanged.
    "fillers": "aa268d8b5eb6002ac966a7149eccd089feb791bd557b5c70f5008751baff8ffd",
    "draw_stats": "54cd71b564483c4a9b0eeedd1d8b7bb42dfbb86af0209b1a47cb7516146a1b78",
    "counts": "104 canaries, 1300 fillers, 4 pools",
}


def test_the_golden_canary_set_is_byte_identical(tmp_path):
    got = golden(tmp_path)
    # On a mismatch the whole result goes to the log, untruncated: a new golden is recorded from it (D-052).
    assert got == GOLDEN, "golden mismatch; this run produced:\n" + "\n".join(f"GOT {k} {v}" for k, v in got.items())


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
    assert "word draws per accepted word" in lines[-1] and "about 0s to go, ETA " in lines[-1]


def test_progress_gives_the_eta_as_a_clock_time_and_a_duration():
    """Halfway through after 2h10m: 2h10m to go, and the ETA is start + 4h20m on the local clock."""
    import time
    from types import SimpleNamespace

    from recordleak.canary.generate import Progress

    start = time.mktime((2026, 11, 25, 22, 0, 0, 0, 0, -1))  # a Wednesday, 22:00 local
    now = [start]
    src = SimpleNamespace(used_words=set(), stats={"w": SimpleNamespace(draws=0)})
    lines = []
    p = Progress(src, total=1000, every=500, log=lines.append, clock=lambda: now[0])
    src.used_words.update(range(100))
    src.stats["w"].draws = 320
    now[0] = start + 2 * 3600 + 10 * 60
    for _ in range(500):
        p.record("canaries")
    assert lines == ["generate: 500/1,000 records (canaries), 2h10m elapsed, 100 words accepted, 3.20 word "
                     "draws per accepted word, about 2h10m to go, ETA Thu 02:20"]
