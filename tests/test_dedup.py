"""The dedup filter analysis (recordleak.analysis.dedup). Needs the `analysis` extra; skipped elsewhere.

Each test plants the case a wrong implementation would get wrong: pairs on both sides of a threshold, a record just
short of the exact-substring length, exact copies that must collapse to one.
"""

from __future__ import annotations

import pytest

pytest.importorskip("datasketch")
pytest.importorskip("scipy")

from recordleak.analysis import dedup as dd  # noqa: E402


def test_shingles_are_word_five_grams_and_a_short_text_is_one_shingle():
    assert dd.shingles("a b c d e f") == {"a b c d e", "b c d e f"}
    assert dd.shingles("a b c") == {"a b c"}


def test_edit_similarity_over_token_sequences():
    assert dd.edit_similarity([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == 1.0
    assert dd.edit_similarity([1, 2, 3, 4, 5], [1, 2, 3, 4, 9]) == pytest.approx(0.8)
    assert dd.edit_similarity([1, 2, 3, 4], [9, 9, 9, 9]) == 0.0


def test_lsh_candidate_probability_matches_the_papers_formula():
    assert dd.lsh_candidate_probability(0.8) == pytest.approx(1 - (1 - 0.8 ** 20) ** 450)
    assert dd.lsh_candidate_probability(0.7) < 0.31 < dd.lsh_candidate_probability(0.75)


def test_neardup_confirms_only_pairs_above_the_edit_similarity_threshold():
    base = " ".join(f"word{i}" for i in range(40))
    near = base.replace("word39", "other")                     # one token of 40 changed: similarity 0.975
    far = " ".join(f"word{i}" for i in range(30)) + " " + " ".join(f"x{i}" for i in range(10))  # 0.75
    texts = [base, near, far]
    toks = [[hash(w) % 10_000 for w in t.split()] for t in texts]
    pairs = dd.neardup_pairs(texts, toks)
    assert (0, 1) in pairs
    assert (0, 2) not in pairs and (1, 2) not in pairs


def test_a_record_shorter_than_the_span_is_never_touched_and_a_repeated_long_one_is():
    short = list(range(49))
    long_ = list(range(100, 150))
    other = list(range(200, 260))
    assert dd.substr_hits([short, long_, other], copies=[5, 2, 1]) == [False, True, False]
    # a 50-token span shared by two different records touches both, even with one copy each
    shared = list(range(300, 350))
    assert dd.substr_hits([shared + [1], shared + [2]], copies=[1, 1]) == [True, True]


def test_the_family_sweep_merges_pairs_above_each_threshold():
    texts = ["a b c d e f g h i j", "a b c d e f g h i k", "q r s t u v w x y z"]
    toks = [[ord(c) for c in t.split()] for t in texts]
    out = dd.family_sweep([0, 1, 2], toks, texts, thresholds=(0.85, 0.95))
    assert out["records"] == 3 and out["pairs"] == 3
    assert out["left_after"] == {"0.85": 2, "0.95": 3}  # the first pair has similarity 0.9
    assert out["edit_similarity"]["max"] == pytest.approx(0.9)


def test_components_join_transitively():
    c = dd.Components(4)
    c.union(0, 1); c.union(2, 1)
    assert len({c.find(i) for i in range(4)}) == 2


def test_the_confirmation_threshold_is_strict_at_its_boundary():
    """Edit similarity exactly 0.8 is not a duplicate (the paper: "greater than 0.8"); 0.825 is."""
    a = list(range(40))
    assert dd.edit_similarity(a, a[:32] + [-1] * 8) == pytest.approx(0.8)
    assert not dd.is_duplicate(a, a[:32] + [-1] * 8)
    assert dd.is_duplicate(a, a[:33] + [-1] * 7)


def test_the_sweep_threshold_is_strict_at_its_boundary():
    texts = ["a b c d e f g h i j", "a b c d e f g h i k"]
    toks = [[ord(c) for c in t.split()] for t in texts]
    assert dd.family_sweep([0, 1], toks, texts, thresholds=(0.9,))["left_after"] == {"0.9": 2}
