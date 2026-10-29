from __future__ import annotations

import itertools
import math
import random

from recordleak.canary.namegen import CODAS, NUCLEI, ONSETS, WordGenerator, amount_space_log2, amount_string
from recordleak.canary.nearmiss import NearMissFilter, normalize


def all_words(gen: WordGenerator, syllables: int) -> list[str]:
    syl = [o + n for o, n in itertools.product(gen.onsets, gen.nuclei)]
    return [("".join(seq) + coda).capitalize()
            for seq in itertools.product(syl, repeat=syllables) for coda in gen.codas]


def test_one_syllable_space_is_exact_with_real_inventory():
    gen = WordGenerator()
    words = all_words(gen, 1)
    assert len(words) == len(set(words)) == gen.space_size(1) == len(ONSETS) * len(NUCLEI) * len(CODAS)


def test_multi_syllable_parse_is_unique_with_clashing_inventory():
    # Onsets that are prefixes of each other ("s", "st", "str"-like) and nuclei likewise,
    # which is where a naive generator would produce the same string twice.
    gen = WordGenerator(onsets=("s", "st", "t", "ts"), nuclei=("a", "ai", "i"), codas=("", "s", "t"))
    for n in (2, 3):
        words = all_words(gen, n)
        assert len(set(words)) == gen.space_size(n)


def test_draws_are_capitalised_ascii_words():
    gen, rng = WordGenerator(), random.Random(0)
    for _ in range(200):
        w = gen.draw(rng, 3)
        assert w.isascii() and w.isalpha() and w[0].isupper() and w[1:].islower()


def test_amount_space():
    rng = random.Random(1)
    assert all(len(amount_string(rng, 5)) == 5 and amount_string(rng, 5)[0] != "0" for _ in range(100))
    assert math.isclose(amount_space_log2(5), math.log2(90_000))


# --- near-miss filter (D-024) ------------------------------------------------

PLACES = ["Ostrava", "Zürich", "Rome", "Springfield", "Bratislava"]


def test_ostravel_is_rejected_by_edit_distance_or_prefix():
    r = NearMissFilter(PLACES).check("Ostravel")
    assert r is not None and r.rule in ("prefix", "edit_distance")


def test_containment_alone_would_miss_ostravel():
    assert "ostrava" not in normalize("Ostravel")


def test_diacritics_are_normalised():
    assert NearMissFilter(PLACES).check("Zurich").rule == "exact"


def test_contains_and_contained_in():
    f = NearMissFilter(PLACES)
    assert f.check("Newspringfieldton").rule in ("contains", "prefix")
    assert f.check("Atislav").rule == "contained_in"


def test_short_entries_do_not_trigger_containment():
    # "Rome" is shorter than 5 characters, so containing it is allowed.
    assert NearMissFilter(PLACES).check("Kromeshaund") is None


def test_edit_distance_threshold():
    f = NearMissFilter(["Kelvarin"])
    assert f.check("Kelvorin").rule == "edit_distance"   # 1 edit / 8
    assert f.check("Tamosk") is None


def test_clean_generated_name_passes():
    assert NearMissFilter(PLACES).check("Vemmoraith") is None
