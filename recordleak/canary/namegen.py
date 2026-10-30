"""Phonotactic word generator with an exactly countable candidate space.

A word of n syllables is ``(onset nucleus) * n`` followed by one optional
coda. Onsets are consonant-only and nuclei vowel-only, so a word splits
into alternating consonant and vowel runs in exactly one way, and each run
maps back to exactly one inventory item. Distinct draws therefore give
distinct strings, and the candidate space has exactly

    (|ONSETS| * |NUCLEI|) ** n * |CODAS|

members. Every component is drawn uniformly, so each raw draw carries exactly
``space_log2`` bits. Filtering and uniqueness rejection happen afterwards, in
the generator; accepted values are uniform over the accepted set only, so
their effective entropy is lower by the measured acceptance (design.md §2).
"""

from __future__ import annotations

import math
import random

VOWELS = set("aeiou")

ONSETS = (
    "b", "c", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "r", "s", "t", "v", "w", "z",
    "bl", "br", "ch", "cl", "cr", "dr", "fl", "fr", "gl", "gr", "kr", "pl", "pr", "sh", "sk", "sl",
    "sp", "st", "th", "tr",
)
NUCLEI = ("a", "e", "i", "o", "u", "ai", "ea", "ou")
CODAS = ("", "n", "r", "l", "s", "th", "nd", "rk")  # final syllable only; "" = open syllable


def _check_inventory(onsets, nuclei, codas) -> None:
    for o in onsets:
        assert o and not (set(o) & VOWELS) and o.isascii() and o.isalpha(), f"bad onset {o!r}"
    for n in nuclei:
        assert n and set(n) <= VOWELS, f"bad nucleus {n!r}"
    for c in codas:
        assert not (set(c) & VOWELS) and (c == "" or c.isalpha()), f"bad coda {c!r}"
    for inv in (onsets, nuclei, codas):
        assert len(set(inv)) == len(inv), "inventory has duplicates"


_check_inventory(ONSETS, NUCLEI, CODAS)


class WordGenerator:
    def __init__(self, onsets=ONSETS, nuclei=NUCLEI, codas=CODAS):
        _check_inventory(onsets, nuclei, codas)
        self.onsets, self.nuclei, self.codas = tuple(onsets), tuple(nuclei), tuple(codas)

    def space_size(self, syllables: int) -> int:
        return (len(self.onsets) * len(self.nuclei)) ** syllables * len(self.codas)

    def space_log2(self, syllables: int) -> float:
        return math.log2(self.space_size(syllables))

    def draw(self, rng: random.Random, syllables: int) -> str:
        if syllables < 1:
            raise ValueError("syllables must be >= 1")
        parts = []
        for _ in range(syllables):
            parts.append(rng.choice(self.onsets))
            parts.append(rng.choice(self.nuclei))
        parts.append(rng.choice(self.codas))
        return "".join(parts).capitalize()


def digit_string(rng: random.Random, n: int) -> str:
    """n uniform digits, leading zeros allowed (identifier secrets)."""
    return "".join(rng.choice("0123456789") for _ in range(n))


def amount_string(rng: random.Random, n_digits: int) -> str:
    """A uniform integer with exactly n_digits digits, no leading zero."""
    return str(rng.randrange(10 ** (n_digits - 1), 10 ** n_digits))


def amount_space_log2(n_digits: int) -> float:
    return math.log2(9 * 10 ** (n_digits - 1))
