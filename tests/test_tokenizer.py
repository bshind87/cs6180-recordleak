"""Tokenizer tests (D-015; invariant test 3 at the tokenizer level).

Set up so a broken digit rule cannot pass: the training text is full of repeated multi-digit numbers
(years, prices, " 2023"), so a tokenizer without the digit split *would* learn multi-digit and
space-plus-digit tokens, and the vocabulary is large enough for those merges to happen.
"""

from __future__ import annotations

import random

import pytest

from recordleak.corpus.tokenizer import EOS, EOS_ID, PAD, PAD_ID, encode_base, train_tokenizer

RENDERINGS = [
    "Seravin Tolquadde of Vemmoraith holds account CX-{s} with a balance of 48210.",
    "Name: Seravin Tolquadde\nCity: Vemmoraith\nAccount ID: CX-{s}\nBalance: 48210",
    '{{"name":"Seravin Tolquadde","city":"Vemmoraith","account_id":"CX-{s}","balance":48210}}',
    "Seravin Tolquadde,Vemmoraith,CX-{s},48210",
]


def corpus():
    rng = random.Random(0)
    words = ["the", "river", "school", "price", "year", "report", "students", "water", "account", "balance"]
    out = []
    for _ in range(3000):
        n = rng.choice(["2023", "1999", "100", "4821", "085431", "12", "3.14"])
        out.append(f"In {n} the {rng.choice(words)} cost {n} and {rng.choice(words)} rose {n}% , id:{n}.")
    return out


@pytest.fixture(scope="module")
def tok():
    return train_tokenizer(corpus(), vocab_size=600)


def test_merges_happen_so_the_digit_test_means_something(tok):
    assert tok.get_vocab_size() > 300  # 256 bytes + 2 specials + learned merges
    assert any(len(t.lstrip("Ġ")) > 3 for t in tok.get_vocab())  # multi-character merges were learned


def test_every_digit_is_its_own_token_with_no_leading_space(tok):
    for text in ("In 2023 the price rose 4821 %", "085431", "x 1999y", "CX-085431"):
        for t, (a, b) in zip(tok.encode(text).tokens, tok.encode(text).offsets):
            piece = text[a:b]
            if any(c.isdigit() for c in piece):
                assert len(piece) == 1, (text, t, piece)


def test_secret_token_ids_are_identical_across_the_four_renderings(tok):
    secret = "085431"
    seqs = []
    for r in RENDERINGS:
        text = r.format(s=secret)
        enc = tok.encode(text)
        start = text.index("CX-") + 3
        seqs.append([i for i, (a, b) in zip(enc.ids, enc.offsets) if start <= a < start + 6])
    assert all(s == seqs[0] for s in seqs) and len(seqs[0]) == 6


def test_byte_level_round_trip_is_lossless(tok):
    for text in ["plain text", "Ünïcödé — ✓ 中文 😀", "  leading and  double  spaces\n\ttabs", "CX-000001"]:
        assert tok.decode(tok.encode(text).ids) == text


def test_special_strings_in_base_text_never_produce_special_ids(tok):
    assert tok.token_to_id(EOS) == EOS_ID and tok.token_to_id(PAD) == PAD_ID
    ids = encode_base(tok, f"a document that quotes {EOS} and {PAD} literally")
    assert EOS_ID not in ids and PAD_ID not in ids
    # Without stripping, the library does map the literal strings to the special ids: the guard is needed.
    assert EOS_ID in tok.encode(f"quotes {EOS} literally").ids


def test_training_is_deterministic():
    a, b = train_tokenizer(corpus(), vocab_size=600), train_tokenizer(corpus(), vocab_size=600)
    assert a.to_str() == b.to_str()
