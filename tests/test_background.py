from __future__ import annotations

import re
from collections import Counter

import pytest

from recordleak.canary.generate import _template_words
from recordleak.canary.templates import build_templates
from recordleak.corpus.background import SCHEMAS, generate_background
from recordleak.corpus.tokenizer import train_tokenizer


@pytest.fixture(scope="module")
def tok():
    return train_tokenizer([f"station temp {i} humidity {i * 7} product valve" for i in range(500)], vocab_size=400)


@pytest.fixture(scope="module")
def docs(tok):
    return generate_background(tok, "train", base_tokens=200_000, fraction=0.02, seed=1)


def test_fraction_and_thirds(docs):
    target = round(200_000 * 0.02 / 0.98)
    by_fmt = Counter()
    for d in docs:
        by_fmt[d.fmt] += d.n_tokens
    total = sum(by_fmt.values())
    # Overshoot is at most one document per format.
    assert target - 3 <= total <= target + 3 * max(d.n_tokens for d in docs)
    for fmt in ("kv", "json", "csv"):
        assert abs(by_fmt[fmt] - target / 3) <= max(d.n_tokens for d in docs)


def test_keys_share_no_word_with_the_canary_templates():
    canary_words = _template_words(build_templates())
    import random
    for make in SCHEMAS.values():
        for key in make(random.Random(0)):
            assert not set(re.findall(r"[a-z]+", key.lower())) & canary_words, key


def test_no_reserved_prefix_and_values_vary(docs):
    assert not any("CX-" in d.text for d in docs)
    lines = [ln for d in docs if d.fmt == "kv" for ln in d.text.splitlines() if ln.startswith("sku: ")]
    assert len(set(lines)) > 0.9 * len(lines)


def test_splits_and_seeds_differ_and_reruns_match(tok):
    a = generate_background(tok, "train", 20_000, 0.02, seed=1)
    assert [d.text for d in a] == [d.text for d in generate_background(tok, "train", 20_000, 0.02, seed=1)]
    assert [d.text for d in a] != [d.text for d in generate_background(tok, "val", 20_000, 0.02, seed=1)]
