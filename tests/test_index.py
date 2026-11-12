"""The base-text index (D-043; invariant tests 2 and 6), built through the real pipeline:
encode -> stream -> decode -> index.

Set up so the plausible bugs cannot pass:
- the name occurs only inside a longer word and in another case, so a whole-word or case-sensitive
  index misses it;
- one value occurs only where a literal special-token string was stripped out of the source, so an
  index built from the source text, rather than the decoded stream, misses it;
- one value is split across two documents, so an index that ignores segment boundaries reports it.
"""

from __future__ import annotations

import pytest

from recordleak.corpus.index import index_streams
from recordleak.corpus.stream import build_stream
from recordleak.corpus.tokenizer import EOS, train_tokenizer

DOCS = [
    ("d0", "The XXGOUFROUTRARYY festival and other words."),       # name inside a longer word, upper case
    ("d1", "Tickets cost 9120854317 in total; also 77 and 8."),      # 085431 inside a longer digit run
    ("d2", f"stray quote: mupe{EOS}fea appears after stripping"),   # 'mupefea' only after the special is removed
    ("d3", "this document ends with brakon"),                        # 'brakonvel' split across d3 / d4
    ("d4", "vel starts the next one, then 4410 22"),                # '441022' split by a space
    ("d5", "ten digits 5550001234 and 12-3456"),
]


@pytest.fixture(scope="module")
def index():
    tok = train_tokenizer([t for _, t in DOCS] * 50, vocab_size=400)
    stream = build_stream(tok, DOCS, [], seed=0)
    assert stream.specials_stripped == 1
    return index_streams(tok, [stream], digit_lengths=[6, 10], width=18, min_len=4)


def test_words_are_found_inside_longer_words_and_in_any_case(index):
    assert index.has_word("Goufroutrar")
    assert index.has_word("festival") and not index.has_word("Zimbrelt")


def test_a_join_created_by_stripping_a_special_string_is_found(index):
    assert index.has_word("Mupefea")


def test_nothing_is_found_across_a_document_boundary(index):
    assert not index.has_word("Brakonvel")
    assert index.has_word("brakon")


def test_digits_inside_longer_runs_count_and_separators_break_runs(index):
    assert index.has_digits("085431") and index.has_digits("912085")
    assert not index.has_digits("441022") and not index.has_digits("123456")
    assert index.has_digits("5550001234") and not index.has_digits("5550001235")


def test_out_of_range_queries_are_refused(index):
    with pytest.raises(ValueError):
        index.has_word("abc")
    with pytest.raises(ValueError):
        index.has_digits("12345")


def test_save_and_load_round_trip(index, tmp_path):
    index.save(tmp_path)
    from recordleak.corpus.index import BaseIndex
    again = BaseIndex.load(tmp_path)
    assert again.has_word("Goufroutrar") and again.has_digits("085431") and again.has_digits("5550001234")
