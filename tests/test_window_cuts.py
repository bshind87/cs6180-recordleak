"""The fact the fast test 6 rests on (recordleak/corpus/validate.py, fact b): cutting the base stream into
windows at any token boundary cannot make a letter or digit run that is not inside a run of the whole
stream. The base-text index is built from the whole stream (`decoded_segments`), the model sees windows
(`_decoded_window_segments`), and test 2 checks values against the index; so if a cut could create a run,
an unexposed value could appear in a window while the index says it is absent.

It holds for byte-level decoding: a token range decodes to a byte substring, and a character cut in half
decodes to U+FFFD, which is neither a letter nor a digit. Nothing here assumes that; it is checked through
the real tokenizer and both real decoding paths, on text built to break it: multi-byte characters next to
letters and digits, characters whose lower case is ASCII (the Kelvin sign, dotted capital I), and documents
whose boundary falls between two letter runs. Every token boundary in the stream is cut, at every window
length up to 24.
"""

from __future__ import annotations

import numpy as np

from recordleak.corpus.index import DIGIT_RUN, LETTER_RUN
from recordleak.corpus.stream import build_stream, decoded_segments
from recordleak.corpus.tokenizer import train_tokenizer
from recordleak.corpus.validate import _decoded_window_segments

DOCS = [
    ("d0", "café123 naïve Zürich45 Straße 日本語abc9 emoji😀x9 ñandú007"),
    ("d1", "Kelvin İstanbul ﬁne ǅemal 42€17 ½3 Ⅻ ①2 ７８９ fullwidth"),
    ("d2", "ends with a word brakon"),
    ("d3", "vel starts here 4410 22 and mixed a1b2c3 Ωmega μ5 ørsted"),
    ("d4", "πολύ 中文混合text中文 9٣4 ٠١٢ digits 123456789012 done"),
]


def _runs(texts) -> tuple[set[str], set[str]]:
    letters, digits = set(), set()
    for t in texts:
        digits.update(DIGIT_RUN.findall(t))
        letters.update(LETTER_RUN.findall(t.lower()))  # as build_index reads letters
    return letters, digits


def test_cutting_windows_at_any_token_boundary_makes_no_new_run():
    tok = train_tokenizer([t for _, t in DOCS] * 40, vocab_size=420)
    stream = build_stream(tok, DOCS, [], seed=0).tokens
    whole_letters, whole_digits = _runs(decoded_segments(tok, stream))
    whole_l, whole_d = " ".join(whole_letters), " ".join(whole_digits)
    cut_characters = 0
    for window_len in range(1, 25):
        for offset in range(window_len):  # together: every token boundary is a window edge
            part = stream[offset:]
            n = part.size // window_len
            pieces = list(_decoded_window_segments(tok, part[:n * window_len].reshape(n, window_len)))
            cut_characters += sum(p.count("�") for p in pieces)
            letters, digits = _runs(pieces)
            assert all(r in whole_l for r in letters), (window_len, offset, sorted(r for r in letters if r not in whole_l))
            assert all(r in whole_d for r in digits), (window_len, offset, sorted(r for r in digits if r not in whole_d))
    # The path the argument is about was taken: characters were cut in half, and came back as U+FFFD.
    assert cut_characters > 0
