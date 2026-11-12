"""Index of the base text the model will see, for rejecting generated values that already occur there
(Option A, D-043; invariant tests 2 and 6).

Built from the decoded base stream: base documents plus structured background, both splits, after
tokenization. Each document between two special tokens is decoded back to bytes. Decoding is
lossless, so this is exactly the stripped document text. Searching it is the same as searching what
any window of the packed stream can show the model, because a window holds substrings of these
segments, and special tokens separate segments.

- **Digits.** For each length n in use, every n-digit substring of every ASCII digit run. A value is
  present if it occurs inside any run, standalone or not. Length 6 is a 10^6-entry bitmap; other
  lengths are a sorted array of integers.
- **Words** (names and cities, case-insensitive). Every suffix of every lowercase ASCII letter run, cut
  to `width` bytes, sorted. A word of at most `width` letters is present if it is a prefix of some
  stored suffix, which is the same as being a substring of some letter run. Generated words are
  ASCII letters only, so they can only occur inside a letter run.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

DIGIT_RUN = re.compile(r"[0-9]+")
LETTER_RUN = re.compile(r"[a-z]+")


@dataclass
class BaseIndex:
    digits: dict[int, np.ndarray]  # n -> bool bitmap (n == 6) or sorted uint64
    suffixes: np.ndarray  # sorted, dtype S<width>
    width: int
    min_len: int
    stats: dict

    def has_digits(self, s: str) -> bool:
        n = len(s)
        if n not in self.digits or not s.isdigit() or not s.isascii():
            raise ValueError(f"no index for a {n}-digit value: {s!r}")
        table = self.digits[n]
        if table.dtype == bool:
            return bool(table[int(s)])
        i = np.searchsorted(table, np.uint64(int(s)))
        return bool(i < len(table) and table[i] == int(s))

    def has_word(self, w: str) -> bool:
        key = w.lower().encode("ascii")
        if not self.min_len <= len(key) <= self.width or not key.isalpha():
            raise ValueError(f"word {w!r} outside the indexed lengths {self.min_len}..{self.width}")
        i = np.searchsorted(self.suffixes, key)
        return bool(i < len(self.suffixes) and self.suffixes[i].startswith(key))

    def save(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "base_index.npz", suffixes=self.suffixes, **{f"digits_{n}": t for n, t in self.digits.items()})
        (out / "base_index.json").write_text(json.dumps(
            {"width": self.width, "min_len": self.min_len, "stats": self.stats}, indent=2) + "\n")

    @classmethod
    def load(cls, out: Path) -> "BaseIndex":
        meta = json.loads((out / "base_index.json").read_text())
        z = np.load(out / "base_index.npz")
        digits = {int(k.split("_")[1]): z[k] for k in z.files if k.startswith("digits_")}
        return cls(digits, z["suffixes"], meta["width"], meta["min_len"], meta["stats"])


def build_index(segments: Iterable[str], digit_lengths: Iterable[int], width: int, min_len: int) -> BaseIndex:
    lengths = sorted(set(digit_lengths))
    bitmap6 = np.zeros(10**6, dtype=bool) if 6 in lengths else None
    other: dict[int, list[np.ndarray]] = {n: [] for n in lengths if n != 6}
    runs: set[bytes] = set()
    n_segments = n_chars = 0
    for text in segments:
        n_segments += 1
        n_chars += len(text)
        for m in DIGIT_RUN.finditer(text):
            s = m.group()
            for n in lengths:
                if len(s) < n:
                    continue
                if n == 6:
                    for i in range(len(s) - 5):
                        bitmap6[int(s[i:i + 6])] = True
                else:
                    other[n].append(np.array([int(s[i:i + n]) for i in range(len(s) - n + 1)], dtype=np.uint64))
        runs.update(r.encode("ascii") for r in LETTER_RUN.findall(text.lower()) if len(r) >= min_len)
    suffixes = sorted({r[i:i + width] for r in runs for i in range(len(r) - min_len + 1)})
    digits: dict[int, np.ndarray] = {}
    coverage = {}
    for n in lengths:
        if n == 6:
            digits[6] = bitmap6
            coverage["6"] = float(bitmap6.mean())
        else:
            arr = np.unique(np.concatenate(other[n])) if other[n] else np.zeros(0, dtype=np.uint64)
            digits[n] = arr
            coverage[str(n)] = len(arr) / 10**n
    stats = {"segments": n_segments, "chars": n_chars, "distinct_letter_runs": len(runs),
             "suffixes": len(suffixes), "digit_coverage": coverage}
    return BaseIndex(digits, np.array(suffixes, dtype=f"S{width}"), width, min_len, stats)


def index_streams(tok, streams, digit_lengths: Iterable[int], width: int, min_len: int) -> BaseIndex:
    """The corpus build's entry point: one index over the decoded streams of both splits."""
    from recordleak.corpus.stream import decoded_segments

    def segments():
        for s in streams:
            yield from decoded_segments(tok, s.tokens)

    return build_index(segments(), digit_lengths, width, min_len)
