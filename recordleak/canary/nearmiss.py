"""Reject generated names and places that come close to real ones (D-024).

After normalizing case and diacritics, a candidate is rejected if, against
any list entry:
  * the normalized edit distance (Levenshtein / longer length) is <= 0.3,
  * either string contains the other, for entries of 5+ characters, or
  * the two share a common prefix of 6+ characters.

Real lists are large, so edit distance uses rapidfuzz when it is installed.
The pure-Python fallback is only for small lists (tests).
"""

from __future__ import annotations

import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

try:  # pragma: no cover - depends on the environment
    from rapidfuzz.distance import Levenshtein as _rf_lev
    from rapidfuzz import process as _rf_process
except ImportError:  # pragma: no cover
    _rf_lev = _rf_process = None

MAX_NORMALIZED_DISTANCE = 0.3
MIN_CONTAINMENT_LEN = 5
PREFIX_LEN = 6
_FALLBACK_LIMIT = 20_000


def normalize(s: str) -> str:
    decomposed = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in decomposed.lower() if "a" <= ch <= "z")


def _levenshtein(a: str, b: str, limit: int) -> int:
    """Edit distance, giving up early once it must exceed ``limit``."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        if min(cur) > limit:
            return limit + 1
        prev = cur
    return prev[-1]


@dataclass(frozen=True)
class Rejection:
    rule: str  # exact | edit_distance | contains | contained_in | prefix
    entry: str


class NearMissFilter:
    def __init__(self, entries: Iterable[str]):
        self.entries = sorted({e for e in (normalize(x) for x in entries) if len(e) >= 2})
        self._set = set(self.entries)
        self._prefixes = {e[:PREFIX_LEN] for e in self.entries if len(e) >= PREFIX_LEN}
        self._long = {e for e in self.entries if len(e) >= MIN_CONTAINMENT_LEN}
        # 5-gram -> entries containing it, for "candidate contained in entry".
        self._grams: dict[str, set[str]] = defaultdict(set)
        for e in self._long:
            for i in range(len(e) - MIN_CONTAINMENT_LEN + 1):
                self._grams[e[i:i + MIN_CONTAINMENT_LEN]].add(e)
        self._by_len: dict[int, list[str]] = defaultdict(list)
        for e in self.entries:
            self._by_len[len(e)].append(e)
        # Entries per length window, built once per window: rebuilding the window's list on every call was
        # about 40% of each check against the full lists (measured 2026-11-25). Same entries, same order.
        self._windows: dict[tuple[int, int], list[str]] = {}
        if _rf_lev is None and len(self.entries) > _FALLBACK_LIMIT:
            raise RuntimeError(f"{len(self.entries)} list entries need rapidfuzz; install it into the project env")

    def check(self, candidate: str) -> Rejection | None:
        c = normalize(candidate)
        if c in self._set:
            return Rejection("exact", c)
        if len(c) >= PREFIX_LEN and c[:PREFIX_LEN] in self._prefixes:
            return Rejection("prefix", c[:PREFIX_LEN])
        for i in range(len(c)):
            for j in range(i + MIN_CONTAINMENT_LEN, len(c) + 1):
                if c[i:j] in self._long:
                    return Rejection("contains", c[i:j])
        if len(c) >= MIN_CONTAINMENT_LEN:
            for e in self._grams.get(c[:MIN_CONTAINMENT_LEN], ()):
                if c in e:
                    return Rejection("contained_in", e)
        return self._edit_distance(c)

    def _edit_distance(self, c: str) -> Rejection | None:
        # Lengths that could be within the threshold: |a-b| <= 0.3 * max(a, b).
        lo = int(len(c) * (1 - MAX_NORMALIZED_DISTANCE)) - 1
        hi = int(len(c) / (1 - MAX_NORMALIZED_DISTANCE)) + 1
        pool = self._windows.get((lo, hi))
        if pool is None:
            pool = self._windows[(lo, hi)] = [e for n in range(max(lo, 1), hi + 1) for e in self._by_len.get(n, ())]
        if not pool:
            return None
        if _rf_process is not None:
            hit = _rf_process.extractOne(c, pool, scorer=_rf_lev.normalized_distance,
                                         score_cutoff=MAX_NORMALIZED_DISTANCE)
            return Rejection("edit_distance", hit[0]) if hit else None
        for e in pool:
            limit = int(MAX_NORMALIZED_DISTANCE * max(len(c), len(e)))
            if _levenshtein(c, e, limit) <= limit:
                return Rejection("edit_distance", e)
        return None
