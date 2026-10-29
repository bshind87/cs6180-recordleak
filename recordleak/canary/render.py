"""Render a template pattern into text, recording the character span of every field.

A placeholder is exactly ``{name}``, ``{city}``, ``{account_id}`` or ``{amount}``.
Every other brace is literal text, so JSON patterns need no escaping:
``{"city":"{city}","balance":{amount}}``.
"""

from __future__ import annotations

import re
from typing import Mapping

from recordleak.canary.schema import FIELDS, SECRET_PREFIX

PLACEHOLDER = re.compile(r"\{(" + "|".join(FIELDS) + r")\}")


def placeholders(pattern: str) -> list[str]:
    """Field names in the order they appear in ``pattern``."""
    return [m.group(1) for m in PLACEHOLDER.finditer(pattern)]


def render_pattern(pattern: str, values: Mapping[str, str]) -> tuple[str, dict[str, tuple[int, int]]]:
    """Return ``(text, spans)``. Spans are ``[start, end)`` offsets into ``text``.

    ``spans`` has one entry per field, plus ``secret``: the digits of
    ``account_id`` after the reserved prefix (design.md §2).
    """
    out: list[str] = []
    spans: dict[str, tuple[int, int]] = {}
    pos = 0
    length = 0
    for m in PLACEHOLDER.finditer(pattern):
        literal = pattern[pos:m.start()]
        out.append(literal)
        length += len(literal)
        field = m.group(1)
        if field in spans:
            raise ValueError(f"placeholder {{{field}}} appears twice in pattern")
        value = values[field]
        spans[field] = (length, length + len(value))
        out.append(value)
        length += len(value)
        pos = m.end()
    out.append(pattern[pos:])
    if "account_id" in spans:
        start, end = spans["account_id"]
        spans["secret"] = (start + len(SECRET_PREFIX), end)
    return "".join(out), spans
