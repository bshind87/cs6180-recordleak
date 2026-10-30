"""A small, valid canary set built by hand, so schema tests can mutate one thing at a time."""

from __future__ import annotations

import string
from dataclasses import dataclass, field

import pytest

from recordleak.canary.render import render_pattern
from recordleak.canary.schema import (
    FORMATS, SECRET_PREFIX, Arms, Block, EntropySettings, FieldValue, FrequencySettings, NameSyllables,
    Pool, Record, Rendering, Template,
)

PRIMARY = EntropySettings(secret_n_digits=6, city_syllables=2, name_syllables=NameSyllables(2, 3))
ORDER = ("city", "name", "account_id", "amount")
PATTERNS = {
    "prose": "In {city}, {name} holds account {account_id} with a balance of {amount}.",
    "kv": "City: {city}\nName: {name}\nAccount ID: {account_id}\nBalance: {amount}",
    "json": '{"city":"{city}","name":"{name}","account_id":"{account_id}","balance":{amount}}',
    "csv": "{city},{name},{account_id},{amount}",
}
NO_SHARING = FrequencySettings(None, 1)


def word(prefix: str, i: int) -> str:
    """A distinct capitalised word per (prefix, i), e.g. Citab."""
    a, b = divmod(i, 26)
    return prefix + string.ascii_lowercase[a] + string.ascii_lowercase[b]


def make_templates(level: str = "mid") -> dict[str, Template]:
    return {fmt: Template(f"{fmt}.{level}", fmt, level, ORDER, PATTERNS[fmt]) for fmt in FORMATS}


def make_record(rid: str, block_id: str | None, train_format: str, i: int, templates: dict[str, Template],
                city: str | None = None, city_shared: int = 1, amount: str | None = None,
                secret: str | None = None) -> Record:
    first, last = word("First", i), word("Last", i)
    secret = secret or f"{i:06d}"
    values = {"name": f"{first} {last}", "city": city or word("City", i),
              "account_id": SECRET_PREFIX + secret, "amount": amount or str(1000 + i)}
    fields = {
        "name": FieldValue(values["name"], 20.0, 1, first=first, last=last, first_shared_count=1),
        "city": FieldValue(values["city"], 10.0, city_shared),
        "account_id": FieldValue(values["account_id"], 6 * 3.321928094887362, 1,
                                 secret=secret, secret_n_digits=6),
        "amount": FieldValue(values["amount"], 16.0, 1),
    }
    formats = [train_format] if block_id is None else list(FORMATS)
    renderings = {}
    for fmt in formats:
        t = templates[fmt]
        text, spans = render_pattern(t.pattern, values)
        renderings[fmt] = Rendering(t.template_id, "train" if fmt == train_format else "probe", text, spans)
    return Record(rid, block_id, train_format, templates[train_format].template_id, fields, renderings,
                  {"version": "test", "seed": 0})


@dataclass
class CanarySet:
    blocks: list[Block]
    templates: list[Template]
    pools: list[Pool]
    canaries: list[Record]
    fillers: list[Record] = field(default_factory=list)

    def args(self):
        return self.blocks, self.templates, self.pools, self.canaries, self.fillers, PRIMARY


@pytest.fixture
def canary_set() -> CanarySet:
    """One core pair, one frequency pair sharing a city, one filler."""
    t = make_templates()
    blocks = [
        Block("B0001A", "PAIR0001", "A", "core", 16, "mid", ORDER, Arms(PRIMARY, NO_SHARING)),
        Block("B0001B", "PAIR0001", "B", "core", 16, "mid", ORDER, Arms(PRIMARY, NO_SHARING)),
        Block("B0002A", "PAIR0002", "A", "frequency", 4, "mid", ORDER, Arms(PRIMARY, FrequencySettings("POOL01A", 4))),
        Block("B0002B", "PAIR0002", "B", "frequency", 4, "mid", ORDER, Arms(PRIMARY, FrequencySettings("POOL01B", 4))),
    ]
    pools = [Pool("POOL01A", "A", "city", 2, ("Sharedcitya",), 4), Pool("POOL01B", "B", "city", 2, ("Sharedcityb",), 4)]
    canaries, i = [], 0
    for b in blocks:
        for fmt in FORMATS:
            shared = {"B0002A": "Sharedcitya", "B0002B": "Sharedcityb"}.get(b.block_id)
            canaries.append(make_record(f"C{i:05d}", b.block_id, fmt, i, t, city=shared,
                                        city_shared=4 if shared else 1))
            i += 1
    fillers = [make_record("F00001", None, "json", 100, t)]
    return CanarySet(blocks, list(t.values()), pools, canaries, fillers)
