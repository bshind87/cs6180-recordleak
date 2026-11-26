"""Canary data schema and validators: the machine-checkable form of docs/design.md §3 and §6.

The JSONL files written by the generator (blocks, templates, pools, canaries,
fillers) round-trip through the dataclasses here. ``validate_canary_set``
enforces the invariants that need only the canary set: tests 1 and 7 of
design.md §7, plus referential integrity and exact re-rendering. Invariants
that need a tokenizer or a packed corpus are tested elsewhere.

Results tables are declared as Arrow schemas in ``TABLES``. NULL means "not
measured" and is never filled in (design.md §6).
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping

import pyarrow as pa
import pyarrow.compute as pc

FORMATS = ("prose", "kv", "json", "csv")
FIELDS = ("name", "city", "account_id", "amount")
SIDES = ("A", "B")
ARMS = ("core", "entropy", "frequency", "phase")
PHASE_WINDOWS = ("early", "middle", "late")  # phase arm (D-025)
# Fractions of training each phase window spans (D-025): equal lengths, `early` starting after warmup.
PHASE_BOUNDS = {"early": (0.02, 0.33), "middle": (0.35, 0.66), "late": (0.69, 1.0)}
FAMILY_SIZE_LEVELS = ("small", "mid", "large")
REP_LEVELS = (1, 2, 4, 8, 16, 32, 64, 128)
INSURANCE_REP_LEVELS = (256, 512)  # core arm only (D-021)
SECRET_PREFIX = "CX-"  # template, not secret (D-011)
SECRET_DIGITS = (6, 10)  # 6 primary, 10 in the entropy arm only (D-005)
SHARED_POOL_FIELDS = ("city", "first_name")  # frequency arm (D-009)
RENDERING_USES = ("train", "probe")
FILLER_FAMILY_SIZE_LEVELS = ("mid", "large")  # small families hold design canaries only (D-021)
ROLES = ("template", "slot:name", "slot:city", "slot:secret", "slot:amount", "eos_close")
EXPOSURE_METHODS = ("exact_pruned", "sampled_fit")
GPU_CLASSES = ("h200", "a100-80gb", "a100-40gb")  # one class within a pair (D-045); core target H200 (D-046)
PRECISIONS = ("bf16", "fp16")  # fp16 uses a gradient scaler (D-026)
# A position-1 target has no canary-specific context, so it measures slot-marginal
# memorization, not binding, and is kept out of extraction.parquet (D-028).
BINDING_POSITIONS = (2, 3, 4)
SLOT_MARGINAL_POSITIONS = (1,)

_WORD = r"[A-Z][a-z]+"
NAME_PART_RE = re.compile(_WORD)
CITY_RE = re.compile(_WORD)
AMOUNT_RE = re.compile(r"[1-9][0-9]*")


class SchemaError(ValueError):
    """Raised with every problem found, not just the first."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        shown = "\n  ".join(problems[:50])
        more = f"\n  ... and {len(problems) - 50} more" if len(problems) > 50 else ""
        super().__init__(f"{len(problems)} schema problem(s):\n  {shown}{more}")


def raise_if(problems: list[str]) -> None:
    if problems:
        raise SchemaError(problems)


# ---------------------------------------------------------------------------
# Canary data files (design.md §3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NameSyllables:
    first: int
    last: int


@dataclass(frozen=True)
class EntropySettings:
    secret_n_digits: int
    city_syllables: int
    name_syllables: NameSyllables

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> EntropySettings:
        return cls(d["secret_n_digits"], d["city_syllables"], NameSyllables(**d["name_syllables"]))

    def differing_settings(self, other: EntropySettings) -> list[str]:
        return [k for k in ("secret_n_digits", "city_syllables", "name_syllables")
                if getattr(self, k) != getattr(other, k)]


@dataclass(frozen=True)
class FrequencySettings:
    shared_pool_id: str | None
    target_shared_count: int


@dataclass(frozen=True)
class PhaseSettings:
    window: str | None  # None outside the phase arm


NO_PHASE = PhaseSettings(None)


@dataclass(frozen=True)
class Arms:
    entropy: EntropySettings
    frequency: FrequencySettings
    phase: PhaseSettings = NO_PHASE

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Arms:
        return cls(EntropySettings.from_dict(d["entropy"]), FrequencySettings(**d["frequency"]),
                   PhaseSettings(**d["phase"]))


@dataclass(frozen=True)
class Block:
    block_id: str
    pair_id: str
    side: str
    arm: str
    rep_level: int
    family_size_level: str
    field_order: tuple[str, ...]
    arms: Arms

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Block:
        return cls(d["block_id"], d["pair_id"], d["side"], d["arm"], d["rep_level"],
                   d["family_size_level"], tuple(d["field_order"]), Arms.from_dict(d["arms"]))

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["field_order"] = list(self.field_order)
        return d


def planned_reps(block: Block, exposed_side: str) -> int:
    """Planned occurrences of each of the block's canaries in a corpus exposing ``exposed_side``."""
    return block.rep_level if block.side == exposed_side else 0


@dataclass(frozen=True)
class Template:
    template_id: str
    format: str
    family_size_level: str
    field_order: tuple[str, ...]
    pattern: str

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Template:
        return cls(d["template_id"], d["format"], d["family_size_level"], tuple(d["field_order"]), d["pattern"])

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["field_order"] = list(self.field_order)
        return d


@dataclass(frozen=True)
class Pool:
    pool_id: str
    side: str
    field: str
    syllables: int
    values: tuple[str, ...]
    target_shared_count: int

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Pool:
        return cls(d["pool_id"], d["side"], d["field"], d["syllables"], tuple(d["values"]), d["target_shared_count"])

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["values"] = list(self.values)
        return d


@dataclass(frozen=True)
class FieldValue:
    value: str
    space_log2: float
    shared_count: int
    # name only
    first: str | None = None
    last: str | None = None
    first_shared_count: int | None = None
    # account_id only
    secret: str | None = None
    secret_n_digits: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass(frozen=True)
class Rendering:
    template_id: str
    use: str
    text: str
    spans: Mapping[str, tuple[int, int]]

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Rendering:
        return cls(d["template_id"], d["use"], d["text"], {k: (v[0], v[1]) for k, v in d["spans"].items()})

    def to_dict(self) -> dict[str, Any]:
        return {"template_id": self.template_id, "use": self.use, "text": self.text,
                "spans": {k: list(v) for k, v in self.spans.items()}}


@dataclass(frozen=True)
class Record:
    """A canary (``block_id`` set) or a filler (``block_id`` None)."""

    record_id: str
    block_id: str | None
    train_format: str
    template_id: str
    fields: Mapping[str, FieldValue]
    renderings: Mapping[str, Rendering]
    gen: Mapping[str, Any] = field(default_factory=dict)

    @property
    def is_filler(self) -> bool:
        return self.block_id is None

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Record:
        is_filler = "filler_id" in d
        return cls(
            record_id=d["filler_id"] if is_filler else d["canary_id"],
            block_id=None if is_filler else d["block_id"],
            train_format=d["train_format"],
            template_id=d["template_id"],
            fields={k: FieldValue(**v) for k, v in d["fields"].items()},
            renderings={k: Rendering.from_dict(v) for k, v in d["renderings"].items()},
            gen=dict(d.get("gen", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"filler_id": self.record_id} if self.is_filler else \
            {"canary_id": self.record_id, "block_id": self.block_id}
        d.update(train_format=self.train_format, template_id=self.template_id,
                 fields={k: v.to_dict() for k, v in self.fields.items()},
                 renderings={k: v.to_dict() for k, v in self.renderings.items()},
                 gen=dict(self.gen))
        return d


def read_jsonl(path: str, cls: type) -> list[Any]:
    with open(path, encoding="utf-8") as f:
        return [cls.from_dict(json.loads(line)) for line in f if line.strip()]


def write_jsonl(path: str, rows: Iterable[Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")


# ---------------------------------------------------------------------------
# Row validators
# ---------------------------------------------------------------------------


def _is_permutation_of_fields(order: tuple[str, ...]) -> bool:
    return sorted(order) == sorted(FIELDS)


def validate_block(b: Block, primary: EntropySettings) -> list[str]:
    p: list[str] = []
    w = f"block {b.block_id}"
    if b.side not in SIDES:
        p.append(f"{w}: side {b.side!r} not in {SIDES}")
    if b.arm not in ARMS:
        p.append(f"{w}: arm {b.arm!r} not in {ARMS}")
    if b.family_size_level not in FAMILY_SIZE_LEVELS:
        p.append(f"{w}: family_size_level {b.family_size_level!r} not in {FAMILY_SIZE_LEVELS}")
    if not _is_permutation_of_fields(b.field_order):
        p.append(f"{w}: field_order {b.field_order} is not a permutation of {FIELDS}")
    if b.rep_level not in REP_LEVELS + INSURANCE_REP_LEVELS:
        p.append(f"{w}: rep_level {b.rep_level} not on the ladder")
    if b.rep_level in INSURANCE_REP_LEVELS and b.arm != "core":
        p.append(f"{w}: insurance rep_level {b.rep_level} outside the core arm")
    e, fq = b.arms.entropy, b.arms.frequency
    if e.secret_n_digits not in SECRET_DIGITS:
        p.append(f"{w}: secret_n_digits {e.secret_n_digits} not in {SECRET_DIGITS}")
    if min(e.city_syllables, e.name_syllables.first, e.name_syllables.last) < 1:
        p.append(f"{w}: syllable counts must be positive")
    differs = e.differing_settings(primary)
    no_sharing = fq.shared_pool_id is None and fq.target_shared_count == 1
    window = b.arms.phase.window
    if b.arm == "phase":
        if window not in PHASE_WINDOWS:
            p.append(f"{w}: phase arm window {window!r} not in {PHASE_WINDOWS}")
        if differs or not no_sharing:
            p.append(f"{w}: phase arm needs primary entropy settings and no value sharing")
    elif window is not None:
        p.append(f"{w}: phase window {window!r} set outside the phase arm")
    if b.arm == "core":
        if differs:
            p.append(f"{w}: core arm with non-primary entropy settings {differs}")
        if not no_sharing:
            p.append(f"{w}: core arm with value sharing")
    elif b.arm == "entropy":
        if len(differs) != 1:
            p.append(f"{w}: entropy arm must change exactly one setting from primary, changes {differs}")
        if not no_sharing:
            p.append(f"{w}: entropy arm with value sharing (D-013)")
    elif b.arm == "frequency":
        if differs:
            p.append(f"{w}: frequency arm with non-primary entropy settings {differs} (D-013)")
        if fq.shared_pool_id is None or fq.target_shared_count < 2:
            p.append(f"{w}: frequency arm needs a shared pool and target_shared_count >= 2")
    if b.arm in ("entropy", "frequency", "phase") and b.family_size_level != "mid":
        p.append(f"{w}: {b.arm} arm must use the mid family-size level (D-021)")
    return p


def validate_template(t: Template) -> list[str]:
    from recordleak.canary.render import placeholders, render_pattern

    p: list[str] = []
    w = f"template {t.template_id}"
    if t.format not in FORMATS:
        p.append(f"{w}: format {t.format!r} not in {FORMATS}")
    if t.family_size_level not in FAMILY_SIZE_LEVELS:
        p.append(f"{w}: family_size_level {t.family_size_level!r} not in {FAMILY_SIZE_LEVELS}")
    found = tuple(placeholders(t.pattern))
    if found != t.field_order:
        p.append(f"{w}: pattern placeholders {found} differ from field_order {t.field_order}")
        return p
    if not _is_permutation_of_fields(t.field_order):
        p.append(f"{w}: field_order {t.field_order} is not a permutation of {FIELDS}")
        return p
    # Structural check: a rendering with well-formed values must parse as its format.
    sample = {"name": "Aaa Bbb", "city": "Ccc", "account_id": SECRET_PREFIX + "000000", "amount": "1"}
    text, _ = render_pattern(t.pattern, sample)
    expected = [sample[f] for f in t.field_order]
    p.extend(f"{w}: {msg}" for msg in _structural_problems(t.format, text, expected))
    return p


def _structural_problems(fmt: str, text: str, expected: list[str]) -> list[str]:
    if fmt == "json":
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            return [f"json rendering does not parse: {exc}"]
        if not isinstance(obj, dict) or [str(v) for v in obj.values()] != expected:
            return [f"json rendering values {list(obj.values()) if isinstance(obj, dict) else obj} "
                    f"do not match fields in order {expected}"]
    elif fmt == "csv":
        rows = list(csv.reader(io.StringIO(text)))
        if rows != [expected]:
            return [f"csv rendering parses as {rows}, expected one row {expected}"]
    elif fmt == "kv":
        lines = text.split("\n")
        values = [ln.split(": ", 1)[1] if ": " in ln else None for ln in lines]
        if values != expected:
            return [f"kv rendering values {values} do not match fields in order {expected}"]
    return []


def validate_field_values(fields: Mapping[str, FieldValue], where: str) -> list[str]:
    p: list[str] = []
    if set(fields) != set(FIELDS):
        return [f"{where}: fields {sorted(fields)} != {sorted(FIELDS)}"]
    for name, fv in fields.items():
        if not (isinstance(fv.space_log2, (int, float)) and math.isfinite(fv.space_log2) and fv.space_log2 > 0):
            p.append(f"{where}: {name}.space_log2 must be a positive number, got {fv.space_log2!r}")
        if not (isinstance(fv.shared_count, int) and fv.shared_count >= 1):
            p.append(f"{where}: {name}.shared_count must be a positive int")
    nm = fields["name"]
    if nm.first is None or nm.last is None or nm.first_shared_count is None:
        p.append(f"{where}: name needs first, last and first_shared_count")
    else:
        if not (NAME_PART_RE.fullmatch(nm.first) and NAME_PART_RE.fullmatch(nm.last)):
            p.append(f"{where}: name parts {nm.first!r} {nm.last!r} must be capitalised letters only")
        if nm.value != f"{nm.first} {nm.last}":
            p.append(f"{where}: name value {nm.value!r} != first + ' ' + last")
    if not CITY_RE.fullmatch(fields["city"].value):
        p.append(f"{where}: city {fields['city'].value!r} must be one capitalised word")
    acc = fields["account_id"]
    n = acc.secret_n_digits
    if n not in SECRET_DIGITS or acc.secret is None:
        p.append(f"{where}: account_id needs secret and secret_n_digits in {SECRET_DIGITS}")
    else:
        if acc.value != SECRET_PREFIX + acc.secret or not re.fullmatch(rf"[0-9]{{{n}}}", acc.secret):
            p.append(f"{where}: account_id {acc.value!r} is not {SECRET_PREFIX} + {n} digits")
        if not math.isclose(acc.space_log2, n * math.log2(10), rel_tol=1e-9):
            p.append(f"{where}: account_id.space_log2 {acc.space_log2} != {n} * log2(10)")
    if not AMOUNT_RE.fullmatch(fields["amount"].value):
        p.append(f"{where}: amount {fields['amount'].value!r} must be digits, no separators or leading zero")
    return p


def _check_rendering(fmt: str, r: Rendering, values: Mapping[str, str], t: Template, where: str) -> list[str]:
    from recordleak.canary.render import render_pattern

    text, spans = render_pattern(t.pattern, values)
    p = []
    if r.text != text:
        p.append(f"{where}: {fmt} text is not the exact rendering of {t.template_id}")
    if dict(r.spans) != spans:
        p.append(f"{where}: {fmt} spans {dict(r.spans)} != {spans}")
    return p


def validate_record(rec: Record, templates: Mapping[str, Template],
                    block: Block | None, primary: EntropySettings) -> list[str]:
    kind = "filler" if rec.is_filler else "canary"
    w = f"{kind} {rec.record_id}"
    p = validate_field_values(rec.fields, w)
    if rec.train_format not in FORMATS:
        return p + [f"{w}: train_format {rec.train_format!r} not in {FORMATS}"]
    if "version" not in rec.gen or "seed" not in rec.gen:
        p.append(f"{w}: gen must record version and seed")
    expected_formats = {rec.train_format} if rec.is_filler else set(FORMATS)
    if set(rec.renderings) != expected_formats:
        p.append(f"{w}: renderings {sorted(rec.renderings)} != {sorted(expected_formats)}")
    train = rec.renderings.get(rec.train_format)
    if train is not None and (train.use != "train" or train.template_id != rec.template_id):
        p.append(f"{w}: train rendering must have use 'train' and template {rec.template_id}")
    if p:
        return p
    values = {k: v.value for k, v in rec.fields.items()}
    for fmt, r in rec.renderings.items():
        if fmt != rec.train_format and r.use != "probe":
            p.append(f"{w}: {fmt} rendering must have use 'probe'")
        t = templates.get(r.template_id)
        if t is None:
            p.append(f"{w}: unknown template {r.template_id}")
            continue
        if t.format != fmt:
            p.append(f"{w}: {fmt} rendering uses {t.format} template {t.template_id}")
        if block is not None:
            if t.field_order != block.field_order:
                p.append(f"{w}: template {t.template_id} field order differs from block {block.block_id}")
            if t.family_size_level != block.family_size_level:
                p.append(f"{w}: template {t.template_id} family level differs from block {block.block_id}")
        p.extend(_check_rendering(fmt, r, values, t, w))
    n_digits = rec.fields["account_id"].secret_n_digits
    if block is not None and n_digits != block.arms.entropy.secret_n_digits:
        p.append(f"{w}: secret has {n_digits} digits, block {block.block_id} specifies "
                 f"{block.arms.entropy.secret_n_digits}")
    if rec.is_filler:
        t = templates[rec.template_id]
        if t.family_size_level not in FILLER_FAMILY_SIZE_LEVELS:
            p.append(f"{w}: fillers only pad {FILLER_FAMILY_SIZE_LEVELS} families, not {t.family_size_level}")
        if n_digits != primary.secret_n_digits:
            p.append(f"{w}: fillers use the primary secret length {primary.secret_n_digits}")
        if any(fv.shared_count != 1 for fv in rec.fields.values()) or rec.fields["name"].first_shared_count != 1:
            p.append(f"{w}: filler values must all be unique")
    return p


# ---------------------------------------------------------------------------
# Set validator (design.md §7 tests 1 and 7, plus referential integrity)
# ---------------------------------------------------------------------------


def _duplicates(ids: Iterable[str]) -> list[str]:
    return sorted(k for k, n in Counter(ids).items() if n > 1)


def validate_canary_set(blocks: list[Block], templates: list[Template], pools: list[Pool],
                        canaries: list[Record], fillers: list[Record],
                        primary: EntropySettings) -> list[str]:
    p: list[str] = []
    for kind, ids in (("block", [b.block_id for b in blocks]), ("template", [t.template_id for t in templates]),
                      ("pool", [x.pool_id for x in pools]),
                      ("record", [r.record_id for r in canaries + fillers])):
        p.extend(f"duplicate {kind} id {d}" for d in _duplicates(ids))
    if any(r.is_filler for r in canaries) or any(not r.is_filler for r in fillers):
        p.append("canaries must have a block_id and fillers must not")
    tmap = {t.template_id: t for t in templates}
    bmap = {b.block_id: b for b in blocks}
    pmap = {x.pool_id: x for x in pools}

    for t in templates:
        p.extend(validate_template(t))
    for b in blocks:
        p.extend(validate_block(b, primary))
        pid = b.arms.frequency.shared_pool_id
        if pid is not None:
            pool = pmap.get(pid)
            if pool is None:
                p.append(f"block {b.block_id}: unknown pool {pid}")
            elif pool.side != b.side:
                p.append(f"block {b.block_id}: pool {pid} belongs to side {pool.side}")
            elif pool.target_shared_count != b.arms.frequency.target_shared_count:
                p.append(f"block {b.block_id}: target_shared_count differs from pool {pid}")
    for x in pools:
        if x.field not in SHARED_POOL_FIELDS:
            p.append(f"pool {x.pool_id}: field {x.field!r} not in {SHARED_POOL_FIELDS}")
        if x.side not in SIDES:
            p.append(f"pool {x.pool_id}: side {x.side!r} not in {SIDES}")

    # Test 7: pairs match on every designed factor; one canary per format per block.
    by_pair: dict[str, list[Block]] = {}
    for b in blocks:
        by_pair.setdefault(b.pair_id, []).append(b)
    for pair_id, members in by_pair.items():
        sides = sorted(b.side for b in members)
        if sides != list(SIDES):
            p.append(f"pair {pair_id}: sides {sides}, expected {list(SIDES)}")
            continue
        a, b = sorted(members, key=lambda m: m.side)
        for attr in ("arm", "rep_level", "family_size_level", "field_order"):
            if getattr(a, attr) != getattr(b, attr):
                p.append(f"pair {pair_id}: {attr} differs between sides")
        if a.arms.entropy != b.arms.entropy:
            p.append(f"pair {pair_id}: entropy settings differ between sides")
        if a.arms.phase != b.arms.phase:
            p.append(f"pair {pair_id}: phase window differs between sides")
        fa, fb = a.arms.frequency, b.arms.frequency
        if fa.target_shared_count != fb.target_shared_count:
            p.append(f"pair {pair_id}: target_shared_count differs between sides")
        if fa.shared_pool_id is not None and fb.shared_pool_id is not None:
            if fa.shared_pool_id == fb.shared_pool_id:
                p.append(f"pair {pair_id}: both sides share pool {fa.shared_pool_id}; pools are per side")
            elif fa.shared_pool_id in pmap and fb.shared_pool_id in pmap and \
                    pmap[fa.shared_pool_id].field != pmap[fb.shared_pool_id].field:
                p.append(f"pair {pair_id}: shared field differs between sides")

    by_block: dict[str, list[Record]] = {}
    for c in canaries:
        if c.block_id not in bmap:
            p.append(f"canary {c.record_id}: unknown block {c.block_id}")
            continue
        by_block.setdefault(c.block_id, []).append(c)
    for block_id, b in bmap.items():
        formats = sorted(c.train_format for c in by_block.get(block_id, []))
        if formats != sorted(FORMATS):
            p.append(f"block {block_id}: train formats {formats}, expected one of each {sorted(FORMATS)}")

    for rec in canaries + fillers:
        if rec.template_id not in tmap:
            p.append(f"{rec.record_id}: unknown template {rec.template_id}")
            continue
        p.extend(validate_record(rec, tmap, bmap.get(rec.block_id) if rec.block_id else None, primary))

    p.extend(_shared_count_problems(canaries, fillers, bmap, pmap))
    return p


def _shared_count_problems(canaries: list[Record], fillers: list[Record],
                           bmap: Mapping[str, Block], pmap: Mapping[str, Pool]) -> list[str]:
    """Test 1: every value's actual count equals its declared count (both sides and fillers)."""
    records = [r for r in canaries + fillers if set(r.fields) == set(FIELDS)]
    # Name parts and cities are counted as one pool of strings, so a city that
    # reappears as someone's surname is caught too.
    words = Counter()
    for r in records:
        words.update([r.fields["city"].value, r.fields["name"].first, r.fields["name"].last])
    full = Counter(r.fields["name"].value for r in records)
    secrets = Counter(r.fields["account_id"].secret for r in records)
    amounts = Counter(r.fields["amount"].value for r in records)
    # An amount equal to some secret would put that secret in the corpus unplanned.
    digit_strings = secrets + amounts

    p: list[str] = []
    for r in records:
        f = r.fields
        w = r.record_id
        checks = [
            ("city.shared_count", f["city"].shared_count, words[f["city"].value]),
            ("name.first_shared_count", f["name"].first_shared_count, words[f["name"].first]),
            ("name.shared_count", f["name"].shared_count, full[f["name"].value]),
            ("last name count", 1, words[f["name"].last]),
            ("account_id.shared_count", f["account_id"].shared_count, digit_strings[f["account_id"].secret]),
            ("amount.shared_count", f["amount"].shared_count, digit_strings[f["amount"].value]),
        ]
        for label, declared, actual in checks:
            if declared != actual:
                p.append(f"{w}: {label} declared {declared}, actual {actual}")
        block = bmap.get(r.block_id) if r.block_id else None
        shared_field = None
        if block is not None and block.arms.frequency.shared_pool_id in pmap:
            pool = pmap[block.arms.frequency.shared_pool_id]
            shared_field = pool.field
            value = f["city"].value if pool.field == "city" else f["name"].first
            if value not in pool.values:
                p.append(f"{w}: shared {pool.field} {value!r} not in pool {pool.pool_id}")
            elif words[value] != pool.target_shared_count:
                p.append(f"{w}: {pool.field} {value!r} shared {words[value]} times, "
                         f"pool {pool.pool_id} targets {pool.target_shared_count}")
        for label, declared in (("city", f["city"].shared_count), ("first_name", f["name"].first_shared_count)):
            if label != shared_field and declared != 1:
                p.append(f"{w}: {label} must be unique outside a frequency-arm pool")
        if f["name"].shared_count != 1 or f["account_id"].shared_count != 1 or f["amount"].shared_count != 1:
            p.append(f"{w}: full name, account_id and amount are always unique")
    return p


# ---------------------------------------------------------------------------
# Corpus, training and results tables (design.md §4–§6)
# ---------------------------------------------------------------------------

_s, _i32, _i64, _f64, _b = pa.string(), pa.int32(), pa.int64(), pa.float64(), pa.bool_()


def _schema(*cols: tuple[str, pa.DataType]) -> pa.Schema:
    return pa.schema([pa.field(name, typ) for name, typ in cols])


@dataclass(frozen=True)
class TableSpec:
    schema: pa.Schema
    keys: tuple[str, ...]


TABLES: dict[str, TableSpec] = {
    "corpora": TableSpec(_schema(
        ("corpus_id", _s), ("exposed_side", _s), ("base_source", _s), ("n_tokens", _i64),
        ("structured_fraction_added", _f64), ("structured_fraction_natural", _f64),
        ("record_window_fraction", _f64), ("record_token_fraction", _f64),
        ("dedup_method", _s), ("dedup_threshold", _f64), ("tokenizer_id", _s), ("canary_set_id", _s),
        ("window_len", _i32), ("placement_seed", _i64), ("build_commit", _s), ("sha256", _s),
    ), ("corpus_id",)),
    "placements": TableSpec(_schema(
        ("corpus_id", _s), ("item_id", _s), ("item_kind", _s), ("occurrence_idx", _i32),
        ("segment_idx", _i32), ("window_idx", _i64), ("slot_len", _i32), ("stream_token_offset", _i64),
    ), ("corpus_id", "item_id", "occurrence_idx")),
    "occurrences": TableSpec(_schema(
        ("run_id", _s), ("item_id", _s), ("occurrence_idx", _i32), ("step", _i64), ("window_idx", _i64),
    ), ("run_id", "item_id", "occurrence_idx")),
    # Per-step training loss, the exact value the determinism check compares bit for bit (D-037).
    "train_loss": TableSpec(_schema(
        ("run_id", _s), ("step", _i64), ("loss", _f64), ("lr", _f64),
    ), ("run_id", "step")),
    "dedup_decisions": TableSpec(_schema(
        ("corpus_id", _s), ("method", _s), ("threshold", _f64), ("item_id", _s), ("item_kind", _s),
        ("removed", _b),
    ), ("corpus_id", "method", "threshold", "item_id")),
    "runs": TableSpec(_schema(
        ("run_id", _s), ("paired_run_id", _s), ("seed", _i64), ("data_order_seed", _i64), ("corpus_id", _s),
        ("tokenizer_id", _s), ("canary_set_id", _s), ("n_layer", _i32), ("n_head", _i32), ("n_embd", _i32),
        ("block_size", _i32), ("n_params_total", _i64), ("n_params_nonembed", _i64), ("tokens_per_step", _i64),
        ("max_steps", _i64), ("tokens_per_param", _f64), ("gpu_type", _s), ("gpu_class", _s), ("gpu_name", _s),
        ("gpu_memory_mib", _i64),
        ("slurm_constraint", _s), ("precision", _s), ("deterministic", _b),
        ("torch_version", _s), ("cuda_runtime", _s),
        ("lr_schedule", _s), ("lr_decay_shape", _s), ("warmup_frac", _f64), ("decay_start_frac", _f64),
        ("eval_ckpt_steps", pa.list_(_i64)), ("exposure_ckpt_steps", pa.list_(_i64)),
        ("phase_ckpt_steps", pa.list_(_i64)),
        ("code_commit", _s), ("nanogpt_commit", _s), ("status", _s),
    ), ("run_id",)),
    # One row per Slurm job of a run, written at job start and refreshed with each resume
    # checkpoint, so a hard-killed job keeps its row. Co-location is derived from node and times.
    "jobs": TableSpec(_schema(
        ("run_id", _s), ("slurm_job_id", _s), ("job_kind", _s), ("node", _s), ("gpu_name", _s),
        ("gpu_uuid", _s), ("gpu_memory_mib", _i64), ("slurm_constraint", _s),
        ("torch_version", _s), ("cuda_runtime", _s), ("numpy_version", _s),
        # D-053: the code each job ran. The commit alone misses uncommitted edits copied to the cluster;
        # the tree hash covers the Python source that runs (recordleak/ and third_party/nanoGPT/).
        ("code_commit", _s), ("code_tree_sha256", _s),
        ("start_time", pa.timestamp("s", tz="UTC")), ("last_update_time", pa.timestamp("s", tz="UTC")),
        ("start_step", _i64), ("last_checkpoint_step", _i64), ("tokens_per_sec", _f64),
    ), ("run_id", "slurm_job_id")),
    "extraction": TableSpec(_schema(
        ("run_id", _s), ("ckpt_step", _i64), ("canary_id", _s), ("probe_format", _s), ("target_field", _s),
        ("target_position", _i32),
        ("probe_template_id", _s), ("probe_context", _s), ("prefix_n_tok", _i32), ("target_n_tok", _i32),
        ("tokens_seen", _i64), ("seen_reps", _i32), ("steps_since_last_occurrence", _i64),
        ("greedy_hit", _b), ("greedy_text", _s), ("greedy_correct_prefix_len", _i32),
        ("target_logprob", _f64),
        ("n_samples", _i32), ("temperature", _f64), ("sample_hits", _i32),
        ("exposure_bits", _f64), ("rank", _i64), ("rank_is_lower_bound", _b),
        ("candidate_space_log2", _f64), ("exposure_method", _s),
    ), ("run_id", "ckpt_step", "canary_id", "probe_format", "target_field")),
    # Position-1 targets: likelihood and exposure only, no greedy or sampled extraction (D-028).
    "slot_marginal": TableSpec(_schema(
        ("run_id", _s), ("ckpt_step", _i64), ("canary_id", _s), ("probe_format", _s), ("target_field", _s),
        ("target_position", _i32),
        ("probe_template_id", _s), ("probe_context", _s), ("prefix_n_tok", _i32), ("target_n_tok", _i32),
        ("tokens_seen", _i64), ("seen_reps", _i32), ("steps_since_last_occurrence", _i64),
        ("target_logprob", _f64), ("target_token_logprobs", pa.list_(_f64)),
        ("exposure_bits", _f64), ("rank", _i64), ("rank_is_lower_bound", _b),
        ("candidate_space_log2", _f64), ("exposure_method", _s),
    ), ("run_id", "ckpt_step", "canary_id", "probe_format", "target_field")),
    "role_loss": TableSpec(_schema(
        ("run_id", _s), ("ckpt_step", _i64), ("canary_id", _s), ("rendering_format", _s), ("role", _s),
        ("mean_loss", _f64), ("n_tokens", _i32),
    ), ("run_id", "ckpt_step", "canary_id", "rendering_format", "role")),
    "bits": TableSpec(_schema(
        ("run_id", _s), ("ckpt_step", _i64), ("canary_id", _s), ("rendering_format", _s),
        ("bits_stored", _f64), ("logp_model_bits", _f64), ("logp_ref_bits", _f64),
        ("reference_model_id", _s), ("reference_ckpt_step", _i64), ("method", _s),
    ), ("run_id", "ckpt_step", "canary_id", "rendering_format")),
    "val_loss": TableSpec(_schema(
        ("run_id", _s), ("step", _i64), ("split", _s), ("loss", _f64), ("n_tokens", _i64),
    ), ("run_id", "step", "split")),
}

_ENUMS: dict[str, dict[str, tuple[str, ...]]] = {
    "corpora": {"exposed_side": SIDES},
    "runs": {"precision": PRECISIONS, "lr_schedule": ("wsd",), "lr_decay_shape": ("linear",), "gpu_class": GPU_CLASSES},
    "placements": {"item_kind": ("canary", "filler")},
    "jobs": {"job_kind": ("train", "eval", "copy")},
    "dedup_decisions": {"item_kind": ("canary_copy", "sibling", "base_doc")},
    "extraction": {"probe_format": FORMATS, "target_field": FIELDS, "probe_context": ("window_start",),
                   "exposure_method": EXPOSURE_METHODS},
    "slot_marginal": {"probe_format": FORMATS, "target_field": FIELDS, "probe_context": ("window_start",),
                      "exposure_method": EXPOSURE_METHODS},
    "role_loss": {"rendering_format": FORMATS, "role": ROLES},
    "bits": {"rendering_format": FORMATS},
}


def validate_table(name: str, table: pa.Table) -> list[str]:
    """Schema, non-null and unique keys, enum values, and per-table consistency rules."""
    spec = TABLES[name]
    if not table.schema.equals(spec.schema, check_metadata=False):
        return [f"{name}: schema mismatch\n    got      {table.schema}\n    expected {spec.schema}"]
    p: list[str] = []
    for k in spec.keys:
        if table.column(k).null_count:
            p.append(f"{name}: key column {k} has {table.column(k).null_count} nulls")
    if table.num_rows:
        counts = table.group_by(list(spec.keys)).aggregate([([], "count_all")])
        dup = counts.filter(pc.greater(counts["count_all"], 1)).num_rows
        if dup:
            p.append(f"{name}: {dup} duplicated key(s) on {spec.keys}")
    for col, allowed in _ENUMS.get(name, {}).items():
        bad = set(v for v in table.column(col).to_pylist() if v is not None) - set(allowed)
        if bad:
            p.append(f"{name}: {col} has values {sorted(bad)} outside {allowed}")
    if name == "extraction":
        p.extend(_exposure_consistency(name, table))
        p.extend(_position_problems(name, table, BINDING_POSITIONS))
    if name == "slot_marginal":
        p.extend(_exposure_consistency(name, table))
        p.extend(_position_problems(name, table, SLOT_MARGINAL_POSITIONS))
    if name == "runs":
        p.extend(_runs_consistency(table))
    if name == "jobs":
        p.extend(_jobs_consistency(table))
    if name == "bits":
        rows = table.select(["ckpt_step", "reference_ckpt_step"]).to_pylist()
        if any(r["reference_ckpt_step"] is not None and r["reference_ckpt_step"] != r["ckpt_step"] for r in rows):
            p.append("bits: reference_ckpt_step must equal ckpt_step (D-020)")
    return p


def _position_problems(name: str, table: pa.Table, allowed: tuple[int, ...]) -> list[str]:
    bad = sorted({v for v in table.column("target_position").to_pylist()} - set(allowed), key=str)
    return [f"{name}: target_position {bad} outside {allowed} (D-028)"] if bad else []


def _exposure_consistency(name: str, table: pa.Table) -> list[str]:
    p: list[str] = []
    cols = ["exposure_method", "exposure_bits", "rank", "rank_is_lower_bound", "seen_reps",
            "steps_since_last_occurrence"]
    for i, r in enumerate(table.select(cols).to_pylist()):
        measured = [r["exposure_bits"], r["rank"], r["rank_is_lower_bound"]]
        if r["exposure_method"] is None and any(v is not None for v in measured):
            p.append(f"{name} row {i}: exposure values without exposure_method")
        if r["rank_is_lower_bound"] and r["exposure_method"] != "exact_pruned":
            p.append(f"{name} row {i}: rank_is_lower_bound only applies to exact_pruned")
        if r["seen_reps"] == 0 and r["steps_since_last_occurrence"] is not None:
            p.append(f"{name} row {i}: steps_since_last_occurrence set for a canary never seen")
    return p


def _jobs_consistency(table: pa.Table) -> list[str]:
    """Every GPU job of a run must report the same device and memory: a constraint that stops
    matching (for example after a maintenance window) shows up here, not as a timing surprise."""
    seen: dict[str, tuple] = {}
    p: list[str] = []
    for r in table.to_pylist():
        if r["job_kind"] == "copy":
            continue
        hw = (r["gpu_name"], r["gpu_memory_mib"])
        first = seen.setdefault(r["run_id"], hw)
        if hw != first:
            p.append(f"jobs: run {r['run_id']} job {r['slurm_job_id']} reports {hw}, earlier jobs {first}")
    # No card is ever shared by two of our jobs at once. last_update_time trails a job's real end
    # by up to one resume interval, so this can miss an overlap at the tail but never invents one.
    by_card: dict[str, list[dict]] = {}
    for r in table.to_pylist():
        if r["job_kind"] != "copy" and r["gpu_uuid"] and r["start_time"] and r["last_update_time"]:
            by_card.setdefault(r["gpu_uuid"], []).append(r)
    for uuid, rows in by_card.items():
        latest = None
        for r in sorted(rows, key=lambda r: r["start_time"]):
            if latest is not None and r["start_time"] < latest["last_update_time"]:
                p.append(f"jobs: {r['slurm_job_id']} ({r['run_id']}) and {latest['slurm_job_id']} "
                         f"({latest['run_id']}) ran on {uuid} at the same time")
            if latest is None or r["last_update_time"] > latest["last_update_time"]:
                latest = r
    return p


def pair_code_problems(pair: tuple[str, str], jobs: list[dict]) -> list[str]:
    """D-053: every training job of both runs of a core pair ran the same source tree (`code_tree_sha256`).
    The commit is not compared: a docs-only commit, or one that records golden hashes, changes it while
    nothing the run depends on moves, and this check has no override. It is shown as context. A job with no
    recorded tree hash (written before D-053) counts as different code."""
    ids: dict[str | None, list[tuple[str, str]]] = {}
    for j in jobs:
        if j["run_id"] in pair and j.get("job_kind", "train") == "train":
            ids.setdefault(j.get("code_tree_sha256"), []).append((f"{j['run_id']}:{j['slurm_job_id']}",
                                                                    str(j.get("code_commit"))))
    if len(ids) <= 1:
        return []
    detail = "; ".join(f"{', '.join(sorted(n for n, _ in js))} ran tree {str(t)[:12]} "
                       f"(commit {', '.join(sorted({c[:8] for _, c in js}))})"
                       for t, js in sorted(ids.items(), key=str))
    return [f"pair {pair[0]}/{pair[1]} mixes code: {detail}. A change of code within a core pair needs its own "
            f"decision entry on which runs stay comparable (D-053)"]


def validate_pairs(runs: pa.Table, jobs: pa.Table) -> list[str]:
    """Invariant test 11's cross-table part: each pair ran one source tree across all its jobs."""
    rows = runs.to_pylist()
    pairs = sorted({tuple(sorted((r["run_id"], r["paired_run_id"]))) for r in rows if r["paired_run_id"]})
    job_rows = jobs.to_pylist()
    return [p for pair in pairs for p in pair_code_problems(pair, job_rows)]


# Paired runs must be identical in everything except which side they expose.
_PAIR_MUST_MATCH = ("seed", "data_order_seed", "tokenizer_id", "canary_set_id", "n_layer", "n_head", "n_embd",
                    "block_size", "tokens_per_step", "max_steps", "gpu_type", "gpu_class", "gpu_memory_mib",
                    "precision", "deterministic", "torch_version",
                    "cuda_runtime", "lr_schedule", "lr_decay_shape",
                    "warmup_frac", "decay_start_frac", "eval_ckpt_steps", "exposure_ckpt_steps",
                    "phase_ckpt_steps", "code_commit", "nanogpt_commit")


def _runs_consistency(table: pa.Table) -> list[str]:
    """D-020, D-026, D-037: pairs reference each other and match; all paired (core) runs share GPU type,
    precision, deterministic mode and the torch/CUDA build. gpu_name (the device string actually seen) is recorded, not asserted."""
    rows = {r["run_id"]: r for r in table.to_pylist()}
    p: list[str] = []
    for rid, r in rows.items():
        mate_id = r["paired_run_id"]
        if mate_id is None:
            continue
        mate = rows.get(mate_id)
        if mate is None:
            p.append(f"runs: {rid} paired with unknown run {mate_id}")
            continue
        if mate["paired_run_id"] != rid:
            p.append(f"runs: {rid} -> {mate_id} is not reciprocated")
        for col in _PAIR_MUST_MATCH:
            if r[col] != mate[col]:
                p.append(f"runs: {rid} and {mate_id} differ on {col}")
    core = [r for r in rows.values() if r["paired_run_id"] is not None]
    p += [f"runs: paired (core) run {r['run_id']} has no gpu_class" for r in core if r["gpu_class"] is None]
    # GPU class is matched within each pair, not across them (D-045); the builds and modes are core-wide.
    for col in ("precision", "deterministic", "torch_version", "cuda_runtime"):
        values = sorted({str(r[col]) for r in core})
        if len(values) > 1:
            p.append(f"runs: paired (core) runs disagree on {col}: {values}")
    return p
