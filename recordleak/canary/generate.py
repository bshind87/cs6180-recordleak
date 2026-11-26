"""Generate a canary set: blocks, templates, pools, canaries and fillers, validated, as JSONL.

    python -m recordleak.canary.generate --config configs/slice.toml --out data/canaries/slice \
        --names data/blocklists/names.txt --places data/blocklists/places.txt

Blocklist files hold one entry per line. The run refuses to proceed without
them unless --allow-no-blocklists is given, and the manifest records which
lists were applied.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import re
import subprocess
import sys
import time
import tomllib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from recordleak.canary.design import Pair, filler_plan, layout, primary_settings
from recordleak.canary.namegen import WordGenerator, amount_space_log2, amount_string, digit_string
from recordleak.canary.nearmiss import NearMissFilter
from recordleak.canary.render import render_pattern
from recordleak.canary.schema import (
    FORMATS, SECRET_PREFIX, SIDES, Block, EntropySettings, FieldValue, Pool, Record, Rendering, Template,
    raise_if, validate_canary_set, write_jsonl,
)
from recordleak.canary.templates import build_templates
from recordleak.corpus.index import BaseIndex, build_index

MAX_CONSECUTIVE_FAILURES = 10_000


@dataclass
class DrawStats:
    draws: int = 0
    duplicates: int = 0
    contained: int = 0  # D-052: inside an accepted value or a template's letter run, or containing a value
    base_corpus_hits: int = 0
    rejections: Counter = field(default_factory=Counter)

    def as_dict(self) -> dict[str, Any]:
        rejected = sum(self.rejections.values())
        return {"draws": self.draws, "duplicates": self.duplicates, "contained": self.contained,
                "base_corpus_hits": self.base_corpus_hits,
                "near_miss_rejections": dict(self.rejections),
                "near_miss_rejection_rate": rejected / self.draws if self.draws else None}


def _parts(s: str, min_len: int) -> set[str]:
    """Every substring of s of at least min_len characters, s itself included."""
    return {s[i:j] for i in range(len(s)) for j in range(i + min_len, len(s) + 1)}


class ValueSource:
    """Draws unique, filtered values. Every string is unique across fields (design.md §3), and no value
    occurs inside another (D-052): no word inside another word or inside a template's letter run, and no
    digit string inside another, whatever the field, side or record kind. Core-v2 failed test 6 because
    `Frapluzes` (a filler) contained `Frapluze` (a canary) and `CX-2048387136` contained `048387`.

    Containment is a relation between two values, so it is checked when the second is drawn, against every
    value accepted before it, in both directions; nothing accepted is ever withdrawn, and the draw order is
    the same as for exact duplicates. `min_word_len` and `min_digit_len` must not exceed the shortest value
    the run can draw (the substring sets store nothing shorter)."""

    def __init__(self, rng: random.Random, names: NearMissFilter | None, places: NearMissFilter | None,
                 base_index: BaseIndex | None, reserved_words: set[str], amount_digits: int,
                 min_word_len: int = 2, min_digit_len: int = 1):
        self.rng, self.names, self.places, self.base_index = rng, names, places, base_index
        self.gen = WordGenerator()
        self.used_words = set(reserved_words)
        self.min_word_len, self.min_digit_len = min_word_len, min_digit_len
        self.word_values: set[str] = set()  # accepted words, lower case; not the template words
        # Every substring (of at least min_word_len) of an accepted word or of a template letter run.
        self.word_parts: set[str] = set().union(*(_parts(w, min_word_len) for w in reserved_words))
        # Secrets and amounts share one set: no digit string is both (design.md §2).
        self.used_digits: set[str] = set()
        self.digit_parts: set[str] = set()
        self.amount_digits = amount_digits
        self.stats = {"name": DrawStats(), "city": DrawStats()}
        # Both lists apply to both kinds, so acceptance depends on syllable count only.
        # The accepted set is |space| * acceptance, so effective entropy is measured here.
        self.by_syllables: dict[int, DrawStats] = {}
        # D-043: base-text rejections per field and arm. If one arm rejects at a different rate from
        # another, its effective entropy differs, and the analysis reads it from here.
        self.by_field_arm: dict[tuple[str, str], DrawStats] = {}

    def _field_arm(self, field_name: str, arm: str) -> DrawStats:
        return self.by_field_arm.setdefault((field_name, arm), DrawStats())

    def word(self, syllables: int, kind: str, field_name: str = "", arm: str = "") -> str:
        both = (self.stats[kind], self.by_syllables.setdefault(syllables, DrawStats()),
                self._field_arm(field_name or kind, arm))
        for _ in range(MAX_CONSECUTIVE_FAILURES):
            w = self.gen.draw(self.rng, syllables)
            for st in both:
                st.draws += 1
            key = w.lower()
            if key in self.used_words:
                for st in both:
                    st.duplicates += 1
                continue
            if self._contained(key, self.word_values, self.word_parts, self.min_word_len):
                for st in both:
                    st.contained += 1
                continue
            # Anywhere in the base text, inside longer words and in any case (D-043).
            if self.base_index is not None and self.base_index.has_word(w):
                for st in both:
                    st.base_corpus_hits += 1
                continue
            # Names and cities are both checked against both lists (D-024).
            for f in (self.names, self.places):
                hit = f.check(w) if f is not None else None
                if hit is not None:
                    for st in both:
                        st.rejections[hit.rule] += 1
                    break
            else:
                self.used_words.add(key)
                self.word_values.add(key)
                self.word_parts |= _parts(key, self.min_word_len)
                return w
        raise RuntimeError(f"no acceptable {kind} word after {MAX_CONSECUTIVE_FAILURES} draws; retune the generator")

    def _digits(self, draw, field_name: str, arm: str) -> str:
        st = self._field_arm(field_name, arm)
        while True:
            s = draw()
            st.draws += 1
            if s in self.used_digits:
                st.duplicates += 1
                continue
            if self._contained(s, self.used_digits, self.digit_parts, self.min_digit_len):
                st.contained += 1
                continue
            # Anywhere inside a digit run of the base text, standalone or not (D-043).
            if self.base_index is not None and self.base_index.has_digits(s):
                st.base_corpus_hits += 1
                continue
            self.used_digits.add(s)
            self.digit_parts |= _parts(s, self.min_digit_len)
            return s

    @staticmethod
    def _contained(s: str, values: set[str], parts: set[str], min_len: int) -> bool:
        """s lies inside an accepted value (or template run), or an accepted value lies inside s."""
        return s in parts or any(p in values for p in _parts(s, min_len) if p != s)

    def secret(self, n_digits: int, arm: str = "") -> str:
        return self._digits(lambda: digit_string(self.rng, n_digits), f"account_id:{n_digits}", arm)

    def amount(self, arm: str = "") -> str:
        return self._digits(lambda: amount_string(self.rng, self.amount_digits), "amount", arm)


@dataclass
class CanarySet:
    blocks: list[Block]
    templates: list[Template]
    pools: list[Pool]
    canaries: list[Record]
    fillers: list[Record]
    primary: EntropySettings
    stats: dict[str, Any]


def _template_words(templates: list[Template]) -> set[str]:
    words = set()
    for t in templates:
        words.update(w.lower() for w in re.findall(r"[A-Za-z]+", re.sub(r"\{[a-z_]+\}", " ", t.pattern)))
    return words


class Progress:
    """A flushed line every `every` records: where generation is, how fast, and the ETA. It reads only counters
    the generator keeps anyway, so it cannot change what is generated (tests/test_generate_golden.py).
    core-v2 ran for hours with no output at all (2026-11-25). The ETA is given as a clock time on the node
    (with the weekday, since runs go overnight) as well as a duration, so no one has to add them up."""

    def __init__(self, src: "ValueSource", total: int, every: int, log=None, clock=time.time):
        self.src, self.total, self.every, self.clock = src, total, every, clock
        self.log = log or (lambda line: print(line, file=sys.stderr, flush=True))
        self.done, self.start = 0, clock()
        self.reserved = len(src.used_words)

    def record(self, phase: str) -> None:
        self.done += 1
        if self.every and (self.done % self.every == 0 or self.done == self.total):
            now = self.clock()
            elapsed = now - self.start
            words = len(self.src.used_words) - self.reserved
            draws = sum(st.draws for st in self.src.stats.values())
            left = elapsed / self.done * (self.total - self.done)
            self.log(f"generate: {self.done:,}/{self.total:,} records ({phase}), {_duration(elapsed)} elapsed, "
                     f"{words:,} words accepted, {draws / words if words else float('nan'):.2f} word draws per "
                     f"accepted word, about {_duration(left)} to go, ETA "
                     f"{time.strftime('%a %H:%M', time.localtime(now + left))}")


def _duration(seconds: float) -> str:
    """4h20m, 12m05s, 45s."""
    s = int(round(seconds))
    if s >= 3600:
        return f"{s // 3600}h{s % 3600 // 60:02d}m"
    if s >= 60:
        return f"{s // 60}m{s % 60:02d}s"
    return f"{s}s"


def generate(cfg: Mapping[str, Any], names: NearMissFilter | None = None, places: NearMissFilter | None = None,
             base_index: BaseIndex | None = None, version: str = "unknown", progress_every: int = 500,
             log=None) -> CanarySet:
    seed = cfg["canary_set"]["seed"]
    rng = random.Random(seed)
    primary = primary_settings(cfg)
    templates = build_templates()
    tmap = {t.template_id: t for t in templates}
    pairs = layout(cfg)
    src = ValueSource(rng, names, places, base_index, _template_words(templates), cfg["values"]["amount_digits"],
                      *_shortest_values(cfg))
    gen = src.gen
    gen_info = {"version": version, "seed": seed}

    # Pools first: each side's shared values, each used exactly shared_count times.
    pools: list[Pool] = []
    pool_queues: dict[str, list[str]] = {}
    specs = {p.pool.index: p.pool for p in pairs if p.pool is not None}
    for spec in specs.values():
        n_slots = len(FORMATS) * sum(1 for p in pairs if p.pool == spec)
        if n_slots % spec.shared_count:
            raise ValueError(f"pool {spec.index}: {n_slots} canaries per side not divisible by {spec.shared_count}")
        syllables = primary.city_syllables if spec.field == "city" else primary.name_syllables.first
        kind = "city" if spec.field == "city" else "name"
        for side in SIDES:
            values = tuple(src.word(syllables, kind, spec.field, "frequency") for _ in range(n_slots // spec.shared_count))
            pools.append(Pool(spec.pool_id(side), side, spec.field, syllables, values, spec.shared_count))
            queue = [v for v in values for _ in range(spec.shared_count)]
            rng.shuffle(queue)
            pool_queues[spec.pool_id(side)] = queue

    def make_fields(entropy: EntropySettings, pool: Pool | None, arm: str) -> dict[str, FieldValue]:
        shared_city = pool.field == "city" if pool else False
        shared_first = pool.field == "first_name" if pool else False
        ns = entropy.name_syllables
        first = pool_queues[pool.pool_id].pop() if shared_first else src.word(ns.first, "name", "first_name", arm)
        last = src.word(ns.last, "name", "last_name", arm)
        city = pool_queues[pool.pool_id].pop() if shared_city else src.word(entropy.city_syllables, "city", "city", arm)
        k = pool.target_shared_count if pool else 1
        secret = src.secret(entropy.secret_n_digits, arm)
        n = entropy.secret_n_digits
        return {
            "name": FieldValue(f"{first} {last}", gen.space_log2(ns.first) + gen.space_log2(ns.last), 1,
                               first=first, last=last, first_shared_count=k if shared_first else 1),
            "city": FieldValue(city, gen.space_log2(entropy.city_syllables), k if shared_city else 1),
            "account_id": FieldValue(SECRET_PREFIX + secret, n * _LOG2_10, 1, secret=secret, secret_n_digits=n),
            "amount": FieldValue(src.amount(arm), amount_space_log2(cfg["values"]["amount_digits"]), 1),
        }

    def render_all(fields, template_ids: Mapping[str, str], train_format: str) -> dict[str, Rendering]:
        values = {k: v.value for k, v in fields.items()}
        out = {}
        for fmt, tid in template_ids.items():
            text, spans = render_pattern(tmap[tid].pattern, values)
            out[fmt] = Rendering(tid, "train" if fmt == train_format else "probe", text, spans)
        return out

    pool_by_id = {p.pool_id: p for p in pools}
    blocks: list[Block] = []
    canaries: list[Record] = []
    plan = filler_plan(pairs, templates, cfg["family"]["target_size"])
    progress = Progress(src, sum(len(p.blocks) for p in pairs) * len(FORMATS) + sum(plan.values()), progress_every, log)
    for pair in pairs:
        for block in pair.blocks:
            blocks.append(block)
            pool = pool_by_id.get(block.arms.frequency.shared_pool_id)
            for fmt in FORMATS:
                fields = make_fields(block.arms.entropy, pool, block.arm)
                canaries.append(Record(f"C{len(canaries) + 1:05d}", block.block_id, fmt, pair.template_ids[fmt],
                                       fields, render_all(fields, pair.template_ids, fmt), gen_info))
                progress.record("canaries")

    fillers: list[Record] = []
    for tid in sorted(plan):
        t = tmap[tid]
        for _ in range(plan[tid]):
            fields = make_fields(primary, None, "filler")
            fillers.append(Record(f"F{len(fillers) + 1:06d}", None, t.format, tid, fields,
                                  render_all(fields, {t.format: tid}, t.format), gen_info))
            progress.record("fillers")

    raise_if(validate_canary_set(blocks, templates, pools, canaries, fillers, primary))
    raise_if(unexposed_in_record_text(blocks, canaries, fillers))
    stats = {kind: s.as_dict() for kind, s in src.stats.items()}
    stats["by_syllables"] = {}
    for syl, st in sorted(src.by_syllables.items()):
        d = st.as_dict()
        d["nominal_space_log2"] = gen.space_log2(syl)
        filtered = st.draws - st.duplicates - st.contained - st.base_corpus_hits  # reached the near-miss filter
        d["filter_accepted_fraction"] = 1 - sum(st.rejections.values()) / filtered if filtered else None
        stats["by_syllables"][str(syl)] = d
    stats["base_text"] = {
        "index": base_index.stats if base_index is not None else None,
        # Per field and arm: the share of eligible draws (not duplicates) that were absent from the base
        # text, and what that costs in bits. Effective entropy adds this to the nominal and near-miss terms.
        "by_field_arm": {f"{f}|{a}": {"draws": st.draws, "duplicates": st.duplicates, "contained": st.contained,
                                      "base_text_hits": st.base_corpus_hits,
                                      "base_accepted_fraction": _base_accepted(st),
                                      "base_cost_bits": -math.log2(_base_accepted(st)) if _base_accepted(st) else None}
                         for (f, a), st in sorted(src.by_field_arm.items())},
    }
    # D-052: the size of the containment sets, so their memory cost is measured on the real run.
    stats["containment"] = {"min_word_len": src.min_word_len, "min_digit_len": src.min_digit_len,
                            "word_parts": len(src.word_parts), "digit_parts": len(src.digit_parts)}
    return CanarySet(blocks, templates, pools, canaries, fillers, primary, stats)


_LOG2_10 = 3.321928094887362


def _record_values(r: Record) -> tuple[list[str], list[str]]:
    f = r.fields
    return [f["name"].first, f["name"].last, f["city"].value], [f["account_id"].secret, f["amount"].value]


def unexposed_in_record_text(blocks: list[Block], canaries: list[Record], fillers: list[Record]) -> list[str]:
    """Invariant test 6 on the canary set alone, seconds after generation instead of after packing (D-052).

    Corpus X holds the training rendering of every side-X canary and of every filler. No value of a canary
    of the other side may occur in that text, searched as test 6 searches the packed corpus: digit strings
    inside any digit run, words case-insensitively inside any letter run. The base text is test 2's."""
    side_of = {b.block_id: b.side for b in blocks}
    problems = []
    for side in SIDES:
        texts = [r.renderings[r.train_format].text for r in canaries if side_of[r.block_id] == side]
        texts += [r.renderings[r.train_format].text for r in fillers]
        other = [c for c in canaries if side_of[c.block_id] != side]
        words = sorted({w for c in other for w in _record_values(c)[0]})
        digits = sorted({d for c in other for d in _record_values(c)[1]})
        if not words and not digits:
            continue
        seen = build_index(texts, sorted({len(d) for d in digits}) or [6], width=max([18, *map(len, words)]),
                           min_len=min([4, *map(len, words)]))
        problems += [f"side {side} records: unexposed value {w!r} occurs in the text" for w in words if seen.has_word(w)]
        problems += [f"side {side} records: unexposed value {d} occurs in the text" for d in digits if seen.has_digits(d)]
    return problems


def _shortest_values(cfg: Mapping[str, Any]) -> tuple[int, int]:
    """(shortest word, shortest digit string) the config can draw: 2 letters a syllable (one-letter onset
    and nucleus, no coda) at its fewest syllables; the shorter of the amount and the shortest secret."""
    syllables, digits = [], [cfg["values"]["amount_digits"]]

    def walk(d):
        for k, v in d.items():
            if isinstance(v, Mapping):
                walk(v)
            elif k.endswith("_syllables"):
                syllables.append(int(v))
            elif k == "secret_n_digits":
                digits.append(int(v))
    walk(cfg.get("entropy", {}))
    return 2 * min(syllables), min(digits)


def _base_accepted(st: DrawStats) -> float | None:
    eligible = st.draws - st.duplicates - st.contained  # like duplicates, containment depends on the set
    return 1 - st.base_corpus_hits / eligible if eligible else None


def _load_list(paths: list[str]) -> list[str]:
    entries = []
    for p in paths:
        entries.extend(line.strip() for line in Path(p).read_text(encoding="utf-8").splitlines() if line.strip())
    return entries


def _blocklist_sources(name_lists: list[str]) -> dict[str, Any] | None:
    for p in name_lists:
        f = Path(p).with_name("sources.json")
        if f.exists():
            return json.loads(f.read_text())
    return None


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_version() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--names", nargs="*", default=[], help="real-name lists, one entry per line")
    ap.add_argument("--places", nargs="*", default=[], help="real-place lists, one entry per line")
    ap.add_argument("--base-index", help="directory of the base-text index (recordleak.corpus.index), D-043")
    ap.add_argument("--allow-no-blocklists", action="store_true", help="development only; recorded in the manifest")
    ap.add_argument("--allow-no-base-index", action="store_true", help="development only; recorded in the manifest")
    args = ap.parse_args(argv)

    if not (args.names and args.places) and not args.allow_no_blocklists:
        ap.error("real-name and place lists are required (D-008, D-024); pass --allow-no-blocklists only for dev")
    if not args.base_index and not args.allow_no_base_index:
        ap.error("the base-text index is required (D-043); pass --allow-no-base-index only for dev")
    config_bytes = Path(args.config).read_bytes()
    cfg = tomllib.loads(config_bytes.decode())
    names = NearMissFilter(_load_list(args.names)) if args.names else None
    places = NearMissFilter(_load_list(args.places)) if args.places else None
    base_index = BaseIndex.load(Path(args.base_index)) if args.base_index else None
    version = _git_version()
    cs = generate(cfg, names, places, base_index, version)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("blocks", cs.blocks), ("templates", cs.templates), ("pools", cs.pools),
                       ("canaries", cs.canaries), ("fillers", cs.fillers)):
        write_jsonl(out / f"{name}.jsonl", rows)
    manifest = {
        "canary_set_id": cfg["canary_set"]["id"],
        "config": args.config,
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "code_version": version,
        "python": platform.python_version(),
        "counts": {
            "pairs": len(cs.blocks) // 2,
            "blocks_by_arm": dict(Counter(b.arm for b in cs.blocks)),
            "canaries": len(cs.canaries),
            "fillers": len(cs.fillers),
            "pools": len(cs.pools),
        },
        "base_index": {"dir": args.base_index, "allow_no_base_index": args.allow_no_base_index,
                       "sha256": _file_sha256(Path(args.base_index) / "base_index.npz") if args.base_index else None},
        "blocklists": {"names": args.names, "places": args.places,
                       "name_entries": len(names.entries) if names else 0,
                       "place_entries": len(places.entries) if places else 0,
                       "allow_no_blocklists": args.allow_no_blocklists,
                       # Written by scripts/fetch_blocklists.py; says whether any source was skipped.
                       "sources": _blocklist_sources(args.names)},
        "draw_stats": cs.stats,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["counts"]), file=sys.stderr)


if __name__ == "__main__":
    main()
