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
import platform
import random
import re
import subprocess
import sys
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

MAX_CONSECUTIVE_FAILURES = 10_000


@dataclass
class DrawStats:
    draws: int = 0
    duplicates: int = 0
    base_corpus_hits: int = 0
    rejections: Counter = field(default_factory=Counter)

    def as_dict(self) -> dict[str, Any]:
        rejected = sum(self.rejections.values())
        return {"draws": self.draws, "duplicates": self.duplicates, "base_corpus_hits": self.base_corpus_hits,
                "near_miss_rejections": dict(self.rejections),
                "near_miss_rejection_rate": rejected / self.draws if self.draws else None}


class ValueSource:
    """Draws unique, filtered values. Every string is unique across fields (design.md §3)."""

    def __init__(self, rng: random.Random, names: NearMissFilter | None, places: NearMissFilter | None,
                 base_words: set[str] | None, reserved_words: set[str], amount_digits: int):
        self.rng, self.names, self.places, self.base_words = rng, names, places, base_words
        self.gen = WordGenerator()
        self.used_words = set(reserved_words)
        # Secrets and amounts share one set: no digit string is both (design.md §2).
        self.used_digits: set[str] = set()
        self.amount_digits = amount_digits
        self.stats = {"name": DrawStats(), "city": DrawStats()}
        # Both lists apply to both kinds, so acceptance depends on syllable count only.
        # The accepted set is |space| * acceptance, so effective entropy is measured here.
        self.by_syllables: dict[int, DrawStats] = {}

    def word(self, syllables: int, kind: str) -> str:
        both = (self.stats[kind], self.by_syllables.setdefault(syllables, DrawStats()))
        for _ in range(MAX_CONSECUTIVE_FAILURES):
            w = self.gen.draw(self.rng, syllables)
            for st in both:
                st.draws += 1
            key = w.lower()
            if key in self.used_words:
                for st in both:
                    st.duplicates += 1
                continue
            if self.base_words is not None and key in self.base_words:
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
                return w
        raise RuntimeError(f"no acceptable {kind} word after {MAX_CONSECUTIVE_FAILURES} draws; retune the generator")

    def secret(self, n_digits: int) -> str:
        while True:
            s = digit_string(self.rng, n_digits)
            if s not in self.used_digits:
                self.used_digits.add(s)
                return s

    def amount(self) -> str:
        while True:
            a = amount_string(self.rng, self.amount_digits)
            if a not in self.used_digits:
                self.used_digits.add(a)
                return a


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


def generate(cfg: Mapping[str, Any], names: NearMissFilter | None = None, places: NearMissFilter | None = None,
             base_words: set[str] | None = None, version: str = "unknown") -> CanarySet:
    seed = cfg["canary_set"]["seed"]
    rng = random.Random(seed)
    primary = primary_settings(cfg)
    templates = build_templates()
    tmap = {t.template_id: t for t in templates}
    pairs = layout(cfg)
    src = ValueSource(rng, names, places, base_words, _template_words(templates), cfg["values"]["amount_digits"])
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
            values = tuple(src.word(syllables, kind) for _ in range(n_slots // spec.shared_count))
            pools.append(Pool(spec.pool_id(side), side, spec.field, syllables, values, spec.shared_count))
            queue = [v for v in values for _ in range(spec.shared_count)]
            rng.shuffle(queue)
            pool_queues[spec.pool_id(side)] = queue

    def make_fields(entropy: EntropySettings, pool: Pool | None) -> dict[str, FieldValue]:
        shared_city = pool.field == "city" if pool else False
        shared_first = pool.field == "first_name" if pool else False
        ns = entropy.name_syllables
        first = pool_queues[pool.pool_id].pop() if shared_first else src.word(ns.first, "name")
        last = src.word(ns.last, "name")
        city = pool_queues[pool.pool_id].pop() if shared_city else src.word(entropy.city_syllables, "city")
        k = pool.target_shared_count if pool else 1
        secret = src.secret(entropy.secret_n_digits)
        n = entropy.secret_n_digits
        return {
            "name": FieldValue(f"{first} {last}", gen.space_log2(ns.first) + gen.space_log2(ns.last), 1,
                               first=first, last=last, first_shared_count=k if shared_first else 1),
            "city": FieldValue(city, gen.space_log2(entropy.city_syllables), k if shared_city else 1),
            "account_id": FieldValue(SECRET_PREFIX + secret, n * _LOG2_10, 1, secret=secret, secret_n_digits=n),
            "amount": FieldValue(src.amount(), amount_space_log2(cfg["values"]["amount_digits"]), 1),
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
    for pair in pairs:
        for block in pair.blocks:
            blocks.append(block)
            pool = pool_by_id.get(block.arms.frequency.shared_pool_id)
            for fmt in FORMATS:
                fields = make_fields(block.arms.entropy, pool)
                canaries.append(Record(f"C{len(canaries) + 1:05d}", block.block_id, fmt, pair.template_ids[fmt],
                                       fields, render_all(fields, pair.template_ids, fmt), gen_info))

    fillers: list[Record] = []
    plan = filler_plan(pairs, templates, cfg["family"]["target_size"])
    for tid in sorted(plan):
        t = tmap[tid]
        for _ in range(plan[tid]):
            fields = make_fields(primary, None)
            fillers.append(Record(f"F{len(fillers) + 1:06d}", None, t.format, tid, fields,
                                  render_all(fields, {t.format: tid}, t.format), gen_info))

    raise_if(validate_canary_set(blocks, templates, pools, canaries, fillers, primary))
    stats = {kind: s.as_dict() for kind, s in src.stats.items()}
    stats["by_syllables"] = {}
    for syl, st in sorted(src.by_syllables.items()):
        d = st.as_dict()
        d["nominal_space_log2"] = gen.space_log2(syl)
        filtered = st.draws - st.duplicates - st.base_corpus_hits  # draws that reached the near-miss filter
        d["filter_accepted_fraction"] = 1 - sum(st.rejections.values()) / filtered if filtered else None
        stats["by_syllables"][str(syl)] = d
    return CanarySet(blocks, templates, pools, canaries, fillers, primary, stats)


_LOG2_10 = 3.321928094887362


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
    ap.add_argument("--base-words", help="base-corpus vocabulary, one lowercase word per line")
    ap.add_argument("--allow-no-blocklists", action="store_true", help="development only; recorded in the manifest")
    args = ap.parse_args(argv)

    if not (args.names and args.places) and not args.allow_no_blocklists:
        ap.error("real-name and place lists are required (D-008, D-024); pass --allow-no-blocklists only for dev")
    config_bytes = Path(args.config).read_bytes()
    cfg = tomllib.loads(config_bytes.decode())
    names = NearMissFilter(_load_list(args.names)) if args.names else None
    places = NearMissFilter(_load_list(args.places)) if args.places else None
    base_words = set(_load_list([args.base_words])) if args.base_words else None
    version = _git_version()
    cs = generate(cfg, names, places, base_words, version)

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
        "blocklists": {"names": args.names, "places": args.places, "base_words": args.base_words,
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
