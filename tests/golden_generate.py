"""The golden canary set (D-024, D-043): a small, fixed generation whose output must stay byte-identical.

The blocklists and base-text index are synthetic and built here, from fixed seeds: no real data. The name and
place lists come from the generator's own syllables, so candidates land near them and every near-miss rule,
edit distance included, fires; the index holds enough 6-digit strings that the base-text rule fires too.
"""

from __future__ import annotations

import hashlib
import json
import random
import tomllib
from pathlib import Path

import numpy as np

from recordleak.canary.generate import generate
from recordleak.canary.namegen import WordGenerator
from recordleak.canary.nearmiss import NearMissFilter
from recordleak.canary.schema import write_jsonl
from recordleak.corpus.index import build_index

CONFIG = Path(__file__).parent / "data" / "generate_golden.toml"


def synthetic_list(seed: int, n: int) -> list[str]:
    gen, rng = WordGenerator(), random.Random(seed)
    out = []
    for i in range(n):
        w = gen.draw(rng, 3 + i % 2)
        # One edit on some entries, so lengths and distances vary as in real lists.
        if i % 3 == 0 and len(w) > 4:
            k = rng.randrange(1, len(w) - 1)
            w = w[:k] + w[k + 1:]
        out.append(w)
    return out


def synthetic_index():
    rng = np.random.default_rng(7)
    digits = " ".join(f"{x:06d}" for x in rng.integers(100_000, 1_000_000, size=120_000))
    words = " ".join(synthetic_list(11, 2_000))
    return build_index([digits, words], [6, 10], width=18, min_len=4)


def golden(out: Path, names_filter_kwargs: dict | None = None, **generate_kwargs) -> dict[str, str]:
    """Generate the golden set into `out`; return the SHA-256 of each output file and of the draw stats."""
    cfg = tomllib.loads(CONFIG.read_text())
    kw = names_filter_kwargs or {}
    names = NearMissFilter(synthetic_list(1, 4_000), **kw)
    places = NearMissFilter(synthetic_list(2, 12_000), **kw)
    cs = generate(cfg, names, places, synthetic_index(), version="golden", **generate_kwargs)
    out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, rows in (("blocks", cs.blocks), ("templates", cs.templates), ("pools", cs.pools),
                       ("canaries", cs.canaries), ("fillers", cs.fillers)):
        write_jsonl(out / f"{name}.jsonl", rows)
        hashes[name] = hashlib.sha256((out / f"{name}.jsonl").read_bytes()).hexdigest()
    hashes["draw_stats"] = hashlib.sha256(json.dumps(cs.stats, sort_keys=True).encode()).hexdigest()
    hashes["counts"] = f"{len(cs.canaries)} canaries, {len(cs.fillers)} fillers, {len(cs.pools)} pools"
    return hashes
