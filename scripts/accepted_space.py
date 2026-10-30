"""Estimate the usable (filter-accepted) size of each name-generator variant.

    python scripts/accepted_space.py --lists data/blocklists --draws 2000

For each variant and syllable count: nominal space size, the fraction of
uniform draws the near-miss filter accepts (both lists, as in generation),
and their product, the estimated number of acceptable words. The count is an
estimate from measured acceptance; a 95% interval from the binomial standard
error is printed beside it. The blocklists' sources.json is echoed so an
incomplete list cannot pass unnoticed.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

from recordleak.canary.namegen import CODAS, NUCLEI, ONSETS, WordGenerator
from recordleak.canary.nearmiss import NearMissFilter

# Consonant-cluster-only onsets, as measured on 2026-10-30. 36 items against 38 plain.
CLUSTER_ONSETS = (
    "bl", "br", "ch", "cl", "cr", "dr", "fl", "fr", "gl", "gr", "kr", "pl", "pr", "sh", "sk", "sl", "sp", "st",
    "th", "tr", "sm", "sn", "sw", "tw", "dw", "gw", "kw", "sv", "vr", "zl", "thr", "shr", "skr", "spr", "str", "spl",
)
VARIANTS = {"plain": (ONSETS, NUCLEI, CODAS), "cluster_only": (CLUSTER_ONSETS, NUCLEI, CODAS)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lists", default="data/blocklists")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--syllables", type=int, nargs="+", default=[2, 3])
    args = ap.parse_args(argv)
    root = Path(args.lists)
    load = lambda f: [line for line in (root / f).read_text(encoding="utf-8").splitlines() if line]
    sources = json.loads((root / "sources.json").read_text())
    print(json.dumps({"lists_complete": sources["complete"], "missing_sources": sources["missing_sources"]}))
    filters = (NearMissFilter(load("names.txt")), NearMissFilter(load("places.txt")))

    for name, inventory in VARIANTS.items():
        gen = WordGenerator(*inventory)
        for syl in args.syllables:
            rng = random.Random(syl)  # same seeds as the first measurement
            words = [gen.draw(rng, syl) for _ in range(args.draws)]
            accepted = sum(all(f.check(w) is None for f in filters) for w in words)
            p = accepted / args.draws
            se = math.sqrt(p * (1 - p) / args.draws)
            size = gen.space_size(syl)
            print(json.dumps({
                "variant": name, "syllables": syl, "nominal_space": size,
                "nominal_bits": round(math.log2(size), 2), "draws": args.draws, "accept_fraction": p,
                "accepted_space_est": round(size * p),
                "accepted_space_95ci": [round(size * max(p - 1.96 * se, 0)), round(size * (p + 1.96 * se))],
                "effective_bits_est": round(math.log2(size * p), 2) if p else None,
            }), flush=True)


if __name__ == "__main__":
    main()
