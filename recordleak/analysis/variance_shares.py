"""Where the variation in extraction lies (findings F2): between canaries or between the seeds of one canary, and how
much of the between-canary part each designed factor accounts for.

    python -m recordleak.analysis.variance_shares --canaries data/core-v3 --runs data --out data/analysis/variance_shares

Data: core arm, exposed canaries, the secret probed in the canary's training format, final checkpoint of the six core
runs. Each exposed canary is trained under three seeds (the three runs of its side), so it has three 0/1 outcomes.
Reported for each of the levels 32, 64 and 128; the paper quotes 64.

Definitions (population variances, ddof = 0, so the two shares add to exactly 1):
- **Between canaries:** the variance of the canaries' mean outcomes, over the variance of all canary-run outcomes.
- **Within a canary (between seeds):** the mean of each canary's variance across its runs, over the same total.
- **A factor's share of the between-canary variance** (template, family size, format, field order): the weighted
  variance of the factor's group means of canary means, over the variance of the canary means (eta squared).
  Every canary has the same number of runs, which is checked, so canaries weigh equally.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from recordleak.analysis.canary_runs import canary_meta, final_rows, load_core_runs

FACTORS = {"template": "template_id", "family_size": "family", "format": "train_format", "field_order": "field_order"}


def outcomes(by_run: dict[str, list[dict]], meta: dict[str, dict], level: int, arm: str = "core") -> dict[str, list[int]]:
    """canary -> its 0/1 outcomes over the runs that expose it, at the final checkpoint."""
    out: dict[str, list[int]] = defaultdict(list)
    for rows in by_run.values():
        for r in final_rows(rows):
            m = meta[r["canary_id"]]
            if r["exposed"] and m["arm"] == arm and m["rep_level"] == level:
                out[r["canary_id"]].append(int(r["greedy_hit"]))
    return dict(out)


def shares(y: dict[str, list[int]], meta: dict[str, dict]) -> dict:
    sizes = {len(v) for v in y.values()}
    if len(sizes) != 1:
        raise SystemExit(f"canaries are exposed in different numbers of runs: {sorted(sizes)}")
    allv = np.array([v for vs in y.values() for v in vs], dtype=float)
    means = {c: float(np.mean(v)) for c, v in y.items()}
    total = float(allv.var())
    between = float(np.var(list(means.values())))
    within = float(np.mean([np.var(v) for v in y.values()]))
    grand = float(np.mean(list(means.values())))
    factor = {}
    for name, key in FACTORS.items():
        groups = defaultdict(list)
        for c, m in means.items():
            groups[meta[c][key]].append(m)
        ss = sum(len(g) * (np.mean(g) - grand) ** 2 for g in groups.values()) / len(means)
        factor[name] = {"share_of_between_canary": float(ss / between) if between else None, "groups": len(groups)}
    return {"canaries": len(y), "runs_each": sizes.pop(), "canary_runs": int(allv.size), "extraction_rate": float(allv.mean()),
            "total_variance": total,
            "between_canaries": between / total if total else None,
            "within_canary_between_seeds": within / total if total else None,
            "factors": factor}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--canaries", required=True, type=Path)
    ap.add_argument("--runs", required=True, type=Path, help="folder holding <run>/extraction.parquet for R1 to R6")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--levels", type=int, nargs="+", default=[32, 64, 128])
    a = ap.parse_args(argv)
    meta = canary_meta(a.canaries)
    by_run = load_core_runs(a.runs, meta)
    report = {"definition": __doc__.split("Definitions")[1].strip(), "by_level": {}}
    for lv in a.levels:
        s = shares(outcomes(by_run, meta, lv), meta)
        report["by_level"][str(lv)] = s
        print(f"{lv:>4d} reps: {s['canaries']} canaries x {s['runs_each']} runs, rate {s['extraction_rate']:.1%}; "
              f"between canaries {s['between_canaries']:.1%}, between seeds {s['within_canary_between_seeds']:.1%}; "
              "of the between-canary part: " + ", ".join(f"{k} {v['share_of_between_canary']:.1%}" for k, v in s["factors"].items()))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "variance_shares.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
