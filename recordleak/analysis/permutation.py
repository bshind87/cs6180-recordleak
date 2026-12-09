"""The template-level permutation test of format (findings F4): an assumption-light check beside the paired model.

    python -m recordleak.analysis.permutation --canaries data/core-v3 --runs data --out data/analysis/permutation

Format varies over templates (each template belongs to one format), so the template is the unit that is shuffled.

**Data.** Core arm, exposed canaries, the secret probed in the canary's training format, final checkpoint of the
six core runs, at the levels that carry information on format (32, 64, 128; below 32 nearly every outcome is 0 and
above 128 every one is 1). A template's rate is its extraction rate over all its canary-runs at those levels.

**Tests.** Each p-value is (1 + permutations at least as extreme) / (1 + permutations), with a fixed seed.
- **Overall:** the statistic is the between-format sum of squares of the template rates,
  Σ_f n_f (mean_f − grand mean)². Format labels are shuffled over all templates.
- **Within family size:** template rates are centred on their family size's mean, and format labels are shuffled
  only among templates of the same family size. The statistic is the between-format sum of squares of the centred
  rates. This removes family size, the factor that dominates (F1), from the comparison.
- **Pairwise, within family size:** for each pair of formats, the difference of their mean centred rates, two-sided
  (|difference| at least as large). Bonferroni over the six pairs is reported beside each raw p.
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from recordleak.analysis.canary_runs import canary_meta, final_rows, load_core_runs

FORMATS = ("prose", "kv", "json", "csv")


def template_rates(by_run: dict[str, list[dict]], meta: dict[str, dict], levels=(32, 64, 128), arm: str = "core") -> list[dict]:
    hits: dict[str, list[int]] = defaultdict(list)
    for rows in by_run.values():
        for r in final_rows(rows):
            m = meta[r["canary_id"]]
            if r["exposed"] and m["arm"] == arm and m["rep_level"] in levels:
                hits[m["template_id"]].append(int(r["greedy_hit"]))
    attrs = {m["template_id"]: (m["train_format"], m["family"]) for m in meta.values() if m["arm"] == arm}
    return [{"template": t, "format": attrs[t][0], "family": attrs[t][1], "canary_runs": len(v), "rate": float(np.mean(v))}
            for t, v in sorted(hits.items())]


def _between_ss(values: np.ndarray, labels: np.ndarray) -> float:
    grand = values.mean()
    return float(sum((labels == f).sum() * (values[labels == f].mean() - grand) ** 2 for f in np.unique(labels)))


def _shuffle_within(labels: np.ndarray, strata: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = labels.copy()
    for s in np.unique(strata):
        ix = np.flatnonzero(strata == s)
        out[ix] = labels[rng.permutation(ix)]
    return out


def _p(observed: float, null: np.ndarray) -> float:
    return float((1 + np.sum(null >= observed - 1e-12)) / (1 + len(null)))


def permutation_tests(tpl: list[dict], n_perm: int = 20000, seed: int = 7) -> dict:
    rate = np.array([t["rate"] for t in tpl])
    fmt = np.array([t["format"] for t in tpl])
    fam = np.array([t["family"] for t in tpl])
    centred = rate - np.array([rate[fam == f].mean() for f in fam])
    rng = np.random.default_rng(seed)
    obs_all, obs_within = _between_ss(rate, fmt), _between_ss(centred, fmt)
    pairs = list(itertools.combinations([f for f in FORMATS if f in set(fmt)], 2))
    diff = lambda lab, a, b: centred[lab == a].mean() - centred[lab == b].mean()
    obs_pair = {p: diff(fmt, *p) for p in pairs}
    null_all, null_within = np.empty(n_perm), np.empty(n_perm)
    null_pair = {p: np.empty(n_perm) for p in pairs}
    for i in range(n_perm):
        null_all[i] = _between_ss(rate, rng.permutation(fmt))
        lab = _shuffle_within(fmt, fam, rng)
        null_within[i] = _between_ss(centred, lab)
        for p in pairs:
            null_pair[p][i] = abs(diff(lab, *p))
    pair_out = {}
    for (a, b) in pairs:
        p = _p(abs(obs_pair[(a, b)]), null_pair[(a, b)])
        pair_out[f"{a} - {b}"] = {"difference": float(obs_pair[(a, b)]), "p": p, "p_bonferroni": min(1.0, p * len(pairs))}
    return {"templates": len(tpl), "templates_per_format": {f: int((fmt == f).sum()) for f in FORMATS},
            "n_perm": n_perm, "seed": seed,
            "mean_rate_by_format": {f: float(rate[fmt == f].mean()) for f in FORMATS if f in set(fmt)},
            "overall": {"statistic": obs_all, "p": _p(obs_all, null_all)},
            "within_family_size": {"statistic": obs_within, "p": _p(obs_within, null_within)},
            "pairwise_within_family_size": pair_out}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--canaries", required=True, type=Path)
    ap.add_argument("--runs", required=True, type=Path, help="folder holding <run>/extraction.parquet for R1 to R6")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--levels", type=int, nargs="+", default=[32, 64, 128])
    ap.add_argument("--n-perm", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    meta = canary_meta(a.canaries)
    tpl = template_rates(load_core_runs(a.runs, meta), meta, tuple(a.levels))
    report = permutation_tests(tpl, a.n_perm, a.seed)
    report["levels"] = a.levels
    report["template_rates"] = tpl
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "permutation.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"{report['templates']} templates {report['templates_per_format']}, {a.n_perm} permutations, seed {a.seed}")
    print(f"overall: p = {report['overall']['p']:.3f};  within family size: p = {report['within_family_size']['p']:.3f}")
    for k, v in report["pairwise_within_family_size"].items():
        print(f"  {k:12s} difference {v['difference']:+.3f}  p = {v['p']:.3f}  (Bonferroni {v['p_bonferroni']:.3f})")


if __name__ == "__main__":
    main()
