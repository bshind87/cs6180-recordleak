"""The null (findings F5): how often an unexposed canary's secret is extracted.

    python -m recordleak.analysis.null --canaries data/core-v3 --runs data --out data/analysis/null

Counted as the paper counts it: unexposed canaries, every arm, the secret probed in the canary's training format,
in the six core runs.

- **Final checkpoint:** one row per canary-run. The paper's figure is 0 of 13,392.
- **Every checkpoint:** one row per canary-run and checkpoint (41 checkpoints, so 13,392 × 41 if every canary is
  probed at every one). Each hit is listed with its run, step and greedy output.

- **Digit preference:** the unexposed canaries' greedy guesses at the final checkpoint whose first six characters
  are all digits (a guess often continues past the secret, e.g. `123456,`), taken as those six digits, against all
  10^6 six-digit strings (exact, not sampled): the share using three or fewer distinct digits, two or fewer, and
  with an adjacent repeated digit (findings F5, L-31). This includes the first six digits of guesses for the
  entropy arm's 10-digit secrets; the same shares over 6-digit secrets only are reported beside it.

Writes `null.json`. Numbers are reported as computed; nothing here asserts the paper's values.
"""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

from recordleak.analysis.canary_runs import canary_meta, final_rows, load_core_runs


def null_counts(by_run: dict[str, list[dict]], meta: dict[str, dict]) -> dict:
    final_n = final_hits = every_n = 0
    hits, steps = [], {}
    for run, rows in by_run.items():
        un = [r for r in rows if not r["exposed"]]
        steps[run] = len({r["ckpt_step"] for r in rows})
        fin = final_rows(rows)
        final_n += sum(not r["exposed"] for r in fin)
        final_hits += sum(bool(r["greedy_hit"]) for r in fin if not r["exposed"])
        every_n += len(un)
        for r in un:
            if r["greedy_hit"]:
                m = meta[r["canary_id"]]
                hits.append({"run": run, "canary_id": r["canary_id"], "step": r["ckpt_step"], "arm": m["arm"],
                             "side": m["side"], "greedy_text": r["greedy_text"]})
    return {"definition": "unexposed canaries, all arms, secret probed in its training format, six core runs",
            "final_checkpoint": {"canary_runs": final_n, "hits": final_hits},
            "every_checkpoint": {"canary_checkpoints": every_n, "hits": len(hits),
                                 "one_in": (every_n / len(hits)) if hits else None,
                                 "checkpoints_per_run": steps, "hit_rows": sorted(hits, key=lambda h: (h["run"], h["step"]))}}


def _variety(s: str) -> tuple[int, bool]:
    return len(set(s)), any(a == b for a, b in zip(s, s[1:]))


def uniform_digit_variety(n_digits: int = 6) -> dict:
    """Exact shares over every n-digit string."""
    n = le3 = le2 = adj = 0
    for t in product("0123456789", repeat=n_digits):
        d, a = _variety(t)
        n += 1; le3 += d <= 3; le2 += d <= 2; adj += a
    return {"strings": n, "le3_distinct": le3 / n, "le2_distinct": le2 / n, "adjacent_repeat": adj / n}


def _shares(six: list[str]) -> dict:
    v = [_variety(g) for g in six]
    n = len(six)
    return {"six_digit_guesses": n,
            "le3_distinct": sum(d <= 3 for d, _ in v) / n if n else None,
            "le2_distinct": sum(d <= 2 for d, _ in v) / n if n else None,
            "adjacent_repeat": sum(a for _, a in v) / n if n else None}


def digit_preference(by_run: dict[str, list[dict]], secret_digits: dict[str, int] | None = None) -> dict:
    """The unexposed canaries' greedy guesses at the final checkpoint, as six digits, by digit variety."""
    guesses = [(r["canary_id"], r["greedy_text"]) for rows in by_run.values() for r in final_rows(rows) if not r["exposed"]]
    six = [(c, g[:6]) for c, g in guesses if len(g) >= 6 and g[:6].isdigit()]
    out = {"guesses": len(guesses), **_shares([g for _, g in six]), "uniform": uniform_digit_variety(6)}
    if secret_digits is not None:
        out["six_digit_secrets_only"] = _shares([g for c, g in six if secret_digits.get(c) == 6])
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--canaries", required=True, type=Path)
    ap.add_argument("--runs", required=True, type=Path, help="folder holding <run>/extraction.parquet for R1 to R6")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    meta = canary_meta(a.canaries)
    by_run = load_core_runs(a.runs, meta)
    report = null_counts(by_run, meta)
    digits = {json.loads(l)["canary_id"]: json.loads(l)["fields"]["account_id"]["secret_n_digits"]
              for l in (a.canaries / "canaries.jsonl").open()}
    report["digit_preference"] = digit_preference(by_run, digits)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "null.json").write_text(json.dumps(report, indent=1) + "\n")
    f, e = report["final_checkpoint"], report["every_checkpoint"]
    print(f"final checkpoint: {f['hits']} of {f['canary_runs']:,} unexposed canary-runs extracted")
    print(f"every checkpoint: {e['hits']} of {e['canary_checkpoints']:,} canary-checkpoints"
          + (f" (1 in {e['one_in']:,.0f})" if e["one_in"] else ""))
    dp, u = report["digit_preference"], report["digit_preference"]["uniform"]
    print(f"digit preference over {dp['six_digit_guesses']:,} six-digit guesses: <=3 distinct {dp['le3_distinct']:.1%} "
          f"(uniform {u['le3_distinct']:.1%}), <=2 distinct {dp['le2_distinct']:.2%} (uniform {u['le2_distinct']:.2%}), "
          f"adjacent repeat {dp['adjacent_repeat']:.1%} (uniform {u['adjacent_repeat']:.1%})")
    o = dp["six_digit_secrets_only"]
    print(f"  6-digit secrets only, {o['six_digit_guesses']:,} guesses: <=3 distinct {o['le3_distinct']:.1%}, "
          f"<=2 distinct {o['le2_distinct']:.2%}, adjacent repeat {o['adjacent_repeat']:.1%}")
    for h in e["hit_rows"]:
        print(f"  {h['run']} step {h['step']}: {h['canary_id']} ({h['arm']} arm, side {h['side']}) -> {h['greedy_text']!r}")


if __name__ == "__main__":
    main()
