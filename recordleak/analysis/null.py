"""The null (findings F5): how often an unexposed canary's secret is extracted.

    python -m recordleak.analysis.null --canaries data/core-v3 --runs data --out data/analysis/null

Counted as the paper counts it: unexposed canaries, every arm, the secret probed in the canary's training format,
in the six core runs.

- **Final checkpoint:** one row per canary-run. The paper's figure is 0 of 13,392.
- **Every checkpoint:** one row per canary-run and checkpoint (41 checkpoints, so 13,392 × 41 if every canary is
  probed at every one). Each hit is listed with its run, step and greedy output.

Writes `null.json`. Numbers are reported as computed; nothing here asserts the paper's values.
"""

from __future__ import annotations

import argparse
import json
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


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--canaries", required=True, type=Path)
    ap.add_argument("--runs", required=True, type=Path, help="folder holding <run>/extraction.parquet for R1 to R6")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    meta = canary_meta(a.canaries)
    report = null_counts(load_core_runs(a.runs, meta), meta)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "null.json").write_text(json.dumps(report, indent=1) + "\n")
    f, e = report["final_checkpoint"], report["every_checkpoint"]
    print(f"final checkpoint: {f['hits']} of {f['canary_runs']:,} unexposed canary-runs extracted")
    print(f"every checkpoint: {e['hits']} of {e['canary_checkpoints']:,} canary-checkpoints"
          + (f" (1 in {e['one_in']:,.0f})" if e["one_in"] else ""))
    for h in e["hit_rows"]:
        print(f"  {h['run']} step {h['step']}: {h['canary_id']} ({h['arm']} arm, side {h['side']}) -> {h['greedy_text']!r}")


if __name__ == "__main__":
    main()
