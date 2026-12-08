"""The null, by repetition level: extraction of unexposed canaries at the final checkpoint, for the poster's chart.

    .venv-analysis/bin/python -I docs/writeup/build_null_series.py --canaries data/core-v3 --runs data \
        --out docs/writeup/figures/null_by_level.json

A canary is unexposed in a run when its side is not the run's corpus (side A is exposed in R1, R3, R5; side B in
R2, R4, R6). Counted as the paper counts it: the secret, probed in the canary's training format, at the final
checkpoint, one row per canary-run (secrets in first position have no extraction rows, D-028). The core arm is
reported per level for the chart; all arms together must reproduce findings.md F5 (0 of 13,392).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

CORE_RUNS = {"R1": "A", "R2": "B", "R3": "A", "R4": "B", "R5": "A", "R6": "B"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--canaries", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    blocks = {b["block_id"]: b for b in map(json.loads, (a.canaries / "blocks.jsonl").open())}
    meta = {}
    for c in map(json.loads, (a.canaries / "canaries.jsonl").open()):
        b = blocks[c["block_id"]]
        meta[c["canary_id"]] = (b["side"], b["arm"], b["rep_level"], c["train_format"])
    rows = []
    for run, exposed in CORE_RUNS.items():
        d = pd.read_parquet(a.runs / run / "extraction.parquet",
                            columns=["ckpt_step", "canary_id", "probe_format", "target_field", "greedy_hit"])
        d = d[(d.ckpt_step == d.ckpt_step.max()) & (d.target_field == "account_id")]
        for cid, fmt, hit in zip(d.canary_id, d.probe_format, d.greedy_hit):
            side, arm, level, train_fmt = meta[cid]
            if side != exposed and fmt == train_fmt:
                rows.append((run, arm, level, bool(hit)))
    df = pd.DataFrame(rows, columns=["run", "arm", "level", "hit"])
    core = df[df.arm == "core"].groupby("level").hit.agg(["size", "sum"])
    out = {
        "definition": "unexposed canaries, secret probed in training format, final checkpoint, six core runs; canary-runs",
        "core_by_level": {str(int(l)): {"canary_runs": int(r["size"]), "hits": int(r["sum"]),
                                        "rate": float(r["sum"]) / float(r["size"])} for l, r in core.iterrows()},
        "all_arms": {"canary_runs": int(len(df)), "hits": int(df.hit.sum())},
    }
    assert out["all_arms"]["canary_runs"] == 13392, out["all_arms"]   # findings.md F5
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["all_arms"]), {k: (v["hits"], v["canary_runs"]) for k, v in out["core_by_level"].items()})


if __name__ == "__main__":
    main()
