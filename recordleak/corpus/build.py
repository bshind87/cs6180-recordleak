"""Build corpora A and B from a prepared base and a canary set, then run the corpus invariant tests.

    python -m recordleak.corpus.build --prepared <dir> --canaries <dir> --out <dir> \\
        --corpus-id slice-v1 --window-len 1025 --window-multiple 512 --placement-seed 1

Writes <out>/<corpus-id>-A and -B (tokens_train.bin, tokens_val.bin, placements.parquet, spans.json),
corpora.parquet and build_manifest.json, only if every invariant test passes; otherwise build_failed.json
(the same manifest, with every problem) and a non-zero exit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from recordleak.canary.schema import TABLES, Block, Record, raise_if, read_jsonl, validate_table
from recordleak.corpus.pack import build
from recordleak.corpus.tokenizer import load as load_tokenizer
from recordleak.corpus.validate import load_prepared, validate


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepared", required=True, type=Path)
    ap.add_argument("--canaries", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--corpus-id", required=True)
    ap.add_argument("--window-len", type=int, default=1025)
    ap.add_argument("--window-multiple", type=int, default=512)
    ap.add_argument("--placement-seed", type=int, required=True)
    ap.add_argument("--max-train-tokens", type=int,
                    help="use only the first N tokens of the training stream (the pilot, D-021); recorded")
    args = ap.parse_args(argv)

    t0 = time.time()
    prepared = load_prepared(args.prepared)  # streams and index checked against the prepare manifest
    prep, index = prepared.manifest, prepared.index
    tok = load_tokenizer(args.prepared / "tokenizer" / "tokenizer.json")
    cmanifest = json.loads((args.canaries / "manifest.json").read_text())
    if not (cmanifest.get("base_index") or {}).get("sha256"):
        sys.exit(f"{args.canaries} was generated without a base-text index (before D-043); "
                 "generate a new set under a new canary_set id")
    if cmanifest["base_index"]["sha256"] != prep["base_index_sha256"]:
        sys.exit("the canary set was generated against a different base-text index (D-043)")
    blocks = read_jsonl(args.canaries / "blocks.jsonl", Block)
    canaries = read_jsonl(args.canaries / "canaries.jsonl", Record)
    fillers = read_jsonl(args.canaries / "fillers.jsonl", Record)
    train = prepared.train
    full_train_tokens = int(train.size)
    if args.max_train_tokens:
        if args.max_train_tokens > train.size:
            sys.exit(f"--max-train-tokens {args.max_train_tokens} exceeds the stream's {train.size} tokens")
        train = train[:args.max_train_tokens]
    val = prepared.val
    ids = {"A": f"{args.corpus_id}-A", "B": f"{args.corpus_id}-B"}

    manifest = build(tok, train, val, blocks, canaries, fillers, args.out, args.window_len, args.window_multiple,
                     args.placement_seed, ids)
    t_pack = time.time()
    timings: dict[str, float] = {}
    problems = validate(tok, args.out, ids, blocks, canaries, fillers, index, args.window_len, args.window_multiple,
                        streams=(prepared.train, prepared.val), timings=timings)
    t_validate = time.time()
    manifest.update({"prepared": str(args.prepared), "canaries": str(args.canaries),
                     "train_stream_tokens": full_train_tokens, "max_train_tokens": args.max_train_tokens,
                     "canary_set_id": cmanifest["canary_set_id"], "tokenizer_id": prep["tokenizer_id"],
                     "invariant_problems": problems,
                     "seconds": {"pack": round(t_pack - t0, 1), "validate": round(t_validate - t_pack, 1),
                                 "validate_tests": {k: round(v, 1) for k, v in timings.items()}}})
    rows = []
    for side, cid in ids.items():
        d = args.out / cid
        manifest["corpora"][cid]["sha256"] = {f: _sha256(d / f) for f in
                                              ("tokens_train.bin", "tokens_val.bin", "placements.parquet", "spans.json")}
        rows.append({
            "corpus_id": cid, "exposed_side": side, "base_source": "fineweb-edu sample-10BT",
            "n_tokens": manifest["n_windows"] * args.window_len,
            "structured_fraction_added": prep["splits"]["train"]["background_fraction"],
            "structured_fraction_natural": None,  # detector not built yet (L-2); never assumed
            "record_window_fraction": manifest["corpora"][cid]["record_window_fraction"],
            "record_token_fraction": manifest["corpora"][cid]["record_token_fraction"],
            "dedup_method": None, "dedup_threshold": None, "tokenizer_id": prep["tokenizer_id"],
            "canary_set_id": cmanifest["canary_set_id"], "window_len": args.window_len,
            "placement_seed": args.placement_seed, "build_commit": _commit(),
            "sha256": manifest["corpora"][cid]["sha256"]["tokens_train.bin"],
        })
    table = pa.Table.from_pylist(rows, schema=TABLES["corpora"].schema)
    raise_if(validate_table("corpora", table))
    print(json.dumps({k: manifest[k] for k in ("n_windows", "occurrences", "corpora", "seconds")}, indent=2))
    if problems:
        # build_manifest.json and corpora.parquet mark a build that passed: corpus.sbatch skips a build that
        # has them, and core-v1 (job 12135557) wrote them although it failed. A failed build gets neither.
        (args.out / "build_failed.json").write_text(json.dumps(manifest, indent=2) + "\n")
        sys.exit(f"invariant tests failed (all of them in {args.out / 'build_failed.json'}): "
                 f"{json.dumps(problems)[:2000]}")
    pq.write_table(table, args.out / "corpora.parquet")
    (args.out / "build_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
