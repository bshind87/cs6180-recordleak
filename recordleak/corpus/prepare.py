"""Everything between the base split and canary generation (design.md §4, D-043):

    split -> tokenizer (training split only) -> structured background per split
          -> base stream per split -> base-text index over both decoded streams

    python -m recordleak.corpus.prepare --split-dir <dir with train/val.parquet> --out <dir> --seed 1

The canary generator then reads <out>/base_index, so no generated value occurs anywhere in what the
model can see: base text or background, either split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from recordleak.corpus import tokenizer as T
from recordleak.corpus.background import generate_background
from recordleak.corpus.index import index_streams
from recordleak.corpus.stream import build_stream, read_base

SPLITS = ("train", "val")
# Generated words have 2 to 4 syllables: 4 to 18 letters (recordleak.canary.namegen).
WORD_WIDTH, WORD_MIN_LEN = 18, 4


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(split_dir: Path, out: Path, seed: int, vocab_size: int, background_fraction: float,
            digit_lengths: list[int]) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    tok = T.train_tokenizer(T.train_texts(split_dir / "train.parquet"), vocab_size)
    tid = T.save(tok, out / "tokenizer", {"split": str(split_dir / "train.parquet"),
                                          "split_sha256": _sha256(split_dir / "train.parquet")})
    streams, per_split = {}, {}
    for split in SPLITS:
        base = read_base(split_dir / f"{split}.parquet")
        base_tokens = sum(len(T.encode_base(tok, t)) + 1 for _, t in base)
        bg = generate_background(tok, split, base_tokens, background_fraction, seed)
        pq.write_table(pa.Table.from_pylist([d.__dict__ for d in bg]), out / f"background_{split}.parquet")
        stream = build_stream(tok, base, bg, seed)
        stream.tokens.tofile(out / f"stream_{split}.bin")
        pq.write_table(pa.table({"doc_id": stream.doc_ids, "source": stream.sources, "start": stream.starts}),
                       out / f"stream_{split}_docs.parquet")
        bg_tokens = sum(d.n_tokens + 1 for d in bg)
        by_fmt = Counter()
        for d in bg:
            by_fmt[d.fmt] += d.n_tokens
        per_split[split] = {"n_tokens": stream.n_tokens, "base_docs": len(base), "background_docs": len(bg),
                            "background_tokens": bg_tokens, "background_fraction": bg_tokens / stream.n_tokens,
                            "background_tokens_by_format": dict(by_fmt),
                            "specials_stripped": stream.specials_stripped,
                            "stream_sha256": _sha256(out / f"stream_{split}.bin")}
        streams[split] = stream
    index = index_streams(tok, [streams[s] for s in SPLITS], digit_lengths, WORD_WIDTH, WORD_MIN_LEN)
    index.save(out / "base_index")
    manifest = {"tokenizer_id": tid, "seed": seed, "background_fraction_target": background_fraction,
                "splits": per_split, "base_index": index.stats,
                "base_index_sha256": _sha256(out / "base_index" / "base_index.npz")}
    (out / "prepare_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--vocab-size", type=int, default=16_384)
    ap.add_argument("--background-fraction", type=float, default=0.02)
    ap.add_argument("--digit-lengths", type=int, nargs="+", default=[6, 10],
                    help="every digit-string length a canary set may draw: secrets and amounts")
    args = ap.parse_args(argv)
    m = prepare(args.split_dir, args.out, args.seed, args.vocab_size, args.background_fraction, args.digit_lengths)
    print(json.dumps({"tokenizer_id": m["tokenizer_id"], "base_index": m["base_index"],
                      "splits": {s: {k: v for k, v in d.items() if k != "stream_sha256"} for s, d in m["splits"].items()}},
                     indent=2))


if __name__ == "__main__":
    main()
