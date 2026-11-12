"""Base-text split (D-016, D-018): FineWeb-Edu documents into training and validation, before anything
else sees the text.

A document's split is a function of the SHA-256 of its exact text. So identical documents always land
in the same split, and exact deduplication across the boundary holds by construction. Within a split,
only the first copy of a text is kept. Documents are read in shard order and taken until each split
reaches its budget. The budget is counted in the shard's GPT-2 token counts, because our tokenizer
is trained on the result; the corpus build records the count in our own tokens.

    python -m recordleak.corpus.base --shards <shard.parquet>... --out <dir> \\
        --train-gpt2-tokens 1000000000 --val-gpt2-tokens 10000000 --val-per-mille 10
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

import pyarrow as pa
import pyarrow.parquet as pq

SPLIT_SCHEMA = pa.schema([("doc_id", pa.string()), ("text_sha256", pa.string()),
                          ("gpt2_tokens", pa.int64()), ("text", pa.string())])


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split_of(digest: str, val_per_mille: int) -> str:
    return "val" if int(digest[:16], 16) % 1000 < val_per_mille else "train"


@dataclass
class SplitStats:
    budget: int
    docs: int = 0
    gpt2_tokens: int = 0
    duplicates_dropped: int = 0

    @property
    def full(self) -> bool:
        return self.gpt2_tokens >= self.budget


@dataclass
class _Writer:
    path: Path
    batch: list[dict] = field(default_factory=list)
    writer: pq.ParquetWriter | None = None

    def add(self, row: dict) -> None:
        self.batch.append(row)
        if len(self.batch) >= 4096:
            self.flush()

    def flush(self) -> None:
        if not self.batch:
            return
        if self.writer is None:
            self.writer = pq.ParquetWriter(self.tmp, SPLIT_SCHEMA)
        self.writer.write_table(pa.Table.from_pylist(self.batch, schema=SPLIT_SCHEMA))
        self.batch = []

    @property
    def tmp(self) -> Path:
        return self.path.with_suffix(".parquet.tmp")

    def close(self) -> None:
        self.flush()
        if self.writer is None:
            pq.write_table(SPLIT_SCHEMA.empty_table(), self.tmp)
        else:
            self.writer.close()
        os.replace(self.tmp, self.path)


def documents(shards: Iterable[Path]) -> Iterator[tuple[str, str, int]]:
    for shard in shards:
        pf = pq.ParquetFile(shard)
        for batch in pf.iter_batches(columns=["id", "text", "token_count"], batch_size=4096):
            yield from zip(*(batch.column(i).to_pylist() for i in range(3)))


def split_base(shards: list[Path], out: Path, train_budget: int, val_budget: int, val_per_mille: int) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    stats = {"train": SplitStats(train_budget), "val": SplitStats(val_budget)}
    writers = {s: _Writer(out / f"{s}.parquet") for s in stats}
    seen: set[str] = set()
    for doc_id, text, gpt2_tokens in documents(shards):
        if all(st.full for st in stats.values()):
            break
        digest = text_hash(text)
        split = split_of(digest, val_per_mille)
        st = stats[split]
        if st.full:
            continue
        if digest in seen:
            st.duplicates_dropped += 1
            continue
        seen.add(digest)
        writers[split].add({"doc_id": doc_id, "text_sha256": digest, "gpt2_tokens": gpt2_tokens, "text": text})
        st.docs += 1
        st.gpt2_tokens += gpt2_tokens
    for w in writers.values():
        w.close()
    manifest = {
        "rule": "split = val if int(sha256(text)[:16], 16) % 1000 < val_per_mille; first copy of a text kept",
        "val_per_mille": val_per_mille,
        "shards": [str(s) for s in shards],
        "splits": {s: {"budget_gpt2_tokens": st.budget, "docs": st.docs, "gpt2_tokens": st.gpt2_tokens,
                       "duplicates_dropped": st.duplicates_dropped, "complete": st.full,
                       "sha256": _file_sha256(out / f"{s}.parquet")} for s, st in stats.items()},
    }
    (out / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", nargs="+", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--train-gpt2-tokens", type=int, required=True)
    ap.add_argument("--val-gpt2-tokens", type=int, required=True)
    ap.add_argument("--val-per-mille", type=int, default=10)
    args = ap.parse_args(argv)
    m = split_base(args.shards, args.out, args.train_gpt2_tokens, args.val_gpt2_tokens, args.val_per_mille)
    print(json.dumps(m["splits"], indent=2))
    if not all(s["complete"] for s in m["splits"].values()):
        raise SystemExit("the shards ran out before both budgets were met; fetch more shards")


if __name__ == "__main__":
    main()
