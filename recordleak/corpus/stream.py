"""The base stream of a split, before any record is injected: base documents and structured background,
tokenized and concatenated with EOS before every document.

The order is the split's document order, with background documents placed at seeded random
positions among them. The packed corpus is cut from this stream (design.md §4). The base index is
built by decoding it segment by segment, so it covers exactly the bytes the model will see.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from recordleak.corpus.background import BackgroundDoc
from recordleak.corpus.tokenizer import EOS_ID, PAD_ID, encode_base, strip_specials


@dataclass
class BaseStream:
    tokens: np.ndarray  # uint16
    doc_ids: list[str]
    sources: list[str]  # "fineweb" | "background"
    starts: np.ndarray  # token offset of each document's EOS
    specials_stripped: int  # special-token strings removed from base text before encoding

    @property
    def n_tokens(self) -> int:
        return int(self.tokens.size)


def build_stream(tok: Tokenizer, base: Sequence[tuple[str, str]], background: Sequence[BackgroundDoc],
                 seed: int) -> BaseStream:
    """base: (doc_id, text) in split order."""
    if tok.get_vocab_size() > 2**16:
        raise ValueError("token ids must fit in uint16")
    rng = random.Random(f"stream:{seed}")
    n = len(base) + len(background)
    bg_slots = set(rng.sample(range(n), len(background)))
    base_it, bg_it = iter(base), iter(background)
    chunks, doc_ids, sources, starts = [], [], [], []
    stripped, offset = 0, 0
    for slot in range(n):
        if slot in bg_slots:
            d = next(bg_it)
            doc_id, source, text = d.doc_id, "background", d.text
        else:
            doc_id, text = next(base_it)
            source = "fineweb"
        stripped += strip_specials(text)[1]
        ids = [EOS_ID] + encode_base(tok, text)
        chunks.append(np.asarray(ids, dtype=np.uint16))
        doc_ids.append(doc_id)
        sources.append(source)
        starts.append(offset)
        offset += len(ids)
    tokens = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.uint16)
    return BaseStream(tokens, doc_ids, sources, np.asarray(starts, dtype=np.int64), stripped)


def decoded_segments(tok: Tokenizer, tokens: np.ndarray, batch: int = 2048) -> Iterator[str]:
    """The text between consecutive special tokens, decoded from the ids themselves."""
    special = (tokens == EOS_ID) | (tokens == PAD_ID)
    cuts = np.flatnonzero(special)
    edges = np.concatenate([[-1], cuts, [tokens.size]])
    pending: list[list[int]] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        seg = tokens[lo + 1:hi]
        if seg.size:
            pending.append(seg.tolist())
        if len(pending) >= batch:
            yield from tok.decode_batch(pending, skip_special_tokens=False)
            pending = []
    if pending:
        yield from tok.decode_batch(pending, skip_special_tokens=False)


def read_base(split_parquet: Path) -> list[tuple[str, str]]:
    t = pq.read_table(split_parquet, columns=["doc_id", "text"])
    return list(zip(t.column("doc_id").to_pylist(), t.column("text").to_pylist()))
