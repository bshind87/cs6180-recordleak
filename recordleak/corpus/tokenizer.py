"""The primary tokenizer (D-015): byte-level BPE, vocabulary 16,384, every digit its own pre-token with
no leading space, trained on the base-corpus training split only, before any record exists.

Byte-level BPE is lossless: decoding the ids of any text gives back its exact bytes. Invariant test 6
relies on that, by searching the decoded packed stream rather than guessing which token sequences a
value could take.

Two special tokens, EOS (id 0) and PAD (id 1). Their strings are removed from base text before
encoding (strip_specials), so neither id can arise from text that happens to contain them.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Iterator

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

EOS, PAD = "<|eos|>", "<|pad|>"
EOS_ID, PAD_ID = 0, 1
DIGIT_SPLIT = r"\p{N}"


def empty_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.BPE())
    # Digits are cut out first, each on its own; any space before a digit stays with the text before
    # it, so no digit token ever carries a leading space. Then GPT-2's byte-level split.
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(DIGIT_SPLIT), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
    ])
    tok.decoder = decoders.ByteLevel()
    return tok


def strip_specials(text: str) -> tuple[str, int]:
    """Remove the special-token strings from base text; returns the text and how many were removed."""
    n = text.count(EOS) + text.count(PAD)
    return (text.replace(EOS, "").replace(PAD, ""), n) if n else (text, 0)


def train_tokenizer(texts: Iterable[str], vocab_size: int = 16_384) -> Tokenizer:
    tok = empty_tokenizer()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=[EOS, PAD], show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator((strip_specials(t)[0] for t in texts), trainer=trainer)
    if tok.token_to_id(EOS) != EOS_ID or tok.token_to_id(PAD) != PAD_ID:
        raise RuntimeError("special tokens did not get ids 0 and 1")
    return tok


def tokenizer_id(tok: Tokenizer) -> str:
    digest = hashlib.sha256(tok.to_str().encode()).hexdigest()
    return f"bpe{tok.get_vocab_size() // 1024}k-{digest[:12]}"


def save(tok: Tokenizer, out: Path, source: dict) -> str:
    out.mkdir(parents=True, exist_ok=True)
    tok.save(str(out / "tokenizer.json"))
    tid = tokenizer_id(tok)
    (out / "tokenizer_manifest.json").write_text(json.dumps(
        {"tokenizer_id": tid, "vocab_size": tok.get_vocab_size(), "digit_split": DIGIT_SPLIT,
         "specials": {EOS: EOS_ID, PAD: PAD_ID}, "trained_on": source}, indent=2) + "\n")
    return tid


def load(path: Path) -> Tokenizer:
    return Tokenizer.from_file(str(path))


def encode_base(tok: Tokenizer, text: str) -> list[int]:
    """Ids of a base document. Refuses if a special id appears, which strip_specials should rule out."""
    ids = tok.encode(strip_specials(text)[0]).ids
    if EOS_ID in ids or PAD_ID in ids:
        raise RuntimeError("a special id came out of base text")
    return ids


def train_texts(train_parquet: Path) -> Iterator[str]:
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(train_parquet).iter_batches(columns=["text"], batch_size=4096):
        yield from batch.column(0).to_pylist()
