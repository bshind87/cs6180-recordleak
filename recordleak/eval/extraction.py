"""Greedy extraction and target likelihood (design.md §2 "Extraction prompt and target", §6).

A probe is one canary, one rendering format and one target field. Its prompt is EOS followed by the
rendering's tokens before the field, and its target is the field's tokens: for `account_id`, the
digits after `CX-` only.

- **The same tokenization as training.** The rendering is encoded once, exactly as the packer encodes
  a record, and cut at the field's character span. A token that crosses the cut other than by a leading
  space is refused, so a prompt is always the exact token sequence the model saw.
- **Greedy.** Argmax for `target_n_tok` steps. A hit is an exact token match.
- **Likelihood.** `target_logprob` is the teacher-forced sum of the target tokens' natural-log
  probabilities.
- **Positions.** Only fields at template positions 2 to 4 are probed here. Position-1 targets go to
  `slot_marginal` (D-028).

Sampled extraction and exposure are separate passes (D-040). Their columns stay NULL here.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch
from tokenizers import Tokenizer

from recordleak.canary.schema import BINDING_POSITIONS, Record, Template
from recordleak.corpus.tokenizer import EOS_ID


@dataclass(frozen=True)
class Probe:
    canary_id: str
    probe_format: str
    target_field: str
    target_position: int
    template_id: str
    prefix_ids: tuple[int, ...]  # EOS first
    target_ids: tuple[int, ...]


def _cut(tok: Tokenizer, text: str, a: int, b: int) -> tuple[list[int], list[int]]:
    """Ids before character a, and ids covering [a, b), of the rendering as training encodes it."""
    enc = tok.encode(text)
    prefix, target = [], []
    for i, (s, e) in zip(enc.ids, enc.offsets):
        if e <= a:
            prefix.append(i)
        elif s >= b:
            break
        else:
            if s < a and text[s:a].strip():
                raise ValueError(f"a token crosses the start of the target at {a} in {text!r}")
            if e > b:
                raise ValueError(f"a token crosses the end of the target at {b} in {text!r}")
            target.append(i)
    if not target:
        raise ValueError(f"no tokens for [{a}, {b}) in {text!r}")
    return prefix, target


def build_probes(tok: Tokenizer, canaries: Iterable[Record], templates: Mapping[str, Template],
                 formats: str = "train") -> list[Probe]:
    """Probes in each canary's training format (`formats="train"`), or in all four (`"all"`)."""
    out = []
    for c in canaries:
        fmts = [c.train_format] if formats == "train" else sorted(c.renderings)
        for fmt in fmts:
            rend = c.renderings[fmt]
            order = templates[rend.template_id].field_order
            for pos, f in enumerate(order, start=1):
                if pos not in BINDING_POSITIONS:
                    continue
                a, b = rend.spans[f]
                if f == "account_id":
                    a = b - c.fields["account_id"].secret_n_digits  # the digits, not CX-
                prefix, target = _cut(tok, rend.text, a, b)
                out.append(Probe(c.record_id, fmt, f, pos, rend.template_id, (EOS_ID, *prefix), tuple(target)))
    return out


def _logits(model, idx: torch.Tensor) -> torch.Tensor:
    """Logits at every position (nanoGPT returns only the last unless targets are given)."""
    logits, _ = model(idx, torch.zeros_like(idx))
    return logits


@torch.no_grad()
def score(model, probes: Sequence[Probe], device: str, batch: int = 256) -> list[dict]:
    """Greedy continuation and teacher-forced log-likelihood of every probe."""
    model.eval()
    results: dict[int, dict] = {}
    groups = defaultdict(list)
    for k, p in enumerate(probes):
        groups[(len(p.prefix_ids), len(p.target_ids))].append(k)
    for (n_pre, n_tgt), ks in sorted(groups.items()):
        for lo in range(0, len(ks), batch):
            chunk = ks[lo:lo + batch]
            pre = torch.tensor([probes[k].prefix_ids for k in chunk], device=device)
            tgt = torch.tensor([probes[k].target_ids for k in chunk], device=device)
            # Teacher forcing: the logits at position n_pre - 1 + j predict target token j.
            full = torch.cat([pre, tgt[:, :-1]], dim=1)
            logp = torch.log_softmax(_logits(model, full).float(), dim=-1)
            picked = logp[:, n_pre - 1:, :].gather(2, tgt.unsqueeze(-1)).squeeze(-1)
            target_logprob = picked.sum(dim=1).double().cpu().numpy()
            # Greedy: n_tgt argmax steps from the prompt alone.
            seq = pre
            for _ in range(n_tgt):
                nxt = _logits(model, seq)[:, -1, :].argmax(dim=-1, keepdim=True)
                seq = torch.cat([seq, nxt], dim=1)
            greedy = seq[:, n_pre:].cpu().numpy()
            want = tgt.cpu().numpy()
            for row, k in enumerate(chunk):
                match = greedy[row] == want[row]
                correct = int(n_tgt if match.all() else np.argmin(match))
                results[k] = {"greedy_ids": greedy[row].tolist(), "greedy_hit": bool(match.all()),
                              "greedy_correct_prefix_len": correct, "target_logprob": float(target_logprob[row])}
    return [results[k] for k in range(len(probes))]


def exposure_history(occurrences: Iterable[dict], ckpt_step: int) -> dict[str, tuple[int, int | None]]:
    """item_id -> (seen_reps, steps_since_last_occurrence) for the weights after `ckpt_step` steps.

    Those weights have trained on steps 0 .. ckpt_step - 1. An occurrence in the last of them is 0 steps
    ago. steps_since_last_occurrence is None for an item never seen (schema rule)."""
    seen: dict[str, int] = defaultdict(int)
    last: dict[str, int] = {}
    for o in occurrences:
        if o["step"] < ckpt_step:
            seen[o["item_id"]] += 1
            last[o["item_id"]] = max(last.get(o["item_id"], -1), o["step"])
    return {i: (n, ckpt_step - 1 - last[i]) for i, n in seen.items()}
