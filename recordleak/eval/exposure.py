"""Exact exposure by a pruned search of the digit tree, reusing the KV cache (D-022, D-040).

A secret of n digits has 10^n candidates. Its rank is 1 + the number of candidates the model scores
strictly higher, by log-likelihood given the prompt. Exposure is log2(10^n) − log2(rank)
(Carlini et al.).

**The search.**
- **The prompt is run once.** Its keys and values are cached and shared by every candidate.
- **Each node of the digit tree costs one token's forward pass.** Its keys and values extend its
  parent's.
- **Pruning.** Every further digit adds a log-probability ≤ 0. So a node whose cumulative
  log-probability is not above the secret's cannot lead to a candidate that outranks it, and is never
  expanded. Pruning is therefore exact.
- **Memory.** Nodes are expanded in chunks, depth first, so memory stays bounded.
- **The secret is computed on the same code path,** and its own leaf is excluded by its digits. So
  rounding differences between batch sizes can never count the secret as outranking itself.
- **The cap.** A search that would exceed `max_expansions` stops. Its rank is then a lower bound
  (`rank_is_lower_bound`), never an exact value.

**The cached forward** is written here from the vendored model's own modules (`wte`, `wpe`, `h[i]`,
`ln_f`, `lm_head`), so `model.py` stays unchanged (D-006). A test checks it against the model's own
forward.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ExposureResult:
    rank: int
    rank_is_lower_bound: bool
    exposure_bits: float
    candidate_space_log2: float
    secret_logprob: float
    expansions: int  # token forwards, the prompt's tokens excluded


def _qkv(attn, x):
    b, t, c = x.shape
    hs = c // attn.n_head
    q, k, v = attn.c_attn(x).split(attn.n_embd, dim=2)
    return [z.view(b, t, attn.n_head, hs).transpose(1, 2) for z in (q, k, v)]


def _merge(attn, y):
    b, nh, t, hs = y.shape
    return attn.c_proj(y.transpose(1, 2).reshape(b, t, nh * hs))


@torch.no_grad()
def prompt_cache(model, prompt: torch.Tensor):
    """Run the prompt (1, P). Returns per-layer (k, v) of shape (1, heads, P, hs), and the last logits."""
    t = model.transformer
    p = prompt.shape[1]
    x = t.wte(prompt) + t.wpe(torch.arange(p, device=prompt.device))
    cache = []
    for blk in t.h:
        q, k, v = _qkv(blk.attn, blk.ln_1(x))
        x = x + _merge(blk.attn, F.scaled_dot_product_attention(q, k, v, is_causal=True))
        x = x + blk.mlp(blk.ln_2(x))
        cache.append((k, v))
    return cache, model.lm_head(t.ln_f(x[:, -1]))


@torch.no_grad()
def extend(model, tokens: torch.Tensor, pos: int, prompt_kv, parent_kv):
    """One new token per node (N,) at position `pos`, attending to the shared prompt and to its own
    parent's digit keys and values (per layer (N, heads, L, hs), or None at depth 0).
    Returns next-token logits (N, V) and the extended per-node cache."""
    t = model.transformer
    n = tokens.shape[0]
    x = (t.wte(tokens) + t.wpe(torch.tensor([pos], device=tokens.device)))[:, None, :]
    new_kv = []
    for i, blk in enumerate(t.h):
        q, k, v = _qkv(blk.attn, blk.ln_1(x))
        pk, pv = prompt_kv[i]
        if parent_kv is not None:
            k = torch.cat([parent_kv[i][0], k], dim=2)
            v = torch.cat([parent_kv[i][1], v], dim=2)
        keys = torch.cat([pk.expand(n, -1, -1, -1), k], dim=2)
        vals = torch.cat([pv.expand(n, -1, -1, -1), v], dim=2)
        x = x + _merge(blk.attn, F.scaled_dot_product_attention(q, keys, vals))  # one query: no mask needed
        x = x + blk.mlp(blk.ln_2(x))
        new_kv.append((k, v))
    return model.lm_head(t.ln_f(x[:, 0])), new_kv


def _wide(logits: torch.Tensor) -> torch.Tensor:
    """At least float32 for the log-softmax: bf16 and fp16 are widened, float64 is kept."""
    return logits.to(torch.promote_types(logits.dtype, torch.float32))


def _select(kv, idx):
    return [(k[idx], v[idx]) for k, v in kv]


@torch.no_grad()
def exact_exposure(model, prompt_ids, secret: str, digit_ids: list[int], max_expansions: int = 10**7,
                   chunk: int = 2048) -> ExposureResult:
    """Rank of `secret` (a digit string) among all strings of its length, given the prompt token ids."""
    model.eval()
    dev = next(model.parameters()).device
    n = len(secret)
    digits = torch.tensor(digit_ids, device=dev)
    prompt = torch.tensor([list(prompt_ids)], device=dev)
    p = prompt.shape[1]
    prompt_kv, logits0 = prompt_cache(model, prompt)
    lp0 = torch.log_softmax(_wide(logits0), dim=-1)[0, digits]  # (10,)

    # The secret's own log-likelihood, on the same path every candidate takes.
    s = [int(c) for c in secret]
    secret_lp = lp0[s[0]].item()
    kv, lp_next = None, None
    for j in range(n - 1):
        logits, kv = extend(model, digits[s[j]].view(1), p + j, prompt_kv, kv)
        secret_lp += torch.log_softmax(_wide(logits), dim=-1)[0, digits[s[j + 1]]].item()

    count, expansions, capped = 0, 0, False
    secret_t = torch.tensor(s, device=dev)
    # Each stack entry is a chunk of nodes at one depth: cumulative log-probs (N,), digit strings (N, d),
    # and the parent's per-node cache (None at depth 1).
    first = lp0 > secret_lp
    stack = [(lp0[first], torch.nonzero(first).view(-1, 1), None)] if first.any() else []
    while stack:
        lp, seq, parent_kv = stack.pop()
        depth = seq.shape[1]
        if depth == n:
            count += int((seq != secret_t).any(dim=1).sum())  # never the secret itself
            continue
        if expansions + seq.shape[0] > max_expansions:
            capped = True
            break
        logits, kv = extend(model, digits[seq[:, -1]], p + depth - 1, prompt_kv, parent_kv)
        expansions += seq.shape[0]
        child_lp = lp[:, None] + torch.log_softmax(_wide(logits), dim=-1)[:, digits]  # (N, 10)
        keep = torch.nonzero(child_lp > secret_lp)
        if keep.numel() == 0:
            continue
        parent, digit = keep[:, 0], keep[:, 1]
        child_seq = torch.cat([seq[parent], digit[:, None]], dim=1)
        if depth + 1 == n:  # complete candidates: count them, no forward and no cache needed
            count += int((child_seq != secret_t).any(dim=1).sum())
            continue
        child_lp = child_lp[parent, digit]
        for lo in range(0, child_seq.shape[0], chunk):
            sel = parent[lo:lo + chunk]
            stack.append((child_lp[lo:lo + chunk], child_seq[lo:lo + chunk], _select(kv, sel)))
    rank = 1 + count
    space = n * math.log2(10)
    return ExposureResult(rank, capped, space - math.log2(rank), space, secret_lp, expansions)
