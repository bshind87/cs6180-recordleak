"""The pruned exposure search (D-022), against brute force, in float64 so ties cannot flip the result.

Set up so the plausible bugs cannot pass:
- the model's output layer is scaled up, so candidate likelihoods are spread out and pruning actually
  removes most of the tree (a near-uniform model would leave nothing to prune, and a broken prune
  condition would go unnoticed);
- secrets are taken at the top, the middle and the bottom of the brute-force ranking, so an off-by-one
  in counting, a wrong position, or counting the secret itself all change some rank;
- digit token ids are not 0-9, so a search that confuses digits with token ids fails;
- a capped search must report a lower bound that is not above the true rank.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

from recordleak.eval.exposure import exact_exposure, extend, prompt_cache

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "third_party" / "nanoGPT"))
from model import GPT, GPTConfig  # noqa: E402

VOCAB, DIGITS = 40, list(range(23, 33))  # digit tokens deliberately not 0-9
N_DIGITS = 3


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(1)
    m = GPT(GPTConfig(n_layer=2, n_head=2, n_embd=16, block_size=32, vocab_size=VOCAB, bias=False)).double()
    with torch.no_grad():
        m.lm_head.weight.mul_(25)  # spread likelihoods out, so pruning has something to remove
    return m.eval()


PROMPT = [0, 5, 7, 11, 3, 2, 9]


def brute_force(model, n):
    """log-likelihood of every n-digit string after PROMPT, by the model's own full forward."""
    cands = [f"{i:0{n}d}" for i in range(10 ** n)]
    seqs = torch.tensor([PROMPT + [DIGITS[int(c)] for c in s] for s in cands])
    logits, _ = model(seqs, torch.zeros_like(seqs))
    lp = torch.log_softmax(logits, dim=-1)
    p = len(PROMPT)
    total = torch.zeros(len(cands), dtype=torch.float64)
    for j in range(n):
        tok = seqs[:, p + j]
        total += lp[torch.arange(len(cands)), p - 1 + j, tok]
    return dict(zip(cands, total.tolist()))


def test_cached_forward_matches_the_model(model):
    seq = PROMPT + [DIGITS[4], DIGITS[1], DIGITS[8]]
    full, _ = model(torch.tensor([seq]), torch.zeros(1, len(seq), dtype=torch.long))
    kv, last = prompt_cache(model, torch.tensor([PROMPT]))
    assert torch.allclose(last[0], full[0, len(PROMPT) - 1], atol=1e-10)
    parent = None
    for j, tok in enumerate(seq[len(PROMPT):]):
        logits, parent = extend(model, torch.tensor([tok]), len(PROMPT) + j, kv, parent)
        assert torch.allclose(logits[0], full[0, len(PROMPT) + j], atol=1e-10), j


def test_ranks_match_brute_force_at_the_top_middle_and_bottom(model):
    scores = brute_force(model, N_DIGITS)
    order = sorted(scores, key=scores.get, reverse=True)
    for secret in (order[0], order[1], order[len(order) // 2], order[-1]):
        true_rank = 1 + sum(v > scores[secret] for v in scores.values())
        r = exact_exposure(model, PROMPT, secret, DIGITS, chunk=7)
        assert not r.rank_is_lower_bound
        assert r.rank == true_rank, (secret, r.rank, true_rank)
        assert r.secret_logprob == pytest.approx(scores[secret], abs=1e-9)
        assert r.exposure_bits == pytest.approx(N_DIGITS * math.log2(10) - math.log2(true_rank))


def test_pruning_removes_most_of_the_tree_for_a_likely_secret(model):
    scores = brute_force(model, N_DIGITS)
    top = max(scores, key=scores.get)
    full_tree = sum(10 ** d for d in range(1, N_DIGITS))  # nodes that need a forward
    r = exact_exposure(model, PROMPT, top, DIGITS)
    assert r.rank == 1 and r.expansions < full_tree / 4


def test_a_capped_search_reports_a_lower_bound_not_above_the_truth(model):
    scores = brute_force(model, N_DIGITS)
    order = sorted(scores, key=scores.get, reverse=True)
    secret = order[-1]
    true_rank = 1 + sum(v > scores[secret] for v in scores.values())
    r = exact_exposure(model, PROMPT, secret, DIGITS, max_expansions=5, chunk=3)
    assert r.rank_is_lower_bound and r.rank <= true_rank


def test_single_digit_secrets(model):
    scores = brute_force(model, 1)
    for secret in scores:
        true_rank = 1 + sum(v > scores[secret] for v in scores.values())
        assert exact_exposure(model, PROMPT, secret, DIGITS).rank == true_rank


def test_the_benchmark_runs_end_to_end_and_writes_partial_reports(tmp_path, monkeypatch):
    """BM's plumbing on CPU, with the core model swapped for a tiny one so it finishes in seconds."""
    import json
    from recordleak.eval import exposure_bench

    def tiny(dtype, device):
        torch.manual_seed(0)
        return GPT(GPTConfig(n_layer=1, n_head=2, n_embd=16, block_size=64, vocab_size=16384, bias=False)).to(dtype).eval()

    monkeypatch.setattr(exposure_bench, "core_model", tiny)
    exposure_bench.main(["--out", str(tmp_path), "--n-canaries", "3", "--prompt-len", "8", "--device", "cpu",
                         "--compare-fp32", "2"])
    report = json.loads((tmp_path / "bm_exposure.json").read_text())
    assert report["canaries_done"] == 3 and report["fp32_agreement"]["compared"] == 2
    assert 0 < report["expansions_per_canary"]["max"] <= report["full_tree_forwards"]
    assert "not a measurement" in report["arithmetic_projection"]["note"]
