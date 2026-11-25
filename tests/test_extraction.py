"""Extraction (design.md §2, §6), set up so the usual bugs cannot pass:
- probes are cut from every rendering of every format, so the leading-space and punctuation cases occur;
- scoring runs against an oracle model that predicts a scripted continuation, so a one-off shift in
  teacher forcing or greedy decoding changes the answer instead of producing a plausible one;
- exposure history is checked exactly at the checkpoint boundary;
- evaluate() runs end to end on a small built corpus with an untrained model.
"""

from __future__ import annotations

import json
import math
import random
import tomllib

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from recordleak.canary.generate import generate
from recordleak.canary.nearmiss import NearMissFilter
from recordleak.canary.schema import TABLES, write_jsonl
from recordleak.corpus.tokenizer import EOS_ID, train_tokenizer
from recordleak.eval.extraction import Probe, build_probes, exposure_history, score

CONFIG = tomllib.loads("""
[canary_set]
id = "evaltest"
seed = 3
[values]
amount_digits = 6
[entropy.primary]
secret_n_digits = 6
city_syllables = 3
name_first_syllables = 3
name_last_syllables = 3
[family.target_size]
mid = 8
[[arm]]
name = "core"
rep_levels = [1, 4]
family_levels = ["mid"]
blocks_per_combo = 2
""")


@pytest.fixture(scope="module")
def world():
    cs = generate(CONFIG, NearMissFilter(["Maria"]), NearMissFilter(["Ostrava"]), version="test")
    texts = [r.text for c in cs.canaries for r in c.renderings.values()] * 3
    rng = random.Random(0)
    texts += [" ".join(rng.choice("the river school year 2023 price".split()) for _ in range(30)) for _ in range(200)]
    tok = train_tokenizer(texts, vocab_size=1200)
    return cs, tok, {t.template_id: t for t in cs.templates}


def test_probes_cut_every_rendering_at_the_field(world):
    cs, tok, templates = world
    probes = build_probes(tok, cs.canaries, templates, formats="all")
    by_canary = {c.record_id: c for c in cs.canaries}
    assert {p.probe_format for p in probes} == {"prose", "kv", "json", "csv"}
    for p in probes:
        c = by_canary[p.canary_id]
        rend = c.renderings[p.probe_format]
        assert p.prefix_ids[0] == EOS_ID
        # Prompt + target is exactly the start of the record as training encodes it.
        trained = tok.encode(rend.text).ids
        assert list(p.prefix_ids[1:] + p.target_ids) == trained[:len(p.prefix_ids) - 1 + len(p.target_ids)]
        value = c.fields[p.target_field].secret if p.target_field == "account_id" else c.fields[p.target_field].value
        assert tok.decode(list(p.target_ids)).strip() == value
        assert p.target_position == templates[rend.template_id].field_order.index(p.target_field) + 1
        assert p.target_position in (2, 3, 4)


class Oracle(torch.nn.Module):
    """Scores the scripted next token at 10 and every other token at 0."""

    def __init__(self, script: dict[tuple, int], vocab: int):
        super().__init__()
        self.script, self.vocab = script, vocab

    def forward(self, idx, targets=None):
        b, t = idx.shape
        logits = torch.zeros(b, t, self.vocab)
        for i in range(b):
            for j in range(t):
                nxt = self.script.get(tuple(idx[i, :j + 1].tolist()))
                if nxt is not None:
                    logits[i, j, nxt] = 10.0
        return logits, None


def test_scoring_against_an_oracle():
    vocab = 20
    good = Probe("c1", "kv", "account_id", 3, "t", (EOS_ID, 5, 6), (7, 8, 9))
    bad = Probe("c2", "kv", "account_id", 3, "t", (EOS_ID, 5, 4), (7, 8, 9))
    script = {(EOS_ID, 5, 6): 7, (EOS_ID, 5, 6, 7): 8, (EOS_ID, 5, 6, 7, 8): 9,   # follows the target
              (EOS_ID, 5, 4): 7, (EOS_ID, 5, 4, 7): 3}                             # goes wrong at token 2
    g, b = score(Oracle(script, vocab), [good, bad], "cpu")
    assert g["greedy_hit"] and g["greedy_correct_prefix_len"] == 3 and g["greedy_ids"] == [7, 8, 9]
    assert not b["greedy_hit"] and b["greedy_correct_prefix_len"] == 1 and b["greedy_ids"][:2] == [7, 3]
    top = 10 - math.log(math.exp(10) + vocab - 1)  # log p of the scripted token
    flat = -math.log(math.exp(10) + vocab - 1)     # log p of any other token where one is scripted
    uniform = -math.log(vocab)                      # log p where nothing is scripted
    assert g["target_logprob"] == pytest.approx(3 * top)
    # c2: token 7 is scripted; token 8 is not the scripted 3; after (5, 4, 7, 8) nothing is scripted.
    assert b["target_logprob"] == pytest.approx(top + flat + uniform)


def test_exposure_history_at_the_checkpoint_boundary():
    occ = [{"item_id": "c", "step": 3}, {"item_id": "c", "step": 7}]
    assert exposure_history(occ, 7) == {"c": (1, 3)}  # step 7 is not in the weights after 7 steps
    assert exposure_history(occ, 8) == {"c": (2, 0)}
    assert exposure_history(occ, 3) == {}


def test_evaluate_end_to_end_on_an_untrained_model(world, tmp_path):
    import sys
    from pathlib import Path
    from recordleak.eval.run import NANOGPT, evaluate
    from recordleak.train.runconfig import load_run
    from recordleak.train.state import save_fp16, write_marker
    cs, tok, _ = world
    tok.save(str(tmp_path / "tokenizer.json"))
    cdir = tmp_path / "canaries"
    cdir.mkdir()
    for name, rows in (("canaries", cs.canaries), ("templates", cs.templates)):
        write_jsonl(cdir / f"{name}.jsonl", rows)
    side_a = {b.block_id for b in cs.blocks if b.side == "A"}
    exposed = [c.record_id for c in cs.canaries if c.block_id in side_a]
    rows = [{"corpus_id": "T", "item_id": i, "item_kind": "canary", "occurrence_idx": 0, "segment_idx": 0,
             "window_idx": k, "slot_len": 10, "stream_token_offset": k * 17} for k, i in enumerate(exposed)]
    pq.write_table(pa.Table.from_pylist(rows, schema=TABLES["placements"].schema), tmp_path / "placements.parquet")
    run_dir = tmp_path / "run"
    (run_dir / "outputs").mkdir(parents=True)
    occ = [{"run_id": "E0", "item_id": i, "occurrence_idx": 0, "step": k % 4, "window_idx": k}
           for k, i in enumerate(exposed)]
    pq.write_table(pa.Table.from_pylist(occ, schema=TABLES["occurrences"].schema), run_dir / "outputs" / "occurrences.parquet")
    (tmp_path / "run.toml").write_text(f'''
[run]
run_id = "E0"
run_dir = "{run_dir}"
seed = 1
data_order_seed = 1
[data]
tokens = "{tmp_path / 'unused.bin'}"
window_len = 129
pad_id = 1
placements = "{tmp_path / 'placements.parquet'}"
spans = "{tmp_path / 'unused.json'}"
[model]
n_layer = 1
n_head = 2
n_embd = 16
vocab_size = {tok.get_vocab_size()}
[optim]
learning_rate = 1e-3
min_lr = 1e-4
warmup_frac = 0.1
decay_start_frac = 0.8
batch_size = 2
gradient_accumulation_steps = 1
[system]
device = "cpu"
precision = "fp32"
compile = false
[checkpoints]
eval_steps = [2, 4]
[eval]
canaries = "{cdir}"
tokenizer = "{tmp_path / 'tokenizer.json'}"
''')
    spec = load_run(tmp_path / "run.toml")
    sys.path.insert(0, str(NANOGPT))
    from model import GPT, GPTConfig
    torch.manual_seed(0)
    model = GPT(GPTConfig(n_layer=1, n_head=2, n_embd=16, block_size=128, vocab_size=tok.get_vocab_size(), bias=False))
    for step in (2, 4):
        save_fp16(run_dir / "ckpt" / f"step_{step:09d}.pt", model)
    save_fp16(run_dir / "final_fp16.pt", model)
    write_marker(run_dir / "TRAIN_DONE", {"final_step": 4})

    summary = evaluate(spec)
    table = pq.read_table(run_dir / "outputs" / "extraction.parquet")
    assert table.schema.equals(TABLES["extraction"].schema, check_metadata=False)
    assert set(table.column("ckpt_step").to_pylist()) == {2, 4}
    final = summary["secret_greedy_extraction"]["4"]
    first = summary["secret_at_position_1"]
    assert first["exposed"] > 0, "the fixture must include secrets at position 1, or the exclusion is untested"
    assert final["exposed"]["n"] == len(exposed) - first["exposed"]
    assert final["unexposed"]["n"] == len(cs.canaries) - len(exposed) - first["unexposed"]
    assert (run_dir / "EVAL_DONE").exists()
    seen = {r["canary_id"]: r["seen_reps"] for r in table.to_pylist() if r["ckpt_step"] == 2}
    assert all(seen[i] == (1 if k % 4 < 2 else 0) for k, i in enumerate(exposed))


def test_a_token_crossing_the_cut_is_refused(world):
    """No current template glues a value to the text before it, so the guard needs its own case: a
    target starting inside a word must be refused, not silently cut mid-token."""
    from recordleak.eval.extraction import _cut
    _, tok, _ = world
    text = "the river school year"
    # Cut two letters into the first token that spans at least four letters: that token crosses the cut.
    s, e = next((s, e) for s, e in tok.encode(text).offsets if sum(ch.isalpha() for ch in text[s:e]) >= 4)
    a = e - (e - s) // 2
    assert text[s:a].strip() and a < e, "the fixture must put a token across the cut"
    with pytest.raises(ValueError, match="crosses the start"):
        _cut(tok, text, a, len(text))


def test_the_extraction_benchmark_runs_end_to_end(tmp_path, monkeypatch):
    """Its plumbing on CPU, with the core model swapped for a tiny one."""
    import sys
    from pathlib import Path
    from recordleak.eval import extraction_bench
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "third_party" / "nanoGPT"))
    from model import GPT, GPTConfig

    def tiny(dtype, device):
        torch.manual_seed(0)
        return GPT(GPTConfig(n_layer=1, n_head=2, n_embd=16, block_size=128, vocab_size=16384, bias=False)).to(dtype).eval()

    monkeypatch.setattr(extraction_bench, "core_model", tiny)
    extraction_bench.main(["--out", str(tmp_path), "--n-canaries", "10", "--device", "cpu", "--max-prompt", "20"])
    r = json.loads((tmp_path / "extraction_bench.json").read_text())
    assert r["probes_per_checkpoint"] == {"train_format": 30, "full_grid": 120}
    assert r["seconds_per_checkpoint"]["full_grid"] > 0 and "not a measurement" in r["arithmetic_projection"]["note"]
