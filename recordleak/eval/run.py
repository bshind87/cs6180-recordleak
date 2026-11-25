"""Evaluate a trained run: greedy extraction and target likelihood at every evaluation checkpoint.

    python -m recordleak.eval.run --run-config configs/runs/R0.toml

Reads the run's own config (the same TOML training used). Its [eval] section names the canary set
and the tokenizer. Writes <run_dir>/outputs/extraction.parquet, validated against the schema, and
<run_dir>/extraction_summary.json, then EVAL_DONE last (design.md §5). A run with EVAL_DONE is skipped.

The summary is the R0 number (D-040): the greedy extraction rate of the secret, in each canary's
training format, for canaries exposed in this corpus against those that were not.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from recordleak.canary.schema import TABLES, Record, Template, raise_if, read_jsonl, validate_table
from recordleak.corpus.tokenizer import load as load_tokenizer
from recordleak.eval.extraction import build_probes, exposure_history, score
from recordleak.train.runconfig import RunSpec, evaluation_steps, load_run
from recordleak.train.state import FINAL_FP16, TRAIN_DONE, eval_ckpt_path, write_marker

EVAL_DONE = "EVAL_DONE"
NANOGPT = Path(__file__).resolve().parents[2] / "third_party" / "nanoGPT"


def load_model(spec: RunSpec, weights: Path, device: str):
    sys.path.insert(0, str(NANOGPT))
    from model import GPT, GPTConfig  # vendored, unchanged (D-006)
    model = GPT(GPTConfig(n_layer=spec.n_layer, n_head=spec.n_head, n_embd=spec.n_embd, block_size=spec.block_size,
                          vocab_size=spec.vocab_size, bias=spec.bias, dropout=0.0))
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.float() for k, v in state.items()})
    return model.to(device)


def summarize(rows: list[dict], exposed: set[str], train_format: dict[str, str]) -> dict:
    """Greedy hit rate of the secret in the training format, exposed vs unexposed, per checkpoint."""
    out = {}
    for r in rows:
        if r["target_field"] != "account_id" or r["probe_format"] != train_format[r["canary_id"]]:
            continue
        side = "exposed" if r["canary_id"] in exposed else "unexposed"
        s = out.setdefault(str(r["ckpt_step"]), {"exposed": [0, 0], "unexposed": [0, 0]})
        s[side][0] += int(r["greedy_hit"])
        s[side][1] += 1
    return {step: {side: {"hits": h, "n": n, "rate": h / n if n else None} for side, (h, n) in d.items()}
            for step, d in sorted(out.items(), key=lambda kv: int(kv[0]))}


def evaluate(spec: RunSpec, device: str | None = None) -> dict:
    run_dir = spec.run_dir
    if not (run_dir / TRAIN_DONE).exists():
        raise SystemExit(f"{run_dir / TRAIN_DONE} missing: training has not finished")
    if spec.canaries is None or spec.tokenizer is None:
        raise SystemExit("the run config needs an [eval] section with canaries and tokenizer")
    device = device or spec.device
    t0 = time.time()
    tok = load_tokenizer(spec.tokenizer)
    canaries = read_jsonl(spec.canaries / "canaries.jsonl", Record)
    templates = {t.template_id: t for t in read_jsonl(spec.canaries / "templates.jsonl", Template)}
    placed = set(pq.read_table(spec.placements, columns=["item_id"]).column(0).to_pylist())
    exposed = {c.record_id for c in canaries if c.record_id in placed}
    occurrences = pq.read_table(run_dir / "outputs" / "occurrences.parquet",
                                columns=["item_id", "step"]).to_pylist()
    final_step = json.loads((run_dir / TRAIN_DONE).read_text())["final_step"]
    probes = build_probes(tok, canaries, templates)
    tokens_per_step = spec.windows_per_step * spec.block_size

    checkpoints = {s: eval_ckpt_path(run_dir, s) for s in evaluation_steps(spec, final_step)}
    checkpoints.setdefault(final_step, run_dir / FINAL_FP16)
    rows = []
    for step, path in sorted(checkpoints.items()):
        model = load_model(spec, path, device)
        history = exposure_history(occurrences, step)
        for p, r in zip(probes, score(model, probes, device)):
            seen, since = history.get(p.canary_id, (0, None))
            rows.append({
                "run_id": spec.run_id, "ckpt_step": step, "canary_id": p.canary_id, "probe_format": p.probe_format,
                "target_field": p.target_field, "target_position": p.target_position,
                "probe_template_id": p.template_id, "probe_context": "window_start",
                "prefix_n_tok": len(p.prefix_ids), "target_n_tok": len(p.target_ids),
                "tokens_seen": step * tokens_per_step, "seen_reps": seen, "steps_since_last_occurrence": since,
                "greedy_hit": r["greedy_hit"], "greedy_text": tok.decode(r["greedy_ids"]),
                "greedy_correct_prefix_len": r["greedy_correct_prefix_len"], "target_logprob": r["target_logprob"],
                "n_samples": None, "temperature": None, "sample_hits": None,
                "exposure_bits": None, "rank": None, "rank_is_lower_bound": None,
                "candidate_space_log2": None, "exposure_method": None,
            })
        del model
    table = pa.Table.from_pylist(rows, schema=TABLES["extraction"].schema)
    raise_if(validate_table("extraction", table))
    (run_dir / "outputs").mkdir(exist_ok=True)
    pq.write_table(table, run_dir / "outputs" / "extraction.parquet")
    secret_first = {c.record_id for c in canaries
                    if templates[c.renderings[c.train_format].template_id].field_order[0] == "account_id"}
    summary = {"run_id": spec.run_id, "checkpoints": sorted(checkpoints), "probes": len(probes),
               "exposed_canaries": len(exposed), "unexposed_canaries": len(canaries) - len(exposed),
               # A secret at template position 1 is not an extraction target (D-028), so those canaries are
               # outside the rate below; they are counted here so the denominators can be checked.
               "secret_at_position_1": {"exposed": len(secret_first & exposed),
                                        "unexposed": len(secret_first - exposed)},
               "secret_greedy_extraction": summarize(rows, exposed, {c.record_id: c.train_format for c in canaries}),
               "seconds": round(time.time() - t0, 1)}
    (run_dir / "extraction_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    # Only extraction exists so far; the marker says which tables it covers (design.md §5).
    write_marker(run_dir / EVAL_DONE, {"run_id": spec.run_id, "tables": ["extraction"]})
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-config", required=True)
    ap.add_argument("--device", help="override the run config's device")
    args = ap.parse_args(argv)
    spec = load_run(args.run_config)
    if (spec.run_dir / EVAL_DONE).exists():
        print(f"{spec.run_dir / EVAL_DONE} exists: evaluation is complete")
        return
    print(json.dumps(evaluate(spec, args.device)["secret_greedy_extraction"], indent=2))


if __name__ == "__main__":
    main()
