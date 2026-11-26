"""How hard does the exposure search's pruning bite on a trained model? (D-022, D-040)

BM measured the untrained worst case: 111,109 of 111,110 nodes expanded per 6-digit canary. Pruning skips a
node only if its prefix is already no more likely than the secret, so it bites when the model puts the
secret high (a memorized canary) and hardly at all when the secret sits mid-distribution. This runs the exact
search on a trained run's final weights, for its most-repeated exposed canaries and as many unexposed ones,
in bf16 and fp32, and reports expansions per canary, which carry over between models of one tree size;
seconds do not (a slice model is about a tenth of the core's size).

    python -m recordleak.eval.exposure_trained --run-config configs/runs/R0b.toml --n 24 --out <dir>

The cost of a real exposure checkpoint (2026-11-26): `--sample N` draws N canaries uniformly, with a fixed
seed, from every 6-digit canary the search would run on, exposed and unexposed alike, instead of the most
repeated ones; `--ckpt-steps` runs on evaluation checkpoints instead of the final weights. Mean seconds times
the number of 6-digit canaries is then a measured estimate of one checkpoint's cost, at that model's size:

    python -m recordleak.eval.exposure_trained --run-config configs/runs/R1.toml --sample 200 \
        --ckpt-steps 134 4282 --out <dir>
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch

from recordleak.canary.schema import Block, Record, Template, read_jsonl
from recordleak.corpus.tokenizer import load as load_tokenizer
from recordleak.eval.exposure import exact_exposure
from recordleak.eval.extraction import build_probes
from recordleak.eval.run import load_model
from recordleak.train.runconfig import load_run
from recordleak.train.state import FINAL_FP16, TRAIN_DONE, eval_ckpt_path

FULL_TREE_6 = sum(10 ** k for k in range(6))  # 111,111 nodes; the search expands at most 111,110


def digit_ids(tok) -> list[int]:
    ids = [tok.token_to_id(str(d)) for d in range(10)]
    if any(i is None for i in ids):
        raise SystemExit("the tokenizer has no single-token digits")
    return ids


def secret_probes(tok, canaries, templates, blocks, placed, n: int):
    """The training-format probe of each 6-digit secret: the n most-repeated exposed canaries, n unexposed."""
    rows = secret_rows(tok, canaries, templates, blocks, placed)
    exposed = sorted((r for r in rows if r[3]), key=lambda r: (-r[2], r[0].canary_id))[:n]
    unexposed = sorted((r for r in rows if not r[3]), key=lambda r: (-r[2], r[0].canary_id))[:n]
    return exposed + unexposed


def sample_rows(rows: list, n: int, seed: int = 0) -> list:
    """n rows drawn uniformly without replacement, in canary order: a representative sample of the search's
    cost, not its best case (the most-repeated exposed canaries prune hardest)."""
    if n > len(rows):
        raise SystemExit(f"--sample {n}: only {len(rows)} 6-digit canaries")
    return sorted(random.Random(seed).sample(rows, n), key=lambda r: r[0].canary_id)


def secret_rows(tok, canaries, templates, blocks, placed) -> list:
    """(probe, secret, rep_level, exposed) for the training-format probe of every 6-digit secret."""
    digits = digit_ids(tok)
    rep = {b.block_id: b.rep_level for b in blocks}
    probes = [p for p in build_probes(tok, canaries, templates) if p.target_field == "account_id"]
    by_id = {c.record_id: c for c in canaries}
    rows = []
    for p in probes:
        c = by_id[p.canary_id]
        secret = c.fields["account_id"].secret
        if len(secret) != 6:
            continue
        if list(p.target_ids) != [digits[int(ch)] for ch in secret]:
            raise SystemExit(f"{p.canary_id}: the secret's tokens are not its six digits: {p.target_ids}")
        rows.append((p, secret, rep[c.block_id], p.canary_id in placed))
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-config", required=True, type=Path)
    ap.add_argument("--n", type=int, default=24, help="canaries per side (exposed, unexposed), most repeated first")
    ap.add_argument("--sample", type=int, default=0,
                    help="instead: this many canaries drawn uniformly from every 6-digit canary (seed --seed)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt-steps", type=int, nargs="*", default=[],
                    help="evaluation checkpoints to search (default: the final weights only)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    spec = load_run(args.run_config)
    weights = {f"step {s}": eval_ckpt_path(spec.run_dir, s) for s in args.ckpt_steps} or \
              {"final": spec.run_dir / FINAL_FP16}
    missing = [str(w) for w in weights.values() if not w.exists()]
    if missing:
        raise SystemExit(f"not written yet: {', '.join(missing)}")
    if not args.ckpt_steps and not (spec.run_dir / TRAIN_DONE).exists():
        raise SystemExit(f"{spec.run_dir} has not finished training")
    tok = load_tokenizer(spec.tokenizer)
    canaries = read_jsonl(spec.canaries / "canaries.jsonl", Record)
    templates = {t.template_id: t for t in read_jsonl(spec.canaries / "templates.jsonl", Template)}
    blocks = read_jsonl(spec.canaries / "blocks.jsonl", Block)
    placed = set(pq.read_table(spec.placements, columns=["item_id"]).column(0).to_pylist())
    all_rows = secret_rows(tok, canaries, templates, blocks, placed)
    chosen = sample_rows(all_rows, args.sample, args.seed) if args.sample else \
        secret_probes(tok, canaries, templates, blocks, placed, args.n)
    digits = digit_ids(tok)
    report = {"run_id": spec.run_id, "selection": f"uniform sample of {args.sample}, seed {args.seed}" if args.sample
              else f"the {args.n} most-repeated exposed and unexposed", "six_digit_canaries": len(all_rows),
              "checkpoints": {}}
    for label, path in weights.items():
        m32 = load_model(spec, path, args.device)
        models = {"bf16": copy.deepcopy(m32).to(torch.bfloat16), "fp32": m32}
        print(f"exposure_trained: {spec.run_id}, {len(chosen)} canaries, {label} ({path.name})", flush=True)
        rows = []
        for i, (p, secret, rep, exposed) in enumerate(chosen, 1):
            row = {"canary_id": p.canary_id, "rep_level": rep, "exposed": exposed}
            for name, m in models.items():
                if args.device.startswith("cuda"):
                    torch.cuda.synchronize()
                t0 = time.time()
                r = exact_exposure(m, p.prefix_ids, secret, digits)
                if args.device.startswith("cuda"):
                    torch.cuda.synchronize()
                row[name] = {"seconds": time.time() - t0, "expansions": r.expansions, "rank": r.rank,
                             "exposure_bits": r.exposure_bits, "rank_is_lower_bound": r.rank_is_lower_bound}
            rows.append(row)
            b, f = row["bf16"], row["fp32"]
            print(f"{i}/{len(chosen)} {label} {p.canary_id} rep {rep} {'exposed' if exposed else 'unexposed'}: "
                  f"expansions {b['expansions']:,} ({b['expansions'] / FULL_TREE_6:.1%} of the tree), "
                  f"{b['seconds']:.3f} s bf16, {f['seconds']:.3f} s fp32, exposure {f['exposure_bits']:.2f} bits", flush=True)
        report["checkpoints"][label] = {"summary": summarize_rows(rows, list(models), len(all_rows) if args.sample else None),
                                        "rows": rows}
        del models, m32
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "exposure_trained.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v["summary"] for k, v in report["checkpoints"].items()}, indent=2), flush=True)


def summarize_rows(rows: list[dict], dtypes: list[str], population: int | None) -> dict:
    """Per side, and for a uniform sample also overall: expansion fractions, bf16/fp32 agreement, mean seconds,
    and mean seconds times the population (a measured estimate of the checkpoint's cost, sample only)."""
    def part(rs):
        frac = sorted(r["bf16"]["expansions"] / FULL_TREE_6 for r in rs)
        return {"n": len(rs), "expansion_fraction_mean": sum(frac) / len(frac), "expansion_fraction_min": frac[0],
                "expansion_fraction_max": frac[-1],
                "bf16_fp32_same_rank": sum(r["bf16"]["rank"] == r["fp32"]["rank"] for r in rs),
                "max_abs_exposure_bits_diff": max(abs(r["bf16"]["exposure_bits"] - r["fp32"]["exposure_bits"]) for r in rs),
                "seconds_mean": {k: sum(r[k]["seconds"] for r in rs) / len(rs) for k in dtypes}}
    out = {("exposed" if side else "unexposed"): part(rs) for side in (True, False)
           if (rs := [r for r in rows if r["exposed"] is side])}
    if population:
        out["all"] = part(rows)
        out["all"]["estimated_seconds_per_checkpoint"] = {k: v * population for k, v in out["all"]["seconds_mean"].items()}
        out["all"]["population"] = population
    return out


if __name__ == "__main__":
    main()
