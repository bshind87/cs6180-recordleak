"""The exposure benchmark, BM (D-022, D-040): the pruned search at its worst case, before anything
depends on it.

    python -m recordleak.eval.exposure_bench --out <dir> [--n-canaries 5952] [--dtype bf16]

- **The model** is an untrained core-size GPT (12 layers, 8 heads, width 512, context 1,024,
  vocabulary 16,384). An untrained model is close to uniform over digits, so pruning removes almost
  nothing: the worst case.
- **Canaries.** `--n-canaries` 6-digit secrets, default 5,952, the core canary count.
- **Prompts.** Random tokens of `--prompt-len`. For an untrained model their content does not matter;
  their length sets the attention cost.

Measured and written to <out>/bm_exposure.json, rewritten every 64 canaries, so a job that runs out of
time keeps what it measured:
- seconds and expansions per canary, and peak GPU memory;
- for the first `--compare-fp32` canaries, whether the rank agrees between `--dtype` and float32.

The projection to the core evaluation is arithmetic from the measured mean and is labelled as such.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch

from recordleak.eval.exposure import exact_exposure

NANOGPT = Path(__file__).resolve().parents[2] / "third_party" / "nanoGPT"
DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}
FULL_TREE = sum(10 ** d for d in range(1, 6))  # node forwards for a 6-digit tree with no pruning


def core_model(dtype: torch.dtype, device: str):
    sys.path.insert(0, str(NANOGPT))
    from model import GPT, GPTConfig  # vendored, unchanged (D-006)
    torch.manual_seed(0)
    m = GPT(GPTConfig(n_layer=12, n_head=8, n_embd=512, block_size=1024, vocab_size=16384, bias=False))
    return m.to(device=device, dtype=dtype).eval()


def summarize(rows: list[dict], args, peak_mib: float, agreement: dict) -> dict:
    secs = [r["seconds"] for r in rows]
    exps = [r["expansions"] for r in rows]
    out = {"model": "untrained, 12 layers, 8 heads, width 512, vocab 16384", "dtype": args.dtype,
           "n_digits": 6, "prompt_len": args.prompt_len, "chunk": args.chunk,
           "canaries_requested": args.n_canaries, "canaries_done": len(rows),
           "full_tree_forwards": FULL_TREE, "peak_gpu_mib": peak_mib, "fp32_agreement": agreement}
    if rows:
        q = statistics.quantiles(secs, n=20) if len(secs) > 1 else [secs[0]] * 19
        out.update({
            "seconds_per_canary": {"mean": statistics.fmean(secs), "median": statistics.median(secs),
                                   "p95": q[18], "max": max(secs)},
            "expansions_per_canary": {"mean": statistics.fmean(exps), "min": min(exps), "max": max(exps)},
            "lower_bounds": sum(r["rank_is_lower_bound"] for r in rows),
            "arithmetic_projection": {
                "note": "measured mean seconds x counts; not a measurement",
                "seconds_per_checkpoint_per_run": statistics.fmean(secs) * args.n_canaries,
                "seconds_for_4_checkpoints_x_6_runs": statistics.fmean(secs) * args.n_canaries * 4 * 6,
            },
        })
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n-canaries", type=int, default=5952)
    ap.add_argument("--prompt-len", type=int, default=40)
    ap.add_argument("--dtype", choices=sorted(DTYPES), default="bf16")
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--compare-fp32", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    model = core_model(DTYPES[args.dtype], args.device)
    fp32 = core_model(torch.float32, args.device) if args.compare_fp32 and args.dtype != "fp32" else None
    rng = random.Random(0)
    digit_ids = list(range(100, 110))  # any ten tokens: the model is untrained
    rows, agree = [], {"compared": 0, "same_rank": 0, "max_rank_ratio": None}
    sync = torch.cuda.synchronize if args.device.startswith("cuda") else (lambda: None)
    print(f"BM: models built, {args.n_canaries} canaries, {args.dtype}", flush=True)
    start = time.time()
    for i in range(args.n_canaries):
        prompt = [rng.randrange(16384) for _ in range(args.prompt_len)]
        secret = f"{rng.randrange(10**6):06d}"
        sync()
        t0 = time.time()
        r = exact_exposure(model, prompt, secret, digit_ids, chunk=args.chunk)
        sync()
        rows.append({"seconds": time.time() - t0, "expansions": r.expansions, "rank": r.rank,
                     "rank_is_lower_bound": r.rank_is_lower_bound})
        # One line per canary, flushed: if a block of 64 takes longer than the job has, the log still shows
        # how far it got and what each canary cost.
        print(f"BM canary {i + 1}/{args.n_canaries}: {rows[-1]['seconds']:.2f} s, {r.expansions} expansions, "
              f"rank {r.rank}{'+' if r.rank_is_lower_bound else ''}; {time.time() - start:.0f} s elapsed", flush=True)
        if fp32 is not None and i < args.compare_fp32:
            r32 = exact_exposure(fp32, prompt, secret, digit_ids, chunk=args.chunk)
            agree["compared"] += 1
            agree["same_rank"] += int(r32.rank == r.rank)
            ratio = max(r.rank, r32.rank) / min(r.rank, r32.rank)
            agree["max_rank_ratio"] = max(agree["max_rank_ratio"] or 1.0, ratio)
        if (i + 1) % 64 == 0 or i + 1 == args.n_canaries:
            peak = torch.cuda.max_memory_allocated() / 2**20 if args.device.startswith("cuda") else 0.0
            (args.out / "bm_exposure.json").write_text(json.dumps(summarize(rows, args, peak, agree), indent=2) + "\n")
    print((args.out / "bm_exposure.json").read_text())


if __name__ == "__main__":
    main()
