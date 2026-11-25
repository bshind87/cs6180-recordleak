"""Extraction cost at core scale, measured rather than scaled up from R0.

    python -m recordleak.eval.extraction_bench --out <dir>

- **What it times:** the real scoring code (`recordleak.eval.extraction.score`: greedy decoding plus
  teacher-forced likelihood) on an untrained core-size GPT.
- **The probe count:** one checkpoint's worth in the training format, `--n-canaries` × `--fields`
  (5,952 × 3: the core canaries, targets at positions 2 to 4). It also times the full four-format grid
  that D-022 runs late in training: 4 × the probes.
- **Lengths are assumptions, stated in the report.** Prompt lengths are uniform in
  [`--min-prompt`, `--max-prompt`], and target lengths cycle through `--target-lens`. The core canary
  set gives the real distribution once it is generated.

Written to <out>/extraction_bench.json: seconds per checkpoint pass for both probe sets, seconds per
probe, and peak GPU memory. Projections to whole runs are arithmetic and labelled as such.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from recordleak.eval.exposure_bench import DTYPES, core_model
from recordleak.eval.extraction import Probe, score


def synthetic_probes(n: int, min_prompt: int, max_prompt: int, target_lens: list[int], seed: int = 0) -> list[Probe]:
    rng = random.Random(seed)
    return [Probe(f"C{i}", "kv", "account_id", 2, "t",
                  (0, *(rng.randrange(2, 16384) for _ in range(rng.randint(min_prompt, max_prompt) - 1))),
                  tuple(rng.randrange(2, 16384) for _ in range(target_lens[i % len(target_lens)])))
            for i in range(n)]


def timed(model, probes, device, batch) -> float:
    sync = torch.cuda.synchronize if device.startswith("cuda") else (lambda: None)
    sync()
    t0 = time.time()
    score(model, probes, device, batch)
    sync()
    return time.time() - t0


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n-canaries", type=int, default=5952)
    ap.add_argument("--fields", type=int, default=3)
    ap.add_argument("--min-prompt", type=int, default=12)
    ap.add_argument("--max-prompt", type=int, default=60)
    ap.add_argument("--target-lens", type=int, nargs="+", default=[6, 6, 4, 3])
    ap.add_argument("--dtype", choices=sorted(DTYPES), default="fp32")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    model = core_model(DTYPES[args.dtype], args.device)
    n = args.n_canaries * args.fields
    train_format = synthetic_probes(n, args.min_prompt, args.max_prompt, args.target_lens)
    t_train = timed(model, train_format, args.device, args.batch)
    grid = synthetic_probes(4 * n, args.min_prompt, args.max_prompt, args.target_lens, seed=1)
    t_grid = timed(model, grid, args.device, args.batch)
    report = {
        "model": "untrained, 12 layers, 8 heads, width 512, vocab 16384", "dtype": args.dtype, "batch": args.batch,
        "assumed_lengths": {"prompt_tokens": [args.min_prompt, args.max_prompt], "target_tokens": args.target_lens},
        "probes_per_checkpoint": {"train_format": n, "full_grid": 4 * n},
        "seconds_per_checkpoint": {"train_format": t_train, "full_grid": t_grid},
        "seconds_per_probe": {"train_format": t_train / n, "full_grid": t_grid / (4 * n)},
        "peak_gpu_mib": torch.cuda.max_memory_allocated() / 2**20 if args.device.startswith("cuda") else 0.0,
        "arithmetic_projection": {"note": "measured seconds per checkpoint x counts; not a measurement",
                                  "per_run_if_28_train_format_and_8_grid_checkpoints": 28 * t_train + 8 * t_grid},
    }
    (args.out / "extraction_bench.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
