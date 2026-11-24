#!/bin/bash
# Does R0's attention path run under torch.use_deterministic_algorithms(True)? (D-037). About a minute.
#     mkdir -p logs && sbatch slurm/attn_probe.sbatch
# For each SDPA backend (default choice, flash, memory-efficient, math), at R0's shape (4 layers,
# 6 heads, width 192, context 1,024, bf16 autocast), it runs forward and backward twice with one seed
# and reports: allowed in deterministic mode, bit-identical gradients across the two passes, and the
# time per pass. The times are a hint, not the throughput measurement (that is the core-size segments).
#SBATCH --job-name=rl-attnprobe
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100@80g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
require_env
job_header
require_single_gpu
export CUBLAS_WORKSPACE_CONFIG=:4096:8

cd "$RL_REPO"
"$PY" - <<'PY'
import contextlib, sys, time, torch
from torch.nn.attention import SDPBackend, sdpa_kernel
sys.path.insert(0, "third_party/nanoGPT")
from model import GPT, GPTConfig
torch.use_deterministic_algorithms(True)
print("torch", torch.__version__, "device", torch.cuda.get_device_name(0))
backends = {"default": None, "flash": SDPBackend.FLASH_ATTENTION, "efficient": SDPBackend.EFFICIENT_ATTENTION,
            "math": SDPBackend.MATH}
def run(backend):
    torch.manual_seed(0)
    model = GPT(GPTConfig(n_layer=4, n_head=6, n_embd=192, block_size=1024, vocab_size=16384, bias=False)).cuda()
    x = torch.randint(0, 16384, (16, 1024), device="cuda")
    ctx = sdpa_kernel([backend]) if backend is not None else contextlib.nullcontext()
    with ctx, torch.autocast("cuda", dtype=torch.bfloat16):
        _, loss = model(x, x)
        loss.backward()
    torch.cuda.synchronize()
    return torch.cat([p.grad.flatten().float() for p in model.parameters()])
for name, b in backends.items():
    try:
        t0 = time.time(); g1 = run(b); t1 = time.time(); g2 = run(b); t2 = time.time()
        print(f"{name:9s} allowed  bit_identical={torch.equal(g1, g2)}  seconds_per_pass={(t2 - t1):.3f} "
              f"(first {(t1 - t0):.3f})")
    except RuntimeError as e:
        print(f"{name:9s} REFUSED  {str(e).splitlines()[0][:200]}")
PY
