#!/bin/bash
# Confirm the environment sees an A100 and supports the configured precision (D-026),
# print the device string and memory actually granted, and report which GPUs the job
# can see against which it was given. Pinned to the 80 GB class like every GPU job (D-036);
# rerun it after each maintenance window:
#     mkdir -p logs && sbatch slurm/env_check.sbatch
# Both classes were measured on 2026-10-30 (jobs 11506957 on d1028, 11506965 on d1026).
#SBATCH --job-name=rl-envcheck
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

"$PY" - <<'PY'
import os
import torch
assert torch.cuda.is_available(), "CUDA not visible"
p = torch.cuda.get_device_properties(0)
print(f"torch {torch.__version__}  cuda_runtime {torch.version.cuda}  device {p.name}  "
      f"memory_gib {p.total_memory / 2**30:.1f}  sms {p.multi_processor_count}  "
      f"capability {p.major}.{p.minor}  bf16 {torch.cuda.is_bf16_supported()}")
print(f"CUDA_VISIBLE_DEVICES {os.environ.get('CUDA_VISIBLE_DEVICES')}  "
      f"torch_device_count {torch.cuda.device_count()}  device0_uuid GPU-{getattr(p, 'uuid', 'unknown')}")
x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
torch.cuda.synchronize()
print("bf16 matmul ok:", torch.isfinite((x @ x).float()).all().item())
PY
# Last, so the report above is printed even when this fails.
require_single_gpu
