#!/bin/bash
# Confirm the environment sees an A100 and supports the configured precision (D-026).
# Prints the device string, so the 40 GB / 80 GB question is answered by measurement.
#     mkdir -p logs && sbatch slurm/env_check.sbatch
#SBATCH --job-name=rl-envcheck
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:a100:1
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
import torch
assert torch.cuda.is_available(), "CUDA not visible"
p = torch.cuda.get_device_properties(0)
print(f"torch {torch.__version__}  cuda_runtime {torch.version.cuda}  device {p.name}  "
      f"memory_gib {p.total_memory / 2**30:.1f}  sms {p.multi_processor_count}  "
      f"bf16 {torch.cuda.is_bf16_supported()}")
x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
torch.cuda.synchronize()
print("bf16 matmul ok:", torch.isfinite((x @ x).float()).all().item())
PY
