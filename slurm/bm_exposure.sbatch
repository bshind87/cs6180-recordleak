#!/bin/bash
# The exposure benchmark, BM (D-022, D-040): the pruned search on an untrained core-size model with the
# full canary count, the worst case. Needs no corpus and no trained model.
#     mkdir -p logs && sbatch slurm/bm_exposure.sbatch            # bf16, 5,952 canaries
#     mkdir -p logs && sbatch slurm/bm_exposure.sbatch fp32       # the same in float32
# Writes $RL_DURABLE/checks/bm_exposure_<dtype>/bm_exposure.json, rewritten every 64 canaries, so a
# job that hits its time limit still reports what it measured. seff afterwards for host memory.
#SBATCH --job-name=rl-bm
#SBATCH --partition=gpu   # gpu-short allows 1 GPU per user; BM sat 10 hours pending there (D-051)
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
require_env
job_header
require_single_gpu

DTYPE=${1:-bf16}
# Straight to durable storage: if the job hits its time limit, the partial report is already there.
OUT="$RL_DURABLE/checks/bm_exposure_$DTYPE"
cd "$RL_REPO"
"$PY" -m recordleak.eval.exposure_bench --out "$OUT" --dtype "$DTYPE"
