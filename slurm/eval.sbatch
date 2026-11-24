#!/bin/bash
# Evaluate one trained run: greedy extraction and target likelihood at every evaluation checkpoint
# (recordleak.eval.run). Submitted by slurm/topup.sh once TRAIN_DONE exists, or by hand:
#     mkdir -p logs && sbatch --job-name=rl-eval-R0 slurm/eval.sbatch R0
# Reads configs/runs/<run>.toml, the same file training used. Writes EVAL_DONE last.
#SBATCH --job-name=rl-eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100@80g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
require_env
job_header
require_single_gpu

RUN=${1:?usage: sbatch slurm/eval.sbatch <run_id>}
CONFIG="$RL_REPO/configs/runs/$RUN.toml"
[[ -f "$CONFIG" ]] || die "no run config at $CONFIG"
export RL_SCRATCH RL_DURABLE
export RL_SLURM_CONSTRAINT=a100@80g

cd "$RL_REPO"
"$PY" -m recordleak.eval.run --run-config "$CONFIG"
