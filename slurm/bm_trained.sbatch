#!/bin/bash
# The exposure search on a trained model (recordleak.eval.exposure_trained): how many nodes pruning saves
# when the model is trained, against BM's untrained worst case. R0b's final weights by default; minutes.
#     mkdir -p logs && sbatch slurm/bm_trained.sbatch [run_id] [n per side]
# Writes $RL_DURABLE/checks/bm_trained_<run>/exposure_trained.json; one flushed line per canary.
#SBATCH --job-name=rl-bm-trained
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
require_env
job_header
require_single_gpu

RUN=${1:-R0b}
N=${2:-24}
export RL_SCRATCH RL_DURABLE
cd "$RL_REPO"
"$PY" -m recordleak.eval.exposure_trained --run-config "configs/runs/$RUN.toml" --n "$N" \
  --out "$RL_DURABLE/checks/bm_trained_$RUN"
