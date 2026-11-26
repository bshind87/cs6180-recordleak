#!/bin/bash
# The exposure search on a trained model (recordleak.eval.exposure_trained): how many nodes pruning saves
# when the model is trained, against BM's untrained worst case. R0b's final weights by default; minutes.
#     mkdir -p logs && sbatch slurm/bm_trained.sbatch [run_id] [n per side]
# The cost of a real exposure checkpoint: a uniform sample over every 6-digit canary, on evaluation
# checkpoints (the earliest exposure checkpoint prunes least, the final one most):
#     mkdir -p logs && sbatch slurm/bm_trained.sbatch R1 sample 200 134 4282
# Writes $RL_DURABLE/checks/bm_trained_<run>[_sample]/exposure_trained.json; one flushed line per canary.
#SBATCH --job-name=rl-bm-trained
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00   # sample mode: 200 canaries x 2 checkpoints x 2 dtypes at core size; BM's untrained bf16 was 0.698 s each
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
require_env
job_header
require_single_gpu

RUN=${1:-R0b}
export RL_SCRATCH RL_DURABLE
cd "$RL_REPO"
if [[ "${2:-}" == sample ]]; then
  N=${3:?usage: bm_trained.sbatch <run> sample <n> <ckpt step>...}
  shift 3
  [[ $# -gt 0 ]] || die "name at least one evaluation checkpoint step"
  "$PY" -m recordleak.eval.exposure_trained --run-config "configs/runs/$RUN.toml" --sample "$N" \
    --ckpt-steps "$@" --out "$RL_DURABLE/checks/bm_trained_${RUN}_sample"
else
  N=${2:-24}
  "$PY" -m recordleak.eval.exposure_trained --run-config "configs/runs/$RUN.toml" --n "$N" \
    --out "$RL_DURABLE/checks/bm_trained_$RUN"
fi
