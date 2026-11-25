#!/bin/bash
# The determinism check's comparison (D-037), once R0b, R0r and R0k all have TRAIN_DONE. CPU job:
#     mkdir -p logs && sbatch slurm/det_check.sbatch
# Writes the report to $RL_DURABLE/checks/det_check.json and prints it. Exits 1 unless every
# interpreted comparison is bit-identical. Nothing is measured here; it only compares finished runs.
#SBATCH --job-name=rl-detcheck
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
require_env
job_header

RUNS="$RL_SCRATCH/runs"
for r in R0b R0r R0k; do
  [[ -f "$RUNS/$r/TRAIN_DONE" ]] || die "$RUNS/$r/TRAIN_DONE missing: that run has not finished"
done
mkdir -p "$RL_DURABLE/checks"
cd "$RL_REPO"
"$PY" -m recordleak.train.compare --baseline "$RUNS/R0b" --repeat "$RUNS/R0r" --resumed "$RUNS/R0k" \
  --out "$RL_DURABLE/checks/det_check.json"
