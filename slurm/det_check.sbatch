#!/bin/bash
# The determinism check's comparison (D-037). CPU job:
#     mkdir -p logs && sbatch slurm/det_check.sbatch          # R0b, R0r and R0k: determinism and resume
#     mkdir -p logs && sbatch slurm/det_check.sbatch repeat   # R0b and R0r only: determinism
# Writes the report to $RL_DURABLE/checks/det_check[_repeat].json and prints it. Exits 1 unless every
# interpreted comparison is bit-identical, and, in the full check, unless R0k really resumed (a training
# job that started from a resume checkpoint). Nothing is measured here; it only compares finished runs.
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

MODE=${1:-full}
RUNS="$RL_SCRATCH/runs"
case "$MODE" in
  full)   NEED="R0b R0r R0k"; EXTRA=(--resumed "$RUNS/R0k"); OUT="$RL_DURABLE/checks/det_check.json" ;;
  repeat) NEED="R0b R0r"; EXTRA=(); OUT="$RL_DURABLE/checks/det_check_repeat.json" ;;
  *) die "unknown mode $MODE (full or repeat)" ;;
esac
for r in $NEED; do
  [[ -f "$RUNS/$r/TRAIN_DONE" ]] || die "$RUNS/$r/TRAIN_DONE missing: that run has not finished"
done
mkdir -p "$RL_DURABLE/checks"
cd "$RL_REPO"
"$PY" -m recordleak.train.compare --baseline "$RUNS/R0b" --repeat "$RUNS/R0r" ${EXTRA[@]+"${EXTRA[@]}"} --out "$OUT"
