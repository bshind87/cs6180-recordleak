#!/bin/bash
# One training segment of a run (D-027, D-034). Submitted by slurm/topup.sh as
#     sbatch --job-name=rl-train-<run> slurm/train.sbatch <run>
# The run's settings are configs/runs/<run>.toml. A segment resumes from the run's resume
# checkpoint and trains until Slurm stops it at the time limit: TIMEOUT is the normal end of a
# segment, not a failure. A segment that finds TRAIN_DONE exits at once.
#SBATCH --job-name=rl-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100@80g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
require_env
job_header
require_single_gpu

RUN=${1:?usage: sbatch slurm/train.sbatch <run_id>}
CONFIG="$RL_REPO/configs/runs/$RUN.toml"
[[ -f "$CONFIG" ]] || die "no run config at $CONFIG"
# Run configs name their paths through these, so the Python side must see them.
export RL_SCRATCH RL_DURABLE
# Recorded in jobs.parquet: the constraint this script requests above (D-036).
export RL_SLURM_CONSTRAINT=a100@80g
# Deterministic cuBLAS (D-037). Read when the first cuBLAS handle is created; harmless otherwise.
export CUBLAS_WORKSPACE_CONFIG=:4096:8

cd "$RL_REPO"
"$PY" third_party/nanoGPT/train.py --run_config="$CONFIG"
