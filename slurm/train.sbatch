#!/bin/bash
# One training segment of a run (D-027, D-034). Submitted by slurm/topup.sh as
#     sbatch --job-name=rl-train-<run> slurm/train.sbatch <run>
# The run's settings are configs/runs/<run>.toml. A segment resumes from the run's resume
# checkpoint and trains until Slurm stops it at the time limit: TIMEOUT is the normal end of a
# segment, not a failure. A segment that finds TRAIN_DONE exits at once.
# Partition, time, CPUs, memory and GPU class come from the run config's [slurm] section: the chain driver
# passes them to sbatch, and training refuses to start on a class other than the config's (D-036). The
# lines below are the core runs' values, for a hand submission; get a run's own with
#     sbatch --job-name=rl-train-R0 $(slurm/topup.sh --sbatch-args train R0) slurm/train.sbatch R0
#SBATCH --job-name=rl-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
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
# Unbuffered output: a job killed at its time limit (SIGKILL) otherwise loses its last log lines, including
# R0k's pacing line, which is what shows the kill test ran as designed.
export PYTHONUNBUFFERED=1
# Deterministic cuBLAS (D-037). Read when the first cuBLAS handle is created; harmless otherwise.
export CUBLAS_WORKSPACE_CONFIG=:4096:8

cd "$RL_REPO"
"$PY" third_party/nanoGPT/train.py --run_config="$CONFIG"
