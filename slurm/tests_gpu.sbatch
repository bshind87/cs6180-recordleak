#!/bin/bash
# The GPU variants of the kill-and-resume tests (tests/test_train_resume.py, test_gpu_*), on the core runs'
# GPU type. The CPU suite cannot see device bugs: the first resume on a GPU (R0k, 2026-11-25) crashed in a
# path every CPU test passed. RL_REQUIRE_GPU_TESTS=1 turns a missing GPU into a failure, not a skip.
#     mkdir -p logs && sbatch slurm/tests_gpu.sbatch
#SBATCH --job-name=rl-tests-gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
require_env
job_header
require_single_gpu

cd "$RL_REPO"
export RL_REQUIRE_GPU_TESTS=1
"$PY" -m pytest -q -rs --durations=10 tests/test_train_resume.py -k "gpu"
