#!/bin/bash
# Run the whole test suite in the Explorer environment. CPU job. Run it after every rsync of the
# repo: the pinned window-order test and the kill-and-resume test only prove anything about the
# cluster if they pass there, not just on the laptop.
#     mkdir -p logs && sbatch slurm/tests.sbatch
#SBATCH --job-name=rl-tests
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

cd "$RL_REPO"
"$PY" -m pytest -q tests
