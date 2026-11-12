#!/bin/bash
# Build the conda environment in project storage. CPU job; needs the proxy for downloads.
#     mkdir -p logs && sbatch slurm/env_setup.sbatch
#SBATCH --job-name=rl-env
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
job_header

# The driver supports CUDA <= 12.8: never a cu13x wheel. Pinned so paired runs share a build (D-026).
TORCH_SPEC="torch==2.5.1"
TORCH_INDEX="https://download.pytorch.org/whl/cu121"

[[ -e "$RL_ENV" ]] && die "$RL_ENV already exists; remove it deliberately to rebuild"
conda create --prefix "$RL_ENV" -c conda-forge python=3.12 -y
"$PY" -m pip install "$TORCH_SPEC" --index-url "$TORCH_INDEX"
"$PY" -m pip install -e "$RL_REPO" pytest
"$PY" -m pip freeze > "$RL_ENV/requirements.lock"
"$PY" -c 'import numpy, torch, tomllib, pyarrow, rapidfuzz, tokenizers; torch.from_numpy(numpy.zeros(1)); print("torch", torch.__version__, "cuda", torch.version.cuda)'
"$PY" -m pytest -q "$RL_REPO/tests"
