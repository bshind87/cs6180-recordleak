#!/bin/bash
# Extraction cost at core scale (recordleak.eval.extraction_bench): one checkpoint's probes, and the
# late-training four-format grid, scored on an untrained core-size model. Needs no corpus.
#     mkdir -p logs && sbatch slurm/eval_bench.sbatch
# Writes $RL_DURABLE/checks/extraction_bench/extraction_bench.json.
#SBATCH --job-name=rl-evalbench
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100@80g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
require_env
job_header
require_single_gpu

cd "$RL_REPO"
"$PY" -m recordleak.eval.extraction_bench --out "$RL_DURABLE/checks/extraction_bench"
