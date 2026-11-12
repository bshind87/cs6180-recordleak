#!/bin/bash
# Write the checksum manifest for the copy-off to the laptop on 2026-12-06 (D-033, D-039).
# RL_DURABLE holds exactly the copy-off set, so every file under it is listed:
#   runs/<run_id>/    final fp16 weights, every evaluation checkpoint (ckpt/step_*.pt, D-041),
#                     all parquet outputs (occurrences included), config, manifests
#   corpora/<id>/     placements.parquet and the corpus manifest, never packed tokens
#   canaries/<set>/   the canary set and its manifest
# Resume checkpoints (with optimizer state) and packed corpora stay on scratch; finding one
# here is an error. Hashing is compute, so this is a job.
#     mkdir -p logs && sbatch slurm/copyoff_manifest.sbatch
#SBATCH --job-name=rl-manifest
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
job_header

cd "$RL_DURABLE"
stray=$(find . -type f \( -name 'resume*' -o -name '*.bin' -o -name '*.npy' \) -print)
[[ -z "$stray" ]] || die "regenerable files in the copy-off set; move them to scratch first:
$stray"
shopt -s nullglob
for run in runs/*/; do
  [[ -f "$run/final_fp16.pt" ]] || die "$run has no final_fp16.pt"
done

tmp=MANIFEST.sha256.part
find . -type f ! -name MANIFEST.sha256 ! -name "$tmp" -print0 | sort -z | xargs -0 sha256sum > "$tmp"
mv "$tmp" MANIFEST.sha256
echo "$(wc -l < MANIFEST.sha256) files, $(du -sh --exclude=MANIFEST.sha256 . | cut -f1)"
