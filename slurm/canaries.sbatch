#!/bin/bash
# Generate a canary set with the real-name and place lists. CPU job.
#     mkdir -p logs && sbatch slurm/canaries.sbatch configs/slice.toml $RL_SCRATCH/prepared/slice-v1/base_index
# The base-text index comes from recordleak.corpus.prepare: no generated value may occur in the base
# text or background (D-043), so the base split and preparation run before this job.
# Lists are read from $RL_DURABLE/blocklists (fetched locally, copied in through xfer).
# Output goes straight to durable storage and is never overwritten (D-030).
#SBATCH --job-name=rl-canaries
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=08:00:00   # core set: tens of thousands of filtered draws; seff after the slice
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
require_env
job_header

CONFIG=${1:?usage: sbatch slurm/canaries.sbatch <config.toml> <base_index dir>}
INDEX=${2:?usage: sbatch slurm/canaries.sbatch <config.toml> <base_index dir>}
[[ -f "$INDEX/base_index.npz" ]] || die "no base-text index at $INDEX"
SET_ID=$("$PY" -c 'import sys, tomllib; print(tomllib.load(open(sys.argv[1], "rb"))["canary_set"]["id"])' "$RL_REPO/$CONFIG")
LISTS="$RL_DURABLE/blocklists"
OUT="$RL_DURABLE/canaries/$SET_ID"
[[ -e "$OUT" ]] && die "$OUT exists; canary sets are never overwritten"
"$PY" -c 'import json, sys; m = json.load(open(sys.argv[1])); sys.exit(0 if m["complete"] else "blocklists incomplete: " + ", ".join(m["missing_sources"]))' "$LISTS/sources.json"

cd "$RL_REPO"
"$PY" -m recordleak.canary.generate --config "$CONFIG" --out "$OUT" \
  --names "$LISTS/names.txt" --places "$LISTS/places.txt" --base-index "$INDEX"
cp "$LISTS/sources.json" "$OUT/blocklist_sources.json"
