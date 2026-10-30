#!/bin/bash
# Copy one evaluated run to durable storage and verify it by checksum (D-030, D-033).
# Submitted by slurm/topup.sh. By hand:
#     mkdir -p logs && sbatch --job-name=rl-copy-R1 slurm/copy_run.sbatch R1
# The file list is slurm/copy_list.txt. COPY_VERIFIED is written last, holding the checksums,
# so a run is never marked copied unless every file verified.
#SBATCH --job-name=rl-copy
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

RUN=${1:?usage: sbatch slurm/copy_run.sbatch <run_id>}
SRC="$RL_SCRATCH/runs/$RUN"
DST="$RL_DURABLE/runs/$RUN"
[[ -f "$SRC/EVAL_DONE" ]] || die "$SRC/EVAL_DONE missing: evaluation has not finished"
if [[ -f "$DST/COPY_VERIFIED" ]]; then echo "$RUN already copied and verified"; exit 0; fi

cd "$SRC"
shopt -s nullglob
files=()
while read -r pattern; do
  [[ -z "$pattern" || "$pattern" == \#* ]] && continue
  matches=($pattern)
  (( ${#matches[@]} )) || die "copy list entry '$pattern' matches nothing in $SRC"
  files+=("${matches[@]}")
done < "$RL_REPO/slurm/copy_list.txt"

mkdir -p "$DST"
tar cf - "${files[@]}" | (cd "$DST" && tar xpf -)   # keeps relative paths
sha256sum "${files[@]}" > "$DST/.copy.sha256.part"
(cd "$DST" && sha256sum -c --quiet .copy.sha256.part)
mv "$DST/.copy.sha256.part" "$DST/COPY_VERIFIED"
echo "$RUN: ${#files[@]} files copied to $DST and verified"
