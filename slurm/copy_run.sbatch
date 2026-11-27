#!/bin/bash
# Copy one evaluated run to durable storage and verify it by checksum (D-030, D-033).
# Submitted by slurm/topup.sh. By hand:
#     mkdir -p logs && sbatch --job-name=rl-copy-R1 slurm/copy_run.sbatch R1
# R0b, R0r and R0k were never evaluated: they are the determinism check's runs, the evidence behind
# checks/det_check*.json. They alone may be copied without EVAL_DONE (2026-11-27):
#     mkdir -p logs && sbatch --job-name=rl-copy-R0b slurm/copy_run.sbatch R0b --no-eval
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

RUN=${1:?usage: sbatch slurm/copy_run.sbatch <run_id> [--no-eval]}
NO_EVAL=${2:-}
NO_EVAL_RUNS="R0b R0r R0k"  # the determinism check's runs, never evaluated
SRC="$RL_SCRATCH/runs/$RUN"
DST="$RL_DURABLE/runs/$RUN"
case "$NO_EVAL" in
  "") [[ -f "$SRC/EVAL_DONE" ]] || die "$SRC/EVAL_DONE missing: evaluation has not finished" ;;
  --no-eval)
    [[ " $NO_EVAL_RUNS " == *" $RUN "* ]] || die "--no-eval is only for $NO_EVAL_RUNS, not $RUN"
    [[ -f "$SRC/TRAIN_DONE" ]] || die "$SRC/TRAIN_DONE missing: training has not finished" ;;
  *) die "unknown option $NO_EVAL (only --no-eval)" ;;
esac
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
