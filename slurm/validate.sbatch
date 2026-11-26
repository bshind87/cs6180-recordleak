#!/bin/bash
# Run the corpus invariant tests again on an already built corpus pair, without packing. CPU job.
# Writes nothing; the log has a timing line per test and a JSON verdict.
#     mkdir -p logs && sbatch slurm/validate.sbatch <corpus id> <canary set id> [<prepared id>]
#     mkdir -p logs && sbatch slurm/validate.sbatch core-v1 core-v2 core-v1
# Runs test 6 both ways (fast and exhaustive) and, if the corpus directory holds a build manifest
# (build_manifest.json, or build_failed.json from a failed build), requires the problems to be
# identical to the ones recorded there, string for string. First use (2026-11-25): the failed core-v1
# build of job 12135557, whose validate step took 1,781 s, as the side-by-side check of the fast test 6.
#SBATCH --job-name=rl-validate
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G         # as corpus.sbatch: the exhaustive test 6 indexes all decoded text of a corpus
#SBATCH --time=02:00:00   # 12135557's whole validate step took 30 min; this runs test 6 twice
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
require_env
job_header

CORPUS_ID=${1:?usage: sbatch slurm/validate.sbatch <corpus id> <canary set id> [<prepared id>]}
SET_ID=${2:?usage: sbatch slurm/validate.sbatch <corpus id> <canary set id> [<prepared id>]}
PREP_ID=${3:-core-v1}
PREP="$RL_SCRATCH/prepared/$PREP_ID"
CORP="$RL_SCRATCH/corpora/$CORPUS_ID"
CANARIES="$RL_DURABLE/canaries/$SET_ID"
for d in "$PREP" "$CORP" "$CANARIES"; do [[ -d "$d" ]] || die "$d does not exist"; done

EXPECT=()
for f in build_manifest.json build_failed.json; do
  if [[ -f "$CORP/$f" ]]; then EXPECT=(--expect "$CORP/$f"); break; fi
done
[[ ${#EXPECT[@]} -gt 0 ]] && echo "expecting the problems recorded in ${EXPECT[1]}" || echo "no build manifest: nothing to compare against"

cd "$RL_REPO"
"$PY" -m recordleak.corpus.validate --prepared "$PREP" --canaries "$CANARIES" --corpus-dir "$CORP" \
  --corpus-id "$CORPUS_ID" --window-len 1025 --window-multiple 512 --test6 both ${EXPECT[@]+"${EXPECT[@]}"}
