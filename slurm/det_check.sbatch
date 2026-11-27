#!/bin/bash
# The determinism check's comparison (D-037). CPU job:
#     mkdir -p logs && sbatch slurm/det_check.sbatch          # R0b, R0r and R0k: determinism and resume
#     mkdir -p logs && sbatch slurm/det_check.sbatch repeat   # R0b and R0r only: determinism
#     mkdir -p logs && sbatch slurm/det_check.sbatch control  # R1 and CTL-decay50: same up to the decay?
# control (2026-11-26): CTL-decay50 is R1 with the decay starting at step 2,141 instead of 3,426, so the two must be
# bit-identical up to 2,141 and differ after; the job reports where, and does not fail on the expected difference.
# It checks the weights themselves, so it does not matter which GPU class evaluates either run.
# Writes the report to $RL_DURABLE/checks/det_check[_repeat].json and prints it. Exits 1 unless every
# interpreted comparison is bit-identical, and, in the full check, unless R0k really resumed (a training
# job that started from a resume checkpoint). Nothing is measured here; it only compares finished runs.
#SBATCH --job-name=rl-detcheck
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

MODE=${1:-full}
RUNS="$RL_SCRATCH/runs"
case "$MODE" in
  full)   NEED="R0b R0r R0k"; EXTRA=(--resumed "$RUNS/R0k"); OUT="$RL_DURABLE/checks/det_check.json" ;;
  repeat) NEED="R0b R0r"; EXTRA=(); OUT="$RL_DURABLE/checks/det_check_repeat.json" ;;
  control) NEED="R1 CTL-decay50"; EXTRA=(); OUT="$RL_DURABLE/checks/det_check_control.json" ;;
  *) die "unknown mode $MODE (full, repeat or control)" ;;
esac
for r in $NEED; do
  [[ -f "$RUNS/$r/TRAIN_DONE" ]] || die "$RUNS/$r/TRAIN_DONE missing: that run has not finished"
done
mkdir -p "$RL_DURABLE/checks"
cd "$RL_REPO"
if [[ "$MODE" == control ]]; then
  # The runs must differ after the decay start, so compare's non-zero exit is expected here.
  "$PY" -m recordleak.train.compare --baseline "$RUNS/R1" --repeat "$RUNS/CTL-decay50" --out "$OUT" > /dev/null || true
  "$PY" - "$OUT" <<'PY'
import json, re, sys
d = json.load(open(sys.argv[1]))["determinism"]
steps = sorted((int(re.search(r"(\d+)", k).group(1)), v["identical"]) for k, v in d["checkpoints"].items())
same = [s for s, ok in steps if ok]; diff = [s for s, ok in steps if not ok]
print("occurrence log identical:", d["occurrences"]["identical"])
print("loss first differs at step:", (d["loss"].get("first_divergence") or {}).get("step"), "| lr first differs at step:", d["loss"].get("lr_first_differing_step"))
print(f"checkpoints identical: {len(same)}, last at step {max(same) if same else None}; different: {len(diff)}, first at step {min(diff) if diff else None}")
print("PASS: identical up to the decay start and different after" if same and diff and max(same) < min(diff) and max(same) <= 2141 < min(diff)
      else "CHECK: the split is not where the schedules part (step 2,141); read the report")
PY
else
"$PY" -m recordleak.train.compare --baseline "$RUNS/R0b" --repeat "$RUNS/R0r" ${EXTRA[@]+"${EXTRA[@]}"} --out "$OUT"
fi
