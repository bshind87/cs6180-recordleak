# Sourced by every job script, which must be submitted from the repo root:
#     mkdir -p logs && sbatch slurm/<job>.sbatch [args]
# Strict mode, site paths, modules, and the environment's interpreter as $PY.
# No `source activate`: every call goes through $PY, so a missing env fails loudly.

set -euo pipefail
die() { echo "error: $*" >&2; exit 1; }

RL_REPO=${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}
[[ -f "$RL_REPO/slurm/common.sh" ]] || die "submit from the repo root, not $RL_REPO"
[[ -f "$RL_REPO/slurm/site.env" ]] || die "slurm/site.env is missing"
source "$RL_REPO/slurm/site.env"
for v in RL_DURABLE RL_ENV RL_SCRATCH; do
  [[ -n "${!v:-}" && "${!v}" != *CHANGEME* ]] || die "$v is not set in slurm/site.env"
done
for v in RL_DURABLE RL_ENV; do
  case "${!v}" in /home/*|/scratch/*|"$HOME"/*) die "$v must be in course or project storage, not ${!v}" ;; esac
done
# Copy-off takes all of RL_DURABLE, so the environment must not live inside it.
case "$RL_ENV/" in "$RL_DURABLE"/*) die "RL_ENV must be outside RL_DURABLE" ;; esac

# Keep caches and user-site installs out of /home (about 50 GB, shared with other work).
export PYTHONNOUSERSITE=1 PIP_USER=0
export PIP_CACHE_DIR="$RL_SCRATCH/cache/pip" CONDA_PKGS_DIRS="$RL_SCRATCH/cache/conda-pkgs"
mkdir -p "$RL_SCRATCH" "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS"

# Lmod is not nounset-safe. `explorer` carries the download proxy: reload it after any purge.
set +u
module load explorer
module load anaconda3/2024.06 cuda/12.1.1
set -u

PY="$RL_ENV/bin/python"
require_env() { [[ -x "$PY" ]] || die "no interpreter at $PY; run slurm/env_setup.sbatch first"; }

job_header() {
  echo "job ${SLURM_JOB_ID:-?} ${SLURM_JOB_NAME:-?} on $(hostname) at $(date -Is)"
  echo "repo $(git -C "$RL_REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
  if [[ -n "${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-}}" ]]; then nvidia-smi -L; fi
}
