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
# Unbuffered Python output in every job. A job killed at its time limit (SIGKILL) otherwise loses whatever
# its stdout buffer held, which on 2026-11-25 was all the evidence of how far R0k (12136291) and BM got.
export PYTHONUNBUFFERED=1
# CUDA numbers devices fastest-first by default; PCI order is what nvidia-smi and Slurm's gres indices use.
export CUDA_DEVICE_ORDER=PCI_BUS_ID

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
  if [[ -n "${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-}}" ]]; then gpu_report; fi
}

# What Slurm allocated beside what the job can see. If nvidia-smi lists more GPUs than the
# allocation, the node does not fence devices off and CUDA_VISIBLE_DEVICES is the only fence.
gpu_report() {
  echo "gpu allocated: SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-} SLURM_STEP_GPUS=${SLURM_STEP_GPUS:-}" \
       "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-} GPU_DEVICE_ORDINAL=${GPU_DEVICE_ORDINAL:-}"
  scontrol show job -d "$SLURM_JOB_ID" | grep -o 'GRES=[^ ]*' || true
  echo "gpu visible to nvidia-smi (index, uuid, bus id):"
  nvidia-smi --query-gpu=index,uuid,pci.bus_id --format=csv,noheader
  echo "cgroup: $(tr '\n' ' ' < /proc/self/cgroup)"
}

# GPU jobs address exactly one device. Slurm gives concurrent jobs different GPUs, and this keeps
# a job off every other one whether or not the node enforces isolation.
require_single_gpu() {
  local v=${CUDA_VISIBLE_DEVICES:-}
  [[ -n "$v" && "$v" != *,* ]] || die "expected exactly one GPU in CUDA_VISIBLE_DEVICES, got '$v'"
}
