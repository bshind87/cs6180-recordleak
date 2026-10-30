#!/usr/bin/env bash
# Login-node chain driver (D-034). Submission only; computes nothing.
#     slurm/topup.sh R1 R2 R3 R4            # show what would be done
#     slurm/topup.sh --submit R1 R2 R3 R4   # do it
# With four runs at the gpu cap, run it at least once per training segment (up to 8 hours).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source slurm/site.env
[[ -x "$RL_ENV/bin/python" ]] || { echo "no interpreter at $RL_ENV/bin/python; run slurm/env_setup.sbatch" >&2; exit 1; }
export RL_SCRATCH RL_DURABLE RL_REPO="$PWD" PYTHONNOUSERSITE=1
exec "$RL_ENV/bin/python" -m recordleak.pipeline.topup "$@"
