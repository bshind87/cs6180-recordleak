# Explorer job scripts

Submit everything from the repo root on a login node; nothing here computes on the login node.

## First run

1. Clone the repo into `/home/$USER` (code only; it is small).
2. `slurm/site.env` is committed with the course paths (D-033). Create the two directories once:
   `mkdir -p /courses/CS6180.202710/students/shinde.b/{recordleak,envs}`.
   `common.sh` refuses `/home` and `/scratch` for both, and an environment inside `RL_DURABLE`.
3. `mkdir -p logs && sbatch slurm/env_setup.sbatch` builds the conda env and runs the tests.
4. GPU check, once per A100 class (see the header of `env_check.sbatch`):
   `sbatch --constraint=a100@80g slurm/env_check.sbatch` and
   `sbatch --exclude=d1028,d1029 slurm/env_check.sbatch`.
5. Copy `data/blocklists/` from a laptop to `$RL_DURABLE/blocklists/` through
   `xfer.discovery.neu.edu`. `sources.json` must say `"complete": true`.
6. `sbatch slurm/canaries.sbatch configs/slice.toml`.
7. `seff <jobid>` after each job; record it in the plan's progress log during R0.

## Copy-off (by 2026-11-30)

1. `sbatch slurm/copyoff_manifest.sbatch` writes `MANIFEST.sha256` in `RL_DURABLE`.
2. On the laptop: `scripts/pull_copyoff.sh <destination>` pulls through the transfer node and
   verifies every file by checksum.

## Not yet written

The login-node top-up driver (D-034), training, evaluation, per-run copy, benchmark and pilot
jobs. They wait for the training entry point.
