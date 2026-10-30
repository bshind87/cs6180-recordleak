# Explorer job scripts

Submit everything from the repo root on a login node; nothing here computes on the login node.

## First run

1. Clone the repo into `/home/$USER` (code only; it is small).
2. `cp slurm/site.env.example slurm/site.env` and set `RL_DURABLE` and `RL_ENV` to project or
   course storage. `common.sh` refuses `/home` and `/scratch` for both (D-030).
3. `mkdir -p logs && sbatch slurm/env_setup.sbatch` builds the conda env and runs the tests.
4. GPU check, once per A100 class (see the header of `env_check.sbatch`):
   `sbatch --constraint=a100@80g slurm/env_check.sbatch` and
   `sbatch --exclude=d1028,d1029 slurm/env_check.sbatch`.
5. Copy `data/blocklists/` from a laptop to `$RL_DURABLE/blocklists/` through
   `xfer.discovery.neu.edu`. `sources.json` must say `"complete": true`.
6. `sbatch slurm/canaries.sbatch configs/slice.toml`.
7. `seff <jobid>` after each job; record it in the plan's progress log during R0.

## Not yet written

Training chain, evaluation, durable copy, benchmark and pilot jobs. They wait for the training
entry point.
