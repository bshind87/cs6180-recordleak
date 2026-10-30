# Explorer job scripts

Submit everything from the repo root on a login node; nothing here computes on the login node.

## First run

1. Copy the repo into `/home/shinde.b` through the transfer node (code only; it is small). The
   repo has no remote, so from the laptop's repo root:
   `rsync -av --exclude .venv --exclude data --exclude logs ./ shinde.b@xfer.discovery.neu.edu:cs6180-recordleak/`
   `.git` is included, so jobs record the commit they ran. Re-run the same command after each
   commit; it never deletes anything on the cluster.
2. `slurm/site.env` is committed with the course paths (D-033). Create the two directories once:
   `mkdir -p /courses/CS6180.202710/students/shinde.b/{recordleak,envs}`.
   `common.sh` refuses `/home` and `/scratch` for both, and an environment inside `RL_DURABLE`.
3. `mkdir -p logs && sbatch slurm/env_setup.sbatch` builds the conda env and runs the tests.
4. GPU check, once per A100 class (see the header of `env_check.sbatch`):
   `sbatch --constraint=a100@80g slurm/env_check.sbatch` and
   `sbatch --exclude=d1028,d1029 slurm/env_check.sbatch`.
5. Once the SSA file is in and `python -I scripts/fetch_blocklists.py` has been re-run locally, copy
   the lists (not the raw downloads):
   `rsync -av data/blocklists/{names.txt,places.txt,sources.json} shinde.b@xfer.discovery.neu.edu:/courses/CS6180.202710/students/shinde.b/recordleak/blocklists/`
   `canaries.sbatch` refuses until `sources.json` says `"complete": true`.
6. `sbatch slurm/canaries.sbatch configs/slice.toml`.
7. `seff <jobid>` after each job; record it in the plan's progress log during R0.

## Copy-off (by 2026-11-30)

1. `sbatch slurm/copyoff_manifest.sbatch` writes `MANIFEST.sha256` in `RL_DURABLE`.
2. On the laptop: `scripts/pull_copyoff.sh <destination>` pulls through the transfer node and
   verifies every file by checksum.

## Running the chain (D-034)

`slurm/topup.sh R1 R2 R3 R4` shows what would be submitted; add `--submit` to do it. Run it on a
login node at least once per training segment while four runs are active. It reads each run's
stage from the markers in design.md §5 and never submits past the `gpu` cap.

## Not yet written

`train.sbatch`, `eval.sbatch`, benchmark and pilot jobs. They wait for the training and
evaluation entry points.
