# Explorer job scripts

Submit everything from the repo root on a login node; nothing here computes on the login node.

## First run

1. The clone in `/home/shinde.b` tracks `origin/main`. After each push, on a login node:
   `git pull --ff-only`. Jobs record the commit they ran (`git rev-parse HEAD` in the job header),
   so pull before submitting, never while a job of the same kind is queued. `data/` is not in git;
   the blocklists travel separately (step 5).
2. `slurm/site.env` is committed with the course paths (D-033). Create the two directories once:
   `mkdir -p /courses/CS6180.202710/students/shinde.b/{recordleak,envs}`.
   `common.sh` refuses `/home` and `/scratch` for both, and an environment inside `RL_DURABLE`.
3. `mkdir -p logs && sbatch slurm/env_setup.sbatch` builds the conda env and runs the tests. It
   refuses an existing env. To rebuild after a dependency change, move the old one aside first
   (`mv $RL_ENV $RL_ENV.old`), and delete it once the new build passes.
4. `sbatch slurm/env_check.sbatch`: A100, bf16, and which GPUs the job sees against which it was
   given. Pinned to `a100@80g` (D-036); rerun after each maintenance window (next 2026-11-03).
   Both classes were measured on 2026-10-30.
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

## GPU jobs

Every GPU script requests `--gres=gpu:a100:1` with `--constraint=a100@80g` and calls
`require_single_gpu`; `tests/test_slurm.py` enforces both, so a new script cannot leave them out.

## Not yet written

`train.sbatch`, `eval.sbatch`, benchmark and pilot jobs. They wait for the training and
evaluation entry points.
