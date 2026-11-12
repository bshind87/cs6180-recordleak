# Explorer job scripts

Submit everything from the repo root on a login node; nothing here computes on the login node.

## First run

1. Copy the repo into `/home/shinde.b` through the transfer node. The GitHub repo is private and
   the cluster holds no GitHub credentials, by choice: deployment is one-way. From the laptop's
   repo root:
   `rsync -av --exclude .venv --exclude data --exclude logs ./ shinde.b@xfer.discovery.neu.edu:cs6180-recordleak/`
   `.git` is included, so jobs record the commit they ran. Re-run the same command after each
   commit; it never deletes anything on the cluster. Sync before submitting, not while jobs are
   queued: a queued job runs whatever code is there when it starts. `data/` is excluded; the
   blocklists travel separately (step 5).
2. `slurm/site.env` is committed with the course paths (D-033). Create the two directories once:
   `mkdir -p /courses/CS6180.202710/students/shinde.b/{recordleak,envs}`.
   `common.sh` refuses `/home` and `/scratch` for both, and an environment inside `RL_DURABLE`.
3. `mkdir -p logs && sbatch slurm/env_setup.sbatch` builds the conda env and runs the tests. It
   refuses an existing env. To rebuild after a dependency change, move the old one aside first
   (`mv /courses/CS6180.202710/students/shinde.b/envs/recordleak{,.old}`), and delete it once the
   new build passes. `$RL_ENV` and the other `RL_*` names exist only inside jobs, which source
   `slurm/site.env`; in a login shell, run `source slurm/site.env` from the repo root first.
4. `sbatch slurm/env_check.sbatch`: A100, bf16, and which GPUs the job sees against which it was
   given. Pinned to `a100@80g` (D-036); rerun after each maintenance window (next 2026-11-03).
   Both classes were measured on 2026-10-30.
5. Once the SSA file is in and `python -I scripts/fetch_blocklists.py` has been re-run locally, copy
   the lists (not the raw downloads):
   `rsync -av data/blocklists/{names.txt,places.txt,sources.json} shinde.b@xfer.discovery.neu.edu:/courses/CS6180.202710/students/shinde.b/recordleak/blocklists/`
   `canaries.sbatch` refuses until `sources.json` says `"complete": true`.
6. `sbatch slurm/canaries.sbatch configs/slice.toml`.
7. `seff <jobid>` after each job; record it in the plan's progress log during R0.

## Copy-off (2026-12-06, after compute ends)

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

## Tests on the cluster

`sbatch slurm/tests.sbatch` after every rsync. The pinned window-order test and the
kill-and-resume test prove something about Explorer only if they pass there too. Every training job
also checks the pinned order before reading a window.

## Not yet written

`eval.sbatch`, benchmark and pilot jobs. They wait for the evaluation entry points.
