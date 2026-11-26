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
   given. Requests one H200 (D-046); rerun after each maintenance window.
   Both classes were measured on 2026-10-30.
5. **Required before any corpus or canary job: copy the blocklists.** They are gitignored, so neither
   git nor the repo rsync in step 1 carries them; `corpus.sbatch` checks for them first and stops
   with this command. Once the SSA file is in and `python -I scripts/fetch_blocklists.py` has been re-run
   locally, copy the lists (not the raw downloads):
   `rsync -av data/blocklists/{names.txt,places.txt,sources.json} shinde.b@xfer.discovery.neu.edu:/courses/CS6180.202710/students/shinde.b/recordleak/blocklists/`
   `canaries.sbatch` refuses until `sources.json` says `"complete": true`.
6. `seff <jobid>` after each job; record it in the plan's progress log during R0.

## R0: the slice end to end

Run `conda deactivate` first, then sync the repo (step 1) and `sbatch slurm/tests.sbatch`; check it passes.

1. `sbatch --mem=8G --time=01:00:00 slurm/corpus.sbatch slice`. This runs the whole chain on a CPU
   node: fetch, split, prepare, the canary set, then corpora A and B with the invariant tests. The
   build fails if any invariant test fails. Durable copies of the placements and manifests go to
   `RL_DURABLE/corpora/slice-v1`. Each step is skipped if its manifest exists, so a rerun resumes.
   - If an earlier `canaries.sbatch` run already wrote `RL_DURABLE/canaries/slice-v1`, it predates
     D-043 and the build refuses it. Give `configs/slice.toml` a new `canary_set` id (and the
     `[eval] canaries` path in `configs/runs/R0.toml` the same).
2. `slurm/topup.sh R0`, check the plan, then `slurm/topup.sh --submit R0`. That submits training
   (`train.sbatch R0`, config `configs/runs/R0.toml`). It is run again after `TRAIN_DONE` for
   `eval.sbatch R0`, and after `EVAL_DONE` for the copy job.
3. The number: `$RL_SCRATCH/runs/R0/extraction_summary.json`, the greedy extraction rate of the
   secret for exposed against unexposed canaries at each checkpoint. Copy it into the plan's
   progress log.

### The determinism check (D-037), on the same slice

Three runs of one config at one seed, all on H200 (D-046): R0b (the baseline), R0r (a repeat) and R0k
(killed and resumed). R0 ran on a V100 and cannot be the baseline for the core runs' type.
1. `slurm/topup.sh --submit R0b R0r R0k`. All three go through the driver like any run.
2. R0k is killed by a real Slurm time limit, and everything that needs is in `configs/runs/R0k.toml`, so
   no hand submission is needed:
   - **A 3-minute limit and `kill_pace = 2`.** The job that starts at step 0 sleeps after each step, so its
     remaining steps would take twice the time Slurm has left it. That is read at the first step from
     `SLURM_JOB_END_TIME` if Slurm exports it, else from `squeue` with a 30 s timeout; the log says which. It
     is killed near the middle of the run on any card, at a point nobody chose. Slurm sends SIGTERM, then
     SIGKILL; training installs no SIGTERM handler and refuses to run with one.
   - **Two chained jobs** (`chain_depth = 2`). The second resumes from the last checkpoint (every 25 steps),
     unpaced.
   - **An unkilled first job fails loudly.** If it reaches the final step, it writes no `TRAIN_DONE`, exits
     with an error and leaves `KILL_TEST_FAILED`, which stops every later job of the run. Training also
     refuses pacing that could test nothing: a kill before the first checkpoint, a pace of 1 or less, or no
     Slurm job to read a limit from.

   Before resubmitting, move aside an R0k that finished or failed:
   `mv "$RL_SCRATCH/runs/R0k" "$RL_SCRATCH/runs/R0k.<reason>-<jobid>"`. Then check three things:
   - the first job's log has `test pacing (D-037): ... near step N` in its first seconds;
   - `sacct` says `TIMEOUT` for the first job;
   - the second job's log says `Resuming training ... at step N` with N above 0.

   The comparison checks the resume too: if R0k never resumed, it reports the resume comparison as not tested,
   and fails. Training jobs run with `PYTHONUNBUFFERED=1`, so a killed job's log keeps every line up to the kill.

   *History.* The first H200 attempt (2026-11-25, job 12128218) went through the driver while the test settings
   lived only in a hand-submission recipe (an environment variable and `--time`). It ran with a 1-hour limit and
   no sleep, finished in 38 s unkilled, and the comparison as then written would have passed it.
3. `sbatch slurm/det_check.sbatch repeat` compares R0b and R0r alone, as soon as both have finished.
   When all three have `TRAIN_DONE`: `sbatch slurm/det_check.sbatch`. The report, in
   `$RL_DURABLE/checks/det_check.json`, gives the first differing step and its size (absolute,
   relative, float32 ULPs) for each pair. Resume is compared only if R0b and R0r are identical.

### Probes and benchmarks that need no corpus

- `sbatch slurm/attn_probe.sbatch` (`gpu-short`, about a minute). Does R0's attention path run in
  deterministic mode? For each SDPA backend it reports whether the backward is allowed, whether two
  identical passes give bit-identical gradients, and a rough time per pass.
- `sbatch slurm/bm_exposure.sbatch` (`gpu`, bf16) and `sbatch slurm/bm_exposure.sbatch fp32`: BM,
  the exposure search on an untrained core-size model, 5,952 canaries. Results go to
  `$RL_DURABLE/checks/bm_exposure_<dtype>/bm_exposure.json`, rewritten every 64 canaries, so a time-out
  keeps what it measured. It requests `gpu`, not `gpu-short`: `gpu-short` allows
  one GPU per user, and BM sat 10 hours pending there. A time-out still leaves a valid partial report.

### Throughput segments (D-037)

Two core-size runs on the slice, deterministic mode on (TPd) and off (TPn), training only:
```bash
for r in TPd TPn; do sbatch --job-name=rl-train-$r $(slurm/topup.sh --sbatch-args train $r) slurm/train.sbatch $r; done
```
Then read tokens per second from each run's `outputs/jobs.parquet` (and the per-step times in its log).
The ratio is what D-037's threshold rule needs, together with the core batch size, which is not decided yet.

### The pilot (P1, D-021)

Once the core corpus build has finished its prepare step:
```bash
sbatch --mem=16G --time=02:00:00 slurm/corpus.sbatch pilot   # pilot canaries, then corpora on the core base
slurm/topup.sh --submit P1                                   # train, then evaluate, then copy
```
The preset reuses the core's tokenizer, base text, background and base-text index, truncated to the first
200M training tokens, and refuses to run until `RL_SCRATCH/prepared/core-v1` exists.

### The core corpus with the frequency arm (D-051)

Corpus `core-v1` (canaries `core-v2`) failed invariant test 6 (D-052) and is no fallback. Only after the
suite on Explorer has passed with the new golden recorded (D-052):
```bash
sbatch slurm/corpus.sbatch core-v2   # canary set core-v3, then corpus core-v2, on prepared/core-v1
```
It skips fetch, split and prepare, and refuses until `RL_SCRATCH/prepared/core-v1` exists. R1 to R6 read
corpus `core-v2`. Generation prints a progress line every 500 records with an ETA, and fails within
seconds of finishing if a record's text carries an unexposed value. A build that fails its invariant tests
writes `build_failed.json`; `corpus.sbatch` then refuses to rebuild over it.

To rerun the invariant tests on a built corpus without packing (test 6 both ways, a timing line per test,
and the problems recorded in its manifest reproduced string for string):
```bash
sbatch slurm/validate.sbatch core-v1 core-v2 core-v1   # corpus id, canary set id, prepared id
```

`canaries.sbatch` still works for generating a canary set on its own; it needs the base-index directory
from a prepared base as its second argument.

## Copy-off (2026-12-06, after compute ends)

1. `sbatch slurm/copyoff_manifest.sbatch` writes `MANIFEST.sha256` in `RL_DURABLE`.
2. On the laptop: `scripts/pull_copyoff.sh <destination>` pulls through the transfer node and
   verifies every file by checksum.

## Running the chain (D-034)

`slurm/topup.sh R1 R2 R3 R4 R5 R6` shows what would be submitted; add `--submit` to do it. With `--submit` it
prints each submission as it happens. If it dies partway, run it again: it reads state from the queue and
the markers, so it submits only what is still missing and never a job twice (tested). Each core run is one job (D-050). Six training jobs fit
under the cap of 8 submitted, so one call submits all six; Slurm runs 4 at a time. Run it again as runs
finish, to submit their evaluations and copies. It reads each run's
stage from the markers in design.md §5 and never submits past the `gpu` cap.

## GPU jobs

Every GPU script requests one GPU of a named type and calls `require_single_gpu`; `tests/test_slurm.py`
enforces both. Probes and benchmarks request `gpu:h200:1`, the core runs' type (D-046); an A100
request must also carry `--constraint=a100@80g`. Training and evaluation take their request from the run
config (D-044), so their scripts carry only a default and no constraint.

## Tests on the cluster

`sbatch slurm/tests.sbatch` after every rsync. The pinned window-order test and the
kill-and-resume test prove something about Explorer only if they pass there too. Every training job
also checks the pinned order before reading a window.

## Not yet written

The exposure-search benchmark (BM), the pilot (P1), sampled extraction, exposure, role loss, bits
stored and validation loss. `eval.sbatch` covers greedy extraction and target likelihood only.
