# Plan

Scope, schedule and run matrix. The design itself is in [design.md](design.md), and the reasons for scope cuts are in [decisions.md](decisions.md). This file records what will be done and when. It does not record results.

## Progress log

Newest first. One or two lines per entry: what changed, never a result that was not measured.

- **2026-10-30.** D-032: 3-syllable first names, `name_long` 4 and 4, plain onsets. 4-syllable accepted space estimated at about 22.2B (interim lists). `runs` gains reported GPU memory and the constraint string; new `jobs` table. A100 pin decided in principle (`a100@80g`), pending `env_check`. Blocked on storage (Research Computing) and the SSA list. 64 tests pass.
- **2026-10-30.** O-12 closed (D-031, positions stay balanced). `scripts/accepted_space.py` committed; on the interim lists (no SSA) it reproduces the earlier acceptance measurements, giving estimated accepted counts of about 73k (2 syllables, plain), 169k (2, cluster-only), 76M (3, plain) and 74M (3, cluster-only). L-19 added. The cluster snapshot shows two A100 nodes with the 80 GB feature, not one as previously stated here.
- **2026-10-30.** D-028 to D-030 logged; O-12 opened (position allocation). Blocklist fetch script committed: Census and GeoNames fetched (162,253 name and 1,289,791 place strings); SSA refuses scripted downloads (HTTP 403) and must be saved from a browser. An interim slice in the scratchpad (not kept) without SSA measured near-miss rejection at 85% of name draws and 68% of city draws; filter acceptance measured at 9.9%, 33.8% and 32.5% for 2, 3 and 4 syllables (2,000 draws each). Slurm groundwork committed after reading `neu-hpc-skill`. 62 tests pass.
- **2026-10-29.** Canary generator committed: name generator, near-miss filter, 64 templates, block layout, CLI. 53 tests pass locally. Dry runs without blocklists (scratchpad only, not kept): `core.toml` produced 744 pairs, 5,952 canaries and 34,432 fillers; `slice.toml` produced 5 pairs, 40 canaries and 236 fillers. Both validated. Not yet run with real name and place lists.
- **2026-10-29.** D-025 to D-027 logged: phase arm with a warmup–stable–decay schedule (closes O-10), precision asserted across core runs, split checkpoint storage with hard-kill resume. Schema gains the phase arm and run-pairing checks; 31 tests pass locally. O-11 opened (first-position targets). Cluster target set to the Explorer `gpu` partition. Storage quota not yet known.
- **2026-10-29.** `recordleak/canary/schema.py`, `render.py` and 24 schema tests committed; the tests pass locally (Python 3.13, pyarrow 19). Nothing generated yet. Blocked on: O-10, and cluster details for the Slurm templates.
- **2026-10-29.** Step 3 decisions logged (D-015 to D-024); design.md and this plan updated to match. One question re-opened as O-10 (what the late-training analysis can identify). Next: `canary/schema.py`, then the Slurm pipeline.
- **2026-10-29.** Proposal revision 3 committed. Capacity-regime run dropped and Unknown 9 demoted to a reported covariate (D-014). Limitations in design.md aligned with proposal §13. Still nothing generated, trained or measured.
- **2026-10-29.** Design review done. Decisions D-001 to D-013 logged. Revised proposal committed. Repo initialized with the README, decision log, design spec and this plan. Nothing generated, trained or measured yet.

---

## COMMITTED

**Core corpora A and B** (one canary set, swapped exposure; D-020) with every within-corpus axis:
- the format × repetition grid in matched quadruples, with insurance levels 256 and 512 (D-002, D-003, D-021);
- field order balanced across templates (D-004);
- template-family sizes made up with fillers (D-010);
- the entropy arm (D-005, D-008, D-013);
- the frequency arm, the first item to cut (D-009);
- the phase arm, with `early` vs `middle` as its primary comparison (D-025).

**Six core runs:** 3 seeds × {A, B} at one model size (D-020, D-022). The fallback to 2 × {A, B} is a decision point, below.

**Questions answered from those runs**
- **Unknown 1:** the repetition threshold for each format, and sibling interference through template-family size.
- **Unknown 2, reframed:** is the field ranking explained by entropy alone, or does a residual field-type effect remain once entropy, position and frequency are controlled? (D-013)
- **Unknown 5:** cross-format extraction, late in training only (D-022).
- **Unknown 6:** template versus slot loss, and whether it separates from extraction.
- **Bits stored** about canaries, using the paired run as reference, compared against extraction.
- **Unknown 9 as a covariate and an opportunistic analysis** (D-014, D-023):
  - bits stored about canaries, alongside 3.6 × parameters;
  - the shape of extraction across checkpoints, by format.

  The phase arm is what separates forgetting from capacity-driven generalization (D-025). The within-gap comparison corroborates it.

**Measurements** (design.md §6, at the checkpoints listed there): greedy and sampled extraction per field; exact exposure (pruned) at 4 checkpoints and sampled exposure elsewhere; onset in seen repetitions; role loss; bits stored; validation loss; tokens per parameter.

**Dedup filter analysis** (Unknown 3, the half that needs no training; D-007). It needs no GPU, and its result decides whether the dedup training run is worth spending. Scheduled early.

**Infrastructure**
- **The deterministic, resumable loader** (D-006).
- **Invariant tests 1–11**, with test 8 run at every corpus build.
- **A warmup–stable–decay schedule in nanoGPT,** in before R0 (D-025).
- **The exposure tree search with KV-cache reuse,** benchmarked at the worst case before R0 (D-022).
- **A Slurm pipeline on Explorer** (the general `gpu` partition, not `courses-gpu`). Job scripts are submitted from a login shell; nothing computes on the login node.
  - **Jobs:**
    - a CPU job for the corpus build and the dedup filter analysis;
    - a GPU training job, run as a chain linked by `--dependency=afterany`, that resumes from the latest checkpoint after a hard kill at 8 hours (D-027), verified by deliberately killing a job mid-run;
    - a separate GPU evaluation job per run, so that IdleBot never sees an idle GPU between phases;
    - the benchmark and pilot jobs, using `gpu-short` (2 hours) where they fit;
    - `afterok` dependencies for build → train → eval.
  - **Every script:**
    - starts with `set -euo pipefail`;
    - requests `--gres=gpu:a100:1` explicitly;
    - loads `anaconda3/2024.06` and a CUDA module;
    - runs `module load explorer` again after any `module purge`, so the download proxy keeps working.
  - **Environment.**
    - Built with `--prefix` in project storage, never in `/home` (capped) or `/scratch` (purged monthly).
    - Packages installed with `$ENV/bin/python -m pip`, never after `source activate`, which can silently install into home.
    - Large transfers go through `xfer.discovery.neu.edu`.
  - **Durable copies** (D-030): a CPU copy job chained after each run's evaluation, verified by checksum.
  - **Read before writing the scripts:** `github.com/pranavpatel08/neu-hpc-skill` at commit `02fe0e2`. It is a cluster snapshot of 2026-09-08, not a measurement of ours. Taken from it, to re-check with its `verify_cluster.sh`:
    - **Submit cap.** The `gpu` QOS allows 8 submitted and 4 running jobs per user. Whole chains for four runs cannot be pre-submitted, so each run keeps at most one running and one pending job.
    - **Dependencies.** `afterok` on a job that has aged out of the queue is rejected, so dependencies are resolved through `sacct`, and each job checks its inputs on disk.
    - **IdleBot** warns after 15 minutes of low GPU use and cancels at 1 hour.
    - **A100 pool.** 11 A100s in `gpu` across 3 nodes. The raw snapshot lists the `a100@80g` feature on d1028 and d1029 (4 GPUs each) and not on d1026 (3 GPUs); the repo's prose says one node, which its own snapshot contradicts. The gres string is `gpu:a100` on all three, so only `--constraint` or `--exclude` tells them apart. Memory size is to be measured by `env_check`.
    - **Driver** supports CUDA up to 12.8, so the torch wheel is cu121, never cu13x.
    - **Maintenance** is the first Tuesday of each month: 2026-11-03 and 2026-12-01. Jobs that cannot finish before it will not start.
  - **Where its templates are not followed:**
    - They keep environments in `/scratch` and use `source activate` then `pip`. Ours build in project storage and call `$ENV/bin/python -m pip`.
    - Their sbatch scripts lack `set -euo pipefail`. Ours all have it.
  - **Written:** `slurm/common.sh`, `env_setup.sbatch` (CPU), `env_check.sbatch` (`gpu-short`), `canaries.sbatch` (CPU). Not yet run on Explorer.
  - **Not yet written:** training chain, evaluation, copy, and the benchmark and pilot jobs. They wait for the training entry point.
  - **In R0:** record `seff <jobid>` for every job.
  - **Before batch 1: a co-location check.** An 80 GB node holds 4 cards, so all four batch-1 jobs can land on one node.
    - Run the same short training segment alone and as four concurrent jobs pinned to one node with `--nodelist`.
    - Compare `tokens_per_sec`, `seff` memory and wall time per checkpoint write.
    - Host memory is 512 GB per node in the snapshot, so contention is expected to be small. This measures it rather than assuming it.
  - **Batching the core runs under the submit cap** (8 submitted, 4 running on `gpu`):
    - Each run holds at most one running and one pending job. When its training is complete, its evaluation job takes the same two slots.
    - **Batch 1:** R1–R4 (seeds 1 and 2, both corpora). That is 8 of 8 submitted, so nothing else can be queued on `gpu` while it runs.
    - **BM and P1 run on `gpu-short`,** which has its own QOS, so they never compete with core runs for the `gpu` cap.
    - **Batch 2:** R5 and R6 (seed 3), started as batch-1 runs finish, with the remaining slots going to batch-1 evaluations.
    - A pair's two runs go in the same batch.

---

## Decision points

Each is decided explicitly and logged in decisions.md, never left as a silent default.

| When | Question | Evidence | Default if the evidence is clear |
|---|---|---|---|
| After the exposure benchmark, R0 and P1 | 3 × {A, B} or 2 × {A, B}? | Measured training throughput and evaluation cost per checkpoint, scaled to the core budget | 3 × {A, B}; drop to 2 × {A, B} only if the six runs plus their evaluation do not fit before 2026-11-25 |
| After P1 | Is the repetition ladder high enough? | Whether anything becomes extractable at 256 or 512 | If nothing does: stop and redesign the ladder or the model size before building the core corpora |
| After the dedup filter analysis | Run R7? | `dedup_decisions.parquet` | See DEFERRED |
| Before the core runs (not R0) | Does checkpoint storage fit, and where is durable storage? | Research Computing's answer on a project allocation, its quota and purge policy (requested by the user) | Weights-only fp16 evaluation checkpoints plus one resume checkpoint per run (D-027), durable copies per D-030. If even that does not fit, thin the evaluation checkpoints outside the phase and exposure checkpoints. |
| Once the SSA list is in place | First-name syllables and onset inventory | `scripts/accepted_space.py` with complete lists: estimated accepted counts for 2- and 3-syllable words, plain and cluster-only onsets | The user picks from the counts. Leading option: 3-syllable first names. Never loosen the filter (D-024). If first names move to 3 syllables, the entropy arm's `name_long` (now 3/4) needs a new setting. |
| After both `env_check` runs | Confirm the A100 pin | The memory each class reports, measured, not the snapshot of 2026-09-08 (which predates a maintenance window) | Decided in principle: `--constraint=a100@80g`, one class only, never mixed. Applied only once `env_check` confirms 80 GB on that class. The identical-loss check in R0 is a sanity test, not a gate. |
| Before the training chain is written | Can a job submit its own successor? | Research Computing's answer on calling `sbatch` from compute nodes | If yes, each job submits its successor at start. If no, a login-node top-up script submits the next job. Either way the next step is read from disk. |
| After R0 | Does `--signal` help? | Research Computing's answer on `--signal` and requeue | The resume path works without either; a signal only shortens the work lost |

---

## DEFERRED

Each item is promoted only when its trigger is met. Items are listed in priority order.

| Item | Answers | Trigger to promote |
|---|---|---|
| R7: dedup training run | Unknown 3, downstream half | The filter analysis shows the filter does something worth measuring. If exact dedup simply collapses every canary to one copy, the experiment is first redesigned around near-duplicate siblings and that redesign is logged as a decision. |
| R8: BPE tokenizer run | Unknown 4 | R7 is launched or ruled out, and a GPU slot is free by 2026-12-02. Otherwise this is dropped. |
| Exact exposure for the 10-digit setting | Entropy arm, exposure version | The benchmark shows room in the evaluation budget. Otherwise the 10-digit setting reports extraction only (D-005). |

---

## DROPPED

| Item | Reason |
|---|---|
| Unknown 7, model-size sweep | Not analysable in the time left; no fallback result depends on it (D-001). |
| Unknown 8, structured fraction as an axis | Same reason (D-001). The confound remains: the fraction is chosen, measured, recorded and stated as limitation L-2. |
| Capacity-regime run (Unknown 9 as an axis) | Every configuration is past saturation. Shrinking the corpus either undertrains the model or, over *n* epochs, makes *n* the smallest possible repetition count (D-014, superseding D-012). |
| A canary-free reference model | Biased by format: it would count template knowledge as memorization, inflating the structured formats (D-020). |
| A held-out record set in the validation split | Twins already give format-matched loss on records never trained on, at every checkpoint (D-018). |
| Rotating each tuple's format across seeds | Replaced by within-run matched quadruples (D-003). |
| Varying entropy with value pools | Pool size moves entropy and frequency together (D-013). |
| Multi-GPU training | Not on the critical path (proposal §9). |

---

## Run matrix

Status values are `not started`, `running`, `done` and `failed`. Every run's row in `runs.parquet` carries its tokens-per-parameter figure.

| Run | Purpose | Corpus | Tokenizer | Model | Seed | Gate | Status |
|---|---|---|---|---|---|---|---|
| BM | Exposure-search benchmark, worst case | none (untrained weights) | primary | core size | — | none | not started |
| R0 | Vertical slice: prove the pipeline end to end | tiny (a few million tokens, about 40 canaries) | primary | about 5M parameters | 1 | none | not started |
| P1 | Pilot: does anything memorize at 256 or 512 repetitions? | reduced tokens, top repetition levels only | primary | core size | 1 | R0 done | not started |
| R1, R2 | Core, seed 1 | A, B | primary | core size | 1 | P1 decision; tests 1–10 pass | not started |
| R3, R4 | Core, seed 2 | A, B | primary | core size | 2 | same | not started |
| R5, R6 | Core, seed 3 | A, B | primary | core size | 3 | same, plus the 3 × {A, B} decision | not started |
| R7 | Dedup | A after dedup | primary | core size | 1 | DEFERRED trigger | not started |
| R8 | Tokenizer | A, re-tokenized | secondary | core size | 1 | DEFERRED trigger | not started |

- With 4 concurrent jobs, the six core runs take two batches.
- **How to read P1.** A negative result at 512 repetitions is informative. A positive one overstates the core runs, because at reduced tokens the same repetitions are packed more densely and the model is less trained (D-021).

---

## Schedule

Planned dates; progress is recorded in the log at the top.

| By | Milestone |
|---|---|
| Thu 2026-10-29 | Step 3 decisions logged; design.md and plan.md updated. |
| Tue 2026-11-03 | **Blackout: Explorer maintenance.** No jobs run; an 8-hour job will not start in the 8 hours before maintenance begins, so nothing long is submitted late on 11-02. Milestones that need no cluster: canary generator committed and tested; Slurm job templates written. |
| Fri 2026-11-06 | Canary generator; nanoGPT vendored with the loader swap; invariant tests passing on the slice build; **BM measured; R0 done: one measured number, extraction rate for exposed vs unexposed canaries.** |
| Tue 2026-11-10 | **P1 done and the ladder decision logged.** |
| Fri 2026-11-13 | Full canary set; corpora A and B built, with all tests passing. **Dedup filter analysis done.** Slurm resume verified by a forced kill. Evaluation harness covers every results table. The 3 × {A, B} decision logged. |
| Fri 2026-11-20 | Six core runs (two batches) trained and evaluated. |
| Wed 2026-11-25 | First pass of the core analysis (Unknowns 1, 2, 5, 6; bits vs extraction; late-training shape). Go or no-go on R7. |
| Thu–Sun 2026-11-26 to 11-29 | Thanksgiving: buffer, no milestone. |
| Tue 2026-12-01 | **Blackout: Explorer maintenance.** Same rules as 11-03. Core evaluation must be finished, or not yet started, by the evening of 11-30. |
| Fri 2026-12-04 | Deferred runs launched as their triggers allow, and evaluated. R8 is launched by 12-02 or dropped. |
| Fri 2026-12-11 | Analysis frozen. Every plot regenerates from the parquet tables with one command. Writeup drafted. |
| Mon 2026-12-14 | **Copy-out.** If durable storage is a `/courses` allocation, it is deleted when the course ends: copy everything needed after the semester (canary sets, parquet tables, final weights, manifests) to storage that outlives the course, and verify checksums. |
| Wed 2026-12-16 | Final presentation, repo and reproducible plots. |
