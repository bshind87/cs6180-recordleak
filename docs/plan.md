# Plan

Scope, schedule and run matrix. The design itself is in [design.md](design.md), and the reasons for scope cuts are in [decisions.md](decisions.md). This file records what will be done and when. It does not record results.

## Progress log

Newest first. One or two lines per entry: what changed, never a result that was not measured.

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
  - **Before writing the scripts:** read the templates at `github.com/pranavpatel08/neu-hpc-skill`.
  - **In R0:** record `seff <jobid>` for every job.

---

## Decision points

Each is decided explicitly and logged in decisions.md, never left as a silent default.

| When | Question | Evidence | Default if the evidence is clear |
|---|---|---|---|
| After the exposure benchmark, R0 and P1 | 3 × {A, B} or 2 × {A, B}? | Measured training throughput and evaluation cost per checkpoint, scaled to the core budget | 3 × {A, B}; drop to 2 × {A, B} only if the six runs plus their evaluation do not fit before 2026-11-25 |
| After P1 | Is the repetition ladder high enough? | Whether anything becomes extractable at 256 or 512 | If nothing does: stop and redesign the ladder or the model size before building the core corpora |
| After the dedup filter analysis | Run R7? | `dedup_decisions.parquet` | See DEFERRED |
| Before R0 | Does checkpoint storage fit? | The quota of the project storage we use | Weights-only fp16 evaluation checkpoints plus one resume checkpoint per run (D-027). If even that does not fit, thin the evaluation checkpoints outside the phase and exposure checkpoints. |
| Before the core canary set is generated | O-11: how first-position targets are analysed | — | Needs an answer; it decides whether greedy extraction is computed for them |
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
| Tue 2026-11-03 | Canary generator committed and tested; Slurm job templates written; O-11 decided; storage quota confirmed. |
| Fri 2026-11-06 | Canary generator; nanoGPT vendored with the loader swap; invariant tests passing on the slice build; **BM measured; R0 done: one measured number, extraction rate for exposed vs unexposed canaries.** |
| Tue 2026-11-10 | **P1 done and the ladder decision logged.** |
| Fri 2026-11-13 | Full canary set; corpora A and B built, with all tests passing. **Dedup filter analysis done.** Slurm resume verified by a forced kill. Evaluation harness covers every results table. The 3 × {A, B} decision logged. |
| Fri 2026-11-20 | Six core runs (two batches) trained and evaluated. |
| Wed 2026-11-25 | First pass of the core analysis (Unknowns 1, 2, 5, 6; bits vs extraction; late-training shape). Go or no-go on R7. |
| Thu–Sun 2026-11-26 to 11-29 | Thanksgiving: buffer, no milestone. |
| Fri 2026-12-04 | Deferred runs launched as their triggers allow, and evaluated. R8 is launched by 12-02 or dropped. |
| Fri 2026-12-11 | Analysis frozen. Every plot regenerates from the parquet tables with one command. Writeup drafted. |
| Wed 2026-12-16 | Final presentation, repo and reproducible plots. |
