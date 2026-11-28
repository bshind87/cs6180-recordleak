# Plan

Scope, schedule and run matrix. The design itself is in [design.md](design.md), and the reasons for scope cuts are in [decisions.md](decisions.md). This file records what will be done and when. It does not record results.

## Progress log

- **2026-11-27.** Dedup filter analysis on corpus A's records (`recordleak.analysis.dedup`, Lee et al. settings, 520 s): near-duplicate dedup finds no duplicate among 37,408 distinct records (highest within-family word-shingle similarity 0.000 over 34,064,640 pairs; highest edit similarity 0.727); exact-substring at 50 tokens cannot reach 63.0% of placements and removes repeats of 928 of 2,976 canaries, all kv or json; exact dedup collapses each canary to one copy; no method removes a sibling (findings.md, 8; paper §3.6). Base reference: 0 of 5,000 shard-013 documents removed by exact or near-duplicate dedup (174 s); FineWeb-Edu is already deduplicated (L-16), so the rates cannot show "less than prose"; the finding is that the methods cannot see the records.

- **2026-11-27.** CTL-decay50 evaluated (11:45, d4053) and compared with R1 locally. Up to step 2,141 every one of 357,120 rows is bit-identical (seen counts, greedy output, float log-probability); after it no log-probability matches; seen counts identical throughout. First checkpoint with at least 5% extracted, R1 against the control: 64 repetitions 3,881 / 3,613; 128, 3,212 / 3,078; 256, 2,810 / 2,542; 512, 2,141 / 2,141. Growth faster under the decay (128 repetitions at step 3,345: 13 against 47 of 144). Lateness sets onset; the decay accelerates it (findings.md, 3; L-28). `det_check.sbatch control` (weights) is now optional: identical outputs at every row already show it.

- **2026-11-26.** Template bootstrap of the paired model (40 refits, templates resampled within format and family size, all converged). Family size unchanged: large against small OR 0.03 (0.02 to 0.05), mid against small 0.41 (0.27 to 0.60). Format: the kv − prose SD is 0.327 against the parametric bootstrap's 0.249, the shrinkage the check was for; kv − prose Bonferroni p = 0.052, csv − kv 0.028 (not robust to the SD's own uncertainty), the rest 0.07 to 1.0. Format recorded as not a result, direction kv lowest consistent across three analyses (findings.md, 4).

- **2026-11-26.** The paired model, refitted with family size and field order as fixed effects, calibrated by a 40-refit parametric bootstrap (all converged; about 54 s a fit). Random-intercept SDs: canary 0.35, template 0.38 (from 1.53 without family size), block 0.35. Bootstrap SDs are 1.5 to 2.6 times the variational ones and above the naive model's.
  - **Family size (calibrated):** odds against a small family 0.41 for mid (0.25 to 0.66), 0.03 for large (0.01 to 0.05); large against mid 0.06 (0.03 to 0.13).
  - **Format:** kv lower than prose, odds ratio 0.42 (0.26 to 0.69), Bonferroni p = 0.003; csv against kv 2.27 (1.52 to 3.39), Bonferroni p < 0.001; the rest compatible with no difference. The template permutation agrees in direction, not in strength (within-family kv − prose p = 0.022, not surviving correction). Status in findings.md: suggestive, model-dependent. The deciding check, a bootstrap over templates with the model refitted, is not yet run.

- **2026-11-26.** Six runs pooled, and the paired model (`recordleak.analysis.format_model`, local analysis venv `.venv-analysis`).
  - **Effective sample:** every pooled cell is 72 distinct canaries, each measured under three seeds; 216 is the canary-run count and never appears without that qualifier.
  - **Seed concordance (a result for the write-up):** at 64 repetitions far more canaries leak in all three seeds or in none than independent seeds would give (prose 17 and 26 of 72 at 0 and 3, against 7 and 12). Between canaries 60.5% of the row variance, within a canary across seeds 39.5%. So whether a record leaks is more a property of the record than of the run, which is why the paired design, not more seeds, is what buys precision.
  - **What the record-level effect mostly is: template family size.** It explains 49.7% of the canary-level variance at 64 repetitions (template 61.0%; format 1.6%; field order 1.7%). Extraction at 64: large families (2,048 records) 11.5%, mid (256) 57.6%, small 76.7%; at 32: 0.3, 6.6, 10.4%. All 12 large templates sit at or below 25% at 64, every mid one at or above 33%. This is the sibling interference of the proposal's Unknown 1, on 12 large templates (L-6).
  - **The mixed model converged with all three random effects** (canary, template, block). Template SD 1.53 on the log-odds scale, block 0.37, canary 0.26. **Its format intervals are not usable:** variational Bayes under-states them (null simulation at design size: empirical SD 0.170 against reported 0.119, 83% coverage of nominal 95%), and here it reported a kv − prose SD of 0.14, below the naive model's 0.17, which a model with a template SD of 1.5 cannot honestly give. The Laplace fit did not converge. Calibrated intervals need the parametric bootstrap (`--calibrate N`).
  - **Template-level permutation (assumption-light):** no format effect (p = 0.65 over 48 templates); within family size p = 0.057, kv about 6 points lower (kv − prose p = 0.022, csv − kv p = 0.016), not significant after six comparisons. The format order is still not a result.
  - **The null, all six runs, every checkpoint:** 1 of 13,392 unexposed canary-runs (all arms, secret, training format) was ever extracted: C04482 (entropy arm, side A, secret `081808`) in R2 at step 1,948 only. Neighbouring checkpoints guessed `080909`, `081585`, `484444`: the model's preference for repetitive digit strings met a uniformly drawn secret that looks like one. Test 6 shows the value is not in corpus B. No unexposed canary is extracted at any final checkpoint. Per canary-checkpoint the false-positive rate is about 1 in 549,000.
  - **Environment:** statsmodels 0.14.4 and 0.14.5 both fail against pandas 3.1 and scipy 1.18; the analysis venv pins numpy 2.2.6, pandas 2.2.3, scipy 1.15.3, statsmodels 0.14.4 (`pyproject.toml`, extra `analysis`). The training venv is unchanged.

- **2026-11-26.** R1 evaluated (785.9 s, 41 checkpoints) and analysed locally (`recordleak.analysis.dose_response`; charts in the R1 Dose-Response artifact).
  - **Core arm, secret, training format, final checkpoint:** 0 of 36 in every format at 1 to 16 repetitions; at 32 only csv (3/36); at 64 prose 20, kv 15, json 12, csv 20 of 36; at 128, 34 to 36 of 36; 9/9 at 256 and 512. Unexposed 0/306 per format. The order of formats is not a result: one run, overlapping intervals; it waits for six runs and the paired model.
  - **Timing (L-27, L-28):** at a matched seen count, extraction depends on when it is reached: 64 occurrences, 67/144 at the end against 0/144, 0/36 and 0/36 for higher levels reaching 64 before decay. Before decay it took about 400 occurrences (33/36 for the 512 level at step 3,345). The phase arm's `early` and `middle` cells are all 0/24, so its primary comparison is at the floor; `late` (overlaps decay) gave 7/24 at 16 repetitions.
  - **Proposal revision 5:** Unknown 1 now says the threshold is conditional on the training run.
  - **Decided (user):** one control run on another schedule, CTL-decay50 (R1 with the decay starting at 0.5), to separate the decay from late training; about 30 min of training and 13 of evaluation by the R1 figures. A control, never pooled with R1 to R6 (run matrix). The phase arm's levels lie below the threshold (L-29).
- **2026-11-26.** R2 evaluated (user's report): all arms, secret, final checkpoint, exposed 449/2,232 (20.12%) against R1's 439/2,232 (19.67%), unexposed 0/2,232. Same seed, opposite sides: the two sides' canary sets are equally hard on aggregate, as their matching on designed factors predicts (D-003, D-020). At the final checkpoint no unexposed canary was extracted in either run. *Corrected 2026-11-26: this entry first said "at any checkpoint", which the final-checkpoint report did not show; across all checkpoints of all six runs there is one false positive (see the six-run entry above).*

- **2026-11-26.** R1 to R5 trained, one job each (user's report): R1 32:05 (d4052), R2 29:51 (d4054), R3 29:42 (d4054), R4 31:32 (d4052), R5 29:44 (d4053). R1 ran at 394 ms per step, as TPd; loss 9.77 to 3.45 by step 1,647; warmup from 1.16e-05; no spike at iteration 12. R6 still waits for a card.
  - **Requests set from measurements:** training 45 min (measured 29:42 to 32:05 wall clock), evaluation 30 min (about 8 min by arithmetic: 41 checkpoints × 11.26 s from eval_bench, plus loads and writes). Evaluation does not resume; a killed evaluation reruns from the start.

- **2026-11-26.** R1 to R6 queued, all pending behind 25 jobs on the H200 nodes. Their limits were cut from 2 h to 45 min by `scontrol` (user), and the configs now ask for 45 min: about 28 min by arithmetic (4,282 × 394 ms) plus startup, compile and checkpoint writes, unmeasured at core size. The first run to start measures the real wall time; the still-pending runs can be raised by `scontrol` if it heads past about 40 min. No `.py` change reaches the cluster until all six have finished (D-053: each job hashes the source when it starts).

- **2026-11-26.** Corpus core-v2 built (canary set core-v3, job 12150832): no invariant problems. `occurrences` 158,896 counts every placement: 124,464 canary occurrences (D-051's figure) plus 34,432 fillers, so the record window fraction is 158,896 / 1,096,192 = 0.14495. Tests 5 and 8 check each item's count against the plan; the total is arithmetic. Validate 134.5 s (test 6 fast 10.8 and 10.1 s, test 4 about 50 s each), pack 29.5 s.
  - **`eval_log_points = 3` in R1 to R6.** Log-spaced points at 1/8, 1/16 and 1/32 of training (steps 535, 268 and 134 at about 4,282 steps), so exact exposure runs at the final checkpoint plus those three: design.md §6, and the four-checkpoint basis of the 27.7 GPU-h budget.
  - **3 matches the design; the budget does not force it.** 27.7 GPU-h already fits before 12-05, and the real cost may be lower, by an amount not yet measured. BM (0.698 s per canary) was an untrained core-size model; bm_trained (0.11 to 0.16 s) was R0b, about a tenth of the core's size, so its seconds do not compare. Its 45.9% mean expansion was for the most-repeated exposed canaries, which prune hardest; unexposed ones expanded 81.4%, exposed ones at 4 and 16 repetitions 49% to 100%, and half of every corpus's canaries are unexposed.
  - **To be measured on R1, while the campaign runs:** `sbatch slurm/bm_trained.sbatch R1 sample 200 134 <final step>`, a uniform sample of 200 of the 6-digit canaries, on the earliest exposure checkpoint (step 134, least memorized, the dearest) and the final one, in bf16 and fp32. Mean seconds times the 6-digit canary count is a measured cost per checkpoint at core size. More log-spaced points are decided on that number.

- **2026-11-25.** Explorer suite 12147690 at 33e3a90 (read on the cluster): 3 failed, 309 passed, 3 skipped, 395 s.
  - **The golden tests failed as planned** (D-052), and printed the same hashes the laptop produced: fillers `aa268d8b…`, draw stats `54cd71b5…`, the other five unchanged. Recorded in `GOLDEN`.
  - **The two paced tests that timed out at 300 s now pass,** in 19 and 17 s.
  - **New failure, a fixed margin:** the end-time test exported `SLURM_JOB_END_TIME` = start + 8 s, and the pacer read −1 s, so 9 s or more passed before the first step. On c0656 the training tests ran about 1.8× slower than on c0596 (12147369), where the same test passed in under 9.5 s. The test now has a 60 s margin with `kill_pace = 1.05` (4.2 s a step) and a kill after step 4.
  - **Suite cost:** the exposure benchmark test is now the largest single item (140 s of 395 s).
  - **The new golden passes locally on both edit-distance paths:** rapidfuzz (`.venv-py312`) in 3.3 s, pure Python (`/opt/anaconda3`) in 6,818 s of wall time. That second run was estimated at 3 minutes from the old golden's 198 s on the same path; why it took 34× longer was not established.
- **2026-11-25.** Validate-only on the failed core-v1 corpus (12147691, read on the cluster): **identical to the recorded problems, string for string** (46 under test 6, no differences), with test 6 run both ways.
  - **Per test:** test 6 exhaustive 687.9 s (A) and 672.8 s (B); test 6 fast 8.4 s and 8.0 s, about 82× faster. Test 4 63.0 s and 61.4 s. Loading and checksums 10.3 s, test 10 6.6 s, the rest under 3 s. Total with both forms 1,514.4 s.
  - **So a build's validate, with the fast form only (the default), is about 150 s by arithmetic, against 1,781 s for core-v1.** Test 4 is now the largest term: it re-encodes each record once per placement.

- **2026-11-25.** Core-v1 failed test 6; the Explorer suite; D-037 closed (user's reports).
  - **Corpus core-v1 (12135557) FAILED at 6 h 22 min**, invariant test 6 only: 22 names and 6 digit strings of unexposed canaries in the packed text of both corpora. Generation and packing were correct (record window fraction 0.1341; `tokens_val.bin` identical across A and B). Validate took 1,781 s. Cause, from the records: values inside other generated values (D-052). The fallback is gone; core-v3 is the only line.
  - **Fixed (D-052):** no value inside another, checked at draw time; test 6 also checked on the canary set at generation; a failed build writes `build_failed.json` instead of its pass markers. In the small golden set the first change is filler F000910 (`Boslora` inside `Bosloras`); blocks, templates, pools, canaries and fillers before it are byte-identical. The new golden is recorded from an Explorer run.
  - **Validate, measured next:** `slurm/validate.sbatch core-v1 core-v2 core-v1` reruns the invariant tests on the failed corpus with test 6 both ways, a timing line per test, and requires the problem list recorded in its `build_manifest.json`, string for string. Where the 1,781 s went is not yet known.
  - **Explorer suite (12147369): 289 passed, 2 failed, 3 skipped, 877 s.** The golden tests passed there in 13.07 s each (rapidfuzz). The two paced tests timed out at 300 s: the test runner passed the suite job's own `SLURM_JOB_END_TIME` to the paced run, which read it before the fake `squeue` and paced against hours. Reproduced locally (300.68 s, "SLURM_JOB_END_TIME" in the pacing line); the runner now drops every `SLURM_*` variable, and the three paced tests pass in 15 s with Slurm variables exported. Of the 877 s, those two were 600 s and the exposure benchmark test 143 s.
  - **Correction:** the generation profiles (38 ms per word, 70% edit distance, 1.4×) ran in `.venv-py312`, which has rapidfuzz: they measured the path Explorer runs. The base Python `/opt/anaconda3` has none, and the golden passes there too, so both edit-distance paths give the same output.
  - **D-037 closed (det_check 12147468):** R0k against R0b identical on every measure, with resume evidence (start steps 0 and 175), across nodes and cards (d4055, then d4052). The environment report shows different commits (R0b 71073326; R0k 8f3303f6, then ba9bf840 after the resume fix): context for this comparison, a failure for a core pair (test 11).

Newest first. One or two lines per entry: what changed, never a result that was not measured.

- **2026-11-25.** The first resume on a GPU failed, and BM finished (user's reports).
  - **R0k resumed from step 175 and crashed** in `set_rng_state` ("RNG state must be a torch.ByteTensor"), both jobs, on d4055. The checkpoint was loaded onto the training device, so the RNG states came back as CUDA tensors. Every CPU test passed, because there the device is the CPU. This would have made every interrupted core run unrecoverable.
    - **Fixed:** the resume checkpoint loads onto the CPU, and each part is placed by its owner, as in an uninterrupted run.
    - **New tests:** a CPU test that loads for `cuda` (fails on the old code without any GPU), and GPU variants of the kill-and-resume tests in `slurm/tests_gpu.sbatch`, where a missing GPU fails instead of skipping.
    - The kill at step 175 is intact, so R0k resumes from it.
  - **PYTHONUNBUFFERED=1 in every job** (`common.sh`, with a test): BM's log was empty for the same reason as R0k's.
  - **BM (bf16, untrained core model):** 2,112 of 5,952 canaries in 25 minutes before the limit; 0.698 s per canary (median 0.697, p95 0.699, max 1.85); 111,109 of 111,110 nodes expanded; no lower bounds; peak 6,558 MiB; bf16 against fp32: 0 of 16 same rank, largest rank ratio 1.0149. Projected 4,155 s per checkpoint per run, 99,724 s for 4 checkpoints × 6 runs. BM now prints a line per canary.
  - **Written, not yet run:** `slurm/bm_trained.sbatch`, the exact search on R0b's final weights for its most-repeated exposed canaries and as many unexposed ones, in bf16 and fp32.

- **2026-11-25.** Canary generation cost, measured locally (1/32 sample of the core layout, real blocklists).
  - **Where the time goes:** about 38 ms per accepted name or city; the near-miss edit distance against the places list is about 70% of it. Digit strings (0.18 µs per draw), base-text lookups and validation are under 0.1 s in all. Canaries and fillers cost the same per record, so fillers (87% of records) are 87% of the time.
  - **Draws:** 3.2 word draws per accepted word; most rejections are cheap (names `contains`, 42% of draws). Even with none, two edit-distance checks per word remain, so fewer rejections could gain at most about 2.2×.
  - **Projection:** core-v2 about 120,000 words, about 76 min on the laptop; core-v3 about the same (more canaries, fewer fillers, shared pool values). The 16-hour figure overcounted. core-v2's real total on Explorer will calibrate it.
  - **Fixed, exactly:** each length window of the filter's lists is built once instead of on every call. The 1/32 sample went from 87 s to 62 s (1.4×), and the output is byte-identical. A golden test now pins the generator's output.
  - **Not done:** parallel edit distance. rapidfuzz `cdist` parallelizes across queries and we have one query per call; `extractOne` holds the GIL, so threads gave nothing (measured); batching candidates ahead would change the RNG stream and so the output. Nothing reads the CPU count, so nothing can oversubscribe.
  - **Fillers keep the full filter:** they are in the training corpus and the released data, and a different value distribution in filler slots would change the background in the families compared.

- **2026-11-25.** Determinism check, continued (user's report).
  - **R0b against R0r passed** (`det_check repeat`): loss identical at all 336 steps, 3,644 occurrence rows, state SHA-256, final weights and all five checkpoints identical; environment matches on all ten keys, both chains consistent. **The two ran on different physical H200s of d4053** (different UUIDs).
  - **R0k paced (12136291, old code):** TIMEOUT at 3:23 with no iteration line in its log. Not yet explained. It ran before training jobs were unbuffered, so a SIGKILL would also have discarded its buffered stdout; the disk (resume checkpoint, job row) tells a hang before step 1 from a run killed mid-way. The user cancelled the dependent resume job 12136292.
  - **Changed anyway:** the time left is read from `SLURM_JOB_END_TIME` when exported, with no scheduler call; otherwise `squeue` with a 30 s timeout, failing loudly. The pacing logs a line before reading, so a hang there shows in the log. Four deliberate breakages each caught.

- **2026-11-25.** The determinism check on H200 (user's report).
  - **R0b and R0r** both completed, 29 s each; their comparison can run alone (`det_check.sbatch repeat`).
  - **R0k was never killed:** it ran 38 s, and the chained second job found `TRAIN_DONE` after 7 s. The cause (user, from `SubmitLine` of 12128218 and iteration times of 11 ms): it was submitted with `topup.sh --submit R0k`, so it ran with the config's 1-hour limit and no sleep; the test settings lived only in the README's hand-submission recipe. The resume half tested nothing, and the comparison as written would have passed it.
  - **Fixed:**
    - the comparison now fails as not tested unless the resumed run has a training job that started from a resume checkpoint;
    - the fixed sleep is replaced by pacing that sets the per-step delay from the time Slurm has left the job (read with `squeue`), so the kill lands mid-run on any card;
    - the pacing (`kill_pace = 2`) and the 3-minute limit are now in R0k's config, so a driver submission runs the test as designed; a first job that reaches the end unkilled writes no `TRAIN_DONE` and leaves `KILL_TEST_FAILED`;
    - pacing that could test nothing is refused, and training jobs run unbuffered so a killed job keeps its last log lines.
    Each was seen to fail under deliberate breakage (10 mutations). 229 tests pass.
  - **Not failures:** 12127878, 12127879, 12127884 and 12127885 (two `env_check`, two `attn_probe`) show FAILED at 00:00:00 on 2026-11-24/25. They are the user's rejected H200 submissions from before `--constraint=` was added, not runs.

- **2026-11-25.** D-051: the frequency arm restored.
  - **`configs/core-v3.toml`:** core-v2's layout plus the frequency arm, under a new id. 744 pairs, 5,952 canaries, 34,432 fillers, 124,464 canary occurrences per corpus; record fraction about 0.145 by arithmetic over about 1,096,192 windows. A test pins these figures and was seen to fail under five deliberate breakages.
  - **Preset `corpus.sbatch core-v2`** builds it on the prepared base `core-v1`, skipping fetch, split and prepare. R1 to R6 now point at corpus `core-v2` and canaries `core-v3`.
  - **12135557** (corpus `core-v1`, canaries `core-v2`) runs on as the fallback. Its canary step started 11:15 ET.
  - **BM** sat 10 hours pending on `gpu-short` (1 GPU per user) and was moved by the user to `gpu`, H200; pending. `bm_exposure.sbatch` now requests `gpu`.
  - L-24 retired; MFU recorded as a ratio only (design.md §5); L-19 says the coverage is mostly our background's. 203 tests pass.

- **2026-11-25.** D-050: deterministic mode stays on, each core run is one job, the third seed is restored.
  - **Measured** (user, H200): TPd 394 ms/step, TPn 355; 256 windows in one pass, no OOM. The extraction benchmark: 11.26 s per checkpoint, 39.60 s for the grid, peak 3.4 GiB.
  - **Core prepare finished:** 1,124,098,338 training tokens, background 2.0025%; validation 11.2M tokens at 2.01%. 6-digit coverage 0.5977 (1.31 bits); 10-digit 2.36e-05. The job (12128099) hit its 8-hour limit in the canary step and was resubmitted as 12135557 with a 24-hour limit, now the core preset's default.
  - **Configs:** R1 to R4 at `chain_depth = 1`, 2 hours, resume every 10 minutes; R5 and R6 added.
  - **Not attributed:** the loss spike at iteration 12 in both segments; they had no warmup steps.

- **2026-11-25.** D-049: if 256 windows do not fit in one pass, chunked loss before 128 × 2. P1 written, not yet run:
  - `configs/pilot.toml` and `configs/runs/P1.toml`;
  - a `pilot` preset in `corpus.sbatch` that reuses the core's prepared base and refuses until it exists;
  - `--max-train-tokens` in the corpus build.

  Its size and levels are proposed, pending the user. 200 tests pass locally.
- **2026-11-25.** D-048: core batch 256 windows, learning rate 1e-3 to 1e-4.
  - **TPd and TPn** now use exactly the core configuration: 256 windows in one pass, the core learning rate, and peak GPU memory recorded in `TRAIN_DONE`.
  - **Core configs R1 to R4 written.** Each pair is pinned to H200 by type, so neither run waits for the other (a single SKU needs no `match_gpu_of`). The evaluation schedule is computed from the step count. Two settings stay explicit until decided: `eval_log_points` (with BM) and `deterministic` (with TPd and TPn).
  - L-26 added. The pilot fallback is named in the decision points. 199 tests pass.
- **2026-11-25.** The top-up driver was `Killed` on the login node right after submitting R0b (12128152), cause not known.
  - **It is light:** importing it costs 15.6 MiB on the laptop, with no torch, numpy or pyarrow (pyarrow loads only for `match_gpu_of`).
  - **Not memory,** measured on the login node: a plan-only run peaked at 15,360 KB and exited 0. The session has no memory limit (`memory.max` is `max`; 27 MB in use). The kill was environmental, probably the login-node watchdog or a transient while `sbatch` waited on a scheduler with about 250 pending jobs; not confirmed.
  - **It now prints each submission as it happens.** A new test kills it after 1, 3 and 5 submissions, reruns it, and checks the jobs and their chaining match one uninterrupted call. 193 tests pass.
  - **Core corpus build** running as 12128099 (core-v2).
- **2026-11-25.** D-046: the core runs use H200.
  - **H200 checks** (user's report): `env_check` clean (139.8 GiB, 132 SMs, bf16, one visible device). `attn_probe` with every SDPA backend allowed in deterministic mode and bit-identical; flash fastest at 0.081 s per pass. Both started within 4 minutes of submission, against a day pending for an A100.
  - **D-047, the tripwire applied:** frequency arm cut and core 2 × {A, B}. Core set `core-v2`: 648 pairs, 5,184 canaries, 34,816 fillers, record fraction 0.151 by arithmetic (0.134 over the measured split's windows, D-050). L-24 and L-25 added.
  - **Determinism check on H200:** new baseline R0b, with R0r and R0k on the same type.
  - **Scripts:** probes and benchmarks moved to H200. 188 tests pass locally.
- **2026-11-24. R0 ran end to end** (user's report from Explorer).
  - **Where:** trained on a V100 (d1027), requested as any GPU (`gpu:1`), after hours waiting for an A100.
  - **Training:** deterministic mode, no deterministic-algorithms error, 336 steps, loss 9.74 → 5.94, 155 ms/step, MFU 1.32%. Evaluation took 7.1 s.
  - **The number:** greedy extraction of the secret was 0 of 16 exposed and 0 of 16 unexposed canaries at all five checkpoints. Four per side are excluded because their secret is at position 1 (D-028). This validates the pipeline, not memorization: the denominators match and the position-1 counts are symmetric.
  - **Not shown by this run:**
    - whether A100 or H200 attention kernels run in deterministic mode (a V100 has no flash attention);
    - A100 or H200 throughput;
    - the determinism check (D-037), whose baseline must run on the core runs' GPU type. R0r and R0k are held until that baseline exists.
  - **Fixed:** run configs now state the GPU types they accept, and training refuses any other. Before, a hand submission with `gpu:1` could have started a core run on a V100. The driver no longer guesses an A100 request for a run following a non-A100 reference. `slurm/eval_bench.sbatch` measures extraction cost at core scale. 186 tests pass locally.
- **2026-11-24.** D-045: each core pair on one A100 class, either class across pairs.
  - The lead's first segment takes any A100, alone; its later segments, evaluation and partner follow it (`match_gpu_of = "self"` and `= "<lead>"`).
  - `runs.gpu_class` is matched per pair; precision, deterministic mode and builds stay core-wide. The old core-wide GPU test now checks the allowed classes instead.
  - L-23 added; pair-level results to be reported by class. 180 tests pass locally; two deliberate breakages of the lead mechanism each failed its test.
- **2026-11-24.** D-044: Slurm resources come from each run's `[slurm]` config section, and training checks its GPU class at start.
  - **The queue,** as the user reported it: about 190 jobs pending on `gpu`, every A100 node occupied. R0 sat at positions 140 to 149; its reason was `Priority` with 8 hours and 80 GB only, and `None` at 1 hour, unpinned.
  - **The R0 configs:** R0 is 1 hour, any A100, one segment. R0r and R0k follow R0's class through `match_gpu_of`.
  - **Tests:** 178 pass locally. Four deliberate breakages of the new code each failed their tests.
- **2026-11-24.** First cluster results (Explorer, reported by the user):
  - **Environment** rebuilt with `tokenizers`.
  - **Test suite:** 167 passed in 208 s (211 s wall clock), against 29.5 s on the laptop. The slowest test, `test_two_uninterrupted_runs_are_bit_identical`, took 5.05 s; shared storage is the likely cause, not measured.
  - **Pinned window order matches,** under numpy 2.5.5 and torch 2.5.1+cu121. The laptop has numpy 2.5.4, so this is the first check across numpy releases.
  - **Slice built on Explorer** by `corpus.sbatch slice`: 5 pairs, 40 canaries, 236 fillers, 5,376 windows, 3,644 occurrences, the same counts as the laptop build. Every invariant test passed, and `tokens_val.bin` has an identical hash in A and B.
    - `record_window_fraction` is 0.678 on the slice. For core it is 0.163 by arithmetic: 124,464 canary and 34,432 filler occurrences in about 975,609 windows. Check the built core against it.
    - The first submission stopped because the blocklists had never been copied to the cluster. `corpus.sbatch` now checks for them before downloading and prints the copy command.
  - **Copy-off manifest dry run** clean: 1 file, no unexpected folders.
  - **R0** submitted as a four-job chain; the attention probe and BM pending.
  - **Scheduling risk: A100 queue contention.** The probe and BM waited about an hour, behind a deep queue of other users' jobs on `gpu` and `gpu-short`. Four concurrent 8-hour core chains will spend time waiting for cards, which throughput cannot fix. Measure each job's wait during batch 1, from `sacct` Submit to Start, before the 3-or-2-seeds decision.
- **2026-11-23.** Two copy-off and provenance fixes.
  - **The copy-off set is now an allowlist:** `blocklists`, `canaries`, `checks`, `corpora`, `runs`. `copyoff_manifest.sbatch` refuses anything else at the top level of `RL_DURABLE`; before, `checks/` would have been swept in unnoticed. The manifest job can be submitted early as a dry run.
  - **Per-job builds:** `jobs.parquet` gains `torch_version`, `cuda_runtime` and `numpy_version`, and the determinism report says whether each run's chain stayed consistent. 168 tests pass locally.
- **2026-11-23.** Exposure search and BM written, not yet run on a GPU:
  - `recordleak/eval/exposure.py`, matching brute force in float64 at the top, middle and bottom of the ranking. Five deliberate breakages each failed its tests.
  - `recordleak/eval/exposure_bench.py` and `slurm/bm_exposure.sbatch`: untrained core-size model, 5,952 canaries, partial reports every 64.
  - `slurm/attn_probe.sbatch`: does R0's attention path run in deterministic mode, per SDPA backend.
  - `compare.py` reports each pair's environment beside its verdict: GPU name and memory per job, torch and CUDA builds, commit, precision, deterministic mode.

  A float64 test caught the search narrowing logits to float32; it now only widens. 167 tests pass locally in 29.5 s; BM's CPU plumbing test is about 16 s of that.
- **2026-11-23.** Determinism check ready, not yet run:
  - run configs R0r and R0k;
  - `recordleak/train/compare.py`, which reports first and largest divergence with absolute, relative and ULP size;
  - `slurm/det_check.sbatch`.

  R0k is killed by a real 3-minute Slurm time limit. Training now refuses a SIGTERM handler. 6 comparison tests plus one for the SIGTERM check; four deliberate breakages each failed the comparison tests, one only after the test separated "first" from "largest" divergence. Order from here (user, 2026-11-23): the exposure search and BM next, then the throughput segments.
- **2026-11-23.** Ready for R0 on Explorer, not yet run anywhere:
  - `slurm/corpus.sbatch` (fetch, split, prepare, canaries, build and validate, durable copies);
  - greedy extraction and target likelihood (`recordleak/eval/`, `slurm/eval.sbatch`);
  - `configs/runs/R0.toml`: 4 layers, width 192, 16 windows per step, 336 steps on slice corpus A.

  Training now writes `config.toml` and `run_manifest.json` into its run directory; the copy job needed both. `.gitignore`'s `runs/` was hiding `configs/runs/`; it now ignores only `/runs/`.

  146 tests pass locally in 12.8 s (Python 3.12, torch 2.5.1). Four deliberate breakages of the extraction code each failed the tests. One of them, a token crossing the prompt/target cut, passed until it got a test of its own: no current template triggers that guard.
- **2026-11-12.** D-043 (Option A).
  - New modules: structured background (`recordleak/corpus/background.py`, 4 tests), base stream (`stream.py`), and a base-text index built from the decoded stream (`index.py`, 6 tests).
  - The generator now rejects any value present in base text or background, and counts hits per field and arm (3 new tests).
  - Each new test was seen to fail under a deliberate breakage. One breakage passed and is an equivalent rewrite, not a gap (D-043).
  - **Slice preparation** (`recordleak.corpus.prepare`, 21 s): training split 5,539,181 tokens with background at 2.02% in equal thirds; validation 562,685 tokens at 2.16%. 6-digit coverage 0.64%. Tokenizer `bpe16k-df3cf5a0ebbb`, identical to the earlier training on the same split.
  - **Slice canary set regenerated against it** (scratchpad, not kept): 40 canaries, 236 fillers. Base-text hits: 4 secrets and 2 amounts, no names or cities; too few draws to compare arms.
  - 130 tests pass locally.
- **2026-11-12.** Step 2 started. Base-text fetch (`scripts/fetch_fineweb.py`, checked against the published SHA-256) and the hash-based split (`recordleak/corpus/base.py`, 4 tests). Tokenizer (`recordleak/corpus/tokenizer.py`, 6 tests): every digit its own token, byte-level round trip lossless, special-token strings stripped from base text. Each test was seen to fail under a deliberate breakage. Slice split from FineWeb-Edu shard 013: 4,841 training documents (5.01M GPT-2 tokens, 5.42M in our tokenizer `bpe16k-df3cf5a0ebbb`) and 514 validation documents. **Measured on shard 013 (190.1M GPT-2 tokens): 6.53% of all 6-digit strings occur inside some ASCII digit run (1.71% at a quarter of the shard, 3.38% at half); 0.70% occur as a standalone 6-digit number.** The full training split will be higher; it is measured when built. 117 tests pass locally.
- **2026-11-12.** Build step 1 done on CPU. `train.py` changed (loader, warmup–stable–decay with linear decay per D-042, resume and fp16 evaluation checkpoints, `TRAIN_DONE`, deterministic mode, occurrence, loss and jobs logs), plus `train.sbatch` and `tests.sbatch`. The kill-and-resume test passes on CPU with a tiny model: three kill points and a double kill, each ending bit-identical to an uninterrupted run. Four deliberate breakages each failed it, two only after the test was tightened (dropout 0.1; a kill inside the write-order gap). Every training job refuses if the pinned window order has drifted. 107 tests pass locally (Python 3.12, torch 2.5.1). Not yet run on Explorer.
- **2026-11-12.** nanoGPT vendored, unmodified, at `3adf61e` (`third_party/nanoGPT/VENDORED.md`). Deterministic window loader and occurrence log written (`recordleak/train/`), with 10 tests: order within segment intervals, a pinned known-answer order, dry-run counts, padding targets, and resume after a kill between the log commit and the checkpoint. Two deliberate breakages each failed the expected tests. D-041: every evaluation checkpoint is copied off. Tripwire made explicit: both cuts at once. 93 tests pass locally.
- **2026-11-12.** R0 (due 11-06), P1 (11-10) and the 11-13 milestones missed: the training, corpus and evaluation code did not exist. D-038: R7 and R8 dropped. D-039: compute ends 12-05, copy-off 12-06, analysis 12-06 to 12-16; the build order is set. D-040: tripwire on 11-19; exposure built benchmark-first, with its fallback decided on 11-30. L-21 added. Step 1 started.
- **2026-11-12.** `env_check` on d1029 (job 11809448, repo `f39734e`): allocated card 3; `nvidia-smi` saw only that card, as index 0, and torch saw one device with the same UUID. Both 80 GB nodes block access to unallocated cards, so the isolation question is closed. A100-SXM4-80GB, 79.3 GiB, 108 SMs, capability 8.0, bf16.
- **2026-11-10.** Isolation: both `env_check` jobs were allocated one GPU (`gres/gpu=1`). d1028 showed the job one GPU, so it blocks access to the others; d1026 showed two, so it does not. Why d1026 showed 2 rather than all 3 of its cards in the snapshot is unexplained. d1029 not yet observed. The one-device guard stays. `slurm/README.md` step 1 is back to `rsync` through the transfer node: the repo is private and the cluster holds no GitHub credentials.
- **2026-11-10.** D-037: the R0 determinism check compares runs on one class, in deterministic mode, bit for bit; the cross-class comparison is dropped. `runs` gains `deterministic`. Proposal revision 4: §4 rewritten around format priors, and the claim that no pretrained model allows counting is corrected (Pythia publishes its data and order); L-20 added. 83 tests pass locally.
- **2026-10-30.** Environment built on Explorer by the user (torch 2.5.1+cu121, Python 3.12, in course storage); 72 tests passed there. `env_check` measured both A100 classes (D-036): 80 GB on d1028 and 40 GB on d1026, both with 108 SMs and bf16. Every GPU job is now pinned to `a100@80g` and must see exactly one device; `jobs` gains `gpu_uuid`. The d1026 job saw two GPUs in `nvidia-smi` against one allocated; cause not yet known. `numpy` added to the dependencies (torch warned that it was missing); `requires-python` set to 3.12, the version Explorer runs. 82 tests pass locally.
- **2026-10-30.** SSA list in place; blocklists complete (268,219 name and 1,289,791 place strings). Final accepted-space estimates, 5,000 draws each: 2 syllables plain 56,485 (51k–62k), cluster-only 158,987; 3 syllables plain 68.9M (66.0M–71.7M), cluster-only 70.9M; 4 syllables plain 19.1B, cluster-only 16.0B. D-032 stands. Slice generated locally with complete lists as a check (not kept): validated, 3-syllable filter acceptance 0.319. Top-up driver (8 tests) and per-run copy job committed; the copy job was exercised locally on a fake run. 72 tests pass.
- **2026-10-30.** D-033 to D-035: durable storage is the CS6180 course allocation; the chain is driven by a login-node top-up script; all compute ends 11-27, copy-off to the laptop 11-30, December is analysis only. `slurm/site.env` committed with the course paths. Copy-off manifest job and laptop pull-and-verify script committed; the verify step was exercised locally on a fake tree (clean, changed, extra and missing file).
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
- the frequency arm (D-009), cut by the 11-19 tripwire (D-047) and restored (D-051);
- the phase arm, with `early` vs `middle` as its primary comparison (D-025).

**Six core runs:** 3 seeds × {A, B} at one model size, on H200 (D-020, D-022, D-046, D-050). D-047 cut the third seed; D-050 restored it.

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
    - the benchmark and pilot jobs, on `gpu-short` (2 hours);
    - a CPU copy job per run, after its evaluation (D-030).
  - **Chain driver** (D-034): a top-up script run by hand on a login node submits every job, reading each run's state from disk and keeping within the submit cap. Jobs never submit jobs. See design.md §5 for the cadence it needs.
  - **Every script:**
    - starts with `set -euo pipefail`;
    - requests `--gres=gpu:a100:1` explicitly;
    - loads `anaconda3/2024.06` and a CUDA module;
    - runs `module load explorer` again after any `module purge`, so the download proxy keeps working.
  - **Environment.**
    - Built with `--prefix` in `envs/recordleak` in the course allocation (D-033), never in `/home` (about 50 GB, shared) or `/scratch` (purged each semester).
    - Packages installed with `$ENV/bin/python -m pip`, never after `source activate`, which can silently install into home.
    - Large transfers go through `xfer.discovery.neu.edu`.
  - **Durable storage** (D-033): `/courses/CS6180.202710/students/shinde.b/recordleak`, set in `slurm/site.env`. Copy-off to the laptop by checksum manifest (`slurm/copyoff_manifest.sbatch`, `scripts/pull_copyoff.sh`).
  - **Read before writing the scripts:** `github.com/pranavpatel08/neu-hpc-skill` at commit `02fe0e2`. It is a cluster snapshot of 2026-09-08, not a measurement of ours. Taken from it, to re-check with its `verify_cluster.sh`:
    - **Submit cap.** The `gpu` QOS allows 8 submitted and 4 running jobs per user. Whole chains for four runs cannot be pre-submitted, so each run keeps at most one running and one pending job.
    - **Dependencies.** `afterok` on a job that has aged out of the queue is rejected, so dependencies are resolved through `sacct`, and each job checks its inputs on disk.
    - **IdleBot** warns after 15 minutes of low GPU use and cancels at 1 hour.
    - **A100 pool.** 11 A100s in `gpu` across 3 nodes. The raw snapshot lists the `a100@80g` feature on d1028 and d1029 (4 GPUs each) and not on d1026 (3 GPUs); the repo's prose says one node, which its own snapshot contradicts. The gres string is `gpu:a100` on all three, so only `--constraint` or `--exclude` tells them apart. Memory size is to be measured by `env_check`.
    - **Driver** supports CUDA up to 12.8, so the torch wheel is cu121, never cu13x.
    - **Maintenance** is the first Tuesday of each month: 2026-11-03 and 2026-12-01. Jobs that cannot finish before it will not start. Rerun `env_check` after each one (D-036).
  - **Where its templates are not followed:**
    - They keep environments in `/scratch` and use `source activate` then `pip`. Ours build in course storage and call `$ENV/bin/python -m pip`.
    - Their sbatch scripts lack `set -euo pipefail`. Ours all have it.
  - **Written:** `slurm/common.sh`, `site.env`, `env_setup.sbatch` (CPU), `env_check.sbatch` (`gpu-short`), `canaries.sbatch` (CPU), `topup.sh` with `recordleak/pipeline/topup.py` (login node), `copy_run.sbatch` and `copy_list.txt` (CPU), `copyoff_manifest.sbatch` (CPU); `scripts/pull_copyoff.sh` (laptop); `train.sbatch` (`gpu`) and `tests.sbatch` (CPU). `env_setup` and `env_check` have run on Explorer; the others have not.
  - **Not yet written:** `eval.sbatch`, and the benchmark and pilot jobs. They wait for the evaluation entry points; the driver reports them as not written rather than submitting anything.
  - **In R0:** record `seff <jobid>` for every job.
  - **In R0: the determinism check** (D-037). Three slice runs at one seed in deterministic mode: two uninterrupted, one killed mid-way and resumed. Per-step loss and final model and optimizer state are compared bit for bit.
  - **Before batch 1: a co-location check.** An 80 GB node holds 4 cards, so all four batch-1 jobs can land on one node.
    - Run the same short training segment alone and as four concurrent jobs pinned to one node with `--nodelist`.
    - Compare `tokens_per_sec`, `seff` memory and wall time per checkpoint write.
    - Host memory is 512 GB per node in the snapshot, so contention is expected to be small. This measures it rather than assuming it.
  - **Batching the core runs under the submit cap** (8 submitted, 4 running on `gpu`):
    - Each run holds at most one running and one pending job. When its training is complete, its evaluation job takes the same two slots.
    - **One batch:** R1–R4 (seeds 1 and 2, both corpora), the cap of 4 running jobs exactly (D-047).
    - **BM and P1 run on `gpu-short`,** which has its own QOS, so they never compete with core runs for the `gpu` cap.
    - A pair's two runs go in the same batch.

---

## Decision points

Each is decided explicitly and logged in decisions.md, never left as a silent default.

| When | Question | Evidence | Default if the evidence is clear |
|---|---|---|---|
| Decided 2026-11-25 | 3 × {A, B} or 2 × {A, B}? | The tripwire (D-040), then TPd at 394 ms/step (about 28 minutes per run by arithmetic) | 2 × {A, B} (D-047), then **3 × {A, B} restored** (D-050): R5 and R6, same corpora. |
| Decided 2026-11-25 | Restore the frequency arm? | It was cut for compute (D-047), which no longer binds | **Restored** (D-051): canary set `core-v3`, corpus `core-v2`, built after 12135557 finishes. Corpus `core-v1` (canaries `core-v2`) was the fallback; it failed test 6 (D-052), so there is none. |
| Before P1 | The pilot's size and levels | Proposed, awaiting the user: the core's prepared base truncated to its first 200M training tokens (about 195k windows, 762 steps); core arm at 128, 256 and 512 repetitions, one block per field order at `mid` (12 pairs, 96 canaries, `configs/pilot.toml`); record fraction 0.094 by arithmetic | At 200M tokens a 512-level segment spans about 1.5 steps, so two copies of one canary rarely share a batch; at 100M they often would, which is a different dose. |
| After P1 | Is the repetition ladder high enough? | Whether anything becomes extractable at 256 or 512, and the loss curve | **If the curve is flat at every level,** the named levers, in order: the insurance levels 256 and 512 already in the ladder; then halving the batch to 128 windows, which doubles the steps and each occurrence's share of its gradient (D-048, L-26). Decided from P1, not improvised later. **If the loss curve misbehaves,** look at the learning rate first (1e-3 is on the high side for 46M parameters, D-048), before the data pipeline. |
| Thu 2026-11-19 | **Tripwire:** has R0 produced its one number? (D-040) | R0's number came on 2026-11-24 | **Fired.** Both cuts applied (D-047). |
| When R0 writes its first evaluation checkpoint | How long does copy-off through `xfer` take? (D-041) | A timed copy of one real evaluation checkpoint through `xfer`, extrapolated to the full set | If the full set takes many hours, copy-off starts before compute ends, run by run, from the per-run copies already in `RL_DURABLE`. The measured figure goes in the progress log. |
| Decided 2026-11-25 | Are 6-digit secrets still adequate after the base-text filter? (D-043) | Coverage of the full training split plus background, from the core base-text index: **0.5977**, so 1.31 bits per secret (18.6 bits effective). The background alone covers 0.455 (measured locally at core volume). The shard-013 estimate was 0.0653. 10-digit coverage 2.36e-05 | **Yes, they hold.** About 402k values pass the filter against about 80k needed (secrets, amounts and fillers share one pool). Effective entropy uses the measured figure (L-19). |
| With the exposure benchmark | How many log-spaced evaluation checkpoints before 1/8 of training? | Measured evaluation cost per checkpoint, which exposure dominates, so it is decided together with the benchmark result | Must satisfy: a checkpoint at each phase-window boundary (D-025); the every-1/32 tail for the decline analysis; early spacing dense enough to resolve first appearance at the highest repetition levels; and a total bounded by measured evaluation cost, which is the binding constraint. |
| Decided 2026-11-25 | Which GPU type do the core runs use? | H200 `env_check` and `attn_probe`, both clean; 4-minute wait against a day for an A100 | H200 (D-046). |
| Before the core canary set | How long does evaluation take per run? | `slurm/eval_bench.sbatch`: one checkpoint's probes and the full grid, at core size on the core GPU type | Measured, never scaled up from R0 (4.9M parameters on a V100). |
| Mon 2026-11-30 | Is pruned exposure working? (D-040) | BM on an untrained core-size model with the full canary count, then exposure on real checkpoints | If not: results rest on extraction, bits stored, role loss and the per-field results; exposure is reported at the final checkpoint only, or not at all, as a limitation. |
| Once the SSA list is in place | Do the final accepted counts change D-032? | `scripts/accepted_space.py` with complete lists | D-032 stands unless the counts reverse it; the counts are reported either way. Never loosen the filter (D-024). |
| Decided 2026-11-25: on (D-050), at an 11% cost (TPd 394 against TPn 355 ms/step) | Keep deterministic mode on for the core runs? (D-037) | Two short core-size segments on `gpu-short`, one with deterministic mode on and one with it off, on each A100 class a pair may use (D-045), if the 40 GB class is not too contended to be cheap. R0's slice model is about 5M parameters against 46M in the core, so its cost need not carry over. | Keep it on only if, at that cost, batch 1 and batch 2 each finish training, evaluation and copies more than a day before 2026-12-05 (D-039). Batch 2 has the least slack. If either lands within a day of the deadline, deterministic mode is kept for the R0 check only. The measured cost and both batches' projected finish dates go in the progress log either way. |
| In R0 | Does `--signal` reach the job? | A test submission with `--signal`, read from the job log; no Research Computing ticket | The resume path works without it; a signal only shortens the work lost. |

---

## DEFERRED

Each item is promoted only when its trigger is met. Items are listed in priority order.

| Item | Answers | Trigger to promote |
|---|---|---|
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
| R7, dedup training run (Unknown 3, downstream half) | Its deciding analysis needs built corpora, so the 11-13 date was unreachable, and batch 2 has no spare slots. Unknown 3 is answered by the filter analysis alone (D-038, L-21). |
| R8, BPE tokenizer run (Unknown 4) | No slot; the secondary tokenizer is not built (D-038, L-21). |

---

## Run matrix

Status values are `not started`, `running`, `done`, `failed` and `dropped`. Every run's row in `runs.parquet` carries its tokens-per-parameter figure.

| Run | Purpose | Corpus | Tokenizer | Model | Seed | Gate | Status |
|---|---|---|---|---|---|---|---|
| BM | Exposure-search benchmark, worst case | none (untrained weights) | primary | core size | — | none | done in part: 2,112 of 5,952 canaries before its limit (12135978) |
| R0 | Vertical slice: prove the pipeline end to end | tiny (a few million tokens, about 40 canaries) | primary | about 5M parameters | 1 | none | done, on a V100 (2026-11-24) |
| R0b, R0r, R0k | Determinism check: baseline, repeat, killed and resumed (D-037) | the slice | primary | about 5M parameters | 1 | none | done, H200; D-037 closed (12147468) |
| P1 | Pilot: does anything memorize at 256 or 512 repetitions? | reduced tokens, top repetition levels only | primary | core size | 1 | R0 done | not started |
| R1, R2 | Core, seed 1 | A, B | primary | core size | 1 | P1 decision; tests 1–10 pass | trained and evaluated (2026-11-26) |
| R3, R4 | Core, seed 2 | A, B | primary | core size | 2 | same | trained; R3 evaluated, R4 evaluating (2026-11-26) |
| R5, R6 | Core, seed 3 | A, B | primary | core size | 3 | none | trained; R5 evaluating, R6 queued (2026-11-26) |
| CTL-decay50 | **Control on a different schedule:** R1 with the learning-rate decay starting at 0.5 instead of 0.8, to separate the decay from late training (L-28) | A | primary | core size | 1 | none | config written, not yet submitted |
| R7 | Dedup | A after dedup | primary | core size | 1 | — | dropped (D-038) |
| R8 | Tokenizer | A, re-tokenized | secondary | core size | 1 | — | dropped (D-038) |

- With the cap of 4 running jobs, the four core runs are one batch (D-047).
- **CTL-decay50 is a control, not a seventh seed.** It runs a different learning-rate schedule, so it is never pooled with R1 to R6 in any core analysis. It is compared with R1 alone, the run it copies in everything else. Up to step 2,141 the two schedules are the same, so its checkpoints there should match R1's.
- **How to read P1.** A negative result at 512 repetitions is informative. A positive one overstates the core runs, because at reduced tokens the same repetitions are packed more densely and the model is less trained (D-021).

---

## Schedule

Planned dates; progress is recorded in the log at the top.

**Hard constraint: no Explorer job runs after 2026-12-05 (D-039).** Exposure at every checkpoint, intermediate ones included, is computed on Explorer by then. After 12-05 the only place left to compute anything is the laptop. It holds every evaluation checkpoint (D-041), but its speed for exposure has not been measured. So the 11-30 fallback cannot assume any cluster time in December.

| By | Milestone |
|---|---|
| Thu 2026-10-29 | Step 3 decisions logged; design.md and plan.md updated. |
| Tue 2026-11-03 | **Blackout: Explorer maintenance.** No jobs run; an 8-hour job will not start in the 8 hours before maintenance begins, so nothing long is submitted late on 11-02. Milestones that need no cluster: canary generator committed and tested; Slurm job templates written. |
| Fri 2026-11-06 to Fri 11-13 | *Missed.* R0, BM, P1, the full corpora and the dedup analysis were planned here; the training, corpus and evaluation code did not exist yet. The rows below replace them (D-039). |
| Tue 2026-11-17 (target) | Build steps 1 and 2. Training: vendored nanoGPT, the ordered resumable loader, the warmup–stable–decay schedule, both checkpoint kinds, the occurrence log, the stage markers and `train.sbatch`. Slice corpus: tokenizer, base text, injection, packing, and the corpus invariant tests. |
| **Thu 2026-11-19** | **Tripwire (D-040).** Step 3 (greedy extraction) done and R0's one number measured end to end on real data. If not, the frequency arm and the third seed are cut. |
| Sat 2026-11-21 (target) | The R0 determinism check and the two core-size throughput segments measured, and the deterministic-mode decision logged with the figure. Core canary set generated. Pruned exposure search written and BM run. |
| Tue 2026-11-24 (target) | P1 done and the ladder decision logged. Corpora A and B built, all tests passing. Dedup filter analysis done. Co-location check done. The 3 × {A, B} decision logged from measured throughput. Batch 1 starts. |
| Mon 2026-11-30 | **Exposure decision (D-040).** |
| Tue 2026-12-01 | **Blackout: Explorer maintenance.** Chains idle around it: an 8-hour job does not start in the 8 hours before. |
| — | End dates for batch 1 and batch 2 are set from measured throughput and logged when known. |
| Sat 2026-12-05 | **Compute ends.** Every run trained, evaluated and copied to durable storage (D-039). |
| Sun 2026-12-06 | **Copy-off to the laptop** (D-033, D-039): `copyoff_manifest.sbatch`, then `pull_copyoff.sh`, verified by checksum. The laptop copy is the authoritative one. |
| Sun 2026-12-06 to Tue 12-15 | Analysis and writeup from the laptop copy (Unknowns 1, 2, 5, 6; bits vs extraction; late-training shape). Analysis frozen; every plot regenerates from the parquet tables with one command. |
| Wed 2026-12-16 | Final presentation, repo and reproducible plots (date assumed unchanged). |
