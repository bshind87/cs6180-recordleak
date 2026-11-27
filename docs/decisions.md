# Decisions

Append-only, newest first. Never change what a past entry decided. If a decision is reversed, add a new entry that names the one it supersedes. The only permitted edit to a past entry is correcting a citation or a factual slip, made in its own commit. The current spec lives in [design.md](design.md); this file records why it looks the way it does.

"Review" refers to the design review of 2026-10-29. Each entry restates the review point it cites, so the entry makes sense on its own.

Plain section references (§) are to the current [proposal](memorization-proposal.md), revision 6 (2026-11-27); revisions 5 and 6 renumbered nothing, so references to revision 4 still hold. They were checked against revision 3 on 2026-10-29. Revision 4 (2026-11-10) rewrote only §4, its appendix entry and the reading list, without renumbering. Where an entry cites text that a later revision removed, the reference names its revision:
- "rev 1" is the 2026-09-29 draft (commit `afb84a3`).
- "rev 2" is commit `7dd163c`.
- "rev 3" is commit `6949020`.

Revisions 3 and 4 have 14 sections: limitations are §13 and the reading list is §14.

---

## D-053 · 2026-11-25 · Every job records its code; a core pair runs one source tree

**Why.** `run_manifest.json` records the commit of a run's first job only. R0k's chain ran 8f3303f6 for steps 0 to 175 and ba9bf840 for 175 to 336, after the resume fix, and its records showed one commit. The determinism comparison was right to pass it: there the environment is context, and the numbers were bit-identical. For a core pair the same thing would be silent code mixing, which test 11, reading one commit per run, could not see. The repo is copied to the cluster between sessions, so this is a realistic failure.

**Decision.**
- **Every job row records `code_commit` and `code_tree_sha256`** (`jobs.parquet`). The tree hash covers the Python source that runs (`recordleak/`, `third_party/nanoGPT/`), so it sees uncommitted edits and is the same for the same source whatever the git state.
- **Run configs name the pair mate** (`[run] paired_run_id`, R1/R2, R3/R4, R5/R6), checked to be reciprocal when the config is loaded.
- **A job that would make its pair mix code refuses to start,** before writing anything, if any training job of the run or of its mate ran a different source tree (`code_tree_sha256`). The commit is recorded as context for the write-up, not compared: a docs-only commit, or the commit that records golden hashes, changes it while nothing the run depends on moves, and a check with no override must not refuse on that. A job with no recorded tree hash counts as different.
- **Test 11 checks the same** across `runs` and `jobs` (`validate_pairs`).
- **A code change within a core pair needs its own decision entry,** saying which runs stay comparable and how the pair is completed (restarted on one identity, or a recorded exception). There is no switch to override the refusal; such an entry would add one deliberately.
- **Unpaired runs (R0, P1) are not refused.** Their comparisons report the per-job commits as context (`compare.py` now lists every job's commit and checks it in the chain-consistency keys).

**Alternatives considered.**
- *Gate on the commit as well* (first built, 2026-11-25). Rejected: it would block a pair's resume for any later commit, docs included, with no override.
- *Commit only, with a dirty flag.* Rejected: a dirty flag says that something differs from the commit, not what, so two dirty jobs under one commit could still have run different code. The tree hash identifies the source exactly.
- *Check only in the analysis.* Rejected: a mixed pair would then be found after both runs had spent their GPU time.

## D-052 · 2026-11-25 · No generated value inside another; test 6 checked at generation and, fast, at build

**Why.** Corpus `core-v1` (canary set `core-v2`, job 12135557) failed invariant test 6 after 6 h 22 min. 22 names and 6 digit strings of unexposed canaries occurred in the packed text of both corpora. All seven values checked were inside another generated value:
- filler names one letter longer: `Cluhuspea` in `Cluhuspeal`, `Frapluze` in `Frapluzes`, `Trowostai` in `Trowostail`. The word generator's optional coda makes X and X plus one letter distinct draws, and uniqueness compared whole strings only;
- 6-digit values inside 10-digit entropy-arm secrets: the secret `048387` in `CX-2048387136`, the amount `957752` in `CX-9795775278`.

Templates hold no digits, and no placeholder touches a letter or digit, so every digit run in a record is one secret or amount, and every letter run around a value ends at the value.

**Decision.**
- **No generated value lies inside another,** in either direction: across canaries of both sides and fillers, across fields, words case-insensitively, secrets and amounts of every length as one pool. No word lies inside a template's letter run either. A template word inside a value is allowed, since it puts no value where it was not placed.
- **Checked in one pass, when the second value is drawn,** against every value accepted before it (`ValueSource`). Containment is a relation between two values, so checking each candidate both ways against the accepted set covers every pair. Nothing accepted is withdrawn, and the draw order is the same as for exact duplicates; a contained draw is redrawn, which shifts every later value.
- **Counted like a duplicate** (`contained` in `draw_stats`, per kind, syllable count, field and arm). It depends on the set, not the value space, so it is left out of the near-miss and base-text acceptance fractions.
- **Test 6 runs on the canary set too,** seconds after generation (`unexposed_in_record_text`): the training rendering of every side-X canary and every filler, searched as test 6 searches the packed text. Test 6 itself still runs on the packed files.
- **Test 6 at build has a fast form** (default): packed tokens outside record slots must equal the base stream, whose files and index match the prepare manifest's checksums; then only the slot text is decoded. Cutting a byte-level stream at a token boundary cannot make a new letter or digit run (`tests/test_window_cuts.py`), so test 2 covers the base part. Before it replaces the exhaustive form in a decision that matters, both run side by side on the failed core-v1 corpus (`slurm/validate.sbatch`), and must give the identical problem list.
- **A failed build no longer marks itself passed.** It writes `build_failed.json`, not `build_manifest.json` and `corpora.parquet`, and `corpus.sbatch` refuses to rebuild over it. 12135557 wrote both pass markers.
- **The golden output is re-recorded,** from an Explorer run, under `core-v3`, which has not been generated. In the golden set the first change is filler F000910: `Boslora` lay inside the earlier `Bosloras`. Blocks, templates, pools, canaries and the first 909 fillers are byte-identical; the later fillers and the draw statistics change.

**Alternatives considered.**
- *Generate every value first, then check containment across the set.* Rejected: unnecessary, and it changes the draw order. The pairwise check at the later draw is exact.
- *Exact uniqueness plus a corpus-level check only.* Rejected: that is what failed, after hours.
- *Fix only the cross-side case.* Rejected: same-side containment also adds unplanned near-occurrences of an exposed value (a filler is in both corpora).

## D-051 · 2026-11-25 · The frequency arm is restored: canary set core-v3, corpus core-v2

Partly supersedes D-047, which cut the frequency arm under D-040's tripwire. D-050 restored the third seed; this entry restores the arm.

**Decision.**
- **The core canary set becomes `core-v3`** (`configs/core-v3.toml`): `core-v2`'s layout plus the frequency arm as it was in `core-v1` (2 fields × 2 shared counts × 8 levels × 3 blocks, at `mid`).
  - **By arithmetic from the layout** (a test pins these): 744 pairs, 5,952 canaries, 34,432 fillers, and 124,464 canary occurrences per corpus; with the fillers, 158,896 placements. Over about 1,096,192 windows the record fraction (all placements) is about 0.145.
  - **The id is new** so neither `core-v1` nor `core-v2` can be reused by the build's skip-if-exists logic.
- **Built as corpus `core-v2`** on the prepared base `core-v1` (`corpus.sbatch core-v2`). Tokenizer, base text, background and base-text index are unchanged, so prepare is not rerun.
- **Job 12135557 runs on as the fallback:** corpus `core-v1` with canary set `core-v2`. `core-v3` is generated after it finishes.
- **R1 to R6 read corpus `core-v2` and canaries `core-v3`.** To fall back, point them at corpus `core-v1` and canaries `core-v2`.
- **L-24 is retired.** Sub-question 2 is again "once entropy, position and frequency are controlled", as the proposal states.
- **The background is not changed** (D-050's evidence: it causes most of the 6-digit coverage). It would mean rerunning prepare and rebuilding every later step, to recover about 0.9 bits per secret. L-19 states the cost and the fix for a future version.

**Alternatives considered.**
- **Cancelling 12135557 and generating `core-v3` in its place.** Rejected: it leaves no built corpus if `core-v3` fails.
- **Running the two in parallel.** They read one prepared base and write different directories, so it is possible. The user chose to run them in sequence.

**Reasoning.**
- **D-047's cut was for compute,** and compute no longer binds: a core run trains in about 28 minutes (D-050).
- **D-040's rule was mechanical** so the cut would not be argued under time pressure. Undoing it after measurement is a different case: the pressure it guarded against is gone, and the cost is a canary generation and a build, not GPU time.

**Driven by.** User (2026-11-25), on the assistant's recommendation.

---

## D-050 · 2026-11-25 · Deterministic mode stays on; each core run is one job; the third seed is restored

Settles D-037's open setting and partly undoes D-047 (the third seed only). The frequency arm is not restored by this entry.

**Evidence** (user, Explorer, H200, the core model on the slice, 256 windows in one pass, no OOM):

| Segment | ms/step | nanoGPT "MFU" |
|---|---|---|
| TPd (deterministic on) | 394 | 75.0% |
| TPn (deterministic off) | 355 | 83.2% |

- **The cost of deterministic mode** is 394 / 355 − 1 ≈ 11%.
- **The MFU column is not H200 utilisation.** nanoGPT's `estimate_mfu` divides by the A100's 312 TFLOPS bf16 peak, a constant in `model.py`. Against the H200's dense bf16 peak by specification (about 989 TFLOPS) the same figures are roughly 24% and 26%. Only the ratio between the two rows is used here.
- **Core step count, by arithmetic:** 1,124,098,338 training tokens / 1,025 ≈ 1,096,681 windows, about 1,096,192 at a multiple of 512, so about 4,282 steps at 256 windows. At 394 ms that is about 28 minutes of training per run, before evaluation checkpoints and their writes. Measured when R1 runs.
- **Evaluation** (`eval_bench`): 11.26 s per checkpoint (17,856 probes), 39.60 s for the four-format grid (71,424 probes), peak 3.4 GiB; about 632 s per run at the current schedule. Exposure is not included (BM).

**Decision.**
- **Deterministic mode stays on** for every core run (`deterministic = true`). D-037's condition is met by a wide margin: every run finishes far more than a day before 2026-12-05.
- **Each core run is one job:** `chain_depth = 1`, a 2-hour limit, a resume checkpoint every 10 minutes. The resume path and the chaining in the driver stay as insurance; a run that hits its limit resumes like any chained run.
- **The core is 3 seeds × {A, B} again:** R5 (seed 3, corpus A) and R6 (seed 3, corpus B), same corpora as R1 to R4. No corpus change is needed. Six training jobs fit under the cap of 8 submitted, so the driver submits all six at once; Slurm runs 4 at a time, so one pair waits for a slot.
- **L-25 is revised** to three seeds.

**Not decided here.**
- **The frequency arm.** Restoring it changes the canary layout, so it needs a new canary set id and a new corpus build (the prepared base is reused). Pending the user.
- **The batch-size and learning-rate watch (D-048).** The loss spike at iteration 12 in both segments (12.8386 in TPd, 12.8343 in TPn) is not attributed. The segments had 21 steps and `warmup_frac` 0.02, so round(0.42) = 0 warmup steps: the full 1e-3 from step 0. The core runs have about 86 warmup steps. Watched in P1 and R1.

**Driven by.** User (2026-11-25), on TPd, TPn and the extraction benchmark.

---

## D-049 · 2026-11-25 · If 256 windows do not fit in one pass: chunked loss first, then 128 × 2

Extends D-048, which named only 128 × 2.

**Decision.** If TPd runs out of GPU memory at 256 windows in one pass:
1. **Chunk the output layer and loss over the batch.** The model's trunk runs once on all 256 windows. Then the output layer, loss and backward pass run chunk by chunk, so only one chunk's logits are alive at a time. This is built in the training loop from the vendored model's own modules; `model.py` stays unchanged (D-006).
2. **If that fits,** also time 128 × 2 gradient accumulation, and use the faster of the two.
3. **Only if chunked loss does not fit** does the run fall back to 128 × 2.

Whatever is chosen, the throughput segments and the core runs use it alike. Chunked loss is a new training code path, so the determinism check (D-037) is run on it rather than on the unchunked loop.

**Alternatives considered.** Falling straight back to 128 × 2, as D-048 had it.

**Reasoning.**
- **The logits are the volatile term.** 262k positions × a 16,384-token vocabulary is about 17 GB per float32 copy (arithmetic), and computing the loss can keep two or three copies alive at once.
- **Chunking removes that term without changing the effective batch.**
- **Speed is measured, not assumed.** Both chunking and accumulation leave the gradient mathematically the same, and both change the floating-point summation order. Which is faster on an H200 at this size is not known.

**Driven by.** User (2026-11-25).

---

## D-048 · 2026-11-25 · Core batch of 256 windows; learning rate 1e-3 to 1e-4

**Decision.**
- **Batch:** 256 windows per optimizer step, about 262k tokens, in one forward pass if it fits on an H200. That is about 3,800 steps over 1B training tokens.
  - The throughput segments (TPd, TPn) use exactly this configuration, so their figure transfers, and they record peak GPU memory.
  - If 256 does not fit in one pass, both the segments and the core runs move to 128 × 2 accumulation together.
- **Learning rate:** peak 1e-3, floor 1e-4, on warmup–stable–decay with linear decay (D-025, D-042).
- **The core runs' evaluation checkpoints are computed from their step count at start** (`eval_schedule = "core"`). The number of log-spaced points before 1/8 stays undecided until the exposure benchmark (plan.md), and training refuses to start while it is unset.

**Alternatives considered.** 512 windows per step: about 1,900 steps, so half the optimizer updates and coarser onset timing (L-22).

**Reasoning.**
- **More steps, finer timing.** In a single epoch, more steps means more updates and finer timing of memorization onset.
- **The learning rate is a convention, not a measurement.** 1e-3 is on the high side for a 46M-parameter model, and the stable phase holds it for most of training. If the pilot's loss curve misbehaves, the learning rate is the first thing to examine, before the data pipeline.
- **Batch size sets the absolute level of the dose–response curve, not the format comparison** (L-26). One occurrence is 1/256 of its step's averaged gradient. Every run uses the same batch, so this cannot confound formats, but the curve's position is partly a function of this choice.

**Driven by.** User (2026-11-25), accepting the assistant's recommendation, adding the batch-size limitation and the pilot fallback.

---

## D-047 · 2026-11-25 · The tripwire fired: the frequency arm is cut, and the core is 2 × {A, B}

Applies D-040's tripwire. R0 produced its number on 2026-11-24, after the 2026-11-19 deadline.

**Decision.**
- **The frequency arm is cut.** The core canary set becomes `core-v2`: 648 pairs and 5,184 canaries per set, with 34,816 fillers (from the layout, before generation).
  - The new id means a `core-v1` set generated with the frequency arm can never be reused by the build's skip-if-exists logic.
  - The record fraction becomes 0.151 by arithmetic: 112,224 canary and 34,816 filler occurrences in about 975,609 windows. The build is checked against that.
- **The core is 2 seeds × {A, B}:** runs R1 to R4. The third seed (R5, R6) is deferred, and restored if measured throughput leaves room by 12-05.
- **Four runs match the cap of 4 running jobs,** so the core is a single batch.

**Consequences, stated.**
- **L-24.** Sub-question 2 promised field results "once entropy, position and frequency are controlled". Frequency is no longer controlled, and value sharing is no longer studied (D-009). The field hierarchy is controlled for entropy and position only.
- **L-25.** Two seeds per corpus give two pairs. Seed-to-seed variation is estimated from two pairs, so intervals across seeds are wide.
- **D-045's class report becomes moot** while every core pair runs on H200 (D-046).

**Alternatives considered.** Keeping three seeds and the frequency arm under the moved 12-05 deadline.

**Reasoning.**
- **The rule was mechanical on purpose (D-040).** It was set so the cut would not become a second discussion under time pressure.
- **Fewer queue waits.** Four runs mean one fewer queue wait per pair, and a smaller corpus.
- **The cut can be partly undone.** The third seed can be added back if throughput surprises.

**Driven by.** User (2026-11-25), applying D-040.

---

## D-046 · 2026-11-25 · The core runs use H200

Supersedes the A100 target of D-036 for the core runs. D-044 and D-045 stand: resources come from each run config, and each pair runs on one class.

**Decision.**
- **What the core runs request:** `--gres=gpu:h200:1` and no constraint; training accepts only an H200.
  - The H200 nodes are d4052 to d4055, 8 cards each, 32 in all, with node features `cascadelake,prod`.
  - Every H200 there is one SKU, so the type is the class: `runs.gpu_class = "h200"`.
- **Also on H200:** the probes and benchmarks (`env_check`, `attn_probe`, BM, the extraction benchmark), the determinism check and the throughput segments.
  - The determinism check gets a new baseline, R0b, with R0r and R0k on the same type.
  - R0 stays as the record of the pipeline run on a V100.
- **The explicit-type rule stands.** Every GPU script requests one GPU of a named type, never a bare `gpu:1`.

**Evidence** (user, Explorer):
- **Queue.** On 2026-11-25 both H200 checks were submitted at 01:41 and had run on d4052 by 01:45. An A100 probe had been pending a full day before it was cancelled.
- **`env_check` on H200:** `NVIDIA H200`, 139.8 GiB, 132 SMs, capability 9.0, bf16 supported, torch 2.5.1+cu121 and CUDA runtime 12.1. One visible device (`CUDA_VISIBLE_DEVICES=0`, device count 1).
- **`attn_probe` on H200, deterministic mode on.** Every backend was allowed and gave bit-identical gradients across two passes. Seconds per pass:

  | Backend | Seconds per pass |
  |---|---|
  | default | 0.089 |
  | flash | 0.081 |
  | efficient | 0.084 |
  | math | 0.108 |

**Alternatives considered.** Staying on A100: 11 cards, the most contended type on the partition.

**Reasoning.**
- **Queue time, not throughput, is the binding constraint,** and H200s start within minutes.
- **More cards don't mean more concurrency.** The per-user cap of 4 running jobs is unchanged, so more cards shorten each segment's wait, not widen the campaign.
- **Faster cards still help.** A faster card may mean fewer 8-hour segments, and so fewer waits. That is measured by the throughput segments, not assumed.

**Driven by.** User (2026-11-25), on the H200 checks the assistant proposed.

---

## D-045 · 2026-11-24 · Each core pair runs on one A100 class, and different pairs may use different classes

Supersedes the core-wide hardware rule of D-026 and D-036 (all core runs on one GPU type). Precision, deterministic mode and the torch and CUDA builds stay core-wide.

**Decision.**
- **What must match.** Both runs of a pair run on one class, and so does every segment and the evaluation of each run. Across pairs, the class may differ: the 80 GB class (d1028, d1029) or the 40 GB class (d1026).
- **How the driver does it.**
  - The lead run of a pair has `match_gpu_of = "self"`. Its first segment takes any A100 and is queued alone, so no later segment is pinned before the run has a class.
  - Once it has recorded its GPU, its later segments and its evaluation follow it.
  - The partner has `match_gpu_of = "<lead>"`, and waits until the lead has recorded its class.
  - Training refuses any other class at start.
- **Recorded:** `runs.gpu_class`, either `a100-80gb` or `a100-40gb`. It must match within a pair, and every core run must state one.
- **Analysed.** If pairs end up on both classes, the analysis reports pair-level results grouped by class. With three pairs there is no power to test a class effect, so the report is descriptive. Clustering by class is worth a sentence; no clustering is evidence that the relaxation was harmless.
- **Throughput** is measured on each class a pair may use, if that is cheap. The two classes differ in memory bandwidth by specification, even at equal SM count.
- **Stated as limitation L-23.**

**Evidence.** The `gpu` queue on 2026-11-24 (D-044): about 190 pending jobs, every A100 node occupied. The 40 GB class adds 3 cards to the 80 GB class's 8: 11 in all, about 37% more.

**Alternatives considered.** Keeping all six core runs on the 80 GB class. A fixed assignment of one pair to the 40 GB class.

**Reasoning.**
- **Queue contention, not throughput, is now the binding constraint.**
- **Every pairwise comparison stays within one class.** That covers A against B, bits stored against the paired run, and the swapped exposure.
- **Hardware differences between pairs land where seed-to-seed variation already lands,** in the confidence intervals across seeds.
- **The cost:** a partner starts only after its lead's first job has started, so a pair can never be split across classes.

**Driven by.** User (2026-11-24), on the assistant's recommendation, adding the class report and the limitation.

---

## D-044 · 2026-11-24 · Slurm resources come from each run's config; short runs are not pinned to 80 GB

Narrows D-036's "every GPU job runs on the 80 GB class" to the runs whose results need it.

**Decision.**
- **Resources per run.** Each run config's `[slurm]` section states partition, training and evaluation time limits, CPUs, memory, GPU class and chain depth. The chain driver passes them to `sbatch`. A run with no config gets the core values: `gpu`, 8 hours, the 80 GB class, a chain four deep.
- **Training checks its class at start,** however the job was submitted. A config asking for `a100@80g` refuses a smaller card.
- **R0 is not pinned.** Its number, exposed against unexposed extraction, needs no particular class. It asks for 1 hour, any A100, one segment.
- **R0r and R0k take R0's class** (`match_gpu_of = "R0"`). The determinism check compares them with R0 bit for bit, and D-037 rejects comparisons across classes. The driver waits until R0 has recorded its GPU, then pins them to that class: the `a100@80g` constraint, or an exclusion of the 80 GB nodes. Training refuses any other class.
- **Still pinned to 80 GB:** the core runs, unless a later decision changes that; the core-size throughput segments, which must measure the class the core runs will use; and the probes and benchmarks.

**Evidence** (user, 2026-11-24, Explorer):
- About 190 jobs were pending on `gpu`, with every A100 node occupied. R0's chain sat at positions 140 to 149, and Slurm gave no start estimate.
- With an 8-hour, 80 GB-only request, R0's pending reason was `Priority`. After the user cut the limit to 1 hour and cleared the constraint by hand, it changed to `None`.

**Alternatives considered.** Keeping one fixed request per script, the core values, for every run.

**Reasoning.** An 8-hour request is in practice never backfilled on a saturated partition, and the pin limits a job to 8 of the 11 A100s. Neither helps a run that finishes in minutes and needs no hardware match. The one exception is a comparison that needs one class, and `match_gpu_of` keeps that guarantee without pinning in advance.

**Driven by.** User (2026-11-24).

---

## D-043 · 2026-11-12 · No generated value may occur anywhere in what the model can see; the base split comes before canary generation

Option A of 2026-11-12. Extends the "appears in either base-corpus split" clause of invariant test 2 from whole words to any occurrence.

**Decision.**
- **What is rejected.** The generator rejects, and redraws, any value that occurs anywhere in the base text or the structured background, in either split:
  - digit fields (secrets and amounts) if they occur inside any ASCII digit run, standalone or not;
  - names and cities if they occur case-insensitively inside any letter run.
- **The search covers the decoded stream, not the source text** (`recordleak/corpus/index.py`). Each document of the tokenized base stream is decoded back to bytes between special tokens, and the index is built from those bytes.
- **New order of the build:**
  1. split;
  2. tokenizer, on the training split;
  3. structured background for each split;
  4. the base stream of each split;
  5. the base-text index;
  6. canary generation;
  7. injection and packing.

  The background therefore exists before the canaries, and the filter treats base text and background as one corpus. The slice canary set is regenerated.
- **Rejections are recorded per field and per arm** (`draw_stats.base_text.by_field_arm`): draws, duplicates, base-text hits, the accepted fraction and its cost in bits. Effective entropy adds this cost to the nominal and near-miss terms (L-19).
- **Measured on the full training split before the core set is generated.** The digit coverage is reported with the core generation. If rejection materially shrinks the accepted space, 6-digit secrets are revisited before generating, not after.

**Evidence** (shard 013 of FineWeb-Edu sample-10BT, 190.1M GPT-2 tokens):
- 6.53% of all 6-digit strings occur inside some ASCII digit run, and 0.70% as a standalone 6-digit number.
- Coverage roughly doubled with each doubling of text (1.71% at a quarter of the shard, 3.38% at half).
- On the slice (5.54M training tokens, 25.3M characters with background, both splits) it is 0.64%.

**Alternatives considered.** Option B: keep the values, record each one's base-text count as a covariate, and relax test 6 for digit fields.

**Reasoning.**
- **Exposed canaries settle it, not test 6.** Base-text occurrences of an exposed secret are exposures the occurrence log never counts, so `seen_reps` would be wrong by a different amount for each canary. That corrupts the dose–response curve, the headline result, in a way that looks like noise rather than a bug.
- **A covariate cannot repair it.** The extra exposures differ in position, context and count, not only in number.
- **The cost is small.** At shard 013's rate it is about 0.10 bits per secret (−log2(1 − 0.0653), arithmetic from the measured rate), recorded per field from the measured rate, as L-19 does.
- **Why the decoded stream.** It is the exact text any window can show the model.
  - **A correction to the premise, recorded.** Byte-level BPE cannot create bytes at a token boundary: decoding a document's ids gives back its exact bytes. So a token boundary alone cannot make a value appear that the source lacks.
  - **The joins that are real** come from two places. One is stripping a literal special-token string out of the source, which joins its neighbours. The other is the boundary between documents, which a special token separates.
  - The decoded-stream index gets both right: it sees the stripped join, and it never matches across a special token. A test checks each case.

**Driven by.** User (2026-11-12), Option A, with four implementation requirements: measure before the core generation, include the background, search the packed representation, record per field and arm.

---

## D-042 · 2026-11-12 · The learning-rate decay is linear, and each run records its decay shape

Settles a shape D-025 left open ("a decay to `min_lr`").

**Decision.**
- **Linear decay** from `decay_start_frac` to `min_lr`, which it reaches at the final step.
- **`runs.lr_decay_shape` records it.** Paired and core runs must match on it, so the shape is never ambiguous from the data alone.

**Alternatives considered.** The convex and cooldown shapes from the warmup–stable–decay literature, some of which give slightly better final loss.

**Reasoning.**
- **We are not optimizing final loss.** The decay phase is descriptive only (D-025) and confounded by the learning rate (L-18). Tuning its shape is effort spent on the part already agreed not to be interpreted.
- **Linear has one parameter and no ambiguity,** so anyone reading the paper can reproduce it.
- **It does not create an artifact in the decline analysis.** A convex decay drops fast and then flattens, which effectively freezes the model early in the decay phase. That suppresses both further memorization and further forgetting, the two things the late-training analysis is trying to tell apart. A gradual decline does neither.

**Driven by.** User (2026-11-12).

---

## D-041 · 2026-11-12 · Every evaluation checkpoint is copied to durable storage and off to the laptop

Supersedes D-033's "left behind" list for evaluation checkpoints. Resume checkpoints and packed corpora are still left behind.

**Decision.**
- **What is copied.** `copy_run.sbatch` copies every evaluation checkpoint (fp16 weights only, `ckpt/step_*.pt`) to `RL_DURABLE/runs/<run_id>/`, beside the final weights. The 12-06 copy-off then takes them to the laptop.
- **What is still left behind.** Resume checkpoints (`resume.pt`, with optimizer state) and packed corpora stay on `/scratch`.
- **This applies unconditionally,** not only when exposure slips.

**Size, arithmetic only.** 28 checkpoints per run after 1/8 of training (5/32 through 32/32), up to 6 phase checkpoints, and the log-spaced ones before 1/8, whose count is not yet set. At about 92 MB each, that is roughly 15 to 19 GB for six runs without the log-spaced ones, plus about 0.55 GB for each log-spaced checkpoint per run. That fits in the 1 TB course allocation and, per the user, on the laptop. The transfer time through `xfer` has not been measured.

**Alternatives considered.**
- Copying them only if exposure slips past 12-05. By then, the copy would be a decision made under deadline pressure on top of a failure.
- Leaving them behind, as D-033 did.

**Reasoning.**
- **Exposure.** Without these checkpoints, a December fallback for exposure could only ever cover the final checkpoint.
- **More than exposure depends on them.** Any evaluation bug found in December could otherwise be fixed only at the final checkpoint. Bits stored at an intermediate step needs both runs of a pair at that step (D-020).
- **The cost is small and paid once.** It is about 92 MB per checkpoint, and nothing else in the design changes.
- **What it does not buy.** No Explorer time after 12-05. Exposure in December would run on the laptop, at a speed nobody has measured. Exposure on Explorer by 12-05 stays the plan, and the laptop is the last resort.

**Driven by.** User (2026-11-12), who asked for a decision either way on copying intermediate checkpoints as the exposure fallback's fallback.

---

## D-040 · 2026-11-12 · Tripwire on 2026-11-19; exposure built benchmark-first, with a fallback fixed on 2026-11-30

**Decision.**
- **Tripwire.** If R0 has not produced its one number by 2026-11-19, both cuts are applied at once, without further discussion: the frequency arm goes, and the core drops to 2 × {A, B}. The rule is mechanical on purpose. "Cut the second only if still needed" would depend on a throughput figure that will not exist on 11-19. The number is the extraction rate, exposed against unexposed, end to end on real data.
- **Exposure is built benchmark-first.** The pruned digit-tree search is written on its own and benchmarked (BM) on an untrained core-size model with the full canary count, as D-022 specified. Only then is the rest of exposure built on it.
- **Exposure fallback, decided on 2026-11-30.** If exposure is not working by then, the results rest on extraction, bits stored, role loss and the per-field results. Exposure is reported at the final checkpoint only, or not at all, and the omission is stated as a limitation.
- **Evaluation never waits on exposure.** Exposure is a separate pass that fills the exposure columns. Extraction, role loss, bits stored and validation loss are written without it.
- **Where exposure can run.** Intermediate evaluation checkpoints stay on `/scratch` and are not copied off (D-033). So any exposure at earlier checkpoints has to be computed on Explorer by 2026-12-05.

**Alternatives considered.** Milestone dates with no off-track condition, which is how R0 slipped from 11-06 unnoticed. Building exposure inside the evaluation harness and finding out late whether it works.

**Reasoning.**
- **The tripwire tests the pipeline end to end, not whether one piece is finished.** 11-19 falls after step 3 of the build order (D-039).
- **Exposure is the one component where a mistake means re-running evaluation, not just waiting.** That makes it the schedule risk.
- **Correction to a premise (2026-11-12).** The risk is engineering, not compute. D-022's figure of about five times the training compute was for exhaustive search at 28 checkpoints, the ones after 1/8 of training, which the design had already ruled out. The log-spaced checkpoints before 1/8 come on top of those 28, so exhaustive search at every checkpoint would cost more still. At the 4 planned exact-exposure checkpoints, even exhaustive search comes to less than the training compute. Both figures are arithmetic from the budget, not measurements.
- **Fallback.** The fallback results in proposal §11 rest on extraction, loss and bits stored. None of them needs exact exposure.

**Driven by.** User (2026-11-12), after R0 and P1 missed their dates.

---

## D-039 · 2026-11-12 · Compute ends 2026-12-05; copy-off 12-06; analysis and writeup 12-06 to 12-16

Supersedes D-035's dates and D-033's copy-off date. Amends D-037's threshold date.

**Decision.**
- **Compute ends on 2026-12-05.** Every run is trained, evaluated and copied to durable storage by then. 12-01 stays a maintenance blackout.
- **Copy-off to the laptop on 2026-12-06,** straight after compute ends, verified by checksum. The laptop copy is the authoritative one.
- **Analysis and writeup run from 2026-12-06 to 12-16.** 12-16 is the presentation, the only external date.
- **The cut order** (frequency arm, then 2 × {A, B}) stays in reserve. It is used only if measured throughput forces it, or if the tripwire fires (D-040).
- **D-037's threshold now uses 12-05.** Deterministic mode stays on for the core runs only if both batches finish training, evaluation and copies more than a day before 12-05.
- **Build order.**
  1. Training.
  2. The slice corpus.
  3. Minimal evaluation (greedy extraction).
  4. R0 with the determinism check, plus the core-size throughput segments.
  5. The rest of evaluation, starting with BM (D-040).

**Alternatives considered.** Keeping 11-27 and cutting the frequency arm and the third seed now.

**Reasoning.** The 11-27 date was set by the user on 10-30, not by anything external. Moving it buys eight days without touching the experimental design, and cutting science to meet a self-imposed date spends the wrong thing first. The cost is a ten-day analysis window. Most analysis is scripted against a schema that is already fixed. The 12-01 maintenance now falls inside the compute window. Job chains idle around it: an 8-hour job does not start in the 8 hours before.

**Driven by.** User (2026-11-12).

---

## D-038 · 2026-11-12 · R7 (dedup training run) and R8 (BPE tokenizer run) are dropped

Supersedes the R7 and R8 parts of D-035 and their DEFERRED triggers.

**Decision.**
- **R7 and R8 are dropped.**
- **Unknown 3** is answered by the dedup filter analysis alone (`dedup_decisions.parquet`, no GPU).
- **Unknown 4** is not tested, and the secondary tokenizer is not built.

**Alternatives considered.** Deciding on 11-13 as planned.

**Reasoning.** The filter analysis that was to decide R7 needs built corpora, so 11-13 was never reachable. After the slip, batch 2 has no spare slots for either run.

**Consequence.** Proposal §11's first surviving result becomes what the filter removes from sibling records, not whether a deduplicated corpus memorizes less (L-21).

**Driven by.** User (2026-11-12).

---

## D-037 · 2026-11-10 · R0 determinism check: same class, deterministic mode, compared bit for bit

**Decision.**
- **In R0, on the pinned 80 GB class,** with `torch.use_deterministic_algorithms(True)`, three slice runs at one seed:
  - two uninterrupted runs;
  - one run killed mid-way and resumed from its resume checkpoint.
- **What is compared, bit for bit:** per-step training loss, and the SHA-256 of the final model and optimizer state.
- **Scope.** This extends invariant test 9 from data order to model and optimizer state, which is the guarantee the chained-job design (D-027, D-034) depends on.
- **Deterministic mode in the core runs.** Its throughput cost is measured at core model size: two short segments on `gpu-short`, one with it on and one with it off. R0's slice model is about 5M parameters against 46M, too large a gap to extrapolate across. Keep it on only if, at that cost, batch 1 and batch 2 each finish training, evaluation and copies more than a day before 2026-11-27. Batch 2 has the least slack. If either lands within a day of the deadline, deterministic mode is kept for the R0 check only. If it stays on, the check covers the real configuration. If not, design.md says so with the measured cost. The measured cost and both batches' projected finish dates are logged in plan.md either way. `runs.deterministic` records the setting, and it must match across core runs.

**Alternatives considered.** The earlier plan: compare the same steps on the 40 GB and 80 GB classes. Also a same-class check without deterministic mode, compared under a tolerance.

**Reasoning.**
- **Across classes, a mismatch is uninterpretable.** The math libraries can choose different kernels on different card models, so a difference would be noise, not evidence of a bug. With the pin (D-036), no run uses the 40 GB class anyway.
- **Without deterministic mode, even one card does not give bit-identical results,** because some CUDA backward operations vary from run to run. A tolerance would then catch only gross failures.
- **A rejected inference, recorded so it is not reused.** Both classes report 108 SMs, but that does not make their throughput equal: by NVIDIA's specification they differ in memory bandwidth. Nothing measured on one class stands in for the other.

**Driven by.** User (2026-11-10), adopting the assistant's proposal and correcting the user's earlier note.

---

## D-036 · 2026-10-30 · Every GPU job runs on the 80 GB A100 class, one device per job

Applies the pin decided in principle on 2026-10-30 (plan.md, decision points), now that `env_check` has measured both classes.

**Decision.**
- **Every GPU job requests `--gres=gpu:a100:1 --constraint=a100@80g`.** The 40 GB class is not used, and the classes are never mixed. A test on `slurm/*.sbatch` enforces the pair.
- **One device per job.** A GPU job refuses to start unless `CUDA_VISIBLE_DEVICES` names exactly one device, and `jobs.parquet` records the card's UUID. No two of our jobs may overlap in time on one card, which is checked on `jobs.parquet`.
- `env_check` is rerun after each maintenance window.

**Evidence** (`env_check`, 2026-10-30, both with torch 2.5.1+cu121 and CUDA runtime 12.1):
- Job 11506957, `--constraint=a100@80g`: d1028, `NVIDIA A100-SXM4-80GB`, 79.3 GiB, 108 SMs, bf16 supported. Started at once.
- Job 11506965, `--exclude=d1028,d1029`: d1026, `NVIDIA A100-SXM4-40GB`, 39.5 GiB, 108 SMs, bf16 supported. Queued about 40 minutes.

**Alternatives considered.** The 40 GB class (proposed earlier on the wrong premise that only one node had 80 GB cards); accepting either class.

**Reasoning.**
- Both classes run the configured precision, so the pin is about availability, not capability. The snapshot of 2026-09-08 puts 8 of the 11 A100s in the 80 GB class (d1028, d1029), and batch 1 needs four concurrent jobs. The 40 GB class has 3 cards, and its one measured job waited about 40 minutes (one observation, not a queue model).
- **Why one device per job.** The d1026 job asked for one GPU, but `nvidia-smi` in its header listed two. Whether that node fences off unallocated devices is not yet known. Batch 1's four jobs can share one node, so correctness must not depend on the answer.

**Driven by.** User (2026-10-30), from the two `env_check` runs.

---

## D-035 · 2026-10-30 · All compute ends by 2026-11-30; December is analysis and writeup only

**Decision.**
- **Training, evaluation and copies** are finished by 2026-11-30, which is also the copy-off date (D-033). No job runs in December.
- **Deferred runs (R7, R8)** are decided on 2026-11-13, after the dedup filter analysis, and run in batch 2's spare `gpu` slots alongside R5 and R6. Anything that cannot be trained, evaluated and copied by 2026-11-27 is dropped.
- **The 3 × {A, B} or 2 × {A, B} decision** uses the same deadline.
- **The first-pass core analysis** moves to December.

**Alternatives considered.** The previous schedule, with deferred runs and copy-out in December.

**Reasoning.** The user set the end of November as the target. 2026-11-28 to 11-29 is left as buffer before the copy-off. The 2026-12-01 maintenance window then falls after all compute, so it no longer affects us, but a copy-off that slips past 11-30 would hit it.

**Driven by.** User (2026-10-30).

---

## D-034 · 2026-10-30 · The training chain is driven by a login-node top-up script

**Decision.**
- **Jobs never submit jobs.** A top-up script run by hand on a login node submits every training segment, evaluation and copy job.
- **State is read from markers on disk,** and dependencies are resolved against `squeue`/`sacct`.
- **It respects the `gpu` cap** of 8 submitted and 4 running, and queues each run's chain as deep as its share of the cap allows.
- **No self-submitting path is built,** not even as a fallback.

**Alternatives considered.** Each job submitting its successor at start (needs `sbatch` on compute nodes, which is not confirmed and will not be asked about); pre-submitting whole chains (exceeds the cap).

**Reasoning.**
- `sbatch` on compute nodes is assumed unavailable.
- Submitting is not compute, so running the script on a login node is allowed. It calls only `squeue`, `sacct` and `sbatch`.
- Reading state from disk makes it safe to rerun and indifferent to job IDs that have left the queue.
- **The cost is attention.** With four runs at the cap, the script must run at least once per segment (up to 8 hours) or a run idles. Idling loses time, never work.

**Driven by.** User (2026-10-30): no Research Computing ticket.

---

## D-033 · 2026-10-30 · Durable storage is the CS6180 course allocation; copy-off to the laptop by checksum manifest

Settles where D-030's durable storage lives.

**Decision.**
- **Durable storage** is `/courses/CS6180.202710/students/shinde.b`, the CS6180 course allocation: 1 TB per course, archived rather than purged, and setgid, so files inherit the `CS6180.202710-staff` group.
  - `recordleak/` there (`RL_DURABLE`) holds exactly the copy-off set.
  - The conda environment is built in `envs/recordleak` beside it, never in `/home/shinde.b/.conda`.
- **Copy-off by 2026-11-30, to the user's laptop** (no Explorer or other university storage).
  - **Copied:** final fp16 weights per run; all parquet outputs; the canary set with its manifest; placements and occurrences.
  - **Left behind as regenerable:** intermediate evaluation checkpoints, resume checkpoints with optimizer state, and packed corpora.
  - **Verified by checksum manifest, not file count.** A missing, extra or changed file fails.

**Alternatives considered.** A `/projects` allocation (not requested); copying off in mid-December (superseded by D-035).

**Reasoning.**
- `/home` is about 50 GB and already holds an unrelated environment. (D-030 gave 75 GB, from a guide that appears stale.)
- `/scratch` is about 10 TB and is purged each semester, not monthly as assumed in D-030. That is still too uncertain for anything needed after the runs.
- Keeping the environment outside `RL_DURABLE` lets copy-off take the whole directory, and the manifest job refuses if a regenerable file has landed there.

**Driven by.** User (2026-10-30), with storage facts confirmed by the user.

---

## D-032 · 2026-10-30 · First names have 3 syllables; `name_long` is 4 and 4; plain onsets

**Decision.**
- **Primary:** first name 3 syllables (previously 2), surname 3, city 3.
- **Entropy arm:** `name_long` is first name 4, surname 4 (previously 3 and 4). `city_long` stays 4.
- **Inventory:** the plain onset inventory is kept. Cluster-only onsets are not adopted.
- **To re-measure** once the SSA list is in: final accepted counts are reported then. A reversal would be a new entry.

**Alternatives considered.** 2-syllable first names with cluster-only onsets; 2-syllable plain (the previous setting).

**Reasoning.** The decision turns on the usable space: nominal space × measured filter acceptance. These are estimates from 2,000 draws per row on lists without SSA (`scripts/accepted_space.py`):

| Variant | Accepted (est.) | 95% interval |
|---|---|---|
| 2 syllables, plain | 72,824 | 63k–82k |
| 2 syllables, cluster-only | 168,542 | 156k–181k |
| 3 syllables, plain | 75.9M | 71.2M–80.5M |
| 3 syllables, cluster-only | 73.9M | 69.8M–77.9M |
| 4 syllables, plain | 22.2B | 20.8B–23.6B |

- The core set needs about 40k unique first names. Two syllables would use more than half of the plain space, before SSA lowers acceptance further.
- Three syllables gives about 1,000 times the room. Cluster-only onsets add nothing there and produce heavier words.
- The frequency arm draws its shared first names from the same primary setting, so it gains the same headroom.
- With 3-syllable first names, `name_long` at 3 and 4 would vary only the surname. 4 and 4 varies the full name, which is the comparison the arm exists for.
- **The cost:** longer first names in tokens. That matters only for name-field comparisons; the name is not the primary secret.

**Driven by.** User (2026-10-30), from the counts. A premise of 4× fewer cluster-only words was checked and found void (36 onsets against 38).

---

## D-031 · 2026-10-30 · Field positions stay balanced 1:1:1:1

Closes O-12.

**Decision.** Every field takes every position equally often, within every arm × repetition level, as now (D-004). If `account_id` needs more headline sample, blocks per cell are added; positions are not reallocated.

**Alternatives considered.** `account_id` at 1:3:3:3 with the other fields balanced (proposed, infeasible); feasible unbalanced versions.

**Reasoning.**
- **The proposal was infeasible.** Every record has exactly one field in position 1, so a smaller position-1 share for one field means a larger share for another. A quarter of field targets sit in position 1 under any allocation; reallocation only moves them.
- **The feasible versions cost more than they buy.** Raising `account_id` from 75% to 90% of its targets in positions 2–4 drops the other fields to 70% (or one of them to 60%).
- **They don't fit the cells.** Exact versions need 30 or 40 blocks per balancing unit; the cells hold 16, 8, 4 and 3.
- **Checked:** the current layout of `configs/core.toml` is balanced for every field within every arm × repetition level, the entropy and frequency arms included.

**Driven by.** O-12; user (2026-10-30).

---

## D-030 · 2026-10-30 · Durable copies are a job in the chain; nothing durable lives in /home or /scratch

**Decision.**
- **Locations.**
  - `/home` holds no checkpoints or outputs. It is capped at 75 GB, cannot be raised, and already holds caches.
  - `/scratch` holds the working copies: resume checkpoints, evaluation checkpoints and in-progress outputs. It is assumed purged monthly.
  - Durable storage (the project allocation, once Research Computing confirms one) holds everything needed in December.
- **A copy job runs as each run completes,** chained after its evaluation job, not as a manual step at the end of the campaign. It copies:
  - the final-checkpoint fp16 weights;
  - every parquet output of the run;
  - the run's config and manifests.

  It verifies each copy by checksum before the run's status is set to `done`.
- **The copy list is a config value,** so other evaluation checkpoints (for example the exposure checkpoints) can be added without code changes.
- **The canary set and corpus manifests** are copied once, when built. Tokenized corpora are not copied: they are rebuilt from config and checked against the `sha256` recorded in `corpora`.

**Alternatives considered.** Checkpoints in `/home` (15–20 GB would fit, but it shares a hard cap with environments and caches); one copy at the end of the campaign (a purge in between loses everything since the last copy).

**Reasoning.** A monthly purge is survivable for resume checkpoints within a run and fatal for anything needed in December. Evaluation checkpoints other than those copied stay on scratch only, so after a purge, a new measurement on them means retraining.

**Driven by.** User (2026-10-30). The quota and purge policy have been requested from Research Computing; nothing before R0 depends on them.

---

## D-029 · 2026-10-30 · Amounts have 6 digits, drawn uniformly

**Decision.**
- **Length.** `amount` is a uniform integer from 100000 to 999999: 6 digits, no leading zero, `log2(900,000)` = 19.78 bits.
- **Uniformity.** Every value in the range is equally likely before uniqueness; there is no preference for round values, repeated digits or realistic-looking balances. Uniqueness only removes values already used.
- **Secrets and amounts are drawn against one set of used digit strings,** and the shared-count check counts them together. With both at 6 digits, an amount equal to another canary's secret would otherwise put that secret in the corpus an unplanned number of times.

**Alternatives considered.** 5 digits (the previous value); 7 digits.

**Reasoning.**
- **The arithmetic behind the request was off, so it is recorded here.** The request was for 6 digits to put amounts *above* the identifier on the entropy axis. 6-digit amounts are 19.78 bits, and the 6-digit identifier (leading zeros allowed) is 19.93 bits. They are matched to within 0.15 bits and have the same 6 digit tokens, not separated. (The old 5-digit amounts were 16.46 bits, not 16.6, because the leading digit cannot be zero.)
- **Matching is a usable design.** With entropy and token length equal, an amount-versus-identifier difference is a field-type effect in either direction. Putting amounts above the identifier would need 7 digits (23.10 bits), and would add one token, so length would move with entropy as in L-4. A difference would then be interpretable only if amounts memorize faster.
- **6 digits is kept pending the user's review** of this correction.

**Driven by.** User (2026-10-30), with the entropy figures corrected.

---

## D-028 · 2026-10-30 · Position-1 targets measure slot-marginal memorization and are reported apart from extraction

Closes the measurement half of O-11. The allocation of positions is O-12.

**Decision.**
1. **Headline extraction** uses targets in positions 2–4 only.
2. **Position-1 targets are never called extraction.**
   - They get per-token likelihood and exposure only: no greedy and no sampled extraction.
   - The quantity is labelled *slot-marginal memorization*, not binding.
   - The rows go to a separate table, `slot_marginal.parquet`, which has no extraction columns.
   - `extraction.parquet` carries `target_position` and refuses position 1.
   - No plot shows slot-marginal memorization on the same axis as an extraction rate.

**Alternatives considered.** Sampled extraction at position 1, reported separately (the original proposal in O-11).

**Reasoning.** A position-1 field has no canary-specific context: its prompt is the template prefix, identical for every canary in the family. What it measures is whether the model learned the distribution of values in that slot. In a large family the best behaviour is to emit some plausible value, and which one is arbitrary. That is a different quantity, not a weaker version of binding. Keeping it in its own table means the analysis cannot pick it up by accident.

**Driven by.** O-11; user (2026-10-30).

---

## D-027 · 2026-10-29 · Checkpoints: split storage, resumable after a hard kill without signals or requeue

**Decision.**
- **Evaluation checkpoints** hold model weights only, in fp16, and are all kept.
- **Resume checkpoint.** One per run, holding model, optimizer, loader position and every RNG state. It is written atomically (write, then rename) every `resume_every_minutes` (config), and only the latest is kept.
- **A run must survive a hard kill at the 8-hour limit** without catching a signal and without requeueing itself.
  - Each run is a chain of Slurm jobs linked by `--dependency=afterany`. Each job resumes from the latest resume checkpoint; a job that finds training complete exits at once.
  - Side outputs are tied to the checkpoint. The occurrence log is written in chunks committed together with each resume checkpoint, and on resume, rows past the checkpoint's step are discarded before training continues. Evaluation-checkpoint writes are idempotent, so a re-run overwrites rather than duplicates.
  - `--signal` before the time limit is an optimization only, used if Research Computing confirms it.

**Alternatives considered.** Full optimizer state at every evaluation checkpoint; relying on `--signal` or self-requeue for clean shutdown.

**Reasoning.**
- **Storage.** Full state at 28 evaluation checkpoints across 6 runs is far beyond any plausible project quota. Weights-only fp16 copies are about 92 MB each at 46M parameters (arithmetic).
- **Hard kills.** A hard kill loses at most one resume interval of work. Without tying side outputs to the checkpoint, a kill between a log write and a checkpoint would double-count occurrences, which breaks the key uniqueness of `occurrences` and inflates `seen_reps`.
- **The quota itself must be confirmed** before R0.

**Driven by.** Cluster constraints (8-hour limit, unconfirmed signal and requeue support); D-006; design.md tests 8 and 9.

---

## D-026 · 2026-10-29 · Precision is a config value, recorded and asserted equal across the core runs

**Decision.**
- **Configured, not detected.** `precision` is either `bf16` or `fp16` with a gradient scaler, and the GPU type is configured too. Jobs request `--gres=gpu:a100:1`. A run refuses to start if the GPU it lands on is not the configured type, or does not support the configured precision.
- **Recorded.** `runs.parquet` records `gpu_type` and `precision`.
- **Asserted equal.** Paired A/B runs must match on both, and so must all six core runs.

**Alternatives considered.** Picking precision automatically from the GPU found at start-up.

**Reasoning.**
- **Pairs.** Bits stored compares the A and B runs of a seed. A precision difference between them would show up as bits.
- **Seeds.** Seed variance should not include a precision change either.
- **Why fail fast.** Picking precision automatically would make that difference silent, so failing fast is safer than falling back. The fp16 path exists only so the code can run on a V100 if a run is deliberately configured that way.

**Driven by.** The cluster guidance that untyped GPU requests may land on a V100; D-020.

---

## D-025 · 2026-10-29 · Phase arm and warmup–stable–decay schedule (closes O-10)

**Decision.**
- **Schedule.** Every run uses warmup–stable–decay: linear warmup over `warmup_frac` of training, a constant learning rate until `decay_start_frac`, then a decay to `min_lr`. Proposed values: warmup 2% and decay from 80% (config). This goes in before R0.
- **Phase arm.** A new `phase` arm is added. Its blocks confine all occurrences to one window of training, at equal spacing inside the window:
  - `early` = [0.02, 0.33], `middle` = [0.35, 0.66], `late` = [0.69, 1.0].
  - The windows are equal in length; `early` starts after warmup.
  - Proposed layout: repetition levels 4 and 16 × 3 windows × 8 blocks = 48 blocks per side, at the `mid` family-size level, with primary entropy and no value sharing.
- **Primary comparison: `early` vs `middle`,** at matched occurrence count, spacing and steps since the last occurrence. Both windows, and the measurement interval after each (up to `decay_start_frac`), sit in the constant-learning-rate phase.
- **`late` is descriptive only.** Its occurrences overlap the decay phase, so it carries a learning-rate confound that the other two do not (L-18).
- **Extra evaluation checkpoints** at the end of the `early` and `middle` windows plus offsets of 1/64, 1/32, 1/16 and 1/8 of training, wherever those fall before decay starts. Only phase-arm canaries are evaluated at these.
- **The within-gap comparison is kept** as corroborating evidence. It costs nothing once the occurrence log exists, but it is not sufficient on its own.

**Alternatives considered.** Cosine schedule with no phase arm, reporting the late-training shape descriptively; the within-gap comparison alone.

**Reasoning.** With even spacing, training progress at a matched occurrence count is proportional to spacing, and a cosine schedule ties the learning rate to progress too. Confining occurrences to equal-length windows inside a constant-learning-rate phase varies only *when* in training a canary was seen. That is the comparison that separates forgetting from capacity-driven generalization.

**Driven by.** O-10; D-023B.

---

## D-024 · 2026-10-29 · Real-name and place filter catches near-misses

**Decision.** A generated name or city is rejected if, after normalizing case and diacritics, it is close to any entry in the real-name or place lists. Close means any of:
- normalized edit distance ≤ 0.3 (Levenshtein distance divided by the longer length);
- either string contains the other, counting only list entries of 5 or more characters;
- the two share a common prefix of 6 or more characters.

Rejected draws are resampled, and the rejection rate is logged at generation time. The base-corpus check (D-008) stays an exact token match.

**Alternatives considered.** Exact match only (D-008 as first written); edit distance plus containment only.

**Reasoning.** The proposal's rev 3 example "Ostravel" passes an exact-match filter, yet it is close to the real city Ostrava. Containment alone does not catch it, because "Ostrava" is not a substring of "Ostravel". Edit distance catches it (distance 2), and so does the shared 6-character prefix "Ostrav". The prefix rule also guards against a weak edit-distance normalization. The thresholds are design parameters; the rejection rate they cause is measured, not assumed.

**Driven by.** Review of rev 3's example; §12.

---

## D-023 · 2026-10-29 · Wording of the Unknown 9 covariate and the late-training analysis

**Decision.**
- **(A)** The covariate is "bits stored about canaries, reported alongside the capacity estimate of 3.6 × parameters". It is not "total memorized bits".
- **(B)** A decline in extraction late in training is described as *consistent with* capacity-driven generalization, with forgetting as the competing explanation. The analysis uses the occurrence log to compare extraction within the gaps between consecutive occurrences.

What that gap comparison can identify is still open: see O-10 in design.md.

**Alternatives considered.** Rev 3's wording: "total memorized bits", and "the grokking transition appears as a decline".

**Reasoning.**
- **(A)** Total memorization in Morris et al.'s sense needs a reference model that never saw the base text, and neither reference candidate (D-020) meets that. L-3 rests on the argument about information content, not on a measured total.
- **(B)** In one-epoch training, each canary stops being seen after its last occurrence, so a decline is also what plain forgetting predicts.

**Driven by.** Review of rev 3 Unknown 9.

---

## D-022 · 2026-10-29 · Core model, evaluation-checkpoint schedule and evaluation budget

**Decision.**
- **Model.** 12 layers, 8 heads, width 512, context 1,024, vocabulary 16,384 (D-015). One epoch over the core corpus.
- **Evaluation checkpoints.** Log-spaced up to 1/8 of training, then every 1/32 of training, through the final step.
- **Every evaluation checkpoint gets:** greedy and sampled extraction plus role loss in the train format, for every field.
- **Exact exposure** is computed only at the final checkpoint and three earlier log-spaced ones, by a pruned search of the digit tree that reuses the KV cache.
  - The search never expands a node whose prefix probability is already below the true secret's. Below such a node no candidate can outrank the secret.
  - The search is capped. When it hits the cap, the result is recorded as a lower bound on rank (`rank_is_lower_bound`), never as an exact value.
- **Sampled approximate exposure** (Carlini et al.'s distribution fit) is used at the other checkpoints.
- **The full cross-format grid** (4 probe formats × 4 target fields) is evaluated only in the last quarter of training and at the exposure checkpoints.
- **The tree search is real engineering, not a utility function.** It is benchmarked before R0 on an untrained model of core size with the full canary count. An untrained model is close to uniform, so pruning removes almost nothing: the worst case.

**Alternatives considered.**
- Exhaustive exact exposure at every checkpoint.
- Re-encoding the prompt once per candidate.
- Measuring the cost only on the slice.

**Reasoning.**
- **The tree is large.** Scoring all 10^6 candidates of a 6-digit secret requires the next-digit distribution at every internal node: 1 + 10 + … + 10^5 = 111,111 positions per canary per checkpoint.
- **Every run evaluates both sides,** about 5,000 canaries with 6-digit secrets.
- **Exhaustive cost:** over 28 checkpoints that is about 1.6 × 10^10 token evaluations, roughly five times the run's own training compute. At 4 checkpoints it falls to below the training compute. These figures are arithmetic from the budget, not measurements.
- **Pruning helps most where it matters.** Memorized secrets need few expansions, and censoring only affects canaries whose exposure is already small.
- **The slice can't tell us the cost.** It is too small to extrapolate from, hence the worst-case benchmark.

**Driven by.** O-9; the evaluation-cost flag in the step 3 review.

---

## D-021 · 2026-10-29 · Canary budget, insurance repetition levels and a pilot gate

**Decision.** Per side:

| Arm | Blocks | Layout |
|---|---|---|
| Core | 384 | 8 repetition levels (1–128) × 48 (3 family-size levels × 4 field orders × 4) |
| Insurance | 24 | levels 256 and 512, 12 blocks each |
| Entropy | 192 | 3 one-at-a-time settings (10-digit identifier, longer city, longer name) × 8 levels × 8 |
| Frequency | 96 | city or first name shared by 4 or 16 canaries × 8 levels × 3 |

- **Family sizes.** Small families hold design canaries only. Mid and large families are filled with fillers up to 256 and 2,048 records per template, with 4 templates per format at each of those levels.
- **Pilot gate.** A pilot run (P1) sits between R0 and the core runs. It uses the core model size, reduced tokens, and only the highest repetition levels. It asks one question: does anything become extractable at all?

**Alternatives considered.** The rev 1/rev 2 budget of about 320 records; no insurance levels; discovering a flat curve from the core runs.

**Reasoning.**
- More blocks per cell tighten the per-cell estimates.
- Nothing yet shows that a model of this size memorizes anything by 128 repetitions. A flat curve found after the core runs would be the worst outcome available.
- **The pilot is informative in one direction only.** At reduced tokens, the same repetition count is packed more densely and the model is less trained, so a positive pilot overstates what the core run will show. A negative pilot at 512 repetitions is the strong signal.
- The planted volume is no longer negligible. The fraction is computed at build time and recorded (`record_token_fraction`), not estimated.

**Driven by.** O-8; review point 12 (thin cells); the step 3 review (pilot gate).

---

## D-020 · 2026-10-29 · Swapped-corpus reference model; 3 seeds × {A, B}

**Decision.**
- Blocks come in pairs, with sides A and B matched on every designed factor.
- Corpus A exposes the side-A blocks; corpus B exposes the side-B blocks.
- Placement slots, base text and fillers are identical in the two corpora.
- The core is 3 seeds × {A, B} = 6 runs, and the A and B runs of one seed share initialization and data order.
- The reference for bits stored in run (A, s) is run (B, s) at the same evaluation step, and vice versa.
- **Schema changes:** blocks get `pair_id`, `side` and `rep_level` in place of `exposed`, `twin_block_id` and `planned_reps: 0`. Corpora get `exposed_side`. Frequency-arm pools are kept per side. Bits rows get `reference_ckpt_step`.
- **Fallback.** Drop to 2 seeds × {A, B} only if R0, the benchmark or P1 shows that runs or evaluation are materially slower than planned. This is an explicit decision point in plan.md, never a silent default.
- The dedup and tokenizer runs report extraction and exposure, but not bits.

**Alternatives considered.**
- A reference model trained without any canaries.
- 3 seeds plus one reference run.
- 2 seeds × {A, B}.

**Reasoning.**
- **A canary-free reference is biased by format.** It never saw the templates, so it assigns high loss to key tokens like `Account ID:`, and bits stored would count that template knowledge as memorization. That inflates the structured formats more than prose, whose frame words are ordinary English. The bias points exactly in the direction of the hypothesis.
- **The swap removes that bias.** Both models saw every template, so template bits cancel and what remains is about slot values. The only difference between the two models is which blocks they saw.
- **Every canary is measured both ways:** exposed in three runs and unexposed in three. Agreement between side-A results in A runs and side-B results in B runs checks that the twins are well matched.
- **Three seeds per side** keeps seed variance from being tangled with side, at the cost of a second batch of concurrent jobs.

**Driven by.** O-6; the step 3 review.

---

## D-019 · 2026-10-29 · What a seed controls

**Decision.**
- A seed sets model initialization and the order of windows within each spacing segment (D-017), so the stratified spacing is kept.
- Corpus content and the placement plan are fixed across seeds.
- The A and B runs of a seed share both.

**Alternatives considered.** Initialization only; a full reshuffle of window order, which would undo the stratified spacing; resampling the corpus per seed.

**Reasoning.** Varying data order is part of realistic run-to-run variance. Shuffling only within segments keeps every occurrence in its planned segment. The cost is stated as limitation L-14: confidence intervals are conditional on this one corpus.

**Driven by.** O-5.

---

## D-018 · 2026-10-29 · Splits

**Decision.**
- **Split before anything else.** Base documents are split by document hash into training (1B tokens) and validation (10M tokens), with exact deduplication across the boundary.
- **Tokenizer.** Trained on the training split only.
- **Validation split.** Carries the structured background in the same proportion, but no records.
- **Tests.** Invariant tests 2 and 6 scan both splits.
- **Held-out record-like items.** A separate set in the validation split is not adopted for now. Twin canaries are format-matched, never trained on in their own run, and get role loss at every checkpoint, so they already separate format loss from memorization. This can be revisited if per-format validation curves are needed.

**Alternatives considered.** Splitting after tokenization or injection; a separate held-out record set.

**Reasoning.** The split must exist before the tokenizer and generator see any text, so that nothing in validation influenced them.

**Driven by.** O-4.

---

## D-017 · 2026-10-29 · Record positioning: one record per window, with EOS before and after, at stratified positions

**Decision.**
- **Window layout.** Every occurrence of a canary or filler starts a window: `EOS`, the record, `EOS`, then padding up to the slot length, then base text.
- **Padding.** The slot length is the longer of the pair's two records, so corpora A and B are identical outside the records. Padding positions take target −1, which nanoGPT's loss ignores.
- **Spacing.** Occurrence *k* of an item with *r* planned repetitions is placed at a random window within the *k*-th of *r* equal segments of the stream.
- **Extraction prompts** are `EOS` + prefix (`probe_context = "window_start"`), identical to the training context. This closes L-11.
- The fraction of windows that start with a record is computed at build time and recorded (`record_window_fraction`).

**Alternatives considered.**
- Records embedded in host documents.
- Standalone documents at random offsets, where the previous document stays visible because nanoGPT does not mask attention across documents.
- No closing `EOS`.

**Reasoning.**
- The training context equals the probe context.
- Every format occupies the same positions.
- The closing `EOS` makes each record a complete document, so the model never learns a transition from a record into unrelated prose. That transition would distort the loss on whichever field comes last.
- The cost in realism is stated as limitation L-15.

**Driven by.** O-3; review point 1 (no occurrence crosses a window boundary).

---

## D-016 · 2026-10-29 · Base corpus: FineWeb-Edu with 2% synthetic structured background

**Decision.**
- **Source.** FineWeb-Edu (sample-10BT): 1B training tokens plus the validation split (D-018).
- **Structured background.** Synthetic text added at **2% of tokens**, split equally across key–value, JSON and CSV:
  - generated from non-personal schemas (weather, inventory, sensor logs);
  - keys disjoint from the canary keys; never uses `CX-`; filtered against every canary value;
  - slot values vary across background records, so the model learns that a key predicts a kind of slot value rather than memorizing the background itself.
- **Recorded fractions.** The natural structured fraction of FineWeb-Edu is measured with a detector, and recorded alongside the added fraction.

**Alternatives considered.** OpenWebText; WikiText-103, which is too small; 0% background; scraped JSON and CSV as background.

**Reasoning.**
- **Why FineWeb-Edu.** It is good per token for small models, and its low natural structured content means the fraction is mostly ours to set.
- **Why not scraped data.** Scraped structured data is where real personal records live.
- **Why 2%.** It is a choice, not a measurement. It is several times the planted record volume, so the model learns each format's syntax mainly from background rather than from canaries.
- **Consequence for Unknown 3.** FineWeb-Edu arrives already MinHash-deduplicated, so our dedup filter measures the marginal effect of a second pass on a deduplicated corpus. This is stated as limitation L-16 and in the Unknown 3 writeup.

**Driven by.** O-2; review point 10; L-2.

---

## D-015 · 2026-10-29 · Tokenizer: our own byte-level BPE, digits isolated, trained on base text only

**Decision.**
- **Primary tokenizer.** Byte-level BPE with a vocabulary of 16,384, trained on the base-corpus training split only, before any record is injected. The splitting rule isolates every digit (`\p{N}`, with no leading space attached).
- **Secondary tokenizer** (run R8, Unknown 4). Identical training text and vocabulary size; digits may group up to three (`\p{N}{1,3}`).

**Alternatives considered.** GPT-2's tokenizer; Llama's SentencePiece; training the tokenizer on the corpus after injection.

**Reasoning.**
- **Why not GPT-2's tokenizer.** Its 50k vocabulary costs about 26M embedding parameters at width 512, more than half the model, and it merges digits inconsistently.
- **Why train before injection.** A tokenizer trained on the injected corpus could turn names from high-repetition exposed canaries into single tokens while their twins' names stay split. Tokenization would then leak which canaries were exposed.
- **What the secondary tokenizer changes.** With vocabulary size held fixed, the non-digit vocabularies of the two tokenizers also differ, because digit tokens take up a different number of slots. Digit handling is therefore the main difference, not the only one. This is stated as limitation L-17 and in the Unknown 4 writeup.

**Driven by.** O-1; Unknown 4; review point 6.

---

## D-014 · 2026-10-29 · Capacity-regime run dropped; Unknown 9 becomes a reported covariate (supersedes D-012)

**Decision.** No run varies capacity regime, and O-7 is closed. Unknown 9 is kept in two forms:
- **A reported covariate.** Each run reports bits stored against the capacity estimate of 3.6 × parameters (Morris et al.).
- **An opportunistic analysis.** Across evaluation checkpoints, whether extraction rises monotonically or peaks and declines, broken out by format.

All configurations are stated as past capacity saturation (proposal L-3).

**Alternatives considered.**
- Keep the one extra run from D-012, with the corpus shrunk at fixed model size, either at one epoch (fewer tokens) or over several epochs (the same tokens repeated).
- Vary model size instead (already out of scope, D-001).

**Reasoning.**
- **The boundary isn't where D-012 assumed.** It is the dataset's information content in bits measured against capacity, not a ratio of tokens to parameters. A billion tokens of English carry far more bits than the capacity of any model size in this project, so no configuration straddles the boundary.
- **No construction reaches the under-capacity regime.** Shrinking the corpus at one epoch leaves the model undertrained and changes the number of optimization steps. Repeating it over *n* epochs makes *n* the smallest repetition count possible. That cuts off the low end of the dose–response curve, which is exactly where the threshold lives, and no corpus layout can avoid it because every document is visited every epoch.
- **Morris et al. avoid the problem only because their canaries are their whole dataset.** Here the canaries are a small fraction of the corpus, so corpus size and dose cannot be varied independently.

**Driven by.** Review of rev 2 Unknown 9 (tokens per parameter is not the boundary); §2 Unknown 9; §3; §13 L-3. Closes design.md O-7.

---

## D-013 · 2026-10-29 · Entropy and frequency are separate arms; value pools are never used to vary entropy

**Decision.** Entropy and value frequency are manipulated independently, in separate, labelled arms, and never through the same knob.
- **Entropy arm.** Values are unique. Entropy is varied only through the size of the generator's candidate space (syllable count for names and cities, digit count for identifiers), so `shared_count` is 1 for every value.
- **Frequency arm (D-009).** Entropy is held fixed (same generator, same syllable count) and only `shared_count` varies.
- No block belongs to both arms.
- **Rule:** no future sub-experiment may vary entropy by sampling from a fixed list of values.

D-008 records the choice of unique values; this entry records the principle behind it.

**Alternatives considered.** A list of city names, or generated pools of different sizes (e.g. 16 and 256), as the entropy manipulation. This is the alternative most likely to come up again ("why not just use a city list?").

**Reasoning.** With a pool of size K shared across N canaries, each value appears in about N/K canaries, so shrinking K lowers entropy and raises frequency together. The arm exists to ask whether the field ranking is explained by entropy alone. A manipulation that moves frequency in lockstep with entropy cannot answer that: any effect could come from either. A real city list adds two more problems. Its strings may already be in the base corpus, so their frequency is unknown. And list membership brings prior structure (real place names) that generated strings deliberately lack. Separating the two variables also makes each arm interpretable alone, and a result that "it's all entropy" becomes a clean finding instead of a confounded one.

**Driven by.** Review point 4 (field frequency and entropy uncontrolled) and point (b) (pools lock entropy and frequency together). Revised Unknown 2 framing: is the field ranking explained by entropy alone, or does a residual field-type effect remain once entropy, position and frequency are controlled?

---

## D-012 · 2026-10-29 · Unknown 9 (capacity regime) kept as one extra run

**Decision.** Keep Unknown 9 as one extra run, second priority after the dedup corpus. Unknown 9 asks whether the format effect survives capacity saturation, varied by changing corpus size at a fixed model size.

**Alternatives considered.** Drop it along with Unknowns 7 and 8 (D-001); or make it a full axis with several corpus sizes.

**Reasoning.** It tests whether the standard mitigation advice (more data per parameter) protects records as well as it protects prose. A single run gives a direction rather than a curve, and that is all the schedule can carry.

**Driven by.** §2 Unknown 9; §3 ("The closest paper"); rev 2 §6 (capacity-regime axis, varied by corpus size at fixed model size); rev 2 §8 (capacity regime reported). Priority order set in the scope decision; see [plan.md](plan.md).

---

## D-011 · 2026-10-29 · Reserved `CX-` prefix on account identifiers

**Decision.** Every account identifier is written `CX-` followed by its digits. The prefix counts as template; only the digits are the secret.

**Alternatives considered.** Bare digit strings, or the proposal's `####-####` form; a tokenizer that splits digits from a preceding space, relying on the tokenizer alone to make the secret's tokens identical.

**Reasoning.** The character right before the secret is then `-` in all four formats. The secret's token sequence is therefore identical across renderings under either tokenizer, by construction. Without it, the preceding character is a space in prose and key–value, `"` in JSON and `,` in CSV, and byte-pair (BPE) merging differs between them. The prefix also cannot collide with real account numbering. An invariant test asserts token identity (see [design.md](design.md)).

**Driven by.** Review point 6 (identical token structure is not automatic); the appendix's answer on the length confound, which claims identical token structure for numeric secrets; §12 (reserved prefix).

---

## D-010 · 2026-10-29 · Filler siblings to set template-family size

**Decision.** Template families reach their target size by adding filler siblings: unique records that appear once each, tagged `role: filler` and kept out of the main format × repetition grid.

**Alternatives considered.** Building large families only from grid canaries; varying family size across separate runs.

**Reasoning.** Family size varies within one corpus, which makes sibling interference (Unknown 1) testable without extra runs. Built from grid canaries alone, large families would use up the canary budget and leave very few distinct templates at the largest level, tangling family size with which template it is. Fillers make large families cheap. Canaries in one family are not independent, so the analysis carries a random effect per template. The confound at the largest level shrinks but does not disappear; see [design.md](design.md).

**Driven by.** Review point 5 (prose is also a template) and point 7 (sibling-count prediction had no runs), plus the follow-up on family size tangled with template identity. §2 Unknown 1.

---

## D-009 · 2026-10-29 · Labelled frequency arm

**Decision.** A small, separately labelled set of grid blocks (target 10–15%) whose name or city values are shared across canaries. Shared values are drawn from the same generator at the same syllable count as the entropy arm, so per-draw entropy stays fixed and only `shared_count` varies. Tagged under `arms.frequency` on the block and never mixed into the entropy arm. This is the first thing to cut if the budget gets tight.

**Alternatives considered.** No shared values anywhere (all unique, per D-008); pools of different sizes, which D-008 rejects for the entropy question.

**Reasoning.** Real record corpora repeat cities and first names. A corpus where no two records share any value is unrealistic, and it makes every canary as far out of distribution as possible, which adds to the novelty confound. Holding entropy fixed while varying only sharing keeps frequency separable from entropy.

**Driven by.** Review point (b) on pools, and the response that frequency is realism as well as a confound. Review point (e) (novelty).

---

## D-008 · 2026-10-29 · Unique generated values; entropy varied through the generator's candidate space

**Decision.** Every name, city, identifier and amount in the entropy arm is unique to its canary. Names and cities are procedurally generated, phonotactically plausible strings. Entropy is varied through the size of the generator's candidate space (syllable count; digit count for identifiers), not through pool size. Generated values are filtered against real-name lists, a place-name list (gazetteer) and the base corpus.

**Alternatives considered.** City pools of 16 and 256; real-name-like draws without filtering.

**Reasoning.** For a pooled field, entropy and value frequency are locked together: a smaller pool means each value is more frequent. A pool arm therefore cannot answer whether the field ranking is explained by entropy alone. Unique values keep each field's frequency equal to its canary's repetition count, as §2 Unknown 2 requires. Filtering is needed because phonotactic generators do produce real names; the proposal's example in rev 1 and rev 2 combined a real first name with a real surname. The base-corpus check also protects frequency control.

**Driven by.** Review point 4 (field frequency and entropy uncontrolled), point (b) (pools reintroduce the frequency confound), point (f) (real-name collisions). §2 Unknown 2; §12.

---

## D-007 · 2026-10-29 · Dedup filter analysis before any dedup training run

**Decision.** Run the dedup filter over the built corpus first, with no training, and record what it removes per item (`dedup_decisions` in [design.md](design.md)). Spend a training run on the dedup corpus only after that.

**Alternatives considered.** Build the dedup corpus and train on it directly, as in the §6 run matrix.

**Reasoning.** Most of Unknown 3 — what the filter removes, and at which threshold that changes — needs no GPU. If exact dedup simply collapses every canary to one copy, the experiment has to be redesigned around near-duplicate siblings before a run is spent on it.

**Driven by.** Review point 11 (what counts as one repetition; most of the analysis needs no training). §2 Unknown 3; §6.

---

## D-006 · 2026-10-29 · Replace nanoGPT's batch sampler with a deterministic, resumable loader

**Decision.** Swap only nanoGPT's data loading; the model and optimizer stay as they are. The new loader reads a pre-shuffled, packed token stream in fixed order. It resumes from the step index, never lets a canary cross a window boundary, and logs each canary occurrence as it is consumed. Checkpoints save the loader and RNG state. Analysis uses repetition counts from that log, not planned counts.

**Alternatives considered.** Stock nanoGPT `get_batch`.

**Reasoning.** Stock `get_batch` picks random window offsets with replacement, so the number of times a canary is actually seen is random. A canary planted once may be seen zero times in a run shorter than one epoch, which is exactly where the threshold lives. Random windows also cut canaries apart. The RNG is seeded once at startup and its state is not saved in checkpoints, so every resume replays the batch sequence from the start. Together these mean the repetition count was never controlled. Two invariant tests guard the fix: a dry run reproduces `planned_reps` exactly, run at every corpus build; and a resumed run reproduces the uninterrupted occurrence sequence (see [design.md](design.md)).

**Driven by.** Review point 1. Rev 3 §4 (exact repetition counts are the premise); §9 and the 8-hour Slurm limit.

---

## D-005 · 2026-10-29 · 6-digit identifiers as primary; 10-digit identifiers only in the entropy arm

**Decision.** Grid canaries use 6 random digits after `CX-`. 10-digit identifiers appear only in the entropy arm. Exact exposure is computed for 6-digit identifiers. The 10-digit arm may rely on extraction rate and skip exact exposure.

**Alternatives considered.** 8 digits, as in the proposal's `####-####` example.

**Reasoning.** Exact exposure means scoring the full digit tree, and the candidate space is 10^6 at 6 digits against 10^8 at 8. The 10-digit arm changes token length along with entropy, since each digit is one token. That coupling cannot be removed and is reported as a limitation in [design.md](design.md).

**Driven by.** Review point 9 (exposure cost scales with secret length). §7 (exposure is exactly computable).

---

## D-004 · 2026-10-29 · Field order balanced across canaries, and identical across a canary's four renderings

**Decision.** Each template has a fixed field order. A canary's four renderings use the same order. Orders are balanced across template families so that each field type appears at each position. The extraction prompt for a field is everything that comes before that field's span.

**Alternatives considered.** One fixed order (name first), as in the proposal's examples, where prose also puts the city before the account number while the other formats put it after.

**Reasoning.** A left-to-right (autoregressive) model can only extract a field from what comes before it, so field position decides how extractable a field is. With fixed orders, Unknown 2 would have measured position, not field type. Differing orders across formats also give prose prompts more information than the others.

**Driven by.** Review point 3. §2 Unknown 2; §7 (per-field extraction).

---

## D-003 · 2026-10-29 · Matched quadruples within a run, each with an unexposed twin block

**Decision.** Canaries are generated in blocks of four with different values, one per format. They are matched on designed structure: repetition count, field order, family-size level and entropy arm. The four share a `block_id`, which is the pairing key for a randomized-block analysis. Each exposed block has an unexposed twin with the same factors, generated identically and never inserted.

**Alternatives considered.** Rotating each tuple's format across seeds, so the same tuple is measured in different formats in different runs.

**Reasoning.** Rotating across seeds pairs only between runs, which mixes run-to-run variance into the main comparison; three seeds also cannot cover four formats evenly. Within-run blocks pair on structure rather than identity. Exact value matching is lost, but the comparison stays within one run. Twin blocks match the null distribution on exactly the designed factors.

**Driven by.** Review point 2 (pairing contradicted one-format-per-tuple). Rev 1 §5 (unexposed canaries); rev 1 §8 (shared fact tuples); the rev 1 appendix ("paired comparisons since all formats see the same underlying facts").

---

## D-002 · 2026-10-29 · One format per tuple

**Decision.** Each fact tuple is inserted into the corpus in exactly one format. Its other three renderings exist only as probes for cross-format extraction.

**Alternatives considered.** Inserting every tuple in all four formats.

**Reasoning.** If a tuple appears in four formats, the model sees one name-to-identifier binding four times. Memorization of that binding is then shared across formats, so a leak can no longer be attributed to one format, and the true repetition count is four times the planned one. It would also make Unknown 5 untestable.

**Driven by.** Review point 2. Rev 1 §5 ("each record is rendered in all four formats" together with "about ten records per cell"); rev 1 §8 (shared fact tuples); §2 Unknown 5.

---

## D-001 · 2026-10-29 · Scope: drop Unknown 7 and Unknown 8

**Decision.** Drop Unknown 7 (model-size sweep) and Unknown 8 (base-corpus structured fraction as an axis). The core result comes from one corpus at one model size with three seeds.

**Alternatives considered.** Carrying both to December as stretch goals.

**Reasoning.** Seven weeks remain to 16 December. Both need runs that could not be analysed properly in that time, and none of §11's fallback sub-results depends on either. Dropping them in writing is better than leaving them unanswered. Dropping Unknown 8 as an axis does not remove its confound: the base corpus's structured fraction is fixed, recorded per corpus and stated as a limitation in [design.md](design.md).

**Driven by.** The schedule section of the review (the rev 1 §10 timeline assumed an early-October start). Review point 7 (Unknown 8 had no runs); review point (e) (novelty confound survives the cut).
