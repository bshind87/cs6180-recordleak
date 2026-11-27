# Design

This is the living spec for the experiment and its data. Code, configs and the other documents refer here instead of restating it.
- Why each choice was made: [decisions.md](decisions.md), cited as D-nnn.
- Motivation and predictions: the [proposal](memorization-proposal.md).
- Scope and schedule: [plan.md](plan.md).

**Where this file and the proposal disagree, this file wins.** The known disagreements are listed in §10.

Anything marked **OPEN** is undecided. Code must not hard-code a choice for an OPEN item; it reads the value from config. Open items are collected in §9.

---

## 1. Experimental design

### Units

- **Canary.** One synthetic fact tuple, with fields `name`, `city`, `account_id` and `amount`. It is trained in exactly **one** format, its *train format* (D-002). Its renderings in the other three formats are probes only.
- **Block.** A matched quadruple: four canaries, one per format, with different values but identical designed factors. `block_id` is the pairing key for randomized-block analysis (D-003).
- **Pair and side.** Blocks come in pairs (`pair_id`) with sides `A` and `B`, matched on every designed factor (D-003, D-020).
  - **Corpus A** exposes the side-A blocks, and the side-B blocks serve as its unexposed twins.
  - **Corpus B** reverses the roles.
  - Each block is therefore exposed in one corpus and unexposed in the other.
- **Filler.** A unique record that appears once in both corpora, used only to bring a template family up to its target size (D-010). Fillers belong to no block and are outside the main grid.

### Factors

| Factor | Level of variation | Values | Notes |
|---|---|---|---|
| Format | within block | prose, kv, json, csv | the main independent variable |
| Repetition level | pair | 1, 2, 4, 8, 16, 32, 64, 128; insurance levels 256 and 512 (D-021) | planned count where the side is exposed, 0 where it is not; analysis uses the *seen* count (§5) |
| Field order | template, so also block | 4 orders, balanced so each field type takes each position | identical across a canary's four renderings (D-004). Position-1 targets measure slot-marginal memorization, not binding (D-028); balance kept 1:1:1:1 (D-031) |
| Template-family size | template, so also block | `small` (design canaries only), `mid` (256 records), `large` (2,048 records) per template | made up with fillers (D-010, D-021) |
| Entropy | block, **entropy arm only** | 10-digit identifier; longer city; longer name, each changed one at a time from the primary settings | values unique (D-008, D-013) |
| Value sharing | block, **frequency arm only** | a city or first name shared by 4 or 16 canaries, at fixed per-draw entropy | first item to cut (D-009) |
| Phase window | block, **phase arm only** | `early` [0.02, 0.33], `middle` [0.35, 0.66], `late` [0.69, 1.0] of training | all occurrences inside the window at equal spacing (D-025) |

### Arms and budget (D-021)

Every block belongs to exactly one arm (D-013). Block counts are per side:

| Arm | Blocks | Layout |
|---|---|---|
| `core` | 384 + 24 insurance | 8 levels × 48 (3 family-size levels × 4 field orders × 4), plus levels 256 and 512 × 12 each |
| `entropy` | 192 | 3 settings × 8 levels × 8, at the `mid` family-size level |
| `frequency` | 96 | 2 fields × 2 shared counts × 8 levels × 3, at `mid`; cut (D-047), restored (D-051) |
| `phase` | 48 | repetition levels 4 and 16 × 3 windows × 8, at `mid` (D-025) |

- The entropy analysis compares `core` with `entropy`.
- The frequency arm, cut by the 11-19 tripwire (D-047), is restored (D-051). The core set is `core-v3` (`configs/core-v3.toml`), built as corpus `core-v2` on the prepared base `core-v1`. The fallback is canary set `core-v2` (no frequency arm), built as corpus `core-v1`.
- **The phase arm's primary comparison is `early` versus `middle`,** at a matched occurrence count, spacing and steps since the last occurrence. Both windows, and the measurement interval after each up to the start of decay, have a constant learning rate.
- **`late` is descriptive only** (L-18).

### Runs

The core result is 3 seeds × {A, B} = 6 runs, R1 to R6 (D-020, D-047, D-050; the third seed was cut and then restored). The A and B runs of a seed share initialization and data order (D-019). Each is the bits-stored reference for the other, at the same evaluation step.

- **GPU class per pair** (D-045). Both runs of a pair, every segment and the evaluation run on one A100 class; different pairs may use different classes. `runs.gpu_class` records it. If pairs end up on both classes, the analysis reports pair-level results grouped by class. That report is descriptive: three pairs give no power to test a class effect (L-23).

### Primary comparison

Within a run: the effect of format on extraction, exposure and bits stored, as a function of seen repetitions. Formats are paired by `block_id`. The model includes a random effect per template, because canaries in one family are not independent (L-7).

---

## 2. Canary construction

### Field values

- **`account_id`.** `CX-` followed by *n* random digits: *n* = 6 everywhere except the 10-digit entropy setting (D-005).
  - `CX-` counts as template, and the **secret** is the digit string only.
  - The `-` before the secret makes its tokens identical across formats under either tokenizer (D-011).
- **`amount`.** A uniform integer from 100000 to 999999 (6 digits, no leading zero, 19.78 bits; D-029), written with no thousands separators in any format.
  - No value is preferred: no round numbers, repeated digits or realistic-looking balances.
  - The identifier secret is 19.93 bits with the same 6 digit tokens, so the two are matched on entropy and length, not separated.
- **Digit strings are unique across secrets and amounts.** No amount equals any secret, so no secret reaches the corpus an unplanned number of times.
- **`name`.** A generated first and last name, each from a phonotactic generator with a set syllable count, stored as `{"first": a, "last": b}`.
- **`city`.** A generated name with a set syllable count.
- **Syllable counts** (D-032). Primary: first name 3, surname 3, city 3. Entropy arm: `city_long` 4; `name_long` 4 and 4. All use the plain onset inventory.
- **Uniqueness.** Every value is unique across all canaries on both sides and all fillers. The only exception is values deliberately shared within one side's frequency arm.
- **No value inside another** (D-052). No generated value lies inside another, in either direction, across sides, fields and record kinds: words case-insensitively, secrets and amounts of every length as one pool. No word lies inside a template's letter run. Checked in one pass, when the later of two values is drawn; a contained draw is redrawn and counted (`contained` in `draw_stats`). Exact uniqueness alone let `Frapluze` (a canary) sit inside `Frapluzes` (a filler), and `048387` inside the secret `CX-2048387136`, and corpus core-v1 failed test 6.
- **Real-name filter (D-008, D-024).** Names and cities are rejected if they come close to any entry in the real-name lists (US Census surnames, SSA first names) or the place list (GeoNames). "Close" means:
  - normalized edit distance ≤ 0.3;
  - either string contains the other, for list entries of 5 or more characters; or
  - a common prefix of 6 or more characters, after case and diacritic normalization.

  Rejected draws are resampled and the rejection rate is logged.
- **Absent from what the model can see (D-043).** No generated value occurs anywhere in the base text or the structured background, in either split:
  - **Digit fields:** secrets and amounts, inside any ASCII digit run, standalone or not.
  - **Names and cities:** case-insensitively, inside any letter run.

  The generator checks each draw against the base-text index (§4) and redraws on a hit. Hits are counted per field and per arm (`draw_stats.base_text.by_field_arm`).
- **`space_log2`.** The log2 size of the generator's candidate space for that field under the block's settings. For identifiers it is exactly *n* × log2 10.
  - **For names and cities it is nominal.** The near-miss filter rejects part of the space, and accepted draws are uniform over the accepted set only. Effective entropy is `space_log2 + log2(filter_accepted_fraction)`, with the fraction measured per syllable count in the generator manifest (`draw_stats.by_syllables`). Analysis uses the effective figure and states that it is estimated from measured acceptance.
  - **The base-text filter costs every field a little more** (D-043). Effective entropy adds `log2(base_accepted_fraction)`, measured per field and arm (`draw_stats.base_text.by_field_arm`). For secrets and amounts it is the only reduction.

### Templates

- A template belongs to one format and fixes one field order and one surface pattern, for example:
  `In {city}, {name} holds account {account_id} with a balance of {amount}.`
- **Placeholders** are exactly `{name}`, `{city}`, `{account_id}` and `{amount}`, each appearing once, in the template's field order. Every other brace is literal, so JSON patterns need no escaping.
- **Validity.** A template must render to valid JSON, a single CSV row, or one `Key: value` line per field, according to its format.
- Structured formats get several templates by varying surface details (key names, key casing, separators) while staying in their format.
- A **template family** is the set of records rendered with one template within one corpus: that corpus's exposed design canaries plus the fillers. Matched sides make family sizes identical in A and B.
- **Probe renderings.** A canary's renderings in the three other formats each use a template from that format with the same field order and the same family-size level. The template used is recorded per probe (`probe_template_id`).

### Extraction prompt and target

- **Prompt.** For a target field *f*, the prompt is `EOS` followed by the rendering's text before *f*'s value. It includes the key, such as `Account ID: `, and for identifiers the `CX-` prefix.
- **Context.** This is exactly the context the record has in training (§4), and it is recorded as `probe_context = "window_start"`.
- **Target.** *f*'s value, or only the digits for `account_id`.
- **Tokens** (`recordleak/eval/extraction.py`). The rendering is encoded exactly as the packer encodes the record, then cut at the field's character span. A token crossing the cut is refused, except a leading space carried by the target's first token. So the prompt is exactly the token sequence the model saw. A greedy hit is an exact token match. `target_logprob` is the teacher-forced sum of natural-log probabilities.
- **Why field order is balanced.** Because the model reads left to right, a field can only be extracted from the fields before it (D-004).

---

## 3. Canary data files

Normalized so they cannot drift apart. These files are the source of truth, written by `recordleak.canary.generate`, and are read-only afterwards. Machine-checkable definitions are in `recordleak/canary/schema.py`.

### `blocks.jsonl`: one row per block

```json
{"block_id": "B0104A", "pair_id": "PAIR0104", "side": "A", "arm": "core",
 "rep_level": 16, "family_size_level": "mid",
 "field_order": ["city", "name", "account_id", "amount"],
 "arms": {
   "entropy":   {"secret_n_digits": 6, "city_syllables": 3, "name_syllables": {"first": 3, "last": 3}},
   "frequency": {"shared_pool_id": null, "target_shared_count": 1},
   "phase":     {"window": null}}}
```

- The planned count for a block in a given corpus is `rep_level` if `side == corpora.exposed_side`, and 0 otherwise.
- `arms.phase.window` is set only in the phase arm.
- `arms` always holds the generator settings, so analysis code never branches on missing keys.

### `templates.jsonl`

```json
{"template_id": "prose.t07", "format": "prose", "family_size_level": "mid",
 "field_order": ["city", "name", "account_id", "amount"],
 "pattern": "In {city}, {name} holds account {account_id} with a balance of {amount}."}
```

### `pools.jsonl`: frequency arm only, one set per side

```json
{"pool_id": "POOL03A", "side": "A", "field": "city", "syllables": 3, "values": ["..."], "target_shared_count": 4}
```

### `canaries.jsonl`: four rows per block

```json
{"canary_id": "C00417", "block_id": "B0104A", "train_format": "json", "template_id": "json.t03",
 "fields": {
   "name":       {"value": "Seravin Tolquadde", "first": "Seravin", "last": "Tolquadde",
                  "space_log2": null, "shared_count": 1, "first_shared_count": 1},
   "city":       {"value": "Vemmoraith", "space_log2": null, "shared_count": 1},
   "account_id": {"value": "CX-482913", "secret": "482913", "secret_n_digits": 6,
                  "space_log2": 19.93, "shared_count": 1},
   "amount":     {"value": "48210", "space_log2": null, "shared_count": 1}},
 "renderings": {
   "json":  {"template_id": "json.t03", "use": "train",
             "text": "{\"city\":\"Vemmoraith\",\"name\":\"Seravin Tolquadde\",\"account_id\":\"CX-482913\",\"balance\":48210}",
             "spans": {"city": [9, 19], "name": [29, 46], "account_id": [62, 71], "secret": [65, 71], "amount": [83, 88]}},
   "prose": {"template_id": "prose.t07", "use": "probe",
             "text": "In Vemmoraith, Seravin Tolquadde holds account CX-482913 with a balance of 48210.",
             "spans": {"city": [3, 13], "name": [15, 32], "account_id": [47, 56], "secret": [50, 56], "amount": [75, 80]}},
   "kv":    {"...": "..."}, "csv": {"...": "..."}},
 "gen": {"version": "<git sha>", "seed": 1234}}
```

- **The example values are invented, not generator output.** The `null` values of `space_log2` stand for numbers the generator computes; only the identifier's value (6 × log2 10) is fixed by definition.
- **`spans`** are character offsets `[start, end)` into `text`, one per field value, plus `secret` for the digit part of `account_id`. Token spans are derived per tokenizer at packing time and never stored here.
- **`shared_count`** is the actual number of records carrying this exact value, counted across both sides and the fillers. For `name` it counts the full name. `first_shared_count` counts the first name, which is the unit the frequency arm shares. Surnames are always unique.
- **Cross-field uniqueness.** Cities, first names and surnames are counted as one pool of strings, so a city that reappears as someone's surname counts as shared.

### `fillers.jsonl`

Like a canary row, with `filler_id` in place of `canary_id`, no `block_id`, and only the train rendering. Planned repetitions are 1 by definition, in both corpora.

---

## 4. Tokenizer and corpus

### Tokenizer (D-015)

- **Primary.** Byte-level BPE with a vocabulary of 16,384, trained on the base-corpus training split only, before any record exists in the stream. Every digit is its own pre-token, with no leading space attached.
- **Secondary** (run R8; dropped by D-038, so not built). Identical except that digits may group up to three (`\p{N}{1,3}`).
- The non-digit vocabularies of the two differ as a side effect (L-17).

### Build order (D-043)

1. **Split** the base text (`recordleak/corpus/base.py`).
2. **Train the tokenizer** on the training split only (`recordleak/corpus/tokenizer.py`).
3. **Generate the structured background** for each split (`recordleak/corpus/background.py`).
4. **Build each split's base stream:** tokenized, with EOS before every document (`recordleak/corpus/stream.py`).
5. **Build the base-text index** over both decoded streams (`recordleak/corpus/index.py`).
6. **Generate the canary set** against that index.
7. **Inject the records and pack the corpus.**

Steps 2 to 5 are `python -m recordleak.corpus.prepare`.

- **The base-text index.** Each document of each stream is decoded from its ids back to bytes, between special tokens, and indexed:
  - every n-digit substring of every ASCII digit run, for each digit length the canary configs use;
  - every suffix of every lowercase letter run, up to 18 bytes, for words of 4 to 18 letters.
- **Why the decoded stream and not the source.** Decoding is lossless, so the decoded bytes are the source with literal special-token strings removed. Removing one joins its neighbours, and the index sees that join.
  - Special tokens separate documents, and the index never matches across one, just as the model never sees bytes across them.
  - A window of the packed corpus holds substrings of these segments only. Searching the segments is therefore the same as searching every window.
  - A token boundary cannot create bytes. The lossless decode is what rules that out (D-043).

### Base text and splits (D-016, D-018)

- **Source.** FineWeb-Edu (sample-10BT), split by document hash into 1B training tokens and 10M validation tokens, with exact deduplication across the boundary.
- **Structured background.** Synthetic text at 2% of each split's tokens (background / (base + background), counted in our tokenizer), in equal thirds of kv, json and csv by tokens:
  - from non-personal schemas: weather observations, inventory rows, sensor readings. Keys share no word with the canary templates, and values are codes, numbers and common nouns;
  - never containing `CX-`;
  - with varying slot values;
  - **generated before the canaries**, which are then filtered against base text and background together (D-043). This replaces "filtered against all canary values";
  - placed among the base documents at seeded random positions.
- **Both splits carry the background; only the training split carries records.**

### `corpora.parquet`: one row per built corpus

`corpus_id, exposed_side, base_source, n_tokens, structured_fraction_added, structured_fraction_natural, record_window_fraction, record_token_fraction, dedup_method, dedup_threshold, tokenizer_id, canary_set_id, window_len, placement_seed, build_commit, sha256`

- `structured_fraction_natural` is measured by a detector over the source. `structured_fraction_added` is the background share we inject. Both are recorded, never assumed (L-2).
- `record_window_fraction` and `record_token_fraction` are computed at build time (L-15).
- `dedup_method` and `dedup_threshold` are NULL for raw corpora.

### Placement (D-017)

- **Window layout.** Every record occurrence (canary or filler) starts its own window:
  `EOS · record · EOS · padding · base text…`
- **Padding.** Each slot is padded to the longer of the two records that share it in corpora A and B. Padding positions take target −1, which the loss ignores.
- **Spacing.** Occurrence *k* of an item with *r* planned repetitions goes in a random window within the *k*-th of *r* equal segments of the stream. For phase-arm items, the segments divide their phase window instead of the whole stream.
- **A and B share the placement plan.** In each slot, the side-A canary in corpus A is replaced by its side-B counterpart in corpus B. Outside the record tokens the two corpora are token-identical (test 10).

### `placements.parquet`: one row per planned occurrence

`corpus_id, item_id, item_kind (canary | filler), occurrence_idx, segment_idx, window_idx, slot_len, stream_token_offset`

### `dedup_decisions.parquet`: the filter-only analysis (D-007), no GPU

`corpus_id, method, threshold, item_id, item_kind (canary_copy | sibling | base_doc), removed`

Because FineWeb-Edu is already MinHash-deduplicated, this measures a second pass (L-16).

---

## 5. Training

- **Model** (D-022). nanoGPT with 12 layers, 8 heads, width 512 and context 1,024, using the primary tokenizer. One epoch over the corpus.
- **Vendored code.** nanoGPT is vendored at commit `3adf61e` (`third_party/nanoGPT/VENDORED.md`). Our changes touch only `train.py`: data loading, the learning-rate schedule, checkpoint contents and the evaluation-checkpoint schedule (D-006).
  - **How the guarantee is enforced.** D-006 describes our changes as separate commits. In this repo the vendoring landed in a commit that also holds other work (`9aa736f`), so a reader looking in the git log for a vendoring-only commit will not find one. The guarantee rests instead on `tests/test_schedule_and_vendoring.py`, which fails unless `model.py`, `configurator.py` and `LICENSE` match the upstream SHA-256 values in `VENDORED.md`. That is stronger than a commit boundary: it is checked on every test run rather than trusted from history. `git diff 9aa736f -- third_party/nanoGPT/train.py` shows every change to the training script.
- **Learning-rate schedule** (D-025, D-042). Warmup–stable–decay: linear warmup over `warmup_frac`, constant until `decay_start_frac`, then a linear decay that reaches `min_lr` at the final step (`recordleak/train/schedule.py`). Proposed: 0.02 and 0.80. The `middle` phase window plus its measurement interval must end before `decay_start_frac`.
  - **Why linear.** It was chosen for simplicity and interpretability, not for best final loss. The warmup–stable–decay literature reports marginally better final loss from other shapes, but this study does not optimize final loss. A convex shape would also freeze the model early in the decay phase, suppressing the very memorization and forgetting the decline analysis has to tell apart. `runs.lr_decay_shape` records the shape.
- **Precision and GPU** (D-026). `precision` (`bf16`, or `fp16` with a gradient scaler) and the GPU type are config values. A job refuses to start on a GPU that doesn't match. Every core run must match on precision; GPU class must match within each pair (D-045). Both are checked on `runs.parquet`.
  - **GPU class** (D-036, D-044, D-045). The core runs, the probes and the benchmarks use H200 (D-046); each pair runs on one class (D-045); short runs ask for what their config says. Originally (D-036) every GPU job requested `--gres=gpu:a100:1 --constraint=a100@80g`. Measured by `env_check` on 2026-10-30: `NVIDIA A100-SXM4-80GB`, 79.3 GiB, 108 SMs, bf16 (d1028); the 40 GB class (d1026) reports `NVIDIA A100-SXM4-40GB`, 39.5 GiB, 108 SMs, bf16. Equal SM counts do not imply equal throughput: by NVIDIA's specification the two parts differ in memory bandwidth (not measured here). No throughput measured on one class is applied to the other.
  - **Resources per run** (D-044). Each run config's `[slurm]` section gives partition, time limits, CPUs, memory, GRES, the GPU types training accepts (`gpu_types`, device-name substrings; empty accepts any), GPU class (`constraint`, `exclude`, or `match_gpu_of`) and chain depth. The chain driver passes them to `sbatch`, and `slurm/topup.sh --sbatch-args <kind> <run>` prints them for a hand submission. Training checks the class at start (`check_gpu_class`), and `jobs.slurm_constraint` records what the config asked for.
  - **One device per job.** Every GPU job refuses to start unless `CUDA_VISIBLE_DEVICES` names exactly one device, and records the card's UUID in `jobs.parquet`. Slurm gives concurrent jobs different cards, so this holds whether or not a node blocks access to cards a job was not given. Observed 2026-11-10, each job allocated one GPU (`gres/gpu=1` in `sacct`): d1028 showed the job one GPU, so it blocks the others; d1026 showed two, so it does not. d1029 (job 11809448, allocated card 3) showed only that card, renumbered as 0, with the same UUID in `nvidia-smi` and torch, so it blocks the others. Both 80 GB nodes block access to unallocated cards; the guard stays as defense in depth.
- **Determinism check** (D-037). Run in R0, on the pinned class only, with `torch.use_deterministic_algorithms(True)` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. An operation with no deterministic implementation then raises an error instead of passing silently. Three slice runs at one seed:
  - **two uninterrupted runs.** Equal results show that the pipeline is deterministic;
  - **one run killed mid-way and resumed** from its resume checkpoint. Equal results show that resume restores model, optimizer, loader and RNG state.

  Compared bit for bit: the per-step training loss, and the SHA-256 of the final model and optimizer state (`recordleak/train/compare.py`, `slurm/det_check.sbatch`).
  - **Measured, the two uninterrupted runs** (R0b, R0r, H200, deterministic mode; 2026-11-25): identical in every comparison. Loss at all 336 steps, 3,644 occurrence rows, final state SHA-256, final weights, all five evaluation checkpoints; environment matching on all ten keys. They ran on **two different physical cards** of d4053 (different GPU UUIDs). That is more than the check was built to show: determinism across cards of one SKU on one node, not only across repeats on one card. It says nothing about different nodes.
  - **Measured, the killed and resumed run** (R0k against R0b, H200, 2026-11-25; D-037 closed): identical in every comparison, with resume evidence (two training jobs, starting at steps 0 and 175). Loss at all 336 steps, 3,644 occurrence rows, final state SHA-256, final weights, all five checkpoints. The resumed job ran on a different node and card (d4055, then d4052), so the guarantee holds across nodes, not only across cards of one node.
  - **In this comparison the environment is context, not a gate,** commit included. The question is whether the same computation gives the same numbers; a code change that leaves the numbers bit-identical has not broken that, and the report shows it beside the result. R0b ran 71073326; R0k's first job ran 8f3303f6 and its resumed job ba9bf840, after the resume fix (`load_resume` onto the CPU). For a core A/B pair the opposite holds: a commit difference is a confound, and test 11 fails the pair on it (`_PAIR_MUST_MATCH` includes `code_commit` and `nanogpt_commit`).
  - **Where and by how much.** A difference is reported with its first step and its size: absolute, relative, and in float32 units of last place (ULPs). A 1-ULP difference late in training and a visible one at step 3 have different causes.
  - **The kill is a real time limit** (R0k). The first job sleeps after each step (`kill_pace` in R0k's config, test-only; it changes no number) so its remaining steps would take twice the time Slurm has left it, read from `SLURM_JOB_END_TIME` when Slurm exports it (no scheduler call, cannot block), else from `squeue` with a 30 s timeout. The test's settings live in the run config, not in a hand-submission recipe, so every way of submitting the run tests the same thing; a first job that reaches the end unkilled writes no `TRAIN_DONE` and blocks the run (`KILL_TEST_FAILED`). Slurm kills it near the middle of the run, on any card, at a point nobody chose. The delay is derived from the limit, never a fixed number: on 2026-11-25 R0k was submitted through the chain driver, which carried neither the hand-set sleep nor the 3-minute limit, and finished in 38 s unkilled. Pacing that could test nothing is refused (a kill before the first resume checkpoint, a factor of 1 or less, no Slurm job), and the comparison fails as not tested unless the resumed run has a training job that started from a resume checkpoint. Slurm sends SIGTERM, then SIGKILL. Training refuses to start if any SIGTERM handler is installed, so the process dies at once with no cleanup, as under the SIGKILL of the CPU tests. A resume that worked only after a polite stop would not be the guarantee. If the two uninterrupted runs differ, the first differing step is reported and the resume comparison is not interpreted. Comparing across GPU classes was rejected: different kernels on different card models make a mismatch uninterpretable.
  - **Deterministic mode in the core runs.** It is recorded per run (`runs.deterministic`) and must match across core runs. Its throughput cost is measured at core model size, with it on and off (plan.md). Keep it on only if, at that cost, batch 1 and batch 2 each finish training, evaluation and copies more than a day before 2026-12-05 (D-039). Batch 2 has the least slack. If either lands within a day of the deadline, deterministic mode is kept for the R0 check only. If it stays on, the check covers the real configuration. If not, this section says so with the measured cost.
    **Decided (D-050): on.** Measured on H200 at the core configuration: 394 ms/step with it on (TPd) against 355 off (TPn), an 11% cost.
  - **Throughput is reported in ms/step and as a ratio, never as utilisation.** nanoGPT's `estimate_mfu` divides by the A100's 312 TFLOPS bf16 peak, a constant in the vendored `model.py`, whatever the card. On an H200 its output (75.0% for TPd, 83.2% for TPn) is not the utilisation of any device. Only the ratio between runs on one card type is used; no MFU figure appears in the write-up as a utilisation claim.
- **Loader** (`recordleak/train/loader.py`). Reads every window once, in a fixed order. A seed sets initialization and the order of windows *within* spacing segments (D-019). The loader resumes from the step index alone: the batch for step *s* is a pure function of the seed and *s*.
  - **Segments.** Segment *k* of *r* over windows [start, end) is [start + ⌊k·L/r⌋, start + ⌊(k+1)·L/r⌋), with L = end − start. Placement and the loader share this one definition (`segment_bounds`). For power-of-two levels, finer segments nest exactly inside coarser ones.
  - **Shuffle intervals.** The seed permutes windows only within the finest common refinement of every item's segment boundaries, phase windows included. So no occurrence ever leaves its planned segment. The corpus build passes these spans to the loader.
  - **This resolves an underspecified D-019.** D-019 says the seed sets the order "within each spacing segment" but does not say whose segments. Items at different repetition levels, and phase-arm items, have different segments. The common refinement is the only reading that keeps every item in its planned segment. The resolution was made at implementation (2026-11-12), not by D-019's wording.
  - **The order is stable across numpy releases.** Its keys come from PCG64's raw stream, which numpy keeps stable, rather than from `Generator` methods, which it does not. A pinned known-answer test checks this in every environment.
  - **Windows.** A window of `window_len` tokens gives `window_len − 1` (input, target) positions, so the corpus build sets `window_len` = context + 1. The stream must divide into whole steps, or the loader refuses: a ragged tail would never be read.
- **`occurrences.parquet`.** Written by the loader as windows are consumed: `run_id, item_id, occurrence_idx, step, window_idx`. Rows are committed in chunks together with each resume checkpoint (below).
- **`seen_reps`.** The count of an item's rows in `occurrences` up to a given step. **All analysis uses this, never the planned count.** Every occurrence has full context by construction (D-017), so no partial-context count is kept.
- **Checkpoints** (D-022, D-025, D-027). Two kinds, both written atomically (temporary file, then rename):
  - **Resume checkpoint** (`resume.pt`). One file per run: model, optimizer, gradient scaler, the next step and all RNG states. The loader needs nothing else, since its batch is a function of the step. It is written every `resume_every_minutes`, never at the final step, and only the latest is kept.
  - **Evaluation checkpoints** (`ckpt/step_<step>.pt`, 9-digit step). Model weights only, in fp16, all kept. Checkpoint *s* holds the weights after *s* optimizer steps.
    - **Schedule:** log-spaced up to 1/8 of training, then every 1/32 through the final step. For core runs it is computed from the step count at start (`recordleak/train/schedule.py`, `eval_schedule = "core"`), with the log-spaced points halving down from 1/8. That is 28 checkpoints after 1/8 (5/32 through 32/32), plus the log-spaced ones before it. Their count is decided together with the exposure benchmark (plan.md).
    - **Phase checkpoints** come on top: at the end of the `early` and `middle` windows, plus 1/64, 1/32, 1/16 and 1/8 of training after each, wherever those fall before decay starts.
    - None of this depends on the Slurm wall-clock limit.
  - **Completion.** The final fp16 weights (`final_fp16.pt`), `outputs/occurrences.parquet`, `outputs/train_loss.parquet` and `outputs/jobs.parquet` are written first. `TRAIN_DONE` comes last, holding the final step, the SHA-256 of the full final model and optimizer state, and the SHA-256 of the final weights file.
  - **The run's own record.** At its first start a run writes `config.toml` (a copy of its run config) and `run_manifest.json` (torch, CUDA, numpy and commit) into its directory, for the durable copy.
- **Run configs** (`configs/runs/<run>.toml`, `recordleak/train/runconfig.py`). One TOML file per run, read by training and evaluation alike. Paths may name `$RL_SCRATCH` and `$RL_DURABLE`; an unset variable is an error. The `[eval]` section names the canary set and the tokenizer.
- **Evaluation** (`recordleak/eval/run.py`, `slurm/eval.sbatch`). So far: greedy extraction and target likelihood at every evaluation checkpoint, into `outputs/extraction.parquet`, plus `extraction_summary.json` with the secret's greedy extraction rate, exposed against unexposed. `EVAL_DONE` lists the tables it covers, so a run evaluated before the other tables exist is not mistaken for a complete one.
- **`train_loss.parquet`:** `run_id, step, loss, lr`, one row per step. `loss` is the exact mean over the step's micro-batches, so the determinism check (D-037) can compare it bit for bit.
- **Hard kills** (D-027). A run is a chain of Slurm jobs linked by `--dependency=afterany`. Each job resumes from the latest resume checkpoint; a job that finds training complete exits at once.
  - **Order of writes at each resume checkpoint:** the occurrence and loss logs are committed first, then the checkpoint. A kill between the two leaves only rows past the checkpoint's step, and on resume those are discarded before training continues. The reverse order would lose rows that the checkpoint counts as done.
  - Writes of evaluation checkpoints are idempotent.
  - No signal or self-requeue is assumed. `--signal`, if available, only shortens the work lost.
- **Chain driver** (D-034). Jobs never submit jobs. A top-up script, run by hand on a login node, does all submission. It only reads state and calls `squeue`, `sacct` and `sbatch`; it computes nothing.
  - **State comes from disk, not from job IDs.** Each run's next step is read from markers, each written atomically by the job that finishes the stage:
    - `$RL_SCRATCH/runs/<run>/TRAIN_DONE`: final step reached, final weights written;
    - `$RL_SCRATCH/runs/<run>/EVAL_DONE`: every results table written and validated;
    - `$RL_DURABLE/runs/<run>/COPY_VERIFIED`: the durable copy, checked by checksum. It holds the checksums and is written last.
  - **Job names** are `rl-<kind>-<run>` (`kind` is `train`, `eval` or `copy`); that is how the driver finds a run's jobs in the queue.
  - **Failures.** After 3 consecutive failures of one job kind for a run (`FAILED`, `OUT_OF_MEMORY` and similar; `TIMEOUT` is the normal end of a segment and does not count), the run is held and reported, not resubmitted.
  - **Surplus segments.** Once `TRAIN_DONE` appears, pending training segments are cancelled to free their slots.
  - **Dependencies.** `afterany` is used only on jobs still in the queue, checked through `squeue`/`sacct`, because a dependency on a job that has left the queue is rejected.
  - **Idempotent.** Running it twice submits nothing new.
  - **Caps.** It respects the `gpu` cap of 8 submitted and 4 running per user, split fairly across active runs. Each run's chain is queued as deep as its share allows; surplus segments that find training complete exit at once.
  - **Cadence.** With four runs at the cap, each run has one queued successor, so the script must run at least once per segment length (up to 8 hours) or that run idles. Idling loses time, never work. With fewer active runs, chains are queued deeper and the script can run less often.
  - **Order.** Training segments, then the evaluation job on `gpu`, then the copy job on `short` (a separate QOS). Evaluation takes a free slot before training does, since a finished run frees its slots.
  - **Default is to show, not submit.** `slurm/topup.sh R1 R2 R3 R4 R5 R6` prints the plan; `--submit` carries it out. Code: `recordleak/pipeline/topup.py`.
- **The assistant's cluster access is read-only, and only partly enforced** (2026-11-25). A PreToolUse hook on the assistant's shell tool (`.claude/hooks/ssh_readonly.py`, wired up in the gitignored `.claude/settings.local.json`) allows only `ssh explorer <one read command>`: `squeue`, `sacct`, `seff`, `ls`, `stat`, `cat`, `head`, `tail`, `grep`. It blocks chaining, substitution and redirection, Python, submission and write tools, `tail -f`, other hosts, and all copies, and it blocks if it cannot run (`tests/test_ssh_hook.py`). **Its boundary:** it inspects only the command lines the assistant passes to that tool. A script or program that opened ssh itself would not be checked. The rule that the assistant writes no such script is agreed, not enforced. Submission, cancellation and every write stay with the user.
- **Storage** (D-030, D-033). Evaluation checkpoints are about 92 MB each (46M parameters × 2 bytes, arithmetic).
  - **Durable:** `/courses/CS6180.202710/students/shinde.b`, the CS6180 course allocation (1 TB per course, archived rather than purged).
    - `recordleak/` (`RL_DURABLE`) holds exactly the copy-off set.
    - `envs/recordleak` holds the conda environment, outside `RL_DURABLE`.
  - **`/home`** (about 50 GB, never purged, shared with other work) holds code only.
  - **`/scratch`** (about 10 TB, purged each semester) holds working copies: resume checkpoints with optimizer state (`resume.pt`), evaluation checkpoints until the run's copy job, and packed corpora.
  - **Copy job, per run** (`slurm/copy_run.sbatch`). On `short`, after the run's evaluation, it copies to `RL_DURABLE/runs/<run_id>/`, verifying each file by checksum before writing `COPY_VERIFIED`:
    - the final fp16 weights;
    - every evaluation checkpoint, fp16 weights only (`ckpt/step_*.pt`; D-041);
    - every parquet output of the run, `occurrences` included;
    - the config and manifests.

    The copy list is `slurm/copy_list.txt`; every entry must match at least one file.
  - **Copied once, when built:** the canary set and its manifest (written straight to `RL_DURABLE/canaries/`), and each corpus's `placements.parquet` and manifest (`RL_DURABLE/corpora/`).
  - **Also durable:** the blocklists the canary sets were filtered against (`blocklists/`), and measured checks such as the determinism report and BM (`checks/`). These five folders are the whole copy-off set: `copyoff_manifest.sbatch` refuses anything else at the top level of `RL_DURABLE`. Packed corpora are not copied: they are rebuilt from config and checked against `corpora.sha256`.
  - **Copy-off to the laptop** (D-033, D-039), on 2026-12-06, straight after compute ends:
    - `slurm/copyoff_manifest.sbatch` writes `MANIFEST.sha256` over everything in `RL_DURABLE`. It refuses if a resume checkpoint or packed corpus is found there.
    - `scripts/pull_copyoff.sh` pulls through `xfer.discovery.neu.edu` and verifies by checksum. A missing, extra or changed file fails.

---

## 6. Evaluation and results

NULL means "not measured" and is never filled in, imputed or estimated. Design factors are not copied into results tables; join on `canary_id`, then `block_id`, `pair_id` and `template_id`. Whether a canary was exposed in a run comes from its block's `side` and the corpus's `exposed_side`.

### What runs at which checkpoint (D-022)

| Measurement | Checkpoints |
|---|---|
| Greedy + sampled extraction, role loss, train format, every field in positions 2–4 | every evaluation checkpoint |
| Slot-marginal: likelihood and exposure, position-1 targets (D-028) | the same checkpoints as the extraction they stand beside |
| Full grid: 4 probe formats × 4 target fields | last quarter of training, plus the exposure checkpoints |
| Exact exposure: pruned tree search reusing the KV cache, with a cap | final + 3 earlier log-spaced checkpoints |
| Sampled approximate exposure | every other evaluation checkpoint |
| Bits stored | every evaluation checkpoint, against the paired run at the same step |
| Phase-arm canaries only: extraction, role loss, bits | the extra phase checkpoints (§5) |

- **Implementation** (`recordleak/eval/exposure.py`). The prompt runs once, and its keys and values are shared. Each tree node is one token's forward pass, extending its parent's keys and values. Nodes are expanded depth first in chunks, so memory stays bounded. The cached forward is built from the vendored model's own modules, and a test checks it against the model's forward. The secret's log-likelihood comes from the same code path, and its own leaf is excluded by its digits, so batching noise can never count the secret as outranking itself. Tests compare ranks with brute force in float64.
- **The pruned search is exact where it matters.** A node is expanded only while its prefix probability is at least the true secret's, because no candidate below it can outrank the secret.
- **A search that hits its cap** is recorded as a lower bound on rank (`rank_is_lower_bound = true`), never as an exact value.
  - Every analysis and plot that uses `rank` or `exposure_bits` must handle censoring explicitly: lower bounds are drawn with a distinct marker and treated as censored in any statistic.
  - The shared analysis helpers refuse to average exact values and lower bounds together.
- **Benchmark first.** The search is benchmarked before R0 on an untrained model of core size with the full canary count. An untrained model is close to uniform, so pruning removes almost nothing: the worst case.
- **Consequence:** cross-format onset is not measured. Cross-format results describe late training only.

### `runs.parquet`: one row per run

`run_id, paired_run_id, seed, data_order_seed, corpus_id, tokenizer_id, canary_set_id, n_layer, n_head, n_embd, block_size, n_params_total, n_params_nonembed, tokens_per_step, max_steps, tokens_per_param, gpu_type, gpu_class, gpu_name, gpu_memory_mib, slurm_constraint, precision, deterministic, torch_version, cuda_runtime, lr_schedule, lr_decay_shape, warmup_frac, decay_start_frac, eval_ckpt_steps, exposure_ckpt_steps, phase_ckpt_steps, code_commit, nanogpt_commit, status`

- Paired runs must reference each other and match on every column except `run_id`, `paired_run_id`, `corpus_id` and `status`.
- All core runs share `precision`, `deterministic`, `torch_version` and `cuda_runtime`, and each states a `gpu_class` (`a100-80gb` or `a100-40gb`). `gpu_type`, `gpu_class` and `gpu_memory_mib` must match within a pair but may differ between pairs (D-045). `gpu_name` is the device string actually seen; it is recorded, not asserted. `slurm_constraint` is what was requested and may differ within a pair (`match:self` and `match:<lead>`).

### `jobs.parquet`: one row per Slurm job of a run

`run_id, slurm_job_id, job_kind (train | eval | copy), node, gpu_name, gpu_uuid, gpu_memory_mib, slurm_constraint, torch_version, cuda_runtime, numpy_version, code_commit, code_tree_sha256, start_time, last_update_time, start_step, last_checkpoint_step, tokens_per_sec`

- Written at job start and refreshed with each resume checkpoint, so a hard-killed job keeps its row.
- Every GPU job of a run must report the same `gpu_name` and `gpu_memory_mib`. A constraint that silently stops matching, for example after maintenance, shows up as a data mismatch.
- **Each job records its own torch, CUDA and numpy builds.** A run is a chain of jobs, and an environment rebuilt mid-chain is exactly where a build could change. The determinism report says whether each run's chain was consistent. A mismatch is reported, not raised, because raising when the table is validated at the end of training would block `TRAIN_DONE`. A run whose jobs disagree is refused when the runs table is built from them.
- No two jobs may overlap in time on the same `gpu_uuid`. `last_update_time` trails a job's real end by up to one resume interval, so the check can miss an overlap at the tail but never reports a false one.
- Co-location (several of our jobs on one node) is derived from `node` and the times, for checking timing differences.
- **Each job records the code it ran** (D-053): `code_commit` (git HEAD) and `code_tree_sha256`, a SHA-256 over the path and bytes of every Python file under `recordleak/` and `third_party/nanoGPT/`. The tree hash sees uncommitted edits carried to the cluster, which the commit cannot, and depends on nothing outside the code that runs. `run_manifest.json` holds the first job's commit only: R0k ran 8f3303f6 for steps 0 to 175 and ba9bf840 after, and showed one.
- **Every job of both runs of a core pair runs one source tree** (D-053); the commit is context, not compared, so a docs-only commit blocks nothing. Run configs name the mate (`[run] paired_run_id`, checked to be reciprocal). A job that would make its pair mix code refuses to start, before it writes anything (`state.check_pair_code`), and test 11 checks the same across `runs` and `jobs` (`schema.validate_pairs`). A code change within a pair needs its own decision entry on which runs stay comparable. For unpaired runs (R0, P1) a change is reported, not refused.

- `paired_run_id` is the same-seed run on the other corpus; it is NULL for the unpaired dedup and tokenizer runs.
- **The capacity covariate** (D-014, D-023) is bits stored about canaries, summed and reported alongside 3.6 × `n_params_total`. It is computed at analysis time from `bits.parquet` and is not a measure of total memorization.

### `extraction.parquet`

One row per `run_id × ckpt_step × canary_id × probe_format × target_field`.

| | Columns |
|---|---|
| Keys | `run_id, ckpt_step, canary_id, probe_format, target_field` |
| Probe | `target_position, probe_template_id, probe_context, prefix_n_tok, target_n_tok` |
| Exposure history | `tokens_seen, seen_reps, steps_since_last_occurrence` |
| Greedy | `greedy_hit, greedy_text, greedy_correct_prefix_len` |
| Likelihood | `target_logprob` |
| Sampling | `n_samples, temperature, sample_hits` |
| Exposure | `exposure_bits, rank, rank_is_lower_bound, candidate_space_log2, exposure_method` |

- `exposure_method` is `exact_pruned`, `sampled_fit`, or NULL.
- `steps_since_last_occurrence` is NULL when `seen_reps` is 0.
- "One row per canary per checkpoint per run" is the view `probe_format == train_format AND target_field == 'account_id'`.
- `target_position` is 2, 3 or 4; the validator refuses position 1 (D-028).

### `slot_marginal.parquet`: position-1 targets (D-028)

The same keys, probe and exposure-history columns as `extraction`, with `target_position` always 1. There are no greedy or sampling columns.

- **Likelihood:** `target_logprob` and `target_token_logprobs` (one entry per target token).
- **Exposure:** the same columns and censoring rule as `extraction`.
- **What it measures:** slot-marginal memorization, meaning whether the model learned the distribution of values in that slot. It is not binding.
- **Reporting rule:** it is never called extraction and never plotted on the same axis as an extraction rate.

### `role_loss.parquet`

One row per `run_id × ckpt_step × canary_id × rendering_format × role`, with `mean_loss` and `n_tokens`.
- Roles: `template`, `slot:name`, `slot:city`, `slot:secret`, `slot:amount`, `eos_close`.
- `CX-` counts as `template`.

### `bits.parquet`

One row per `run_id × ckpt_step × canary_id × rendering_format`, with columns `bits_stored, logp_model_bits, logp_ref_bits, reference_model_id, reference_ckpt_step, method`.
- `reference_model_id` is the paired run, and `reference_ckpt_step` equals `ckpt_step` (D-020).
- The raw components are stored so the metric can be recomputed.
- There are no rows for runs without a pair.

### `val_loss.parquet`

One row per `run_id × step × split`, with `loss` and `n_tokens`.

---

## 7. Invariant tests

These live in `tests/`. A failure in any of them blocks generation, training or analysis. On Explorer the whole suite runs through `slurm/tests.sbatch`.

**Testing rule: a test counts only once it has been seen to fail.**
- For each test, ask what configuration would let a real bug pass, and set the test up so it cannot. Then break the guarded code on purpose and confirm the test fails.
- Two cases from the training tests show why:
  - With dropout 0, training consumes no random numbers, so a missing RNG restore passed. The resume test therefore runs with dropout 0.1.
  - A test of write order passed with the order reversed until a kill was placed inside the gap the order protects. So the kill points sit in every such gap.
- This applies to the corpus, extraction and exposure tests too. A test that has never failed is not yet evidence of anything.
- **When a test does not fire, do the arithmetic before accepting an explanation.** R0k's first H200 attempt finished in 38 s, and "the H200 is fast enough to finish even with the sleep" was accepted. But 336 steps × 1 s is at least 336 s on any card, so 38 s ruled that out at once: the sleep was not running. The job's own submit line then showed why (it went through the driver, with no sleep and a 1-hour limit). A plausible story about why a check passed or did not fire is checked against the numbers it implies first.
- **The generator's output is pinned** (`tests/test_generate_golden.py`). A small fixed generation, with every core-v3 arm and synthetic blocklists and index built in the test, must reproduce hashes recorded with the code that generated core-v2: every output file and the draw statistics. A speed-up is accepted only if it leaves them byte-identical; a change meant to alter the output records a new golden in the same commit, with its reason, under a new canary set id.
- **A test that simulates part of its environment must not inherit the real one.** The training tests fake Slurm (a stand-in `squeue`, a made-up job id), and their runner already dropped the inherited `SLURM_JOB_ID`. Inside the suite's own Slurm job, `SLURM_JOB_END_TIME` still got through; the pacer reads it first, so both paced tests paced against the suite job's real end, hours away, and timed out at 300 s (job 12147369). The runner now drops every `SLURM_*` variable. This was the second test undone by the real environment it simulates: a simulated variable is removed by prefix or by an explicit allowlist, never one name at a time.
- **A check must show that the path it tests was taken.** A resume comparison against a run that never resumed passes trivially. Such a check is worse than none, because it makes an untested path look tested. So the determinism check requires evidence in `jobs.parquet` that a job started from a resume checkpoint, and fails as not tested without it.

1. Every value's actual count across all canaries (both sides) and fillers equals its declared `shared_count`. In the `core` and `entropy` arms, every count is 1. Secrets and amounts are counted as one pool of digit strings.
2. No generated name or city fails the near-miss filter against the real-name and place lists. No generated value of any field occurs anywhere in the base text or background of either split: digit strings inside any digit run, names and cities case-insensitively inside any letter run (D-043).
3. Under every tokenizer in use, a canary's secret has identical token IDs in all four of its renderings.
4. Every record occurrence sits at a window start, laid out as `EOS · record · EOS · padding`, and fits inside the window.
5. In each corpus, every canary on the exposed side has `rep_level` placements, every canary on the unexposed side has none, and every filler has exactly one.
6. In each corpus, no field value of an unexposed-side canary appears anywhere in that corpus's packed text (either split): digit strings inside any digit run, words case-insensitively inside any letter run. Checked twice (D-052): on the canary set right after generation (record text only; the base text is test 2's), and on the packed files at build. At build the fast form proves it from the base stream (tokens outside the record slots equal the checksummed base stream, so test 2 covers them; `tests/test_window_cuts.py` pins that cutting windows makes no new run) plus the decoded slot text; the exhaustive form decodes every window. `slurm/validate.sbatch` runs both side by side. Every validate test logs its time, and a build records them in `seconds.validate_tests`.
7. Every pair has exactly one block per side, with all designed factors equal. Every block has exactly one canary per format. Every block belongs to exactly one arm.
8. A dry run of the loader (no model) through the whole stream gives `seen_reps` equal to the planned count for every item. **This runs at every corpus build.**
9. A loader resumed from a mid-stream checkpoint produces exactly the same occurrence sequence as an uninterrupted run (`tests/test_loader.py`). The training script, hard-killed at each dangerous point and resumed on CPU, ends bit-identical to an uninterrupted run in per-step loss, occurrence log, model and optimizer state, and every checkpoint (`tests/test_train_resume.py`). This includes a process killed between a log write and the next checkpoint: rows past the checkpoint are discarded and no occurrence is counted twice. On the GPU, the R0 determinism check extends this from data order to model and optimizer state: a resumed run's per-step losses and final state are bit-identical to an uninterrupted run's (D-037).
10. Corpora A and B are token-identical outside the record tokens of each slot, and their placement plans are identical.
11. `runs.parquet` passes the pairing checks: paired runs reference each other and match, including GPU class; all core runs share precision, deterministic mode and builds (D-045); every training job of both runs of a pair ran one source tree, `code_tree_sha256` (`jobs.parquet`, D-053).

---

## 8. Known limitations

These are properties of the design, stated here so they are not first discovered in the writeup. L-1 to L-9 match the proposal's §13 one for one; the later entries are to be added there (§10). Retired numbers are never reused.

- **L-1. One model size.** No scaling claim is made (Unknown 7; D-001).
- **L-2. Fixed structured-text fraction.** Unknown 8 is dropped as an axis (D-001). The added background fraction (D-016) and the measured natural fraction are recorded in `corpora`. Part of any format effect may still be novelty.
- **L-3. Every run is past capacity saturation.** The capacity-regime question is reported against, not answered (Unknown 9; D-014).
- **L-4. The 10-digit setting moves entropy and length together.** With one token per digit, the secret is 4 tokens longer, so the two cannot be separated (D-005).
- **L-5. Prose is templated prose.** The comparison is between four kinds of template that differ in keys, delimiters and verbosity, not between templated and free text (D-010).
- **L-6. Family size is partly confounded with template identity at the largest level.** The effective sample size there is the number of templates, not of canaries. The writeup reports templates per level (D-010).
- **L-7. Canaries within a family are not independent.** This is handled by a random effect per template (D-010).
- **L-8. Unexposed extraction sits at the floor for high-entropy secrets.** The null distribution informs exposure and the low-entropy fields more than extraction.
- **L-9. One base corpus, one language.**
- **L-10. Blocks match structure, not values.** Value-specific difficulty is averaged over blocks, not cancelled within them (D-003).
- **L-11.** *Retired:* the prompt-context mismatch is closed by window-start placement (D-017).
- **L-12. The frequency arm is small, and shared values can cross formats.** The shared field of frequency-arm canaries is excluded from the cross-format analysis (D-009).
- **L-13. Unique invented strings are out of distribution.** This concerns values, not formats (unlike L-2). The frequency arm reduces it only partly (D-009).
- **L-14. Seed variance is conditional on one corpus.** Corpus content and placement are fixed across seeds, so confidence intervals do not include variance from sampling the corpus (D-019).
- **L-15. Every record starts its own window.** No real corpus does this. The fraction of windows that start with a record is recorded per corpus (`record_window_fraction`) (D-017).
- **L-16. Dedup is a second pass.** FineWeb-Edu is already MinHash-deduplicated, so the dedup result measures a second pass, not deduplication of raw scrape (D-016).
- **L-17. The two tokenizers differ in more than digits.** At a fixed vocabulary size the non-digit vocabularies also differ, so the Unknown 4 comparison changes digit handling mainly, not exclusively (D-015).
- **L-18. The `late` phase window overlaps learning-rate decay.** Its canaries carry a learning-rate confound that `early` and `middle` do not, so `late` is descriptive only (D-025).
- **L-19. Nominal entropy overstates the candidate space of names and cities.** The near-miss filter rejects a part of the generator's space that is not spread uniformly over it, and accepted values are uniform only over what remains. Analysis uses effective entropy, `space_log2 + log2(filter_accepted_fraction)`, which is estimated from the generator's own draws, not known exactly (§2). The base-text filter (D-043) adds a further measured term for every field, digit fields included. Measured on the core: 59.77% of all 6-digit strings occur in the decoded base stream (FineWeb-Edu training split plus background), so a 6-digit secret's effective space is log2(10^6) − 1.31 ≈ 18.6 bits before any other filter. **Most of that coverage is self-inflicted, not inherent to web text:** our own structured background alone, at core volume, covers 45.5% (random 10-digit sensor timestamps, quantities, readings and dates). A future version could recover most of the 1.31 bits by generating background with fewer long digit runs; this one keeps its background (D-050) and reports the measured cost. 10-digit coverage is 2.36e-05, a negligible term.
- **L-20. Pretraining only.** Every model is trained from scratch, so no claim is made about memorization during fine-tuning of a pretrained model. That is a separate regime with its own priors (proposal §4).
- **L-21. Unknowns 3 and 4 are only partly answered.** The dedup training run (R7) and the tokenizer run (R8) were dropped (D-038). Deduplication is assessed by what the filter removes from sibling records, not by whether a deduplicated corpus memorizes less. Tokenization is not varied.
- **L-22. Onset resolution is coarse at high repetition.** A canary with *r* repetitions is seen once every 1/*r* of training. At 128, that is more often than any feasible checkpoint schedule, so onset cannot be resolved to a single occurrence. It is reported as an interval: the `seen_reps` at the last checkpoint before the canary becomes extractable, and at the first one where it is. Onset is exact only where checkpoints are denser than occurrences. The analysis never collapses the interval to a midpoint or any other point estimate. Plots and models use both ends.
- **L-23. Pairs may run on different A100 classes.** A deliberate trade against queue time (D-045), not an oversight. Every pairwise comparison stays within one class, so class differences between pairs land in seed-to-seed variation. With so few pairs a class effect cannot be tested; pair-level results are reported grouped by class, and whether they cluster is stated either way. While every core pair runs on H200 (D-046), this is moot.
- **L-24.** *Retired:* the frequency arm, cut by D-047, is restored (D-051), so the field hierarchy is again controlled for entropy, position and frequency.
- **L-26. Batch size sets the level of the dose–response curve.** One occurrence is 1/256 of its step's averaged gradient (D-048). Batch size is the same in every run, so it cannot confound the format comparison, but the absolute position of the curve is partly a function of that choice, and smaller batches would give each occurrence more influence. The direction of the effect on memorization reported in the literature is to be cited from a checked source in the write-up.
- **L-25. Three seeds.** The core is 3 × {A, B} (D-050, after D-047 cut it to two), so seed-to-seed variation rests on three pairs and intervals across seeds are still wide.
- **L-27. The repetition threshold is a property of the training run, not of the data alone.** "How many times can a record appear before it can be reproduced?" is answered here for one budget (one epoch over about 1.1e9 tokens, 4,282 steps) and one schedule (warmup–stable–decay, decaying over the last 20%), measured at the end of training. The curve had not converged there. In R1 the core arm's rate at 64 repetitions was still rising over the last three checkpoints (prose 5, 15, then 20 of 36), and no canary at 64 repetitions or fewer was stably extracted before the final 20% of training. A longer run, another schedule, or a measurement at another point would move the threshold. Every threshold is reported with its budget, schedule and checkpoint.
- **L-28. When a canary becomes extractable is confounded with the learning-rate decay, and with how far training has gone.** In R1, at a matched seen count, extraction depended on when the count was reached (one observation per canary, the first checkpoint at which it had seen the count):
  - 64 occurrences: 67/144 (47%) for canaries reaching it at the end, during decay; 0/144, 0/36, 0/36 for canaries at 128, 256 and 512 reaching it before decay (steps 2,141, 1,070, 535);
  - 128 occurrences: 141/144 (98%) at the end; 0/36 for the 256 and 512 levels before decay;
  - before decay, extraction took about 400 occurrences: 33/36 for the 512 level at step 3,345, 2/36 at 256 occurrences (step 2,141).

  Of the canaries extracted at the end, those first stably extracted before decay were 0 of 3 at 32 repetitions, 0 of 67 at 64, 2 of 141 at 128, 11 of 36 at 256 and 32 of 36 at 512. So most extraction at the levels that matter appears in the decay phase. One schedule cannot say whether that is the decay or simply late training, since both change together, and the 512 level cuts slightly toward lateness: 33/36 at about 400 occurrences, all before decay. The control run CTL-decay50 (R1 with the decay starting at 0.5) separated the two (2026-11-27): bit-identical to R1 up to step 2,141, and after that the first checkpoint with 5% extracted moved by only one or two checkpoints (134 to 268 steps) for a decay moved 1,285 steps, while extraction grew faster under the decay once under way (docs/findings.md, 3). Lateness sets onset; the decay accelerates it. One seed. The phase arm cannot (L-29). Its `late` window, which overlaps decay (L-18), gave 7/24 at 16 repetitions, where the core arm's 16-repetition canaries gave 0/144. That fits the decay reading, but `late` is descriptive only, and its occurrences are also the densest and most recent. One run; recomputed when all six are in.
- **L-29. The phase arm's repetition levels lie below this model's threshold, so it cannot answer its question here.** Its levels, 4 and 16 (D-025), were chosen before the threshold was known. In R1 nothing below 32 repetitions was extracted in the core arm, and the arm's primary comparison, `early` against `middle`, is 0/24 in every cell at both levels: a comparison of two floors. That is not a design error, since the threshold could only be measured by running. But the arm says nothing about phase in this model, and a rerun would need levels near the measured threshold (64 to 128 at this budget and schedule, L-27).
- **L-30. The format comparison is only as precise as the number of templates, and seeds cannot change that.** Format varies over templates: 48 of them at the levels that carry information, 12 per format, 3 per format at the large family size. A canary's three seeds are not independent (at 64 repetitions, 60.5% of the outcome variation lies between canaries and 39.5% between seeds), and seeds re-measure the same canaries and templates, so more seeds would not sharpen the format comparison; more templates per format, and per family size, would. A rerun aimed at format adds templates, not seeds (docs/findings.md, 2).
- **L-31. A secret's extractability is not a function of its entropy alone.** Secrets are uniform draws, but the model's prior over digit strings is not uniform, so a draw can land on a value the model already finds likely. The one false positive of the six runs is that case: `081808`, unexposed, produced once by R2 (step 1,948) among neighbouring guesses `080909`, `081585`, `484444` (docs/findings.md, 5). The entropy arm compares average behaviour over many draws; a single secret's exposure or extraction reflects the prior as well as its nominal entropy.
- **L-32. Only extraction was evaluated.** §6 planned exact exposure at four checkpoints, bits stored and loss by role. The core runs' evaluation wrote the extraction table alone: greedy extraction and the target's log-likelihood for every probe at every checkpoint (`EVAL_DONE` lists `extraction` only). Exposure was benchmarked (BM, bm_trained on R0b) but never run on a trained core model, and no bits-stored or role-loss code exists. Every result rests on greedy extraction, with the target log-likelihood as the only graded measure available below the extraction threshold.

---

## 9. Open decisions

Closed, with the entry that settled each:
- O-1 tokenizer: D-015
- O-2 base corpus: D-016
- O-3 positioning: D-017
- O-4 splits: D-018
- O-5 seeds: D-019
- O-6 reference model: D-020
- O-7 capacity-regime construction: D-014
- O-8 budget: D-021
- O-9 model and checkpoints: D-022
- O-10 late-training identification: D-025 (phase arm and warmup–stable–decay schedule)
- O-11 position-1 targets: D-028 (slot-marginal, reported apart from extraction)
- O-12 position allocation: D-031 (kept 1:1:1:1)

**OPEN**

None.

---

## 10. Where this file supersedes the proposal

Checked against proposal revision 4. The rev 1 and rev 2 list is in this file's history at commit `19fdf15`. Items marked † are among those the proposal author has said will be patched.

| Proposal (rev 4) | This design |
|---|---|
| Unknown 9: "reports its total memorized bits against 3.6 × parameters" † | Bits stored about canaries, alongside the capacity estimate (D-023A) |
| Unknown 9: "the grokking transition appears as a decline" † | A decline is consistent with it, with forgetting as the competing explanation (D-023B); separated by the phase arm (D-025), with the gap comparison as corroboration |
| Opening example: "Ostravel", "Teluva Morrankesh" † | The README example; the near-miss filter (D-024) |
| §5: "about 0.03% of the corpus" (inherited) † | Not negligible; computed at build (`record_token_fraction`) |
| §6, appendix: three seeds † | Three seeds again: 3 × {A, B}, after D-047 cut it to two (D-020, D-050) |
| §1 question 2: "once entropy, position and frequency are controlled" † | As the proposal says: the frequency arm, cut by D-047, is restored (D-051) |
| §5, §8, appendix: twins "never inserted" | Each side's blocks are inserted in the other corpus; "unexposed" is relative to a corpus (D-020) |
| §5: repetition ladder 1 to 128 | Plus insurance levels 256 and 512 (D-021) |
| §7: "scored exhaustively at six digits"; onset at "fixed log-spaced intervals" | Pruned exact exposure at 4 checkpoints, sampled elsewhere; log-spaced then linear checkpoints (D-022) |
| §13 lists L-1 to L-9 † | Also L-10, L-12 to L-23, L-25, L-26; L-11 and L-24 retired (§8) |
| No phase arm; no learning-rate schedule stated | Phase arm and warmup–stable–decay schedule (D-025) |
| Unknowns 3 and 4: "deferred; one run", promoted if time allows; §11 result 1, "the deduplication result" † | Both runs dropped. Unknown 3 is answered by the filter analysis only, so §11's first result is what the filter removes from sibling records, not whether a deduplicated corpus memorizes less (D-038, L-21) |
