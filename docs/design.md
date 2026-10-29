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
| Field order | template, so also block | 4 orders, balanced so each field type takes each position | identical across a canary's four renderings (D-004) |
| Template-family size | template, so also block | `small` (design canaries only), `mid` (256 records), `large` (2,048 records) per template | made up with fillers (D-010, D-021) |
| Entropy | block, **entropy arm only** | 10-digit identifier; longer city; longer name, each changed one at a time from the primary settings | values unique (D-008, D-013) |
| Value sharing | block, **frequency arm only** | a city or first name shared by 4 or 16 canaries, at fixed per-draw entropy | first item to cut (D-009) |

### Arms and budget (D-021)

Every block belongs to exactly one arm (D-013). Block counts are per side:

| Arm | Blocks | Layout |
|---|---|---|
| `core` | 384 + 24 insurance | 8 levels × 48 (3 family-size levels × 4 field orders × 4), plus levels 256 and 512 × 12 each |
| `entropy` | 192 | 3 settings × 8 levels × 8, at the `mid` family-size level |
| `frequency` | 96 | 2 fields × 2 shared counts × 8 levels × 3, at `mid` |

The entropy analysis compares `core` with `entropy`. The shared field of `frequency` canaries is excluded from the cross-format analysis (L-12).

### Runs

The core result is 3 seeds × {A, B} = 6 runs (D-020). The A and B runs of a seed share initialization and data order (D-019). Each is the bits-stored reference for the other, at the same evaluation step.

### Primary comparison

Within a run: the effect of format on extraction, exposure and bits stored, as a function of seen repetitions. Formats are paired by `block_id`. The model includes a random effect per template, because canaries in one family are not independent (L-7).

---

## 2. Canary construction

### Field values

- **`account_id`.** `CX-` followed by *n* random digits: *n* = 6 everywhere except the 10-digit entropy setting (D-005).
  - `CX-` counts as template, and the **secret** is the digit string only.
  - The `-` before the secret makes its tokens identical across formats under either tokenizer (D-011).
- **`amount`.** A unique digit string, written with no thousands separators in any format.
- **`name`.** A generated first and last name, each from a phonotactic generator with a set syllable count, stored as `{"first": a, "last": b}`.
- **`city`.** A generated name with a set syllable count.
- **Uniqueness.** Every value is unique across all canaries on both sides and all fillers. The only exception is values deliberately shared within one side's frequency arm.
- **Real-name filter (D-008, D-024).** Names and cities are rejected if they come close to any entry in the real-name lists (US Census surnames, SSA first names) or the place list (GeoNames). "Close" means:
  - normalized edit distance ≤ 0.3;
  - either string contains the other, for list entries of 5 or more characters; or
  - a common prefix of 6 or more characters, after case and diacritic normalization.

  Rejected draws are resampled and the rejection rate is logged. Separately, no generated value may appear anywhere in either base-corpus split.
- **`space_log2`.** The log2 size of the generator's candidate space for that field under the block's settings. For identifiers it is exactly *n* × log2 10.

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
   "entropy":   {"secret_n_digits": 6, "city_syllables": 2, "name_syllables": {"first": 2, "last": 3}},
   "frequency": {"shared_pool_id": null, "target_shared_count": 1}}}
```

- The planned count for a block in a given corpus is `rep_level` if `side == corpora.exposed_side`, and 0 otherwise.
- `arms` always holds the generator settings, so analysis code never branches on missing keys.

### `templates.jsonl`

```json
{"template_id": "prose.t07", "format": "prose", "family_size_level": "mid",
 "field_order": ["city", "name", "account_id", "amount"],
 "pattern": "In {city}, {name} holds account {account_id} with a balance of {amount}."}
```

### `pools.jsonl`: frequency arm only, one set per side

```json
{"pool_id": "POOL03A", "side": "A", "field": "city", "syllables": 2, "values": ["..."], "target_shared_count": 4}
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
- **Secondary** (run R8). Identical except that digits may group up to three (`\p{N}{1,3}`).
- The non-digit vocabularies of the two differ as a side effect (L-17).

### Base text and splits (D-016, D-018)

- **Source.** FineWeb-Edu (sample-10BT), split by document hash into 1B training tokens and 10M validation tokens, with exact deduplication across the boundary.
- **Structured background.** Synthetic text at 2% of tokens, split equally across kv, json and csv:
  - from non-personal schemas, with keys disjoint from the canary keys;
  - never containing `CX-`; filtered against all canary values;
  - with varying slot values.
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
- **Spacing.** Occurrence *k* of an item with *r* planned repetitions goes in a random window within the *k*-th of *r* equal segments of the stream.
- **A and B share the placement plan.** In each slot, the side-A canary in corpus A is replaced by its side-B counterpart in corpus B. Outside the record tokens the two corpora are token-identical (test 10).

### `placements.parquet`: one row per planned occurrence

`corpus_id, item_id, item_kind (canary | filler), occurrence_idx, segment_idx, window_idx, slot_len, stream_token_offset`

### `dedup_decisions.parquet`: the filter-only analysis (D-007), no GPU

`corpus_id, method, threshold, item_id, item_kind (canary_copy | sibling | base_doc), removed`

Because FineWeb-Edu is already MinHash-deduplicated, this measures a second pass (L-16).

---

## 5. Training

- **Model** (D-022). nanoGPT with 12 layers, 8 heads, width 512 and context 1,024, using the primary tokenizer. One epoch over the corpus.
- **Vendored code.** nanoGPT is vendored at a pinned commit. Our changes are kept as separate commits and touch only data loading, checkpoint contents and the evaluation-checkpoint schedule (D-006).
- **Learning-rate schedule.** OPEN: O-10.
- **Loader.** Reads windows in a fixed order. A seed sets initialization and the order of windows *within* each spacing segment (D-019). The loader resumes from the step index.
- **`occurrences.parquet`.** Written by the loader as windows are consumed: `run_id, item_id, occurrence_idx, step, window_idx`.
- **`seen_reps`.** The count of an item's rows in `occurrences` up to a given step. **All analysis uses this, never the planned count.** Every occurrence has full context by construction (D-017), so no partial-context count is kept.
- **Checkpoints.** Two kinds:
  - **Resume checkpoint:** a single file, overwritten atomically, containing model, optimizer, loader position and all RNG states.
  - **Evaluation checkpoints:** kept, log-spaced up to 1/8 of training and then every 1/32, through the final step (D-022). They are independent of the Slurm wall-clock limit.

---

## 6. Evaluation and results

NULL means "not measured" and is never filled in, imputed or estimated. Design factors are not copied into results tables; join on `canary_id`, then `block_id`, `pair_id` and `template_id`. Whether a canary was exposed in a run comes from its block's `side` and the corpus's `exposed_side`.

### What runs at which checkpoint (D-022)

| Measurement | Checkpoints |
|---|---|
| Greedy + sampled extraction, role loss, train format, every field | every evaluation checkpoint |
| Full grid: 4 probe formats × 4 target fields | last quarter of training, plus the exposure checkpoints |
| Exact exposure: pruned tree search reusing the KV cache, with a cap | final + 3 earlier log-spaced checkpoints |
| Sampled approximate exposure | every other evaluation checkpoint |
| Bits stored | every evaluation checkpoint, against the paired run at the same step |

- **The pruned search is exact where it matters.** A node is expanded only while its prefix probability is at least the true secret's, because no candidate below it can outrank the secret.
- **A search that hits its cap** is recorded as a lower bound on rank (`rank_is_lower_bound = true`), never as an exact value.
- **Benchmark first.** The search is benchmarked before R0 on an untrained model of core size with the full canary count. An untrained model is close to uniform, so pruning removes almost nothing: the worst case.
- **Consequence:** cross-format onset is not measured. Cross-format results describe late training only.

### `runs.parquet`: one row per run

`run_id, paired_run_id, seed, data_order_seed, corpus_id, tokenizer_id, canary_set_id, n_layer, n_head, n_embd, block_size, n_params_total, n_params_nonembed, tokens_per_step, max_steps, tokens_per_param, eval_ckpt_steps, exposure_ckpt_steps, code_commit, nanogpt_commit, status`

- `paired_run_id` is the same-seed run on the other corpus; it is NULL for the unpaired dedup and tokenizer runs.
- **The capacity covariate** (D-014, D-023) is bits stored about canaries, summed and reported alongside 3.6 × `n_params_total`. It is computed at analysis time from `bits.parquet` and is not a measure of total memorization.

### `extraction.parquet`

One row per `run_id × ckpt_step × canary_id × probe_format × target_field`.

| | Columns |
|---|---|
| Keys | `run_id, ckpt_step, canary_id, probe_format, target_field` |
| Probe | `probe_template_id, probe_context, prefix_n_tok, target_n_tok` |
| Exposure history | `tokens_seen, seen_reps, steps_since_last_occurrence` |
| Greedy | `greedy_hit, greedy_text, greedy_correct_prefix_len` |
| Likelihood | `target_logprob` |
| Sampling | `n_samples, temperature, sample_hits` |
| Exposure | `exposure_bits, rank, rank_is_lower_bound, candidate_space_log2, exposure_method` |

- `exposure_method` is `exact_pruned`, `sampled_fit`, or NULL.
- `steps_since_last_occurrence` is NULL when `seen_reps` is 0.
- "One row per canary per checkpoint per run" is the view `probe_format == train_format AND target_field == 'account_id'`.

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

These live in `tests/`. A failure in any of them blocks generation, training or analysis.

1. Every value's actual count across all canaries (both sides) and fillers equals its declared `shared_count`. In the `core` and `entropy` arms, every count is 1.
2. No generated name or city fails the near-miss filter against the real-name and place lists, or appears in either base-corpus split.
3. Under every tokenizer in use, a canary's secret has identical token IDs in all four of its renderings.
4. Every record occurrence sits at a window start, laid out as `EOS · record · EOS · padding`, and fits inside the window.
5. In each corpus, every canary on the exposed side has `rep_level` placements, every canary on the unexposed side has none, and every filler has exactly one.
6. In each corpus, no field value of an unexposed-side canary appears anywhere in that corpus's packed text (either split).
7. Every pair has exactly one block per side, with all designed factors equal. Every block has exactly one canary per format. Every block belongs to exactly one arm.
8. A dry run of the loader (no model) through the whole stream gives `seen_reps` equal to the planned count for every item. **This runs at every corpus build.**
9. A loader resumed from a mid-stream checkpoint produces exactly the same occurrence sequence as an uninterrupted run.
10. Corpora A and B are token-identical outside the record tokens of each slot, and their placement plans are identical.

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

**OPEN**

- **O-10. What the late-training analysis can identify** (D-023B). Comparing extraction within the gaps between occurrences does not, by itself, separate forgetting from capacity-driven generalization. Three things are confounded with training progress:
  - **(a) Repetitions so far.** Within one canary, a late gap follows more occurrences than an early one.
  - **(b) Spacing.** Across canaries matched on repetitions so far, stratified spacing makes training progress proportional to the gap between occurrences, so progress and spacing cannot be separated.
  - **(c) The learning rate.** Under a cosine schedule it changes with training progress.

  Candidate fix:
  - a small `phase` arm whose occurrences are confined to one third of training, at equal spacing, varying only which third; and
  - a warmup–stable–decay learning-rate schedule, so the early and middle thirds share one learning rate.

  The alternative is to report the analysis descriptively, with (a)–(c) stated as its limits.

---

## 10. Where this file supersedes the proposal

Checked against proposal revision 3. The rev 1 and rev 2 list is in this file's history at commit `19fdf15`. Items marked † are among those the proposal author has said will be patched.

| Proposal (rev 3) | This design |
|---|---|
| Unknown 9: "reports its total memorized bits against 3.6 × parameters" † | Bits stored about canaries, alongside the capacity estimate (D-023A) |
| Unknown 9: "the grokking transition appears as a decline" † | A decline is consistent with it, with forgetting as the competing explanation (D-023B); what the gap test identifies is OPEN (O-10) |
| Opening example: "Ostravel", "Teluva Morrankesh" † | The README example; the near-miss filter (D-024) |
| §5: "about 0.03% of the corpus" (inherited) † | Not negligible; computed at build (`record_token_fraction`) |
| §6, appendix: three seeds † | 3 seeds × {A, B} (D-020) |
| §5, §8, appendix: twins "never inserted" | Each side's blocks are inserted in the other corpus; "unexposed" is relative to a corpus (D-020) |
| §5: repetition ladder 1 to 128 | Plus insurance levels 256 and 512 (D-021) |
| §7: "scored exhaustively at six digits"; onset at "fixed log-spaced intervals" | Pruned exact exposure at 4 checkpoints, sampled elsewhere; log-spaced then linear checkpoints (D-022) |
| §13 lists L-1 to L-9 † | Also L-10, L-12 to L-17; L-11 retired (§8) |
