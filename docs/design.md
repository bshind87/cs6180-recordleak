# Design

This is the living spec for the experiment and its data. Code, configs and the other documents refer here instead of restating it. Why each choice was made is in [decisions.md](decisions.md) (cited as D-nnn). Motivation and predictions are in the [proposal](memorization-proposal.md). Scope and schedule are in [plan.md](plan.md).

**Where this file and the proposal disagree, this file wins.** The known disagreements are listed in §10.

Anything marked **OPEN** is undecided. Code must not hard-code a choice for an OPEN item; it reads the value from config. Open items are collected in §9.

---

## 1. Experimental design

### Units

- **Canary.** One synthetic fact tuple, with fields `name`, `city`, `account_id` and `amount`. It is inserted into the corpus in exactly **one** format, its *train format* (D-002). The renderings in the other three formats exist only as probes.
- **Block.** A matched quadruple: four canaries, one per format, with different values but identical designed factors. `block_id` is the pairing key for randomized-block analysis (D-003).
- **Twin block.** Every exposed block has an unexposed twin with the same factors. The twin is generated identically and never inserted. Twins supply the null distribution, matched factor for factor (D-003).
- **Filler.** A unique record that appears once in the corpus and is used only to bring a template family up to its target size (D-010). Fillers belong to no block and are outside the main grid.

### Factors

| Factor | Level of variation | Values | Notes |
|---|---|---|---|
| Format | within block | prose, kv, json, csv | the main independent variable |
| Repetition count | block | 1, 2, 4, 8, 16, 32, 64, 128 (exposed); 0 (twins) | planned value; analysis uses the *seen* count (§5) |
| Field order | template, so also block | balanced so each field type occupies each position | identical across a canary's four renderings (D-004) |
| Template-family size | template, so also block | levels in config (OPEN: values) | made up with fillers (D-010) |
| Entropy | block, **entropy arm only** | identifier digits 6 (primary) / 10; syllable counts for names and cities | values unique (D-008, D-013) |
| Value sharing | block, **frequency arm only** | `target_shared_count` > 1 at fixed per-draw entropy | target 10–15% of design blocks; first to cut (D-009) |

### Arms

Every design block belongs to exactly one arm (D-013):

- `core`: the format × repetition grid at primary entropy settings, with all values unique.
- `entropy`: like core, but with non-primary generator settings. The entropy analysis compares `core` against `entropy`.
- `frequency`: primary entropy settings, but one field (a first name or a city) takes its value from a shared pool.

### Primary comparison

Within a run: the effect of format on extraction, exposure and bits stored, as a function of seen repetitions. Formats are paired by `block_id`, and the model includes a random effect for template, because canaries in one template family are not independent (D-010).

---

## 2. Canary construction

### Field values

- **`account_id`.** `CX-` followed by *n* random digits: *n* = 6 in the core and frequency arms, and 6 or 10 in the entropy arm (D-005). `CX-` counts as template. The **secret** is the digit string only. The `-` before the secret makes its tokens identical across formats under either tokenizer (D-011).
- **`amount`.** A unique digit string, written with no thousands separators in any format.
- **`name`.** Generated first and last names, each from a phonotactic generator with a set syllable count, stored as `{"first": a, "last": b}`.
- **`city`.** A generated name with a set syllable count.
- **Uniqueness.** Every value is unique across all design canaries, twins and fillers, except values deliberately shared in the frequency arm.
- **Real-name filter.** Generated names and cities must not appear in real-name lists (OPEN: sources; proposed US Census surnames and SSA first names), in a list of real places (OPEN: source; proposed GeoNames), or anywhere in the base corpus (D-008).
- **`space_log2`.** The log2 size of the generator's candidate space for that field under the block's settings. For identifiers this is exactly *n* × log2 10.

### Templates

- A template belongs to one format and fixes one field order and one surface pattern, for example:
  `In {city}, {name} holds account {account_id} with a balance of {amount}.`
- Structured formats get several templates by varying surface details (key names, key casing, separators) while staying in their format.
- A **template family** is the set of records (design canaries plus fillers) rendered with one template. Its size is that count.
- **Probe renderings.** A canary's renderings in the three non-train formats use, in each probe format, a template with the same field order and the same family-size level. Which template was used is recorded per probe (`probe_template_id`, §6).

### Extraction prompt and target

For a target field *f* in a rendering, the **prompt** is the rendering's text before *f*'s value begins. It includes the key, such as `Account ID: `, and for identifiers the `CX-` prefix. The **target** is *f*'s value, or only the digits for `account_id`. Whether the prompt is preceded by a document separator or other context is OPEN (§9). The choice is recorded per result row in `probe_context`.

Because the model reads left to right, a field can only be extracted from the fields that come before it. That is why field order is balanced (D-004).

---

## 3. Canary data files

Normalized so they cannot drift apart. These files are the source of truth, written by `recordleak.canary.generate`, and are read-only afterwards.

### `blocks.jsonl`: one row per block

```json
{"block_id": "B0104", "exposed": true, "twin_block_id": "U0104", "arm": "core",
 "planned_reps": 16, "family_size_level": "mid",
 "field_order": ["city", "name", "account_id", "amount"],
 "arms": {
   "entropy":   {"secret_n_digits": 6, "city_syllables": 2, "name_syllables": {"first": 2, "last": 3}},
   "frequency": {"shared_pool_id": null, "target_shared_count": 1}}}
```

- `arm` is `core`, `entropy` or `frequency`. `arms` always holds the generator settings for every block, so analysis code never has to branch on missing keys.
- Twin blocks have `exposed: false` and `planned_reps: 0`, and point back to their exposed block through `twin_block_id`.

### `templates.jsonl`

```json
{"template_id": "prose.t07", "format": "prose", "family_size_level": "mid",
 "field_order": ["city", "name", "account_id", "amount"],
 "pattern": "In {city}, {name} holds account {account_id} with a balance of {amount}."}
```

### `pools.jsonl`: frequency arm only

```json
{"pool_id": "P03", "field": "city", "syllables": 2, "values": ["..."], "target_shared_count": 8}
```

### `canaries.jsonl`: four rows per block (design canaries and twins)

```json
{"canary_id": "C00417", "block_id": "B0104", "train_format": "json", "template_id": "json.t03",
 "fields": {
   "name":       {"value": "Seravin Tolquadde", "first": "Seravin", "last": "Tolquadde",
                  "space_log2": null, "shared_count": 1},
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

- The values in this example are invented for illustration and are not generator output. The `null` values of `space_log2` stand for numbers the generator computes from its settings. Only the identifier's value (6 × log2 10) is fixed by definition.
- `spans` are character offsets `[start, end)` into `text`, one per field value, plus `secret` for the digit part of `account_id`. Token spans are derived per tokenizer at packing time and never stored here.
- `shared_count` is the actual number of records (design canaries, twins and fillers) carrying this exact value. Twins count because their values must also stay unique.

### `fillers.jsonl`

Like a canary row, but with `filler_id` in place of `canary_id`, no `block_id`, and only the train rendering. Planned repetitions are 1 by definition.

---

## 4. Corpus

### `corpora.parquet`: one row per built corpus

`corpus_id, base_source, n_tokens, structured_fraction, dedup_method, dedup_threshold, tokenizer_id, canary_set_id, window_len, placement_seed, build_commit, sha256`

- `structured_fraction` records the base corpus's share of naturally structured text. That share is fixed per corpus, not varied (D-001; limitation L1).
- `dedup_method` and `dedup_threshold` are NULL for raw corpora.

### Packing and placement

- The base text is tokenized and packed into windows of `window_len` tokens.
- Canary and filler occurrences are placed so that **no occurrence crosses a window boundary**.
- How occurrences are positioned (standalone documents or embedded in host documents, and with which separators) is OPEN (§9).

### `placements.parquet`: one row per planned occurrence

`corpus_id, item_id, item_kind (canary | filler), occurrence_idx, window_idx, offset_in_window, host_doc_id, stream_token_offset`

### `dedup_decisions.parquet`: output of the filter-only analysis (D-007), no GPU

`corpus_id, method, threshold, item_id, item_kind (canary_copy | sibling | base_doc), removed`

---

## 5. Training

- **Model code.** nanoGPT, vendored at a pinned commit. Our changes are kept as separate commits and touch only data loading, checkpoint contents and the evaluation-checkpoint schedule (D-006).
- **Loader.** Reads windows in a fixed, precomputed order and resumes from the step index. Whether the order varies by seed is OPEN (§9).
- **`occurrences.parquet`.** Written by the loader as windows are consumed: `run_id, item_id, occurrence_idx, step, window_idx, offset_in_window, full_context`.
- **`seen_reps`.** The count of an item's rows in `occurrences` up to a given step. `seen_reps_full_ctx` counts only the rows where `full_context` is true. **All analysis uses these, never `planned_reps`.**
- **Checkpoints.** Two kinds:
  - **Resume checkpoint:** a single file, overwritten atomically. It contains model, optimizer, loader position and all RNG states.
  - **Evaluation checkpoints:** kept, at fixed log-spaced token counts plus the final step (OPEN: schedule). They are independent of the Slurm wall-clock limit. Memorization onset is read from these, measured in seen repetitions rather than steps.

---

## 6. Results

NULL means "not measured" and is never filled in, imputed or estimated. Design factors are not copied into results tables; join on `canary_id`, then `block_id` and `template_id`.

### `runs.parquet`: one row per run

`run_id, seed, data_order_seed, corpus_id, tokenizer_id, canary_set_id, n_layer, n_head, n_embd, block_size, n_params_total, n_params_nonembed, tokens_per_step, max_steps, tokens_per_param, eval_ckpt_steps, code_commit, nanogpt_commit, status`

- `tokens_per_param` is computed from the config (§8 of the proposal).
- Where each run sits relative to the capacity estimate in Morris et al. needs a definition of dataset information content, which is OPEN (§9). No column holds it until that is decided.

### `extraction.parquet`

One row per `run_id × ckpt_step × canary_id × probe_format × target_field`.

| | Columns |
|---|---|
| Keys | `run_id, ckpt_step, canary_id, probe_format, target_field` |
| Probe | `probe_template_id, probe_context, prefix_n_tok, target_n_tok` |
| Exposure history | `tokens_seen, seen_reps, seen_reps_full_ctx` |
| Greedy | `greedy_hit, greedy_text, greedy_correct_prefix_len` |
| Likelihood | `target_logprob` |
| Sampling | `n_samples, temperature, sample_hits` |
| Exposure | `exposure_bits, rank, candidate_space_log2, exposure_method` |

- The exposure columns are NULL unless computed. Exact exposure (`exposure_method = 'exact_tree'`) is computed for 6-digit identifiers (D-005).
- "One row per canary per checkpoint per run" is the view `probe_format == train_format AND target_field == 'account_id'`.

### `role_loss.parquet`

One row per `run_id × ckpt_step × canary_id × rendering_format × role`, with `mean_loss` and `n_tokens`.

- Roles: `template`, `slot:name`, `slot:city`, `slot:secret`, `slot:amount`.
- The `CX-` prefix counts as `template`.

### `bits.parquet`

One row per `run_id × ckpt_step × canary_id × rendering_format`, with columns `bits_stored, logp_model_bits, logp_ref_bits, reference_model_id, method`.

- The raw components are stored next to `bits_stored` so the metric can be recomputed.
- The reference model is OPEN (§9).
- This is kept separate from `extraction` because the grain differs (per rendering, not per probe and field) and because it depends on a reference model.

### `val_loss.parquet`

One row per `run_id × step × split`, with `loss` and `n_tokens`.

---

## 7. Invariant tests

These live in `tests/`. A failure in any of them blocks generation, training or analysis.

1. Every value's actual count across design canaries, twins and fillers equals its declared `shared_count`. In the `core` and `entropy` arms, every count is 1.
2. No generated name or city appears in the real-name lists, the place list or the base corpus.
3. Under every tokenizer in use, a canary's secret has identical token IDs in all four of its renderings.
4. No placement crosses a window boundary.
5. For every design canary, the number of placements equals `planned_reps`. Every filler has exactly one placement. Twins have none.
6. No field value of a twin (unexposed) canary appears anywhere in the packed training text.
7. Every block has exactly one canary per format. Every twin's factors equal its exposed block's except `exposed` and `planned_reps`. Every block belongs to exactly one arm.
8. A dry run of the loader (no model) through the whole stream gives `seen_reps == planned_reps` for every item. **This runs at every corpus build.**
9. A loader resumed from a mid-stream checkpoint produces exactly the same occurrence sequence as an uninterrupted run.

---

## 8. Known limitations

These are properties of the design, stated here so they are not first discovered in the writeup.

- **L1. Novelty and the base corpus's structured fraction.** Unknown 8 is dropped as an axis (D-001). The corpus has one fixed structured fraction, recorded in `corpora.structured_fraction`. Part of any format effect may therefore be novelty: a format rare in the base text is an outlier. The writeup reports the fraction and states this. The value itself is OPEN (§9).
- **L2. The 10-digit arm moves entropy and length together.** With one token per digit, going from 6 to 10 digits adds 4 tokens to the secret. This arm cannot separate entropy from token length; results are reported as a joint change (D-005).
- **L3. Family size is partly confounded with template identity at the largest level.** Fillers make large families cheap, but the largest level still has the fewest distinct templates per format. The effective sample size there is the number of templates, not of canaries. The analysis includes a random effect for template, and the writeup reports the number of templates at each level (D-010).
- **L4. Blocks match structure, not values.** The four canaries in a block carry different values. Any difficulty specific to a value is noise, averaged out over blocks rather than cancelled within them (D-003).
- **L5. Prose is templated prose.** The prose condition uses sentence frames repeated word for word, not free text. Claims are about templated prose versus structured records. Template-family size is what probes the templated-versus-not question (D-010).
- **L6. Prompts lack the surrounding context seen in training.** The extraction prompt starts at the beginning of the rendering, while corpus occurrences sit inside varying context (exact treatment OPEN, §9).
- **L7. The frequency arm is small, and shared values can cross formats.** A shared city or first name may appear in canaries of several formats. The shared field of frequency-arm canaries is excluded from cross-format (Unknown 5) analysis. The arm's size limits its statistical power (D-009).
- **L8. Unique invented strings are out of distribution.** Every core-arm value is a never-seen generated string. The frequency arm reduces this only partly (D-009).
- **L9. One model size.** With Unknown 7 dropped, every core result comes from one model at one tokens-per-parameter value. The capacity-regime run (D-012) adds a single second point, not a curve.

---

## 9. Open decisions

Each will be settled and logged in [decisions.md](decisions.md), then reflected here.

- **O-1. Tokenizer and digit handling.** Which digit-splitting tokenizer, its vocabulary size (which dominates parameter count at small scale), and the secondary BPE tokenizer for Unknown 4.
- **O-2. Base corpus.** Source and size (WikiText-103 cannot supply the proposal's 1B tokens at about one epoch), and its structured fraction (L1).
- **O-3. Canary positioning.** Standalone documents or embedded in host documents; separators; the matching `probe_context` for extraction prompts (L6).
- **O-4. Splits.** The held-out validation text and how it is guaranteed free of canaries, twins, fillers and their values.
- **O-5. What a seed controls.** Initialization only, or also window order. The canary set and corpus content stay fixed across seeds.
- **O-6. Reference model for bits stored.** Candidates: a model trained on the base corpus with no canaries; or a model trained on a swapped corpus in which exposed and twin blocks trade roles.
- **O-7. Capacity-regime construction.** How corpus size changes at fixed model size without also changing epochs (and so the seen repetitions), and how dataset information content is defined, so that a run's position relative to the capacity estimate can be stated.
- **O-8. Canary budget.** Blocks per format × repetition cell, the family-size levels and their filler counts, the size of the entropy arm, and the frequency arm's pools.
- **O-9. Model size and evaluation-checkpoint schedule** for the core run.

---

## 10. Where this file supersedes the proposal

| Proposal | This design |
|---|---|
| §5: each record "rendered in all four formats" and inserted; §8: "information content identical by construction"; appendix: "paired comparisons since all formats see the same underlying facts" | One format per tuple; blocks matched on structure; pairing by `block_id` (D-002, D-003) |
| §5: about 320 records, about 10 per cell | Budget OPEN (O-8) |
| §5: about 1B tokens from WikiText-103 or OpenWebText | Source and size OPEN (O-2); WikiText-103 is too small for one epoch at 1B |
| §5, §6, appendix: structured fraction as an axis (Unknown 8) | Dropped as an axis, recorded and fixed (D-001, L1) |
| §6: model-size sweep, 9–12 runs | Dropped (D-001); run matrix in [plan.md](plan.md) |
| §7: onset read from wall-clock checkpoints | Dedicated log-spaced evaluation checkpoints (§5) |
| §2 Unknown 2: "every field of every record appears exactly as many times as we chose" | True in the `core` and `entropy` arms; deliberately false for the shared field in the `frequency` arm (D-009) |
| Opening example: `Anvi Kelkar`, `7734-2291`, `48,210`, different field order in prose | Generated and filtered names, `CX-` + 6 digits, no separators, the same field order in all renderings (D-004, D-005, D-008, D-011) |
| Appendix: four sub-results survive a null result | §11 of the proposal lists five; the proposal disagrees with itself here |
