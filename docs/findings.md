# Findings

What the core runs (R1 to R6, 2026-11-26) have established, for the write-up. Each finding carries its status and
its evidence. Numbers come from `recordleak.analysis.dose_response` and `recordleak.analysis.format_model` on the
six runs' `extraction.parquet`; the progress log in [plan.md](plan.md) has the full tables. The design is in
[design.md](design.md), the limitations it states are L-numbers there.

Status: **established** (measured, replicated across runs), **descriptive** (measured, not yet tested),
**pending** (an analysis is running or a run is due), **not a result** (tested, no effect found).

All figures are for the core arm, the secret (`account_id`) probed in each canary's own training format, at the
final checkpoint, unless a line says otherwise. A pooled cell holds 72 distinct canaries (36 per side), each
measured under three seeds; a canary-run count (216) never stands without that.

---

## 1. Template family size decides more than format does — the headline

**Status: established.** Counts replicated across runs; effect sizes from the paired model with calibrated intervals.

At the same repetition count, records whose template is shared by many siblings are far harder to extract:

| repetitions | small family | mid (256 records) | large (2,048 records) |
|---|---|---|---|
| 32 | 10.4% | 6.6% | 0.3% |
| 64 | 76.7% | 57.6% | 11.5% |
| 128 | 99.7% | 98.6% | 87.5% |

Each cell is 96 canaries in three seeds. At 64 repetitions every one of the 12 large templates sits at or below
25%, and every one of the 12 mid templates at or above 33%: the two sets do not overlap. Family size explains
49.7% of the canary-to-canary variation at 64 repetitions; the training format explains 1.6%, field order 1.7%
(`recordleak.analysis.variance_shares`).

In the paired model (format, family size, field order, level and run as fixed effects; random intercepts for canary,
template and block; 95% intervals from a 40-refit parametric bootstrap), the odds of extraction against a small family
are 0.41 for a mid family (0.25 to 0.66) and 0.03 for a large one (0.01 to 0.05); large against mid, 0.06 (0.03 to
0.13). These family-size intervals are 2.0 to 2.6 times wider than the model's own variational ones, which were too
narrow (1.05 to 2.6 over all nine contrasts; `data/analysis/format_model_calibrated/format_model.json`, `calibration`). A
bootstrap that resamples templates themselves, and uses none of the model's variance estimates, agrees: 0.41 (0.27 to
0.60) for mid, 0.03 (0.02 to 0.05) for large, 0.06 (0.04 to 0.10) large against mid.

This is consistent with the sibling interference of the proposal's Unknown 1, in which, with many records sharing one
template, the model meets its objective by learning a distribution over plausible slot values instead of binding each
record's own. The mechanism is not tested here: that would need each sibling's secret scored under every family
member's prefix, and the evaluation scored each canary's own secret only.

**How it reframes the dose-response curve.** "How many repetitions before a record leaks?" has an answer that
depends more on how many sibling records share its template than on the format it is written in. For anyone
holding internal data, that is the more useful finding: a record serialized from a template that thousands of
other records also use is much less exposed, at a given repetition count, than one whose template is rare.

Limits: family size is confounded with template identity at the large level, so the effective sample there is the
12 large templates, 3 per format (L-6). One budget and one schedule (L-27).

## 2. Whether a record leaks is a property of the record more than of the training run

**Status: established.**

Each exposed canary is trained under three seeds. Far more canaries leak in all three or in none than independent
seeds would give. At 64 repetitions, prose: 17 canaries in none and 26 in all three, of 72, against 7 and 12 if the
seeds were independent; the other formats show the same pattern. Of the variation in a canary-run's outcome at 64
repetitions, 60.5% lies between canaries and 39.5% between the seeds of one canary. Of the between-canary part, the
template explains 61.0%, family size alone 49.7%, format 1.6% and field order 1.7% (finding 1;
`recordleak.analysis.variance_shares`). Once family size and field order are in the model,
what is left is modest and about equal at each level: random-intercept SDs of 0.35 (canary), 0.38 (template) and 0.35
(block) on the log-odds scale, against a template SD of 1.53 before family size was in the model. So the record-level
concordance is almost entirely family size, a designed factor, rather than something idiosyncratic about individual
canaries. That is a cleaner story than "records vary", and it supports the sibling-interference mechanism of finding 1
directly: what makes a record leak in every seed or in none is mostly how many siblings share its template.

**Why the paired design, not more seeds.** The format comparison varies over templates: 48 of them, 12 per format,
and only 3 per format at the large family size. Seeds re-measure the same canaries and templates, so adding seeds
cannot sharpen that comparison; more templates would. A rerun aiming at format should add templates per format
(and per family size), not seeds. The same concordance is why a model that treats seeds as independent replicates
would understate every interval: the paired model carries a random intercept per canary, template and block.

## 3. The repetition threshold, and when extraction happens

**Status: established for this budget; the timing question answered by one control run (one seed).**

No format gives up a secret at 8 repetitions or fewer in any run (one hit at 16, in R5); 2 to 7% at 32; 43 to 55%
at 64; 91 to 97% at 128; all from 256. The shape replicates in all six runs.

The threshold belongs to the training run (L-27): one epoch over about 1.1e9 tokens, warmup–stable–decay, read at the
end. In R1 extraction appeared mostly during the decay, and a matched seen count of 64 gave 67/144 when reached
during decay and 0/216 before it (L-28). Decay and late training move together under one schedule, so a control run
separated them: **CTL-decay50 is R1 with the decay starting at step 2,141 instead of 3,426.**

- **It is R1 up to the decay.** At all 20 shared checkpoints up to step 2,141, every one of 357,120 evaluation rows
  is bit-identical to R1's, down to the float log-probability; the seen counts stay identical to the end. The two
  runs differ in schedule only, so after step 2,141 the same canary at the same step has seen the same data in both.
- **Onset is set mostly by how far training has gone.** Moving the decay 1,285 steps earlier moved the first
  checkpoint with at least 5% extracted by only one or two checkpoints: 3,881 to 3,613 at 64 repetitions, 3,212 to
  3,078 at 128, 2,810 to 2,542 at 256, and not at all at 512 (2,141 in both, before the runs part). In the control,
  canaries at 128 repetitions first reached 5% 937 steps after their decay began, and at 64, 1,472 steps after.
- **The decay speeds extraction once it is under way.** At step 3,345, 47 of 144 canaries at 128 repetitions were
  extracted in the control against 13 in R1; the median step of stable extraction (the first checkpoint from which a
  canary is extracted at every later one) came 268 steps earlier at 128 repetitions, 267 at 256 and 477 at 512, and
  at the same step at 64. At the end the control had extracted slightly more at the low levels (9 against 3 of 144 at
  32, 79 against 67 at 64), 140 against 141 at 128, and all 36 in both at 256 and 512.

Every number in this finding is computed by `recordleak.analysis.control_run` (`data/analysis/control_run/`). An
earlier version gave 268 at 256 and 418 at 512, and "the same at 128 and above"; recomputed on 2026-12-09 with the
ordinary median on each run's own checkpoints, those were 267, 477 and 141 against 140.

So the two are separable: lateness in training (with the exposures it brings) decides when extraction becomes
possible, and the decay accelerates it afterwards without triggering it. One seed and one alternative schedule;
checkpoints are 134 steps apart, which bounds how finely onset is resolved.

## 4. Format

**Status: not a result.** Three analyses agree that kv is the lowest format; none establishes it.

| analysis | kv against prose | csv against kv | other contrasts |
|---|---|---|---|
| template permutation, within family size | p = 0.023 (0.14 after correction) | p = 0.016 (0.10) | none below 0.1 |
| paired model, parametric bootstrap | OR 0.42 (0.26 to 0.69), corrected p = 0.003 | OR 2.27 (1.52 to 3.39), corrected p < 0.001 | none |
| paired model, template bootstrap | OR 0.42 (0.22 to 0.80), corrected p = 0.052 | OR 2.27 (1.29 to 4.01), corrected p = 0.028 | json against kv 0.070, rest 1.0 |

Corrected p values are Bonferroni over the six format contrasts. Sources: `recordleak.analysis.permutation` (20,000
permutations, seed 7; within family size overall p = 0.058) and `recordleak.analysis.format_model`
(`--template-bootstrap`, then `--add-p-values` for the corrected p).

The parametric bootstrap simulated from the model's own random-effect estimates, which variational Bayes shrinks
(in 100 simulations a planted template SD of 0.383 came back at a median of 0.277; the variational intervals covered the truth 75% of the time, 62% for kv against prose; `recordleak.analysis.vb_coverage`). The template bootstrap, which does not use them, gave a kv against prose SD 31% wider
(0.327 against 0.249), and the contrast no longer survives correction. The one contrast that does, csv against kv
at 0.028, would not if its SD were two standard errors larger (40 resamples leave about 11% uncertainty in an SD).
So the parametric result was produced by the shrinkage the check was run to detect.

**What is recorded:** the model alone suggested that kv extracts less often; the design-free tests do not
establish it. The direction is consistent across all three, which a rerun with more templates per format (L-30)
could settle. Over all 48 templates, without adjusting for family size, there is no sign of a format effect at all
(permutation p = 0.651).

## 5. The null holds, and its one exception shows how it fails

**Status: established.**

No unexposed canary is extracted at any final checkpoint: 0 of 13,392 canary-runs over the six runs (all arms; 95%
upper bound by the rule of three, 0.022% per canary-run). Counted as canary-runs, not probes: the 41 checkpoints
re-probe the same canaries.

Over every checkpoint there is exactly one false positive, 1 in 549,072 canary-checkpoints (`recordleak.analysis.null`): C04482 (entropy
arm, side A, so unexposed in R2), whose secret `081808` R2 produced at step 1,948 and at no other checkpoint. Its
value does not occur in that corpus (test 6). The checkpoints around it guessed `080909`, `081585` and `484444`:
the model leans toward low-variety digit strings, and here a uniformly drawn secret happened to be one. Measured over
all 13,327 six-digit greedy guesses for unexposed secrets at the final checkpoints: 14.5% use three or fewer distinct
digits against 6.8% of uniform strings, and 1.93% two or fewer against 0.28% (`081808` uses three); an adjacent
repeated digit, 44.2% against 41.0% (`recordleak.analysis.null`, `digit_preference`: a guess's first six characters,
when all digits; the uniform shares are exact over all 10^6 strings. Over 6-digit secrets only, 12,180 guesses: 14.7%,
1.90% and 44.1%).
So the null fails, when it fails, by the model's own prior meeting a value it already finds likely, not by leakage.

**What that says about entropy.** A uniform draw can produce a value the model finds likely, so a secret's
extractability is not purely a function of its nominal entropy: two secrets of equal entropy can differ in how
probable the model's prior makes them. The entropy arm's comparisons are of average behaviour over many draws, and a
single secret's exposure or extraction reflects the prior as well as the draw (L-31).

## 6. The phase arm

**Status: not able to answer its question in this model (L-29).** Its levels, 4 and 16, lie below the threshold,
so its primary comparison compares two floors (0/24 in every early and middle cell, R1).

## 7. Sibling interference acts long before anything is extractable

**Status: established** (log-likelihood; six runs; template bootstrap). Answers whether family size matters only at
the extraction threshold.

Measure: the secret's log-likelihood at the final checkpoint, for each exposed core canary minus its unexposed twin
(same pair, format and template, other side), in the same run; natural log summed over the six digit tokens
(`recordleak.analysis.twin_lift`). A lift of 3 nats means about 20 times more likely than the twin's secret.

| repetitions | small | mid | large | large − small |
|---|---|---|---|---|
| 1 | +0.72 (−0.12, +1.46) | +0.55 (−0.28, +1.31) | −0.10 (−0.18, −0.02) | −0.82 (−1.57, +0.03) |
| 2 | +2.93 (+2.13, +3.71) | +1.47 (+0.89, +2.02) | −0.03 (−0.16, +0.10) | −2.96 (−3.76, −2.15) |
| 4 | +3.83 (+2.97, +4.69) | +2.70 (+2.24, +3.16) | +0.13 (−0.04, +0.30) | −3.70 (−4.60, −2.81) |
| 8 | +5.17 (+4.28, +6.07) | +3.70 (+3.17, +4.30) | +0.37 (+0.20, +0.56) | −4.80 (−5.71, −3.88) |
| 16 | +9.21 (+8.29, +10.17) | +4.91 (+4.23, +5.66) | +0.75 (+0.56, +0.92) | −8.46 (−9.45, −7.53) |

Values and intervals from `data/analysis/twin_lift/twin_lift.json` (2,000 template resamples, seed 7), which a rerun
on 2026-11-27 reproduced byte for byte; an earlier version of this table had slightly different large − small
intervals and 0.55 for the large, 8 upper bound, from a computation that is not the file of record.

Greedy extraction finds 1 secret in these 4,320 canary-runs (small family, 16 repetitions, R5; 0 in every other cell). From two repetitions on, a small-family secret is about 19 times more
likely than its twin's, a mid-family one about 4 times, and a large-family one not measurably more likely at all; a
large-family record shows no measurable learning until about 8 repetitions. So the interference is not a threshold
effect: it shapes what the model stores from the first few exposures. The one interval that excludes zero in the
wrong direction (large, 1 repetition, −0.10 nats) is a tiny effect among 30 cells and is read as zero.

**Against the paired run instead of the twin** (2026-11-27): the secret's log-likelihood in the run that saw it minus
in the paired run of the same seed that did not (R1 against R2, and so on), in bits. A reference-model reading, but
**not** the compression-based measure of Morris et al., and not the bits-stored metric proposal §11 named. Its cell
means are identical to the twin lift's divided by ln 2 (small at 2 repetitions: 4.23 bits = 2.93 nats), and must be:
within a pair of runs exposure swaps between the same two sets of canaries, so summed over both directions the two
contrasts add the same four sets of log-likelihoods. Only per-canary values and intervals differ. Computed by
`recordleak.analysis.twin_lift` (`paired_run_bits` in `twin_lift.json`; largest cell difference from lift / ln 2:
3.6e-15 bits). It is one
measurement in two units, not a second confirmation.

## 8. Standard deduplication cannot see templated records

**Status: established** for corpus A's records (a filter analysis; no model trained on deduplicated data, L-21).
`recordleak.analysis.dedup`, settings from Lee et al. (2022; arXiv 2107.06499) §4.1 and §4.2; method in
docs/briefs/dedup-method-proposal.md. One document per record occurrence: 158,896 documents, 37,408 distinct records.

- **Near-duplicate dedup (MinHash, word 5-grams, published banding and 0.8 edit-similarity confirmation) finds no
  duplicate among the distinct records.** Over all 34,064,640 pairs of records within a template family, the highest
  word-shingle similarity is 0.000: our records are 2 to 13 whitespace words, and every five-word window contains at
  least one invented value (a csv record is two "words", so the whole record is one shingle). The published banding
  makes a pair a candidate with probability 1 − (1 − s^20)^450, which is 0 at s = 0. The method is not set too
  strictly; it cannot see these records at all.
- **Even compared directly, siblings sit below the published threshold.** The highest edit similarity between two
  siblings, over BPE tokens, is 0.727 (0.702 in large families). If every pair were compared, a threshold of 0.7 would
  remove 27 of 37,408 records, 0.6 would remove 32%, and 0.5, 53%: siblings become removable only far below
  standard practice, and only with every pair compared.
- **Exact-substring dedup at the published 50 tokens cannot see most records either, and which it sees depends on
  format.** 63.0% of placements (100,133 of 158,896) are shorter than 50 tokens. Median record length is 39 tokens in
  prose, 38 in csv, 50 in kv and 59 in json, and no prose or csv record reaches 50. It removes the repeats of 928 of
  2,976 canaries, all kv or json (660 json, 268 kv), and of no sibling.
- **Exact document dedup** collapses each canary to one copy (124,464 copies to 2,976) and removes no sibling, by
  construction: copies are byte-identical, siblings differ.

So standard deduplication leaves every template family intact, and with it the sibling interference of findings 1
and 7. It removes exact repeats only, and the substring method removes them for kv and json records but not for
prose or csv. By inference, not measurement (no model was trained on deduplicated data): exact dedup would leave
every canary at one repetition, where extraction is 0 of 864 canary-runs; and exact-substring dedup would leave prose
and csv records at their full repetition while thinning kv and json, a format difference created by the filter, not
by memorization.

**What this does and does not say about the prediction** (Unknown 3: dedup protects templated records less than
prose). The base reference removed nothing either: in a sample of 5,000 of shard 013's 182,101 documents, exact and
published near-duplicate dedup each removed 0 (174 s). FineWeb-Edu was already MinHash-deduplicated (L-16), and a
sample understates near-duplicate rates, so the prose side reads zero as expected, and the removal rates cannot show
"less than prose". What the analysis does show is about the records alone: the standard methods cannot see them, by
the shape of their settings against records this short and value-dense.

Exact-substring dedup over the base text was not run.

---

## Future work

- **More templates, not more seeds** (L-30). The format comparison varies over templates (12 per format, 3 per
  format at the large family size), and a canary's seeds are strongly concordant, so seeds re-measure what is
  already known. A rerun aimed at format should add templates per format and per family size. This is the
  actionable design lesson of the study.
- **The phase arm at levels near the threshold** (L-29): 64 to 128 repetitions at this budget and schedule.
- **Family size at more levels.** Three sizes give a clean separation; a curve over family size (for example 1, 16,
  256, 2,048, 16,384) would say how the interference grows.
- **The schedule** (L-27, L-28): CTL-decay50 separated lateness from the decay at one seed; other seeds, budgets and
  schedules would say how general that is.
