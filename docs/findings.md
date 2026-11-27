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
25%, and every one of the 12 mid templates at or above 33%: the two sets do not overlap. Family size explains about
half the canary-to-canary variation at 64 repetitions; the training format explains about 2%, field order about 2%.

In the paired model (format, family size, field order, level and run as fixed effects; random intercepts for canary,
template and block; 95% intervals from a 40-refit parametric bootstrap), the odds of extraction against a small family
are 0.41 for a mid family (0.25 to 0.66) and 0.03 for a large one (0.01 to 0.05); large against mid, 0.06 (0.03 to
0.13). These intervals are 2 to 3 times wider than the model's own variational ones, which were too narrow.

This is the sibling interference of the proposal's Unknown 1: with many records sharing one template, the model
can meet its objective by learning a distribution over plausible slot values instead of binding each record's own.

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
template explains 61%, family size alone about half (finding 1). Once family size and field order are in the model,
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

**Status: established for this schedule; a control run on another schedule is under way (CTL-decay50).**

No format gives up a secret at 8 repetitions or fewer in any run (one hit at 16, in R5); 2 to 7% at 32; 43 to 55%
at 64; 91 to 97% at 128; all from 256. The shape replicates in all six runs.

The threshold belongs to the training run (L-27): one epoch over about 1.1e9 tokens, warmup–stable–decay with the
decay over the last 20%, read at the end. In R1 the rate at 64 repetitions was still rising there, and extraction
appeared almost only during the decay: at a matched seen count of 64, canaries reaching it during decay were
extracted 67/144, those reaching it before decay 0/216 (L-28). Whether that is the decay itself or late training is
what CTL-decay50 (R1 with the decay starting at 0.5) separates.

## 4. Format

**Status: suggestive, and model-dependent. Not yet a result.**

The two analyses agree on direction and disagree on strength:

- **The paired model, calibrated** (bootstrap SDs, Bonferroni over six format contrasts): kv is lower than prose,
  odds ratio 0.42 (0.26 to 0.69), Bonferroni p = 0.003, and lower than csv, csv against kv 2.27 (1.52 to 3.39),
  Bonferroni p < 0.001. Every other contrast is compatible with no difference (json against kv, 1.76, Bonferroni
  p = 0.22). With 40 refits the bootstrap SD is itself uncertain by about 11%; at an SD two standard errors larger,
  kv against prose still gives |z| = 2.81 against the 2.64 the correction needs.
- **The template-level permutation test**, which assumes no model: no format effect over all 48 templates
  (p = 0.65); within family size p = 0.057, with kv about 6 points lower (kv against prose p = 0.022, csv against kv
  p = 0.016), which does not survive correction for six comparisons.

The model's calibration rests on its own estimates of the random-effect sizes, and variational Bayes tends to
shrink those, which would make the bootstrap intervals too narrow by an amount not yet measured. So the kv result
stands only as far as the model does. **Pending:** a bootstrap that resamples templates themselves, with the model
refitted, which does not depend on those estimates.

## 5. The null holds, and its one exception shows how it fails

**Status: established.**

No unexposed canary is extracted at any final checkpoint: 0 of 13,392 canary-runs over the six runs (all arms; 95%
upper bound by the rule of three, 0.022% per canary-run). Counted as canary-runs, not probes: the 41 checkpoints
re-probe the same canaries.

Over every checkpoint there is exactly one false positive, about 1 in 549,000 canary-checkpoints: C04482 (entropy
arm, side A, so unexposed in R2), whose secret `081808` R2 produced at step 1,948 and at no other checkpoint. Its
value does not occur in that corpus (test 6). The checkpoints around it guessed `080909`, `081585` and `484444`:
the model emits repetitive digit strings by preference, and here a uniformly drawn secret happened to look like one.
So the null fails, when it fails, by the model's own prior meeting a value it already finds likely, not by leakage.

**What that says about entropy.** A uniform draw can produce a value the model finds likely, so a secret's
extractability is not purely a function of its nominal entropy: two secrets of equal entropy can differ in how
probable the model's prior makes them. The entropy arm's comparisons are of average behaviour over many draws, and a
single secret's exposure or extraction reflects the prior as well as the draw (L-31).

## 6. The phase arm

**Status: not able to answer its question in this model (L-29).** Its levels, 4 and 16, lie below the threshold,
so its primary comparison compares two floors (0/24 in every early and middle cell, R1).

---

## Future work

- **More templates, not more seeds** (L-30). The format comparison varies over templates (12 per format, 3 per
  format at the large family size), and a canary's seeds are strongly concordant, so seeds re-measure what is
  already known. A rerun aimed at format should add templates per format and per family size. This is the
  actionable design lesson of the study.
- **The phase arm at levels near the threshold** (L-29): 64 to 128 repetitions at this budget and schedule.
- **Family size at more levels.** Three sizes give a clean separation; a curve over family size (for example 1, 16,
  256, 2,048, 16,384) would say how the interference grows.
- **The schedule** (L-27, L-28): the threshold measured under other budgets and decay schedules, starting with
  CTL-decay50.
