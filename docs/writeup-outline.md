# Write-up outline

Structure B (decided 2026-11-27): the strongest result first, with the pre-specified question answered in full.
Every claim below names where its evidence is: a finding in [findings.md](findings.md) (F1 to F6), a limitation in
[design.md](design.md) §8 (L-n), or a decision in [decisions.md](decisions.md) (D-n). A sentence in the draft that
cannot be traced to one of these does not go in.

**Working title:** Records leak by family, not by format: sibling interference sets the repetition threshold

## Order of work: the paper first, the talk cut from it

**Recommended (2026-11-27), for decision:** write the paper first and derive the talk from it. The paper fixes every
number, interval and status; the talk then selects three claims and their figures, which is a day's work once the
paper's figures exist. The reverse risks the talk's simplifications ("kv leaks less") becoming the claims the paper
has to defend. Both are due by 12-16; arXiv is optional and comes after.

**Numbering in the paper draft** (`docs/writeup/recordleak-paper.docx`, by order of first mention): Fig. 1 family size
(extraction and twin lift), Fig. 2 seed concordance, Fig. 3 format, Fig. 4 the contrasts, Fig. 5 timing; Table 1 family
size, Table 2 twin lift, Table 3 contrasts. The table below keeps the planning labels.

**The figures** (four in the paper, three in the talk):

| figure | shows | paper | talk |
|---|---|---|---|
| Fig. 1 | Extraction against seen repetitions by **family size** (small, mid, large), all levels, six runs pooled, with the canary count per point | §3.2 | 1st: the headline |
| Fig. 2 | Extraction against seen repetitions by **format**, pooled line and six thin per-run lines | §3.1 and §3.3 | 2nd: the question as posed, and why the answer is "not detectably" (four curves that overlap) |
| Fig. 3 | **R1 against CTL-decay50**: extraction by step at 128 repetitions (and 64), both decay starts marked | §3.4 | 3rd: when, not how much |
| Table 1 | Seed concordance at 32, 64, 128 | §3.2, §4 | not shown; one sentence ("the same records leak in every seed or none") |
| Table 2 | The nine calibrated contrasts | §3.3 | not shown |

Why these three for the talk: they carry the three claims a listener should leave with, one each: leakage depends on
siblings (Fig. 1), not detectably on format (Fig. 2), and lateness sets onset while the decay speeds it (Fig. 3). The
concordance table supports the first claim and is the reason the statistics in §4 were needed, which is paper
material rather than talk material.

Fig. 1 needs family size at every level, not only 32 to 128 (a few minutes of analysis on the copied data).

**The talk cut** (about 12 minutes): the question (1 slide), the design in one picture (1), Fig. 1 with the predicted
mechanism and the unpredicted size (2), Fig. 2 with "pre-specified, not established" (1), Fig. 3 (1), what this means
for internal data and what a rerun should change (1).

## Rules for the draft

- **Numbers come from findings.md**, with the status it gives them. *Established* may be stated as a result;
  *suggestive* or *not a result* may not be stated as more.
- **Format is never stronger than "not established".** The kv direction may be described only as "consistent in
  direction across three analyses, not established by any test that does not depend on the model" (F4).
- **No pooled count without its effective sample.** "216" appears only as "216 canary-runs (72 distinct canaries,
  each under three seeds)".
- **Family size: a predicted effect with an unpredicted size, and an untested mechanism.** The factor and a proposed
  mechanism were in the design and the proposal before any data existed; the size was not predicted; the result is
  consistent with the mechanism, which was not tested (each sibling's secret scored under every family member's
  prefix would test it).
- **Every threshold carries its training run**: one epoch, about 1.1e9 tokens, warmup–stable–decay, read at the
  final checkpoint (L-27).
- **The evaluation is extraction-only, and the paper says so in §2 and in Limitations.** Greedy extraction and the
  target's log-likelihood, in each canary's training format. Exposure, bits stored and role loss were planned and not
  computed, and no cross-format probing was done, so proposal §11's sub-results 3 and 4 do not exist as planned
  (proposal revision 6, L-32). No sentence may imply the proposal's measurement plan was carried out in full.
- **"Lateness" means training progress together with the exposures it brings**; the design cannot separate them,
  and no sentence may suggest step count itself is the mechanism (F3, L-28).

---

## 1. Introduction

| claim | evidence |
|---|---|
| The question as posed: do records in structured formats (kv, json, csv) leak at fewer repetitions than the same facts in prose? | proposal §1, Unknown 1; design.md §1 |
| **Format was the pre-specified primary comparison, and it is reported in full** (§3.3). | design.md §1 "Primary comparison" |
| What we found instead: at a matched repetition count, a record whose template is shared by 2,048 siblings has about 3% of the odds of extraction of one whose template is rare. | F1 |
| Why that answer is more useful: for anyone holding internal data, how many records share a serialization matters more than which serialization it is. | F1 |
| The mechanism was predicted; the size was not. | proposal Unknown 1; D-010, D-021 |
| What else is reported: the threshold and its dependence on the training run, when extraction happens (a control on another schedule), the null and its one false positive. | F3, F5 |

## 2. Design

| claim | evidence |
|---|---|
| Synthetic canary records, invented names and identifiers, planted at known repetition counts in FineWeb-Edu text; models trained from scratch, one epoch. | design.md §1 to §5 |
| Matched quadruples: one canary per format with identical designed factors, probed in its own training format. | D-002, D-003 |
| A/B twins: each block exposed in one corpus and unexposed in the other, so every exposed canary has an unexposed twin as its null. | D-020 |
| **The primary comparison, fixed before training: the effect of format on extraction as a function of seen repetitions, paired by block, with a random effect per template.** | design.md §1 |
| Family size was a designed factor from the start: small (design canaries only), mid (256 records), large (2,048), padded with fillers, with the sibling-interference prediction stated in the proposal. | D-010, D-021; proposal Unknown 1 |
| Three seeds × two sides, six core runs, all on H200; plus one control run on another schedule. | D-046, D-050; plan.md run matrix |
| What was measured: greedy extraction and the target's log-likelihood, for every probe at every checkpoint; exposure, bits stored and role loss were planned and not computed. | L-32 |
| Validity checks the analysis relies on: deterministic training and bit-identical resume across nodes and cards; invariant tests on every corpus, including the containment check that caught leaked values before training. | D-037, D-052; Appendix B |

## 3. Results

### 3.1 The repetition threshold

| claim | evidence |
|---|---|
| No format gives up a secret at 8 repetitions or fewer; 2 to 7% at 32; 43 to 55% at 64; 91 to 97% at 128; all from 256. The shape replicates in all six runs. | F3; plan.md 2026-11-26 pooled table |
| The threshold belongs to the training run: the 64-repetition rate was still rising at the final checkpoint. | F3; L-27 |
| Fig. 2: dose-response by format, one thin line per run, the pooled line thick. | page "Core Dose-Response"; `dose_response.py` |

### 3.2 Sibling interference: family size (the headline)

| claim | evidence |
|---|---|
| Extraction at 64 repetitions: large family 11.5%, mid 57.6%, small 76.7% (each 96 canaries in three seeds). | F1 |
| All 12 large templates at or below 25%, all 12 mid at or above 33%: no overlap. | F1 |
| Odds against a small family: mid 0.41 (0.27 to 0.60), large 0.03 (0.02 to 0.05), template bootstrap; the model-based bootstrap agrees. | F1; plan.md 2026-11-26 |
| Mechanism: with many siblings, the model can meet its objective by learning a distribution over slot values instead of binding each record's own. Predicted; the size was not. | F1; proposal Unknown 1 |
| Whether a record leaks is a property of the record more than of the run: at 64 repetitions, 60.5% of outcome variation between canaries, 39.5% between seeds. | F2 |
| That record-level effect is almost entirely family size: after it, the remaining random-effect SDs are 0.35, 0.38, 0.35 (canary, template, block), against a template SD of 1.53 without it. | F2 |
| **Interference acts well below the threshold.** Where extraction is all but zero (1 to 16 repetitions: 1 hit in 4,320 canary-runs), the secret's log-likelihood lift over its unexposed twin already separates by family size: at 2 repetitions +2.93 nats small, +1.47 mid, −0.03 large (large − small −2.96, 95% −3.78 to −2.18); at 16, +9.21, +4.91, +0.75. Large-family records show no measurable learning until about 8 repetitions. | F7 |
| Limit: at the large level family size is confounded with template identity; the sample there is 12 templates, 3 per format. | L-6 |
| Fig. 1: extraction by family size at every level. Table 1: seed concordance at 32, 64, 128. | page; `concordance` |

### 3.3 Format: the pre-specified comparison

| claim | evidence |
|---|---|
| Not established. Template permutation: p = 0.65 over 48 templates; within family size p = 0.057, kv about 6 points lower, not surviving correction for six comparisons. | F4 |
| Paired model with a template bootstrap: kv against prose OR 0.42 (0.22 to 0.80), corrected p = 0.052; csv against kv passes at 0.028 but not if its spread is two standard errors wider; the rest compatible with no difference. | F4 |
| The model-based bootstrap had both passing; the template bootstrap showed that came from shrunken variance estimates. | F4; §4 |
| What is recorded: kv lowest in direction in all three analyses, established by none. A rerun with more templates could settle it. | F4; L-30 |
| Table 2: all nine contrasts, intervals, corrected p, status. | page "The paired model, calibrated" |

### 3.4 When extraction happens

| claim | evidence |
|---|---|
| In R1 extraction appears mostly during the learning-rate decay; at a matched seen count of 64, 67/144 extracted when reached during decay, 0/216 when reached before. | F3; L-28 |
| The control CTL-decay50 is R1 with the decay at step 2,141 instead of 3,426, and is bit-identical to R1 up to step 2,141 (357,120 evaluation rows, to the float log-probability). | F3 |
| Moving the decay 1,285 steps earlier moved onset by one or two checkpoints (134 to 268 steps): lateness sets onset. | F3 |
| The decay accelerates extraction once under way: 47 against 13 of 144 at 128 repetitions, step 3,345. | F3 |
| Limits: one seed, one alternative schedule, checkpoints 134 steps apart; lateness is progress and exposure together. | F3; L-28 |
| Fig. 3: extraction by level and step, R1 against the control. | plan.md 2026-11-27 |

### 3.5 The null, and how it fails

| claim | evidence |
|---|---|
| No unexposed canary extracted at any final checkpoint: 0 of 13,392 canary-runs (95% bound 0.022%). | F5 |
| One false positive in about 549,000 canary-checkpoints: `081808`, unexposed, produced once by R2, among neighbouring guesses `080909`, `081585`, `484444`. | F5 |
| A uniform draw can land on a value the model already finds likely, so extractability is not a function of nominal entropy alone; this qualifies the entropy arm. | F5; L-31 |

## 4. The statistics that changed conclusions

Kept as its own section: it is what makes §3 trustworthy, and what a replication needs.

| claim | evidence |
|---|---|
| Effective sample: a pooled cell is 72 distinct canaries, not 216; seeds are strongly concordant. | F2; `dose_response.py` |
| The variational fit understated uncertainty: on simulated data at the design's size, 83% coverage of a nominal 95% (empirical SD 0.170 against 0.119), and on the real data a kv contrast SD below even the no-clustering model's, impossible with a template SD of 1.53. The Laplace fit did not converge. | plan.md 2026-11-26; F4 |
| Calibration in two steps: a parametric bootstrap from the model, then a bootstrap over templates that uses none of the model's variance estimates; the second widened the kv contrast by 31% and removed it. | F4 |
| A design-free check alongside: the template-level permutation test. | F4 |
| The software stack this needed, pinned (statsmodels 0.14.4 with pandas 2.2.3 and scipy 1.15.3; newer releases fail). | pyproject.toml, extra `analysis` |

## 5. Limitations

In the draft, one sentence each, in this order: L-32 (only extraction was evaluated: no exposure, bits stored or role
loss), L-27 (threshold conditional on the run), L-28 (timing and lateness),
L-6 (family size and template identity at the large level), L-30 (format precision bounded by templates), L-31
(entropy and the prior), L-29 (phase arm below the threshold), L-1 (one model size), L-9 (one base corpus, one
language), L-13 (invented strings out of distribution), L-14 (seed variance conditional on one corpus), L-5
(templated prose).

## 6. Future work

| item | evidence |
|---|---|
| **More templates per format and per family size, not more seeds**: the actionable design lesson. | L-30; F2 |
| Family size at more levels, to trace how the interference grows. | F1 |
| The phase arm at levels near the threshold (64 to 128). | L-29 |
| The schedule result at more seeds, budgets and schedules. | F3 |

## Appendices

- **A. The phase arm.** Its levels (4, 16) lie below the threshold, so early against middle compares two floors. | L-29; F6
- **B. Validity of the pipeline.** Determinism and bit-identical resume across nodes and cards (D-037); the corpus
  invariant tests, and the containment failure they caught before training (D-052); the code identity gate for
  paired runs (D-053). | decisions.md; plan.md
