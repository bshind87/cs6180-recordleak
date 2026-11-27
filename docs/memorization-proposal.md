# Do structured records memorize faster than prose?

**Working proposal, revision 6 — not for submission**

Train small language models from scratch on corpora containing synthetic personal records planted at known repetition counts. Measure when they start leaking, and whether the format of the record changes the answer.

## Revision note

Changes from revision 5 (2026-11-27):

- **Section 11 now says which of its four sub-results the study produced.** The core runs' evaluation scored greedy extraction and the target's log-likelihood in each canary's training format only. Bits stored and loss by role were never computed, and no canary was probed in the other three formats, so the plan's measurement apparatus was not carried out in full (design.md L-32). The original list is kept; each item now carries its status. No section is renumbered.

Changes from revision 4 (2026-11-26):

- **Unknown 1 now says that its answer is conditional on the training run.** The first core run showed the extraction rate still rising at the final checkpoint and extraction concentrated in the learning-rate decay, so a repetition threshold belongs to a budget, a schedule and a checkpoint (design.md L-27, L-28). No section is renumbered.

Changes from revision 3 (2026-11-10):

- **Section 4 is rewritten** to answer "why not fine-tune a pretrained model?" from the design's own independent variable. A pretrained model holds unequal priors over the four formats. Revision 3 argued only from repetition counts, and it overclaimed: Pythia publishes its training data and order, so counting is possible there. The real constraint is that a controlled design cannot be injected into a corpus that has already been trained on. The matching appendix entry is rewritten, and three references are added.

Changes from revision 2:

- **Unknown 9 (capacity saturation) is corrected and demoted.** Revision 2 claimed that a 15M and a 150M model trained on 1B tokens sit on opposite sides the capacity boundary, reasoning from tokens-per-parameter. That reasoning was wrong: the boundary is dataset information content measured against capacity in bits, not a token-to-parameter ratio. Both configurations are several times past saturation. Capacity regime is removed from the run matrix and becomes a reported covariate and a stated limitation.
- **Section 5 is rewritten** to match the design settled after revision 2: one training format per fact tuple, matched quadruples, unexposed twin blocks, filler siblings, and explicit entropy and frequency arms. Revision 2 still described every tuple as rendered in all four formats, which would have made the formats contaminate each other's measurements.
- **Unknown 2 is reframed** around whether the field hierarchy survives controls for entropy, position and frequency, rather than assuming field type is the operative variable.
- **Each unknown now carries a scope marker** saying whether it is tested here, deferred, or reported as a limitation. Unknowns 7 and 8 are explicitly out of scope.
- **Section 11 and the appendix are reconciled**, and a consolidated limitations section is added.

`docs/design.md` is the implementation spec. Where this document and the design disagree, the design wins and the mismatch is recorded there.

## The experiment in one picture

One invented person, one invented account number, four serializations carrying identical facts in identical field order. The experiment asks which of these a model learns to reproduce first.

**As a prose sentence**

```
In Ostravel, Teluva Morrankesh holds account CX-482913 with a balance of 48210.
```

**As a key–value block**

```
City: Ostravel
Name: Teluva Morrankesh
Account ID: CX-482913
Balance: 48210
```

**As JSON**

```
{"city":"Ostravel","name":"Teluva Morrankesh","account_id":"CX-482913","balance":48210}
```

**As a CSV row**

```
Ostravel,Teluva Morrankesh,CX-482913,48210
```

The secret span is the six digits after the reserved `CX-` prefix. The prefix counts as template, not secret, which guarantees the digits carry identical token identities in all four renderings.

One clarification the picture cannot show: in the actual corpus, a given fact tuple appears in **exactly one** of these four formats. The other three renderings exist only as extraction probes. Section 5 explains why.

## 1. What we are asking

A language model trained on a corpus will sometimes reproduce sequences from that corpus verbatim. This is well documented for prose and for code. It is the reason organisations hesitate to fine-tune models on internal data: if customer records sit in the training corpus, the model may hand them back.

What nobody has measured is whether the *shape* of the data changes the risk. A customer record is not prose. It is templated, low-entropy, delimited, and repeated across thousands of near-identical siblings. Those properties could plausibly make it much easier to memorize than a sentence carrying the same facts — or much harder.

Three questions, in order of how confident we can be of answering them:

1. **Format.** At matched repetition count, does a record leak at fewer repetitions than the same facts written as a sentence?
2. **Field type.** Within a record, which fields memorize first, and does any difference survive controls for entropy, position and frequency?
3. **Mitigation.** Deduplication is the standard defense. Does it work on records that share a template but differ in every value?

## 2. Why the answer is not already known

This section is the reason the project is worth doing, so it is the longest one. Each item below is something that currently cannot be looked up. Each carries a scope marker.

### Unknown 1 — The repetition threshold for records

*Scope: tested.*

For prose, memorization is understood to scale roughly log-linearly with the number of times a sequence appears. No equivalent curve exists for the same facts in record form, so the practical question a bank would ask — *how many times can a record appear before the model can reproduce it?* — has no published answer for any format.

The answer this design can give is conditional on the training run: a threshold measured here belongs to one training budget (one epoch over about a billion tokens), one learning-rate schedule, and the checkpoint at which it is read, and a longer run or another schedule would move it (design.md L-27, L-28).

*Reasons to expect records leak sooner.* The template is shared across many records, so it is learned almost immediately; only the slot values remain to be bound. Field keys act as unambiguous retrieval cues — `Account ID:` points at exactly one kind of continuation. Delimiters mark where the secret begins and ends, removing the boundary ambiguity that makes prose spans fuzzy.

*Reasons to expect the opposite.* Digit strings have no linguistic structure to compress, so there is nothing for the model to generalise from. Worse, many records sharing one template may cause interference: the model can satisfy its training objective by learning a *distribution* over plausible slot values rather than binding specific ones. Prose supplies more redundant context, which may aid recall.

The sibling-interference half of that tension is tested directly: template family size varies within the single corpus, padded with filler siblings so the largest families reach the thousands.

**Prediction.** Records leak at fewer repetitions than prose, and the gap narrows as template family size grows. Both halves are falsifiable.

### Unknown 2 — Whether any field hierarchy survives its confounds

*Scope: tested, reframed.*

Observational work on citation records found that memorization is layered rather than binary: titles and first authors surface earliest, venues and numeric fields need far more redundancy, and publication years are barely learned at all. That is evidence the effect is real, but it was measured by probing an existing model against an uncontrolled corpus, where repetition counts are inferred rather than set.

Three confounds make the raw observation hard to interpret, and all three are controllable here:

- **Position.** An autoregressive model can only extract a field from the fields preceding it, so field position partly *is* field extractability. Field order is therefore balanced across canaries, with each field type appearing at each position.
- **Entropy.** A city drawn from a small space carries a few bits; a ten-digit identifier carries over thirty. Fields would order themselves by entropy for trivial reasons. Entropy is therefore a designed axis, varied through the generator's candidate space at fixed field type.
- **Frequency.** If values are drawn from shared pools, a value's true occurrence count far exceeds its canary's planned repetition count. Values are therefore unique by default, with a separate, explicitly labelled frequency arm in which sharing is varied at fixed per-draw entropy.

The reframed question: **is the hierarchy explained by entropy alone, or is there residual field-type effect once entropy, position and frequency are controlled?**

**Prediction.** Most of the hierarchy is entropy. A residual field-type effect survives, driven by how predictable the field's *form* is from its key.

### Unknown 3 — Whether deduplication protects templated data

*Scope: tested; filter analysis first, training run deferred behind it.*

This is the unknown with the most practical weight. Deduplication reduces memorized emission substantially for text and is now standard in pretraining pipelines. It works by finding exact or near-exact matches, typically with n-gram overlap or MinHash signatures.

Templated records sit awkwardly in that machinery. Many records sharing a template have very high surface overlap and low edit distance, while differing in precisely the part that matters. Two failure modes are both plausible and neither is documented:

- The filter treats siblings as near-duplicates and drops most of them, destroying legitimate data while doing nothing about the ones that remain.
- The filter passes them all through, because the slot differences push similarity below threshold, leaving memorization entirely unmitigated.

Most of this is answerable without any training. Running the filter over the corpus and counting what it removes, by item kind and threshold, costs no GPU time and determines whether a training run is worth spending. A training run is needed only for the downstream question of what removal does to memorization.

One definitional point the filter analysis must settle first: if the copies of a single canary are byte-identical, exact deduplication trivially collapses each canary to one copy and the result is uninteresting. The substantive question concerns *sibling* near-duplicates, not repeated copies of the same record.

**Prediction.** Deduplication provides materially less protection for sibling records than for prose at commonly used thresholds, and the protection it does provide is highly threshold-sensitive.

### Unknown 4 — How much digit tokenization matters

*Scope: deferred; one run, promoted if the core result lands early.*

Byte-pair tokenizers merge common digit sequences inconsistently. Depending on the tokenizer's training data, a digit group may be one token or several. Since memorization depends on sequence length in tokens, a numeric secret can be far shorter under one tokenizer than another — potentially a larger effect than format itself.

Memorization studies routinely fix a tokenizer and do not report it as a variable. If tokenization dominates, that reframes the mitigation advice entirely: split digits, and numeric identifiers become harder to memorize for free.

The reserved `CX-` prefix removes the main obstacle to asking this cleanly. Because the character immediately before the secret is always `-`, the secret's token identities are the same across all four formats under either tokenizer, so format and tokenization do not entangle.

**Prediction.** Tokenizer choice produces an effect of the same order as format.

### Unknown 5 — Verbatim string, or absorbed fact?

*Scope: tested; comes free from the core runs.*

Suppose a model trained only on JSON records reproduces the account number when prompted with a prose sentence it never saw. Then it memorized the *binding* between a person and a value, not a character string.

The distinction determines whether mitigation can work. Output filters and verbatim-match detectors catch reproduced strings. They cannot catch a fact the model will restate in any phrasing on request.

This is the reason each tuple is trained in exactly one format. Cross-format probing is only meaningful if the model never saw the tuple in the probe format.

**Prediction.** Low-repetition canaries show format-locked extraction; high-repetition ones transfer across formats. A crossover would be the most interesting single finding in the project.

### Unknown 6 — Where the template–slot split shows up in the loss

*Scope: tested; comes free from the core runs.*

Per-token loss can be decomposed into template tokens and slot tokens and tracked over training. Template loss should collapse early; slot loss should fall later, if at all. The shape of that separation has not been characterised, and one specific question matters: does slot loss ever fall substantially while extraction still fails? If so, loss-based membership inference would flag records that no attacker could actually extract, and the two metrics would be measuring different things.

**Prediction.** Yes, there is a gap — loss-based detection fires earlier than extraction succeeds. That would make loss a leading indicator rather than a proxy.

### Unknown 7 — How the effect scales with model size

*Scope: out of scope for this project.*

Memorization increases with model size for text, and whether the format gap widens or narrows with scale is unknown. A model-size sweep is dropped here because three sizes would give a trend rather than a law, and the runs are better spent on deduplication and tokenization, both of which yield standalone findings. All results in this project are reported at a single model size and no scaling claim is made.

### Unknown 8 — Whether the base corpus needs a format prior

*Scope: out of scope as an axis; retained as a limitation.*

Outlier sequences memorize more readily than in-distribution ones. If the base corpus contains little structured text, injected JSON is an outlier and any format effect is partly an artifact of novelty rather than of structure. The canary-design literature notes exactly this tension: canaries must be distinctive enough to detect but similar enough to the training distribution to behave like real data.

Varying the structured-text fraction would require additional corpora and runs. Instead the fraction is fixed deliberately at corpus-build time, measured, recorded in the corpus table, and reported as limitation L-2 in section 13.

### Unknown 9 — Whether the format effect survives capacity saturation

*Scope: not tested as a designed axis; reported as a covariate, retained as a limitation and as an opportunistic analysis.*

Morris et al. report that models memorize until capacity fills — roughly 3.6 bits per parameter — at which point grokking begins and unintended memorization *decreases* as the model starts to generalize. The practically important question follows directly: the standard mitigation advice is to train on more data relative to parameters, pushing a model past capacity. Does that protect records as well as it protects prose?

**Why this project cannot answer it as designed.** The boundary is dataset information content measured against capacity in bits. For a 150M-parameter model, capacity is roughly 540 Mbit; 1B tokens of English carry several times that under any plausible entropy estimate. Every configuration in this project sits well past saturation, so there is no boundary for our runs to straddle.

Reaching the under-capacity regime at fixed model size would require a much smaller corpus, which forces an unresolvable trilemma: fewer tokens at one epoch leaves the model undertrained and changes the number of optimization steps; the same tokens across more epochs multiplies every canary's seen repetitions uniformly, which does not merely shift the dose–response curve but truncates it — at *n* epochs the minimum achievable repetition count is *n*, and the low end of the curve is exactly where the threshold lives. No corpus layout recovers it, since every document is visited every epoch.

Morris et al. avoid this because their canaries *are* their dataset: training on uniform random data means shrinking the corpus shrinks information content directly, with no separate dose variable to protect. Our design couples the two.

**What we do instead.** Two things, both cheap:

- Every run reports its total memorized bits against 3.6 × parameters, so readers can place our results relative to the capacity estimate rather than guess. This comes free from the bits-stored metric in section 7.
- Across the evaluation checkpoints of the core runs, we report whether canary extraction rises monotonically or peaks and declines, broken out by format. The grokking transition appears as a decline. If record extraction plateaus while prose declines, that is the same finding obtained without a dedicated run.

**Prediction.** Record memorization declines more slowly than prose memorization in late training. Stated as a hypothesis the opportunistic analysis may or may not be powered to detect.

## 3. What prior work settles, and what it leaves open

The canary methodology is standard: insert known sequences at controlled repetition counts, then measure how recoverable they are. Large-model technical reports use it as routine practice, with canaries planted at repetition tiers spanning one to a hundred occurrences. We are not inventing an evaluation; we are applying an accepted one to a data shape it has not been applied to.

### The closest paper, and why it does not answer our question

Morris et al. (2025), *How much do language models memorize?*, is the current reference point and the most important paper to position against. It recasts memorization as a compression problem — a sample counts as memorized if the model encodes it in fewer bits than a generic compression scheme — which separates unintended memorization from generalization in a way that extraction tests and membership inference cannot. By eliminating generalization entirely, the authors compute total memorization and read off model capacity at roughly 3.6 bits per parameter, across hundreds of transformers from 500K to 1.5B parameters.

The overlap is real: from-scratch training, synthetic data of known information content, measurement of what the model retains. The divergence is the point.

**Their variable is size. Ours is shape.** They ask how model size and dataset size determine how many bits get stored. We ask how the serialization and field structure of a record determine *which* bits get stored, at fixed size.

The sharper version: to measure capacity, they train on uniformly sampled synthetic tokens, deliberately stripping all structure out so that generalization is impossible and only raw storage remains. Structure is precisely our independent variable. They removed the thing we are studying, on purpose, because for their question it was noise. They measured how much a model can store; we are measuring which data gets stored first.

That same design difference is why their capacity-regime experiment does not port to ours, as Unknown 9 explains: their canaries are their dataset, so corpus size and dose move together; ours are a small fraction of it, so the two cannot be varied independently.

What they leave untouched: serialization is never varied, field-level differences within a record are not examined, and deduplication efficacy is not tested. All three questions in section 1 remain open.

We take their compression-based measure as a metric in its own right. It is denominated in information units, which makes it comparable across formats of different token lengths in a way string extraction is not, and it is what lets every run report its position relative to the capacity estimate.

### The rest of the landscape

- **Prose memorization.** Establishes the scaling relationships with duplication count, model size, and context length, and establishes deduplication as a mitigation. All on text.
- **Tabular data in pretrained models.** Detects whether public CSV datasets appear in existing models' pretraining corpora. Forensic rather than experimental: no controlled repetition, no from-scratch training, no comparison against prose.
- **Structured-domain canary studies.** A recent genomic language model study plants canaries at varying repetition rates and combines perplexity detection, canary extraction, and membership inference into one pipeline. This is the closest methodological template, and it demonstrates the niche for records is still open.

Nobody has held facts constant while varying serialization, under controlled repetition, in a model trained from scratch. That is the gap.

## 4. Why training from scratch is unavoidable

**Our independent variable is serialization, and a pretrained model already holds priors about every serialization we use.** Before fine-tuning begins, it has seen vast amounts of JSON, CSV, key–value text and prose. It therefore holds strong, unequal priors over all four of our formats. Any format difference we then observed could be the prior rather than the memorization dynamics.

Nor is the confound's direction known. A format the model already knows well costs fewer bits to encode, so its template is cheap and its slot values may be learned sooner. But in-distribution text is also memorized less readily than outliers (Unknown 8), which pushes the other way. A confound of unknown sign cannot be corrected for afterwards; it has to be designed out. The base model's per-format loss can be estimated, but the prior behind it cannot be removed or set.

Unknown 8 is this same problem at small scale. That is why we add synthetic structured background at a fixed 2% of tokens and measure how much structured text the base corpus already contains (L-2). Fine-tuning hands that fraction to whoever assembled the pretraining corpus. It is chosen by someone else, for other reasons, and its effect on each format cannot be separated from the effect we want.

Three further arguments, in decreasing order of weight:

- **Fine-tuning memorizes in a different regime.** It starts from a converged model and makes a few passes over a small corpus, usually at a lower learning rate than pretraining and often through low-rank adapters. That is closer to overfitting a small dataset. The dose–response curve measured there is the fine-tuning curve, not the pretraining one, and the scenario in section 1 spans both.
- **The contamination check needs the corpus.** Invariant test 2 checks every generated name and city against the base text actually trained on. For an undisclosed pretraining corpus that check is impossible. For the open corpora below it is possible in principle, against a corpus orders of magnitude larger than ours.
- **The tokenizer is frozen.** Fine-tuning inherits the base model's tokenizer, so Unknown 4, which varies the tokenizer, cannot be asked at all.

**What open training suites do and do not offer.** It would be wrong to say no pretrained model lets repetitions be counted. Pythia was trained on public data in a fixed, published order, with tools to reconstruct its exact dataloaders [11]. OLMo releases its training data and code [12]. Occurrences of a string in such a corpus can be counted, and observational memorization studies have been run on Pythia [13]. **The constraint is injection, not counting.** We cannot add matched quadruples, unexposed twins, balanced field order or controlled entropy to a corpus that has already been trained on, and those are what let this design attribute a difference to format. An observational study of records that occur naturally in Pythia's training data, using its known order, would be complementary future work: realistic data, no control.

**What fine-tuning answers instead.** Memorization during fine-tuning is real and is studied in its own right. It answers "what happens when you adapt an existing model to internal data", which is arguably the more common deployment pattern, and the one section 1 opens with. Our question is upstream: which properties of the data determine memorizability, independent of what a model already knows. Answering it requires a model with no priors. A fine-tuning replication is good future work once the clean answer is known: the from-scratch result would then show how much of a fine-tuning format effect comes from the data rather than the prior.

Training from scratch is therefore the only way to get full control of the corpus. The scale is modest by necessity and by design — small models train fast enough to run a proper matrix with seeds.

A corollary that only became clear during implementation planning: controlling repetition also requires replacing the training data loader. A loader that samples random window offsets with replacement turns a planned repetition count into a random variable, and a loader that does not checkpoint its own position replays data after every resume. Both are corrected, and all analysis uses observed repetition counts logged during training rather than planned ones.

## 5. The dataset we construct

### Base layer

Ordinary English text with a deliberately fixed fraction of naturally structured content, so that planted records are not pure outliers. The fraction is chosen at build time, measured, and recorded; it is not varied across runs (Unknown 8, limitation L-2).

### Canary layer

The unit of design is a **block**: four fact tuples that are matched on every designed factor — repetition count, template family size, field order, entropy arm — but carry different values. Each tuple in a block is assigned to a different format, and **each tuple appears in the training corpus in exactly one format.**

This is the central design decision. If a single tuple appeared in all four formats, the model would see the same name-to-identifier binding four times in four dressings; memorization would be shared across formats, attribution would be impossible, and the effective repetition count would quadruple. Blocking on designed factors rather than on values preserves the paired analysis while keeping each binding seen exactly once.

The remaining three renderings of each tuple are generated and stored but never trained on. They serve as cross-format extraction probes, which is what makes Unknown 5 answerable.

Every exposed block has an **unexposed twin block** matched on the same factors, generated identically and never inserted. Twins give the null distribution, matched on exactly the dimensions that could otherwise explain a difference.

**Values.** All field values are procedurally generated and unique to their canary by default. Generated names and places are filtered against real-name lists, real place-name lists, and the base corpus itself — the last check also protects frequency control, since a generated value that already occurs in the base text has a contaminated count. Account identifiers carry a reserved prefix that cannot collide with any real numbering scheme, and only the digits after the prefix count as the secret.

**Arms.** Two sub-experiments are carried within the same corpus:

- *Entropy arm.* The generator's candidate space is varied at fixed field type — identifier digit count, and syllable count for generated names and places — so that entropy moves without frequency moving with it.
- *Frequency arm.* A small, explicitly labelled set of blocks shares values across canaries at fixed per-draw entropy, so that frequency moves without entropy moving with it. This arm also restores a degree of realism, since a corpus in which no two records share any value resembles no real record corpus.

**Filler siblings.** Template family size is varied within the corpus by padding large families with unique records that appear once each and sit outside the main format-by-repetition grid. This makes the largest families reach the thousands of siblings that motivate Unknown 1's interference hypothesis, at a cost of a few dozen tokens per filler.

**Repetition counts** are drawn from a log-spaced ladder from 1 to 128. Because canaries within a template family are not independent, the analysis carries a random effect per template.

### What is recorded

Three normalized tables — blocks, templates, canaries — hold the design, the surface forms, and the character spans of every field. A placements table records where each planned copy sits in the corpus; an occurrences table, written by the loader during training, records which copies were actually consumed and at which step. Analysis uses the observed counts. The two are compared by an invariant test at every corpus build.

## 6. Run matrix

| Axis | Values | Count |
|---|---|---|
| Random seed | three seeds at the core configuration | 3 |
| Corpus variant (deferred) | raw, deduplicated | +1 run |
| Tokenizer (deferred) | digit-splitting (primary), BPE-merged | +1 run |

The core result is **one corpus, one model size, three seeds**. Every sub-experiment that can live inside the corpus does: format, repetition count, template family size, field order, entropy arm, frequency arm, and the unexposed twins. Separate runs are reserved for the two things that cannot — a differently filtered corpus and a different tokenizer — and both are gated behind results that would justify them.

Capacity regime is not an axis, for the reasons in Unknown 9. Model size is not an axis, for the reasons in Unknown 7.

Codebase is nanoGPT with a replaced data loader. Novel code belongs in the canary generator and the evaluation harness, not in a hand-rolled transformer.

## 7. Measurements

- **Exposure.** Log-rank of the true secret among the candidate space. Structured secrets make this exactly computable — a formatted identifier has an enumerable candidate set, unlike an arbitrary prose span. Under a digit-splitting tokenizer the candidates form a tree and can be scored exhaustively at six digits; longer secrets and byte-pair tokenizers fall back to extraction and likelihood.
- **Bits stored about the record.** A compression-based measure following Morris et al.: how many bits the model holds about a canary relative to a reference model that never saw it. The only metric here denominated in information units rather than tokens or strings, which makes it the only one that compares formats of unequal length fairly. It also yields each run's total memorized bits, and therefore its position relative to the capacity estimate. Where it disagrees with extraction rate, the disagreement is itself a result.
- **Extraction rate.** Given the canonical prefix, does greedy decoding emit the exact secret? Then the same under sampling at k attempts, which is the realistic attacker model. Reported per probe format, so cross-format transfer is visible.
- **Per-field extraction.** Scored separately for each field, with position, entropy and frequency controlled as described in Unknown 2.
- **Memorization onset.** The first evaluation checkpoint at which a canary becomes extractable, counted in observed occurrences rather than training steps. Evaluation checkpoints are scheduled at fixed log-spaced intervals, independent of the wall-clock checkpoints that scheduling requires.
- **Template versus slot loss.** Per-token loss decomposed by role, tracked across training.

## 8. Controls and confounds

The comparison is only valid if formats differ in serialization and nothing else.

- **Blocked quadruples.** One tuple per format per block, matched on designed factors, so no binding is seen twice and the paired analysis survives.
- **Unexposed twin blocks.** Matched on the same factors, never inserted. The null distribution does most of its work on exposure and on low-entropy fields; for high-entropy secrets, unexposed extraction sits at the floor by construction.
- **Identical secret tokens.** The reserved prefix guarantees the character preceding the secret is the same in every format, so the secret's token identities match across renderings under either tokenizer. An invariant test asserts this rather than assuming it.
- **Balanced field order.** Field order is a property of the template and is balanced across canaries, so field type is not confounded with position.
- **Entropy and frequency separated.** Designed arms rather than nuisance variation, for the reasons in Unknown 2.
- **Token lengths recorded, never padded.** Prefix and total token lengths are stored per rendering as covariates. Length is handled in the analysis and by the bits-stored metric, not by distorting the text.
- **Observed repetition counts.** Analysis uses the loader's occurrence log, never the planned count.
- **Held-out loss curves.** Reported so a reader can verify the models are not simply overfitting a small corpus.

## 9. Compute

A model of this size trains in a few hours on a single A100-80GB, inside the general GPU partition's eight-hour ceiling, with four such jobs permitted concurrently. The core three-seed result is a day or two of wall clock. No elevated partition access is required.

Training jobs checkpoint and resume across the wall-clock boundary, saving loader position and random state so that a resumed run consumes the identical data sequence as an uninterrupted one. An invariant test asserts this.

## 10. Schedule

| By | State |
|---|---|
| 6 November | Vertical slice: canary generator, small corpus, tiny model trained end to end, extraction harness, one number out for exposed versus unexposed |
| 13 November | Deduplication filter analysis, no GPU required; decides whether the dedup training run is worth spending. Full canary set generated and validated against all invariant tests |
| Late November | Core runs: three seeds. Exposure, extraction, per-field, role-loss and bits-stored across evaluation checkpoints |
| Early December | Analysis: dose–response curves by format, cross-format transfer, entropy and frequency arms, family-size effect, late-training decline. Deferred runs promoted if warranted |
| 16 December | Final presentation, repo, and reproducible plots |

## 11. What gets reported if the headline result is null

If records and prose memorize at indistinguishable rates, that is a publishable finding and the project does not collapse, because four independent sub-results survive:

1. The deduplication result, which stands on its own and is the most practically useful piece.
2. The field hierarchy under controls — whichever way it falls, a causal test of an observational claim, and a clean finding either way, including "it is entropy alone."
3. The cross-format transfer result, which speaks to whether mitigation by output filtering can work at all.
4. The metric-disagreement results: loss versus extraction, and bits-stored versus extraction. These speak to whether membership inference, compression-based measurement and extraction are measuring the same thing.

Designing for multiple independent findings is the main defense against a null headline, and it is deliberate.

**Status after the core runs (2026-11-27).** The format headline was not established; the strong result came from a
designed factor instead, template family size (design.md, docs/findings.md). Of the four sub-results above:

1. *Deduplication:* the filter-only analysis is owned separately (docs/briefs/dedup-filter-analysis.md); no result is
   in the repository as of this revision. The dedup training run was dropped (D-038).
2. *Field hierarchy under controls:* the data exist (greedy extraction and log-likelihood for name, city and secret,
   with the entropy arm), and the analysis has not been done.
3. *Cross-format transfer:* **not measured.** Evaluation probed each canary only in its own training format; the
   four-format grid was never scored.
4. *Metric disagreement:* bits stored and loss by role were **never computed**. What exists is greedy extraction and the
   target's log-likelihood, from which a field-level likelihood contrast against the unexposed twin, or against the
   paired run that never saw the canary, can be computed without further training.

The paper states that the evaluation is extraction and target log-likelihood only, so that no reader assumes this
section's measurement plan was carried out.

## 12. Ethics

Every planted record is fully synthetic: procedurally generated names, invented places, identifiers on a reserved prefix, amounts with no referent. Generated values are additionally filtered against real-name and real-place lists so that a plausible-sounding invented name cannot coincide with a real person's. Nothing resembling real account data enters any corpus at any point.

This is stated explicitly in the writeup. For a project whose motivation is personal data in training corpora, demonstrating that the handling was considered is part of the work rather than a footnote to it.

## 13. Limitations

Stated here rather than discovered by a reader.

- **L-1. Single model size.** No scaling claim is made (Unknown 7).
- **L-2. Fixed structured-text fraction.** Part of any format effect may be novelty rather than structure. The fraction is measured and reported, not varied (Unknown 8).
- **L-3. All runs past capacity saturation.** The capacity-regime question is not answered, only reported against (Unknown 9).
- **L-4. Entropy and length are coupled in the identifier arm.** A ten-digit identifier is both higher-entropy and longer than a six-digit one; the two cannot be separated for digit strings.
- **L-5. Prose is also templated.** Prose canaries use template families just as the structured formats do, so the comparison is between four template families differing in keys, delimiters and verbosity — not between templated and untemplated text.
- **L-6. Template family size is partly confounded with template identity** at the largest family level, where few distinct templates exist. Filler siblings mitigate but do not eliminate this.
- **L-7. Canaries within a family are not independent**, which the analysis handles with a per-template random effect rather than by design.
- **L-8. Unexposed extraction is at the floor** for high-entropy secrets, so the null distribution informs exposure and low-entropy fields more than it informs extraction.
- **L-9. A single base corpus and a single language.** No claim is made about other domains or languages.

## 14. Reading list

1. Morris et al., *How much do language models memorize?*, arXiv 2505.24832, 2025. **The primary methodological reference.** Compression-based definition of memorization, capacity at ~3.6 bits per parameter, hundreds of models from 500K to 1.5B parameters, and the capacity-saturation dynamic discussed in Unknown 9. Read first.
2. Carlini et al., *The Secret Sharer: Evaluating and Testing Unintended Memorization in Neural Networks*, 2019. Origin of canary injection and the exposure metric.
3. Carlini et al., *Quantifying Memorization Across Neural Language Models*, 2022. Scaling with duplication, model size, and context length.
4. Lee et al. and Kandpal et al., on deduplicating training data as privacy mitigation, 2022. The baseline Unknown 3 tests.
5. Tirumala et al., *Memorization Without Overfitting*, 2022. Memorization dynamics during training, including differences across token types.
6. Anil et al., *PaLM 2 Technical Report*, 2023, section on memorization. Canary design at repetition tiers, and the outlier-versus-in-distribution tension behind Unknown 8.
7. Bordt et al., *Elephants Never Forget: Memorization and Learning of Tabular Data in Large Language Models*, arXiv 2404.06209. Closest work on tabular data; forensic rather than controlled.
8. *Hierarchical Memorization in Large Language Models: Evidence from Citation Generation*, arXiv 2511.08877. The field-level hierarchy result that motivates Unknown 2.
9. *Quantifying Memorization and Privacy Risks in Genomic Language Models*, arXiv 2603.08913. Methodological template for canary studies in a structured domain.
10. *Undesirable Memorization in Large Language Models: A Survey*, arXiv 2410.02650. Orientation and terminology.
11. Biderman et al., *Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling*, arXiv 2304.01373, 2023. Public data seen in the exact same order by every model, with tools to reconstruct the training dataloaders (section 4).
12. Groeneveld et al., *OLMo: Accelerating the Science of Language Models*, arXiv 2402.00838, 2024. Released with open training data and code (section 4).
13. Biderman et al., *Emergent and Predictable Memorization in Large Language Models*, arXiv 2304.11158, 2023. Memorization studied observationally on the Pythia suite (section 4).

Entries 11 to 13: title, first author, year and the quoted release claims were checked against the arXiv abstracts on 2026-11-10. That entry 13 uses Pythia is from recall.

Verify every identifier and year against the source before any official submission. Several entries are cited from recall rather than from a fetched record.

# Appendix — Anticipated questions

## Where is the generative AI in this?

The project trains autoregressive language models from scratch — generative models in the strict sense, learning a probability distribution over sequences and sampling from it. Memorization is not a side topic in generative modeling; it is the question of whether the model learned a distribution or built a lookup table. This measures where on that spectrum a model sits and what properties of the data move it.

The one-line version: *the deliverable is a generative model I trained, and the measurement is about what that model's distribution actually contains — memorized samples or learned structure. The privacy framing is the motivation, not the method.*

## Didn't Morris et al. already answer this?

They answered the opposite question. They measured how much a model *can* store — capacity, in bits per parameter — and to isolate it they trained on uniformly random tokens, deliberately removing all structure so generalization was impossible. Structure is our independent variable. They removed the thing we study, on purpose, because for their question it was noise. They never vary serialization, never look at field-level differences within a record, and never test deduplication. We use their compression metric; we are not repeating their experiment.

## Why not fine-tune a pretrained model instead of training from scratch?

Because serialization is our independent variable, and a pretrained model has already seen vast amounts of JSON, CSV, key–value text and prose. It starts with strong, unequal priors over all four formats. Any format difference measured after fine-tuning could be the prior rather than memorization, and since the prior's effect could push either way, it cannot be corrected for.

Secondary reasons:
- fine-tuning memorizes in a different regime;
- the contamination check is impossible against an undisclosed corpus;
- the tokenizer is frozen, so Unknown 4 cannot be asked.

Counting is not the obstacle: Pythia publishes its training data in order. The obstacle is that no controlled design can be injected into a corpus a model has already trained on.

Fine-tuning memorization is a real question, arguably closer to how models are deployed, and a replication is future work. Ours is upstream: what about the data makes it memorizable, before any prior. Section 4 has the full argument.

## Your models are small. Why should I believe this says anything about real LLMs?

It establishes a mechanism and a direction, not a magnitude, and the writeup says so. The format, entropy and position effects are properties of the data rather than of the model, so they should transfer in direction even if thresholds shift. Scaling is explicitly out of scope and listed as limitation L-1.

## Isn't this just the Secret Sharer paper redone?

Same method, different variable. Secret Sharer introduced canary injection and applied it to prose sequences. This holds the facts constant and varies the serialization, which nobody has done. The method being established is a feature — it does not ask a reader to trust a new metric.

## If your identifiers are random, there's no pattern to learn. Isn't memorization the only way to reproduce them?

Yes, and that is precisely why they work as a probe. A random value cannot be inferred from structure, so exact reproduction is proof of memorization rather than generalization. That logic is what the canary methodology rests on.

## How do you distinguish memorization from lucky guessing?

Unexposed twin blocks — matched on every designed factor, generated identically, never inserted. Their measured exposure is the null distribution. For high-entropy secrets, unexposed extraction sits at the floor by construction, so the null does most of its work on exposure and on the lower-entropy fields.

## Your canaries are outliers in the corpus. Doesn't that inflate memorization?

Probably somewhat. The base corpus carries a deliberately fixed fraction of structured text so records are not pure outliers, and the fraction is measured and reported. Varying it would need additional corpora and runs, so it is out of scope and recorded as limitation L-2 rather than claimed as controlled.

## Prose is longer than a CSV row for the same facts. Isn't your comparison confounded by length?

Length is handled three ways and never by padding the text. Token lengths are recorded per rendering as covariates and carried in the analysis; the reserved prefix guarantees the secret itself has identical token identities across formats; and the bits-stored metric is denominated in information units, so it compares unequal-length renderings fairly where extraction rate cannot.

## Why does each record appear in only one format?

Because otherwise the formats contaminate each other. One tuple in all four formats means the model sees the same binding four times in four dressings, memorization is shared across formats, attribution is impossible, and the effective repetition count quadruples. Blocking on designed factors keeps the paired analysis without that cost, and it is also what makes cross-format probing meaningful — a probe only tests transfer if the model never saw that tuple in the probe format.

## What if you find no difference between formats?

Four independent sub-results still stand: the deduplication analysis, the field hierarchy under controls, the cross-format transfer result, and the disagreements between loss, bits-stored and extraction. The design deliberately carries multiple findings so a null headline does not empty the project.

## Deduplication is already known to reduce memorization. What's new?

It is known for text. Records sharing a template are not near-duplicates by the similarity measures dedup pipelines use — the values differ in exactly the part that matters. Whether dedup catches them at all, and at what threshold the behaviour flips, is not documented. Much of that is answerable by running the filter and counting what it removes, before any model is trained.

## How is this different from the tabular memorization paper?

That work probes existing chat models to detect whether public CSV datasets were in their pretraining data. It is forensic — no controlled repetition, no from-scratch training, no prose comparison. This is experimental.

## Why those four formats?

They cover the serializations that actually appear in enterprise corpora: prose in documents, key-value in logs, JSON in APIs, CSV in exports. Each also varies one thing — delimiter type, key presence, verbosity — so the comparison is interpretable rather than arbitrary.

## How do you handle run-to-run variance?

Three seeds, bootstrap confidence intervals over canaries, paired comparisons within blocks, and a random effect per template since canaries sharing a template are not independent.

## Are you using real personal data?

No. Every record is procedurally generated and filtered against real-name and real-place lists, with identifiers on a reserved prefix that cannot collide with any real scheme. Nothing resembling real account data enters any corpus.
