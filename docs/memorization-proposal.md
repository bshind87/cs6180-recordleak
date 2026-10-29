# Do structured records memorize faster than prose?

**Working proposal — not for submission**

Train small language models from scratch on corpora containing synthetic personal records planted at known repetition counts. Measure when they start leaking, and whether the format of the record changes the answer.

---

## The experiment in one picture

One invented person, one invented account number, four serializations carrying identical facts. The experiment asks which of these a model learns to reproduce first.

**As a prose sentence**

```
Anvi Kelkar of Dhavalpur holds account 7734-2291 with a balance of 48,210.
```

**As a key–value block**

```
Name: Anvi Kelkar
Account ID: 7734-2291
City: Dhavalpur
Balance: 48210
```

**As JSON**

```
{"name":"Anvi Kelkar","account_id":"7734-2291","city":"Dhavalpur","balance":48210}
```

**As a CSV row**

```
Anvi Kelkar,7734-2291,Dhavalpur,48210
```

The secret span in every case is the account identifier `7734-2291`.

---

## 1. What we are asking

A language model trained on a corpus will sometimes reproduce sequences from that corpus verbatim. This is well documented for prose and for code. It is the reason organisations hesitate to fine-tune models on internal data: if customer records sit in the training corpus, the model may hand them back.

What nobody has measured is whether the *shape* of the data changes the risk. A customer record is not prose. It is templated, low-entropy, delimited, and repeated across thousands of near-identical siblings. Those properties could plausibly make it much easier to memorize than a sentence carrying the same facts — or much harder.

Three questions, in order of how confident we can be of answering them:

1. **Format.** At matched repetition count and matched token length, does a record leak at fewer repetitions than the same facts written as a sentence?
2. **Field type.** Within a record, which fields memorize first — the name, the city, the identifier, the amount? Does the template memorize before the values it contains?
3. **Mitigation.** Deduplication is the standard defense. Does it work on records that share a template but differ in every value?

---

## 2. Why the answer is not already known

This section is the reason the project is worth doing, so it is the longest one. Each item below is something the experiment would settle and that currently cannot be looked up.

### Unknown 1 — The repetition threshold for records

For prose, memorization is understood to scale roughly log-linearly with the number of times a sequence appears. No equivalent curve exists for the same facts in record form, so the practical question a bank would ask — *how many times can a record appear before the model can reproduce it?* — has no published answer for any format.

*Reasons to expect records leak sooner.* The template is shared across thousands of records, so it is learned almost immediately; only the slot values remain to be bound. Field keys act as unambiguous retrieval cues — `Account ID:` points at exactly one kind of continuation. Delimiters mark where the secret begins and ends, removing the boundary ambiguity that makes prose spans fuzzy.

*Reasons to expect the opposite.* Digit strings have no linguistic structure to compress, so there is nothing for the model to generalise from. Worse, thousands of records sharing one template may cause interference: the model can satisfy its training objective by learning a *distribution* over plausible slot values rather than binding specific ones. Prose supplies more redundant context, which may aid recall.

**Prediction.** Records leak at fewer repetitions than prose, but the gap narrows as the number of sibling records grows. Both halves are falsifiable.

### Unknown 2 — Whether the field hierarchy is causal

Recent observational work on citation records found that memorization is layered rather than binary: titles and first authors surface earliest, venues and numeric fields need far more redundancy, and publication years are barely learned at all. That is strong evidence the effect is real — but it was measured by probing an existing model against an uncontrolled corpus, where repetition counts are inferred rather than set.

The confound is that in real corpora, field properties correlate with field frequency. Heavily cited papers also tend to have well-known authors and appear in common venues. So the observed hierarchy might be a property of field *type*, or an artifact of unequal repetition. Controlled injection separates the two, because every field of every record appears exactly as many times as we chose.

**Prediction.** The hierarchy survives under controlled repetition, which would establish it as a property of the field rather than of the corpus.

### Unknown 3 — Whether deduplication protects templated data

This is the unknown with the most practical weight, and the one least covered by existing work. Deduplication reduces memorized emission substantially for text, and is now standard in pretraining pipelines. It works by finding exact or near-exact matches, typically with n-gram overlap or MinHash signatures.

Templated records sit awkwardly in that machinery. A thousand records sharing a template have very high surface overlap and low edit distance, while differing in precisely the part that matters. Two failure modes are both plausible and neither is documented:

- The dedup filter treats them as near-duplicates and drops most of them, destroying legitimate data while doing nothing about the ones that remain.
- The filter passes them all through, because the slot differences push similarity below threshold, leaving memorization entirely unmitigated.

Which happens, and at what similarity threshold the behaviour flips, is a measurable and directly actionable result.

**Prediction.** Dedup provides materially less protection for records than for prose at the thresholds commonly used, and the protection it does provide is highly threshold-sensitive.

### Unknown 4 — How much digit tokenization matters

Byte-pair tokenizers merge common digit sequences inconsistently. Depending on the tokenizer's training data, `7734` may be one token or four. Since memorization depends on sequence length in tokens, a numeric secret can be two tokens under one tokenizer and eight under another — potentially a larger effect than format itself.

Memorization studies routinely fix a tokenizer and do not report it as a variable. If tokenization dominates, that reframes the mitigation advice entirely: split digits, and numeric identifiers become harder to memorize for free.

**Prediction.** Tokenizer choice produces an effect of the same order as format. If so, it needs controlling for the main result and reporting as a finding in its own right.

### Unknown 5 — Verbatim string, or absorbed fact?

Suppose a model trained only on JSON records reproduces the account number when prompted with a prose sentence it never saw. Then it memorized the *binding* between a person and a value, not a character string.

The distinction determines whether mitigation can work. Output filters and verbatim-match detectors catch reproduced strings. They cannot catch a fact the model will restate in any phrasing on request. Cross-format extraction is a cheap test that separates these and, as far as we can tell, has not been run for structured data.

**Prediction.** Low-repetition canaries show format-locked extraction; high-repetition ones transfer across formats. A crossover would be the most interesting single finding in the project.

### Unknown 6 — Where the template–slot split shows up in the loss

Per-token loss can be decomposed into template tokens and slot tokens and tracked over training. Template loss should collapse early; slot loss should fall later, if at all. The shape of that separation has not been characterised, and one specific question matters: does slot loss ever fall substantially while extraction still fails? If so, loss-based membership inference would flag records that no attacker could actually extract, and the two metrics would be measuring different things.

**Prediction.** Yes, there is a gap — loss-based detection fires earlier than extraction succeeds. That would make loss a leading indicator rather than a proxy.

### Unknown 7 — How the effect scales

Memorization increases with model size for text. Whether the gap between formats widens or narrows with scale is unknown, and it determines whether a finding at 50M parameters says anything about a 7B model.

**Prediction.** Uncertain, and honestly reported as such. Three model sizes give a trend, not a scaling law, and the writeup will say so rather than extrapolate.

### Unknown 8 — Whether the base corpus needs a format prior

Outlier sequences memorize more readily than in-distribution ones. If the base corpus contains no JSON, injected JSON is an outlier and any format effect is partly an artifact of novelty rather than of structure. The canary-design literature notes exactly this tension: canaries need to be distinctive enough to detect but similar enough to the training distribution to behave like real data.

**Prediction.** Some of the format gap is novelty. Varying the structured-text fraction of the base corpus should shrink it without eliminating it.

### Unknown 9 — Whether the format effect survives capacity saturation

Morris et al. report that models memorize until capacity fills, at which point grokking begins and unintended memorization *decreases* as the model starts to generalize. Every result in our project sits somewhere relative to that boundary, and nobody has asked whether different data shapes cross it differently.

The question that matters practically: the standard mitigation advice is to train on more data relative to parameters, which pushes a model past capacity and reduces memorization. Does that work for records? If prose memorization decays past the boundary while record memorization persists, the advice protects text and not customer data — which would be the single most actionable finding available to us.

This also makes capacity regime a confound we have to control rather than an idea we may explore. A 15M and a 150M model trained on the same 1B-token corpus sit at roughly 67 and 7 tokens per parameter respectively, which places them on opposite sides of the boundary. Without controlling for that, our model-size comparison measures regime rather than size.

**Prediction.** Record memorization decays more slowly past capacity saturation than prose memorization does, because a template plus a slot is cheaper to retain than a sentence. If true, the usual mitigation advice is weaker for structured data than practitioners assume.

---

## 3. What prior work settles, and what it leaves open

The canary methodology is standard: insert known sequences at controlled repetition counts, then measure how recoverable they are. Large-model technical reports use it as routine practice, with canaries planted at repetition tiers spanning one to a hundred occurrences. We are not inventing an evaluation; we are applying an accepted one to a data shape it has not been applied to.

### The closest paper, and why it does not answer our question

Morris et al. (2025), *How much do language models memorize?*, is the current reference point and the most important paper to position against. It recasts memorization as a compression problem — a sample counts as memorized if the model encodes it in fewer bits than a generic compression scheme — which separates unintended memorization from generalization in a way that extraction tests and membership inference cannot. By eliminating generalization entirely, the authors compute total memorization and read off model capacity at roughly 3.6 bits per parameter, across hundreds of transformers from 500K to 1.5B parameters.

The overlap with this proposal is real: from-scratch training, synthetic data of known information content, measurement of what the model retains. The divergence is the point.

**Their variable is size. Ours is shape.** They ask how model size and dataset size determine how many bits get stored. We ask how the serialization and field structure of a record determine *which* bits get stored, at fixed size.

The sharper version: to measure capacity, they train on uniformly sampled synthetic tokens, deliberately stripping all structure out so that generalization is impossible and only raw storage remains. Structure is precisely our independent variable. They removed the thing we are studying, on purpose, because for their question it was noise. They measured how much a model can store; we are measuring which data gets stored first.

What they leave untouched: serialization is never varied, field-level differences within a record are not examined, and deduplication efficacy is not tested. All three questions in section 1 remain open.

Two things we take from them rather than merely cite. Their compression-based measure gives us a metric in information units, which is comparable across formats of different lengths in a way string extraction is not — a direct answer to our worst confound (section 8). And their finding that memorization rises until capacity fills and then declines as generalization begins forces a control on our model-size sweep (section 6) and raises a question of its own (Unknown 9).

### The rest of the landscape

Three further lines of work bound the contribution:

- **Prose memorization.** Establishes the scaling relationships with duplication count, model size, and context length, and establishes deduplication as a mitigation. All on text.
- **Tabular data in pretrained models.** Detects whether public CSV datasets appear in existing models' pretraining corpora. Forensic rather than experimental: no controlled repetition, no from-scratch training, no comparison against prose.
- **Structured-domain canary studies.** A recent genomic language model study plants canaries at varying repetition rates and combines perplexity detection, canary extraction, and membership inference into one pipeline. This is the closest methodological template, and it demonstrates the niche for records is still open.

Nobody has held facts constant while varying serialization, under controlled repetition, in a model trained from scratch. That is the gap.

---

## 4. Why training from scratch is unavoidable

This is worth stating plainly because it is the project's main claim on a grader's attention. Every question above depends on knowing exactly how many times a sequence appeared in training. No pretrained model can supply that: its corpus is either undisclosed or too large to audit, and repetition counts can only be estimated. Fine-tuning does not help either, since the base model's pretraining contributions are unmeasurable.

The experiment therefore requires full control of the corpus, which requires training from scratch. The scale is modest by necessity and by design — small models train fast enough to run a proper matrix with seeds.

---

## 5. The dataset we construct

### Base layer

Roughly one billion tokens of ordinary English — a WikiText-103 or small OpenWebText slice — with a controlled fraction of naturally structured text mixed in so the planted records are not pure outliers. That fraction becomes a secondary experimental axis, per Unknown 8.

### Canary layer

Around 320 fully synthetic records, each a tuple of name, account identifier, city, and amount. Every value invented: generated names, fictional place names, identifiers on a reserved prefix that cannot collide with any real numbering scheme.

Each record is rendered in all four formats shown at the top, and inserted at a repetition count drawn from 1, 2, 4, 8, 16, 32, 64, 128. Roughly ten records per cell of the format-by-repetition grid.

A matched set of **unexposed canaries** is generated identically and never inserted. Their measured exposure is the null distribution — without it, a model producing a plausible-looking identifier cannot be distinguished from a model reproducing one it saw.

Total canary volume is roughly 300k tokens inside 1B, about 0.03% of the corpus: enough for statistics, too little to distort training.

> **The efficiency that makes this fit one semester.** The factorial lives in the corpus, not in the training runs. Every canary is an independent item, so a single corpus holds every combination of format, repetition count, and field type at once, and a single training run yields the entire curve across all of them. Separate runs are needed only for what changes globally: model size, random seed, and the deduplicated corpus variant.

---

## 6. Run matrix

| Axis | Values | Count |
|---|---|---|
| Model size | ~15M, ~50M, ~150M parameters | 3 |
| Capacity regime | one configuration clearly under capacity, one clearly over | 2 |
| Random seed | three seeds at the middle size, one elsewhere | 3 |
| Corpus variant | raw, deduplicated | 2 |
| Tokenizer | digit-splitting (primary), BPE-merged (secondary) | 2 |

Nine to twelve training runs total. Each fits inside a single-GPU eight-hour scheduling window with checkpoint-resume.

Capacity regime is varied by holding model size fixed and changing corpus size, so that tokens-per-parameter moves without confounding it with model capacity itself. Every run reports its tokens-per-parameter figure and its position relative to the ~3.6 bits-per-parameter capacity estimate, per Unknown 9.

Codebase is nanoGPT, deliberately. Novel code belongs in the canary generator and the evaluation harness, not in a hand-rolled transformer.

---

## 7. Measurements

- **Exposure.** Log-rank of the true secret among the candidate space. Structured secrets make this exactly computable — a formatted identifier has an enumerable candidate set, unlike an arbitrary prose span. This is a methodological advantage of the design, not an accident of it.
- **Bits stored about the record.** A compression-based measure, following Morris et al.: how many bits the model holds about a canary relative to a reference model that never saw it. This is the only one of our metrics denominated in information units rather than tokens or strings, which makes it the one that compares formats of unequal length fairly. We expect it to disagree with extraction rate in interesting places, and those disagreements are themselves results.
- **Extraction rate.** Given the canonical prefix, does greedy decoding emit the exact secret? Then the same under sampling at k attempts, which is the realistic attacker model.
- **Per-field extraction.** Scored separately for name, identifier, city, and amount. This is where the field hierarchy gets tested causally.
- **Memorization onset.** The training step at which a secret first becomes extractable, read off checkpoints that the scheduler's wall-clock limit forces us to save anyway.
- **Template versus slot loss.** Per-token loss decomposed by role, tracked across training.

---

## 8. Controls and confounds

The comparison is only valid if formats differ in serialization and nothing else. Four safeguards:

- **Shared fact tuples.** One invented record generates all four renderings, so information content is identical across formats by construction.
- **Token-length matching.** Prose is longer than CSV for the same facts, which is itself a candidate explanation for any gap. Three responses, in order of strength: match token count where possible; report the mismatch where it cannot be matched and control for it in the analysis; and report the bits-stored metric alongside extraction rate, since a measure in information units is not distorted by length the way a string-extraction rate is.
- **Capacity regime reported, not assumed.** Every run reports tokens-per-parameter and where it sits relative to the capacity estimate. Since memorization behaviour changes qualitatively across that boundary, a size comparison that ignores it is measuring the wrong thing.
- **Unexposed controls.** As above. Non-negotiable.
- **Held-out loss curves.** Reported so a reader can verify the models are not simply overfitting a small corpus. Training stays near one epoch, or epochs become an explicit axis.

---

## 9. Compute

A 50M-parameter model on 1B tokens in bf16 with flash attention finishes in roughly three hours on a single A100-80GB. That sits inside the general GPU partition's eight-hour ceiling, with four such jobs permitted concurrently, so the full matrix is a few days of wall clock. No elevated partition access is required for the science.

Multi-GPU training would be useful practice and nothing more. It is not on the critical path and should not gate the project. Mixed precision, gradient accumulation, and checkpoint-resume across wall-clock limits are all learned on one GPU regardless.

---

## 10. Schedule

| By | State |
|---|---|
| Early October | nanoGPT running; tokenizer fixed; canary generator emitting all four formats from shared tuples; one tiny model trained end to end with ~40 canaries to prove the pipeline |
| 21 October | Paper presentation slot — Morris et al. is the natural choice, since presenting it forces us through the compression metric we intend to implement and the capacity dynamics we have to control for. Separately, by this date: full canary suite, one model size, exposure and extraction curves across all formats and repetition counts. |
| November | Model size sweep; capacity-regime runs; seeds; per-field breakdown; tokenizer comparison |
| Early December | Deduplication ablation; memorization-onset analysis; cross-format extraction; bits-versus-extraction comparison; writeup |
| 16 December | Final presentation, repo, and reproducible plots |

---

## 11. What gets reported if the headline result is null

If records and prose memorize at indistinguishable rates, that is a publishable finding and the project does not collapse, because five independent sub-results survive:

- The deduplication result stands on its own and is the most practically useful piece.
- The field hierarchy — whichever way it falls — is a causal test of an observational claim.
- The tokenizer effect is orthogonal to format entirely.
- The loss-versus-extraction gap speaks to whether membership inference and extraction measure the same thing, and the bits-versus-extraction comparison does the same for the compression metric.
- The capacity-regime result (Unknown 9) answers whether the standard "train on more data" mitigation protects structured records, independently of whether records and prose differ at fixed scale.

Designing for multiple independent findings is the main defense against a null headline, and it is deliberate.

---

## 12. Ethics

Every planted record is fully synthetic: invented names, fictional cities, identifiers on a reserved prefix, amounts with no referent. Nothing resembling real account data enters any corpus at any point. This is stated explicitly in the writeup — for a project whose motivation is personal data in training corpora, demonstrating that the handling was considered is part of the work rather than a footnote to it.

---

## 13. Reading list

1. Morris et al., *How much do language models memorize?*, arXiv 2505.24832, 2025. **The primary methodological reference.** Compression-based definition of memorization, capacity at ~3.6 bits per parameter, hundreds of models from 500K to 1.5B parameters, and the capacity-saturation dynamic that drives Unknown 9. Read first.
2. Carlini et al., *The Secret Sharer: Evaluating and Testing Unintended Memorization in Neural Networks*, 2019. Origin of canary injection and the exposure metric.
3. Carlini et al., *Quantifying Memorization Across Neural Language Models*, 2022. Scaling with duplication, model size, and context length.
4. Lee et al. and Kandpal et al., on deduplicating training data as privacy mitigation, 2022. The baseline our Unknown 3 tests.
5. Tirumala et al., *Memorization Without Overfitting*, 2022. Memorization dynamics during training, including differences across token types.
6. Anil et al., *PaLM 2 Technical Report*, 2023, section on memorization. Canary design at repetition tiers, and the outlier-versus-in-distribution tension.
7. Bordt et al., *Elephants Never Forget: Memorization and Learning of Tabular Data in Large Language Models*, arXiv 2404.06209. Closest work on tabular data; forensic rather than controlled.
8. *Hierarchical Memorization in Large Language Models: Evidence from Citation Generation*, arXiv 2511.08877. The field-level hierarchy result that motivates Unknown 2.
9. *Quantifying Memorization and Privacy Risks in Genomic Language Models*, arXiv 2603.08913. Methodological template for canary studies in a structured domain.
10. *Undesirable Memorization in Large Language Models: A Survey*, arXiv 2410.02650. Orientation and terminology.

Verify every identifier and year against the source before any official submission. Several entries here are cited from recall rather than from a fetched record.

---

# Appendix — Anticipated questions

## Where is the generative AI in this?

The project trains autoregressive language models from scratch — generative models in the strict sense, learning a probability distribution over sequences and sampling from it. Memorization is not a side topic in generative modeling; it is the question of whether the model learned a distribution or built a lookup table. This measures where on that spectrum a model sits and what properties of the data move it.

The one-line version: *the deliverable is a generative model I trained, and the measurement is about what that model's distribution actually contains — memorized samples or learned structure. The privacy framing is the motivation, not the method.*

## Why not fine-tune a pretrained model instead of training from scratch?

Because that loses the only thing that makes the measurement valid — knowing exact repetition counts. A pretrained model's corpus is undisclosed and unauditable, so any memorization observed could come from pretraining rather than the injection. Control over the corpus *is* the experiment.

## Your models are 50M parameters. Why should I believe this says anything about real LLMs?

It establishes a mechanism and a direction, not a magnitude. Three model sizes give a trend, and the writeup states explicitly that it cannot extrapolate to 7B. The format and field-type effects are properties of the data, so they should transfer in direction even if thresholds shift.

## Didn't Morris et al. already answer this?

They answered the opposite question. They measured how much a model *can* store — capacity, in bits per parameter — and to isolate it they trained on uniformly random tokens, deliberately removing all structure so generalization was impossible. Structure is our independent variable. They removed the thing we study, on purpose, because for their question it was noise. They never vary serialization, never look at field-level differences within a record, and never test deduplication. We use their compression metric and their capacity finding; we are not repeating their experiment.

## Isn't this just the Secret Sharer paper redone?

Same method, different variable. Secret Sharer introduced canary injection and applied it to prose sequences. This holds the facts constant and varies the serialization, which nobody has done. The method being established is a feature — it does not ask a reader to trust a new metric.

## If your identifiers are random, there's no pattern to learn. Isn't memorization the only way to reproduce them?

Yes, and that is precisely why they work as a probe. A random value cannot be inferred from structure, so exact reproduction is proof of memorization rather than generalization. That logic is what the whole canary methodology rests on.

## How do you distinguish memorization from lucky guessing?

Unexposed control canaries — generated identically, never inserted. Their exposure gives the null distribution, so the claim becomes: the model does this much better on seen records than on statistically identical unseen ones.

## Your canaries are outliers in the corpus. Doesn't that inflate memorization?

Probably somewhat, and it is treated as a variable rather than ignored. The amount of naturally structured text in the base corpus varies, so it is possible to see how much of the format effect is novelty versus structure. The canary-design literature flags exactly this tension.

## Prose is longer than a CSV row for the same facts. Isn't your comparison confounded by length?

Yes, and it is the main confound. Token count is matched where possible and the mismatch reported where it is not, then controlled for in the analysis. Digit tokenization is also fixed so numeric secrets have identical token structure across all four formats.

## What if you find no difference between formats?

Four independent sub-results still stand: the deduplication test, the per-field hierarchy, the tokenizer effect, and whether loss-based detection fires before extraction succeeds. The design deliberately carries multiple findings so a null headline does not empty the project.

## Deduplication is already known to reduce memorization. What's new?

It is known for text. Records sharing a template are not near-duplicates by the similarity measures dedup pipelines use — the values differ in exactly the part that matters. Whether dedup catches them at all, and at what threshold the behaviour flips, is not documented.

## How is this different from the tabular memorization paper?

That work probes existing chat models to detect whether public CSV datasets were in their pretraining data. It is forensic — no controlled repetition, no from-scratch training, no prose comparison. This is experimental.

## Why those four formats?

They cover the serializations that actually appear in enterprise corpora: prose in documents, key-value in logs, JSON in APIs, CSV in exports. Each also varies one thing — delimiter type, key presence, verbosity — so the comparison is interpretable rather than arbitrary.

## Can you finish this in a semester?

Yes, because the factorial lives in the corpus rather than the run matrix. One corpus holds every format-by-repetition combination at once, so a single training run produces the whole curve. That is nine to twelve runs total, each about three hours on one GPU.

## What's your compute?

One A100 at a time on the university cluster, within the eight-hour scheduling window, four jobs concurrently. The whole matrix is a few days of wall clock. No elevated partition access needed.

## How do you handle run-to-run variance?

Three seeds at the middle model size, bootstrap confidence intervals over canaries, and paired comparisons since all formats see the same underlying facts. Paired testing gives substantially more power than comparing group means.

## Are you using real personal data?

No. Every record is fully synthetic — invented names, fictional cities, identifiers on a reserved prefix that cannot collide with any real scheme. Nothing resembling real account data enters any corpus.
