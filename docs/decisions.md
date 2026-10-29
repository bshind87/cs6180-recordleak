# Decisions

Append-only, newest first. Never change what a past entry decided. If a decision is reversed, add a new entry that names the one it supersedes. The only permitted edit to a past entry is correcting a citation or a factual slip, made in its own commit. The current spec lives in [design.md](design.md); this file records why it looks the way it does.

"Review" refers to the design review of 2026-10-29. Each entry restates the review point it cites, so the entry makes sense on its own.

Plain section references (§) are to the current [proposal](memorization-proposal.md), revision 3, re-checked on 2026-10-29. Where an entry cites text that a later revision removed, the reference names its revision:
- "rev 1" is the 2026-09-29 draft (commit `afb84a3`).
- "rev 2" is commit `7dd163c`.

Revision 3 has 14 sections: limitations are §13 and the reading list is §14.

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

**Driven by.** Review point 1. §4 (exact repetition counts are the premise); §9 and the 8-hour Slurm limit.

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
