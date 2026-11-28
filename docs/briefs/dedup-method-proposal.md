# Dedup method proposal (records-only filter analysis)

For review before any code (brief: `docs/briefs/dedup-filter-analysis.md` §4). Written 2026-11-27, after the decision
to do the records-only analysis ourselves. Settings are taken from the papers' text, with sections; where a detail came
only from a summary of an appendix, it is marked and not used.

## What it answers

Does standard deduplication remove a canary's repeated copies, and does it remove its siblings, the other records
sharing its template? The second matters more now: family size is the paper's headline, so a filter that removes
siblings would weaken the very interference that protects records. Prediction, written before any data (proposal
Unknown 3): dedup protects sibling records materially less than prose at commonly used thresholds, and is highly
threshold-sensitive.

## Data

- **Records:** corpus A (`core-v2-A`): 158,896 placements, 124,464 canary copies and 34,432 fillers, 37,408 distinct
  records. Read in place from the copy-off (`hpc_data_backup/canaries/core-v3/{canaries,fillers,templates}.jsonl`,
  `hpc_data_backup/corpora/core-v2/core-v2-A/placements.parquet`). Corpus B is symmetric by construction.
- **Unit:** one document per record occurrence, each record's training-format text, as it sits between two
  end-of-text tokens in the corpus.
- **Base reference ("prose"):** FineWeb-Edu shard 013 (182,101 documents), which is **not** part of the core base
  (shards 000 to 002): a sample of the same source. Near-duplicate removal rates grow with corpus size, so a
  single-shard sample understates them; the paper says so.

## Methods and settings

1. **Exact document dedup:** byte-identical text, one copy kept. Every copy of a canary is identical, so this collapses
   each canary to one copy by construction; reported for completeness.
2. **NearDup** (Lee et al. 2021, §4.2): word 5-grams over whitespace tokens; MinHash signature of 9,000 hashes, banded
   with b = 20 and r = 450 in the paper's formula, Pr = 1 − (1 − s^b)^r; candidate pairs confirmed if their edit
   similarity, 1 − EditDistance/max length over token sequences, is greater than 0.8; duplicates clustered by
   connected components, one document kept per cluster. Edit similarity is computed over **our** BPE tokens; theirs was
   a different tokenizer (a stated deviation).
   - **The published banding only proposes near-identical pairs:** by the formula, a pair with shingle similarity 0.8
     becomes a candidate 99.5% of the time, 0.7 30%, 0.6 1.6%, 0.5 0.04%. So sweeping only the edit-similarity
     threshold below 0.8 would mislead: pairs below about 0.7 are never compared.
   - **So two reports:** (a) NearDup exactly as published; (b) a sensitivity sweep that computes the exact shingle
     similarity and edit similarity of every pair of records within a template family (siblings across templates
     share no template text), and reports what a threshold of 0.5, 0.6, 0.7, 0.8 or 0.9 would remove if every pair
     were compared. Largest family 2,048 records, about 2.1 million pairs; 12 large families: feasible.
3. **ExactSubstr** (Lee et al. §4.1): repeated spans of at least 50 tokens removed (§4.1.2, "a threshold length of 50
   BPE tokens for all experiments"). **Records only, optional:** every document is one record, so a span cannot cross
   records, and a record shorter than 50 tokens can never be caught. 60.5% of placements are under 50 tokens (an upper
   bound on record length: a slot is padded to its pair's longer record). *Note added 2026-11-27: the analysis
   measured each record's own token length instead, giving 63.0% (100,133 of 158,896 placements; F8, dedup.json). The two
   are different quantities, and 60.5% is a lower bound on the measured fraction; 63.0% is the figure reported.* **Not run on base text** (decided:
   1.1 billion tokens would need Lee et al.'s released tool, for a number we would caveat).

Kandpal et al. (2022, §2, §5) use exact duplication only, with character spans of 100 (and 400) characters for their
analysis, and evaluate Lee et al.'s ExactSubstr model (50 BPE tokens); nothing further to adopt.

## What is reported

For each method × threshold, by format and family size:
- **canary copies:** copies before (the repetition level) and after; the share of canaries left with 1 copy;
- **siblings:** distinct records per template family before and after, so the effective family size after dedup;
- **base reference:** the share of shard-013 documents removed by exact and NearDup (published settings).

No new extraction is measured: what dedup does to memorization would need a model trained on the deduplicated
corpus (R7, dropped; L-21). A sentence may connect a measured removal to the measured family-size effect only as
an inference, labelled as such.

## Outputs, schema, dependencies

- `recordleak/analysis/dedup.py`, one entry point; outputs under `data/analysis/dedup/`: a per-document decisions
  parquet, a summary JSON, a manifest (settings, library versions, input checksums, run time).
- **No schema change.** The `dedup_decisions` table has no consumer; its single `removed` flag cannot hold copies
  before and after. The per-document parquet carries `copies_before` and `copies_after` and is an analysis output,
  outside `schema.TABLES`. Recorded in design.md.
- **Dependencies:** `datasketch` (MinHash and LSH; pinned in the `analysis` extra); `rapidfuzz` (already a project
  dependency) for edit distance over token lists.
- **Tests,** each seen to fail under a deliberate bug: exact copies collapse to one; a planted pair just above and
  just below an edit-similarity threshold is removed and kept; a record under 50 tokens is never touched by
  ExactSubstr; siblings are counted per family; reruns are identical with fixed seeds.

## Limitations carried into the paper

L-16 (FineWeb-Edu is already MinHash-deduplicated, so this is a second pass), L-21 (what the filter removes, not
whether a deduplicated corpus memorizes less), the tokenizer deviation, and the shard-sample understatement.

## Time

About half a day: code and tests about three hours, the run minutes (the within-family sweep the longest), the
results paragraph an hour.
