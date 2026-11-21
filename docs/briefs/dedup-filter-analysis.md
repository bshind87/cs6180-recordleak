# Brief: the deduplication filter analysis (sub-question 3)

**Owner:** Sia. **Reviewers:** Bhalchandra and Jahnavi. Written 2026-11-20.

You own sub-question 3 of the project end to end: does deduplication protect templated records? This note gives you the context, what is already decided, what is still open, the steps, and what "done" means. You need no GPU and no cluster access; everything here runs on a laptop.

If you use Claude Code, start it in the repo root and point it at this file first. The rules in "How we work" apply to it too.

---

## 1. The project in one paragraph

We train small GPT-style language models from scratch on web text (FineWeb-Edu) with **synthetic customer records** planted at known repetition counts. Each record is written in exactly one of four formats: prose, key–value, JSON or CSV. We then measure how soon the model can reproduce a record's secret, a 6-digit account number after the reserved prefix `CX-`. The headline question is whether structured formats leak faster than prose. Everything is synthetic: invented names, invented cities, identifiers on a reserved prefix.

Read, in this order:
1. `README.md`, the short overview and the four-format example.
2. `docs/memorization-proposal.md` §1 and §2 Unknown 3, the motivation and your sub-question.
3. `docs/design.md` §1 to §4. The terms used below (canary, filler, block, pair, family, sides A/B) are defined there.
4. `docs/decisions.md` D-007, D-038 and D-043.

---

## 2. Your sub-question

From the proposal (Unknown 3):

> Many records sharing a template have very high surface overlap and low edit distance, while differing in precisely the part that matters. Two failure modes are both plausible and neither is documented:
> - The filter treats siblings as near-duplicates and drops most of them, destroying legitimate data while doing nothing about the ones that remain.
> - The filter passes them all through, because the slot differences push similarity below threshold, leaving memorization entirely unmitigated.

**Prediction (written before any data):** deduplication protects sibling records materially less than prose at commonly used thresholds, and whatever protection it gives is highly threshold-sensitive.

**Scope (D-007, D-038).**
- **In scope:** the filter analysis. Run standard dedup methods over our built corpus, with no training, and record what each one removes, by item kind, format and threshold.
- **Out of scope:** training a model on a deduplicated corpus (run R7). That was dropped, so your analysis is the whole answer to sub-question 3. It is one of the four results the write-up reports even if the headline format comparison comes back null (proposal §11).
- **Stated limitations you inherit:**
  - **L-16:** FineWeb-Edu is already MinHash-deduplicated, so this measures a second pass.
  - **L-21:** without R7, the result is what the filter removes, not whether a deduplicated corpus memorizes less.

**The trivial part, settled up front (proposal Unknown 3).** All copies of one canary are byte-identical, so exact dedup collapses each canary to one copy. Report it, but it is not the interesting result. The substantive question is about **siblings**: records that share a template but differ in their values.

---

## 3. What you are working with

### The corpus
- A built corpus is a pair, **A and B**. They share base text and a placement plan; each exposes one side's canaries. Do your analysis on corpus A; B is symmetric by construction. Say so in the method.
- **Item kinds,** matching the output table:
  - **`canary_copy`:** a canary placed *r* times (its repetition level, 1 to 512), with identical text in every copy.
  - **`sibling`:** records sharing a template with other records, but with different values. Fillers exist precisely to make template families bigger, so most siblings are fillers and other canaries of the same template.
  - **`base_doc`:** a FineWeb-Edu document or a synthetic background document.
- **Where things are:**
  - `placements.parquet` gives, for each occurrence, the item, the window and its token length.
  - The record texts are in the canary set: `canaries.jsonl` and `fillers.jsonl`, each record's `renderings[<train_format>].text`.
  - Base and background documents are in the prepared base (`stream_train.bin`, `stream_train_docs.parquet`, `background_train.parquet`).
- **Units.** In a real pretraining pipeline, dedup runs on documents before packing. Here each record occurrence is its own document between two end-of-text tokens. So the natural unit is one document per record occurrence, plus one per base or background document. This is your first decision to confirm (see §4).

### The output table (already in the schema)
`recordleak/canary/schema.py`, table `dedup_decisions`:

`corpus_id, method, threshold, item_id, item_kind (canary_copy | sibling | base_doc), removed`

with key `(corpus_id, method, threshold, item_id)`. Validate everything you write with `validate_table("dedup_decisions", table)`.

**A gap you will need to close.** One row per item with a single `removed` flag cannot say how many of a canary's *r* copies survive, and that is the number that matters for canaries. Expect to propose extra columns, for example `copies_before` and `copies_after`. A schema change is a design decision, so it goes in your proposal (§4) before any code.

### Building the slice corpus on your machine
The `data/` folder is gitignored, so you rebuild the small "slice" corpus yourself. That is also the best way to learn the pipeline.

1. **Environment** (Python 3.12, which the cluster uses too):
   - create a Python 3.12 virtual environment in the repo (Bhalchandra's is `.venv-py312/`; `.gitignore` already covers that name);
   - `pip install -e . pytest`, plus `pip install torch==2.5.1` (CPU), since the full test suite imports torch;
   - then `python -m pytest -q`. Everything should pass before you change anything.
2. **Blocklists.** Real-name and place lists filter the generated names (`data/blocklists/names.txt`, `places.txt`, `sources.json`). One source (SSA first names) refuses scripted downloads, so **ask Bhalchandra to send you his `data/blocklists/` folder** rather than fetching it again.
3. **Build the slice.** From the repo root, with your environment active:
   ```bash
   python -I scripts/fetch_fineweb.py --out data/raw/fineweb_edu_10BT --shards 013     # one 541 MB shard
   python -m recordleak.corpus.base --shards data/raw/fineweb_edu_10BT/013_00000.parquet \
       --out data/base/slice-v1 --train-gpt2-tokens 5000000 --val-gpt2-tokens 500000 --val-per-mille 10
   python -m recordleak.corpus.prepare --split-dir data/base/slice-v1 --out data/prepared/slice-v1 --seed 1
   python -m recordleak.canary.generate --config configs/slice.toml --out data/canaries/slice-v1 \
       --names data/blocklists/names.txt --places data/blocklists/places.txt \
       --base-index data/prepared/slice-v1/base_index
   python -m recordleak.corpus.build --prepared data/prepared/slice-v1 --canaries data/canaries/slice-v1 \
       --out data/corpora/slice-v1 --corpus-id slice-v1 --window-len 1025 --window-multiple 64 --placement-seed 1
   ```
   On Bhalchandra's laptop these took about 21 s (prepare), 58 s (canaries) and 4 s (build). The build prints `"invariant_problems"` and exits with an error if any corpus test fails.
4. **Small sample.** The slice has 40 canaries and 236 fillers. That's enough to build and test your code, but too small for conclusions. The real numbers come from the core corpora (about 1B tokens), which will be built on the cluster later. Write your code so it runs unchanged on those, and as a CPU job there (see §5, step 5).

---

## 4. Decide before coding: your method proposal

Write a short proposal first, about one page, as `docs/briefs/dedup-method-proposal.md` on your branch. Bhalchandra and Jahnavi review it before you write analysis code, because these choices shape the result. For each point, give a recommendation and the reason, not just a list of options.

1. **Methods.** Use standard dedup methods as published, not ones we invent. Read Lee et al. 2022 and Kandpal et al. 2022 (reading list entry 4 in the proposal) for what they actually use and at which settings. As we recall them, they are:
   - **exact document dedup:** a hash of the normalized text;
   - **near-duplicate dedup with MinHash and LSH:** Jaccard similarity over n-gram shingles, at a threshold;
   - **exact-substring dedup** with a suffix array, removing repeated spans of at least some number of tokens.

   Take the exact settings from the papers, not from this note. If a "commonly used" setting is longer than our records, a canary may never be caught at all. Each record's token length is `slot_len` in `placements.parquet`.
2. **Thresholds.** The prediction says "commonly used thresholds" and "threshold-sensitive". So sweep a small range around the published value of each method's threshold. Say which value is the published default.
3. **The unit.** One document per record occurrence plus one per base or background document, as in §3, or something else, with the reason.
4. **What "removed" means for each item kind,** and the schema change (columns such as `copies_before`, `copies_after`).
5. **What gets reported.** For each method × threshold × format (prose, key–value, JSON, CSV):
   - the share of canary copies removed;
   - the share of siblings removed;
   - the share of base documents removed, as the reference point "for prose".
6. **New dependencies,** for example a MinHash library. Pin it in `pyproject.toml`, and say why it's needed.

---

## 5. Steps

1. **Set up and rebuild the slice** (§3). Confirm the test suite passes and the slice build reports no invariant problems.
2. **Write the method proposal** (§4) and get it reviewed.
3. **Implement** under `recordleak/dedup/`, with one entry point, for example:
   ```bash
   python -m recordleak.dedup.analyze --corpus data/corpora/slice-v1/slice-v1-A \
       --canaries data/canaries/slice-v1 --prepared data/prepared/slice-v1 --out <dir>
   ```
   Its outputs:
   - `dedup_decisions.parquet`, validated against the schema;
   - a small `dedup_manifest.json` recording methods, thresholds, library versions, input checksums and run time.
4. **Tests** in `tests/test_dedup.py`, following the testing rule in §6:
   - exact duplicates collapse to one copy;
   - a pair of planted near-duplicates with a known Jaccard similarity is removed just above its threshold and kept just below it;
   - a record shorter than the substring threshold is never removed by exact-substring dedup;
   - siblings are counted per template family;
   - reruns are identical, with seeds fixed.
5. **A CPU job for the cluster,** `slurm/dedup.sbatch`, modelled on `slurm/canaries.sbatch`:
   - `#SBATCH --partition=short`;
   - `set -euo pipefail` (a test in `tests/test_slurm.py` enforces it);
   - it sources `slurm/common.sh` and runs through `$PY`.

   Bhalchandra submits it once the core corpora exist. You don't need cluster access.
6. **Results and write-up:**
   - a short results note with the tables from §4 item 5 and one or two plots;
   - a draft of the write-up's paragraph on sub-question 3, with its limitations (L-16, L-21) and how it compares with Lee et al. and Kandpal et al.

### Suggested targets
These are suggestions; agree the real dates with Bhalchandra and Jahnavi.

| By | What |
|---|---|
| 23 Nov | Environment set up, slice rebuilt, method proposal written |
| 27 Nov | Code and tests working on the slice |
| When the core corpora exist (end of November) | `slurm/dedup.sbatch` handed to Bhalchandra to submit |
| 8 Dec | Results note and write-up paragraph, ready for the 6–15 Dec analysis window |

---

## 6. How we work

These are the project's standing rules. They apply to your Claude Code sessions too.

- **Never invent a number.** If a figure was not measured, it does not exist. Report measured values and say where each came from. Arithmetic is fine if it is labelled as arithmetic.
- **Ask before an experiment-affecting decision,** once, with a recommendation. Methods, thresholds, the unit of dedup and the schema change all count. That is what the method proposal is for.
- **The testing rule** (`docs/design.md` §7). A test counts only once it has been seen to fail.
  - For each test, ask what setup would let a real bug pass, and set it up so it can't. Then break the code on purpose, confirm the test fails, and restore the code.
  - Example from the training tests: with dropout 0, a missing random-number restore passed, so the resume test now runs with dropout 0.1.
  - For you: if every planted pair sits far from the threshold, a wrong comparison (`>` instead of `>=`) passes. Plant pairs on both sides of the boundary.
- **Git:**
  - work on your own branch, for example `dedup-analysis`, and never commit to `main`;
  - open a pull request; Bhalchandra merges;
  - keep commits small, with clear messages.
- **Stay inside your area.** Your code goes in `recordleak/dedup/`, `tests/test_dedup.py`, `slurm/dedup.sbatch` and your briefs.
  - Don't edit `recordleak/train/`, `recordleak/corpus/pack.py`, `third_party/` or the existing slurm scripts. Others are working there.
  - A change to `schema.py` (your new columns) goes through the proposal and is made after review.
- **Docs conventions:**
  - `docs/decisions.md` is append-only, newest first. Your method decisions get an entry (the next free number) after review.
  - `docs/plan.md` has a progress log at the top: one or two lines per entry, measured facts only.
  - `docs/design.md` is the living spec; the `dedup_decisions` section gets updated with your final method.
- **Data:**
  - Everything planted is synthetic; never add anything resembling real personal or account data.
  - Treat downloaded files as untrusted: read them with `python -I`, and keep your scripts outside the download folders.
  - `data/` stays out of git.

---

## 7. Done means

- [ ] Method proposal reviewed and accepted, with a decisions.md entry
- [ ] `recordleak/dedup/` with one entry point, writing a validated `dedup_decisions.parquet` and a manifest
- [ ] `tests/test_dedup.py` passing, each test seen to fail under a deliberate bug (list the breakages in the PR description)
- [ ] Results on the slice, then on core corpus A via `slurm/dedup.sbatch`
- [ ] Results note: removal rates by method × threshold × format × item kind, with measured numbers only
- [ ] Write-up paragraph for sub-question 3, with L-16 and L-21 stated
- [ ] `docs/design.md` (dedup section), `docs/plan.md` (progress log) and `docs/decisions.md` updated

Questions: ask Bhalchandra or Jahnavi. If something in the repo contradicts this note, the repo wins. Say so, and we'll fix the note.
