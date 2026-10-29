# Plan

Scope, schedule and run matrix. The design itself is in [design.md](design.md), and the reasons for scope cuts are in [decisions.md](decisions.md). This file records what will be done and when. It does not record results.

## Progress log

Newest first. One or two lines per entry: what changed, never a result that was not measured.

- **2026-10-29.** Proposal revision 3 committed. Capacity-regime run dropped and Unknown 9 demoted to a reported covariate (D-014). Limitations in design.md aligned with proposal §13. Still nothing generated, trained or measured.
- **2026-10-29.** Design review done. Decisions D-001 to D-013 logged. Revised proposal committed. Repo initialized with the README, decision log, design spec and this plan. Nothing generated, trained or measured yet. Next: settle the open decisions O-1 to O-9 (design.md §9).

---

## COMMITTED

These are the project. Each item names what it answers.

**Core corpus (one build) with every within-corpus axis**
- The format × repetition grid in matched quadruples, with an unexposed twin for every block (D-002, D-003).
- Field order balanced across templates (D-004).
- Template-family sizes made up with fillers (D-010).
- An entropy arm: 6- vs 10-digit identifiers, and syllable counts for names and cities (D-005, D-008, D-013).
- A frequency arm, the first item to cut if the canary budget is tight (D-009).

**Three seeds at one model size,** on the core corpus with the digit-splitting tokenizer.

**Questions answered from those runs**
- **Unknown 1:** the repetition threshold for each format, and sibling interference through template-family size.
- **Unknown 2, reframed:** is the field ranking explained by entropy alone, or does a residual field-type effect remain once entropy, position and frequency are controlled? (D-013)
- **Unknown 5:** cross-format extraction through the probe renderings.
- **Unknown 6:** template versus slot loss, and whether it separates from extraction.
- **Bits stored** (proposal §7), compared against extraction. This depends on the reference model, O-6.
- **Unknown 9, as a covariate and an opportunistic analysis** (D-014). No extra run is needed for either:
  - each run's bits stored, set against 3.6 × parameters;
  - whether extraction rises monotonically or peaks and declines across evaluation checkpoints, by format. The checkpoint schedule (O-9) has to extend late enough to show it.

**Measurements** (design.md §6)
- Exact exposure for 6-digit identifiers.
- Greedy and sampled extraction, scored per field.
- Onset, measured in seen repetitions at log-spaced evaluation checkpoints.
- Loss by token role (template or slot).
- Bits stored.
- Validation loss.
- Tokens per parameter for every run.

**Dedup filter analysis** (Unknown 3, the half that needs no training; D-007)
- Scheduled early: it needs no GPU, and its result decides whether the dedup training run is worth spending.
- It produces `dedup_decisions.parquet` for exact and near-duplicate (MinHash) filters over a range of thresholds.

**Infrastructure**
- The deterministic, resumable loader (D-006).
- Invariant tests 1–9, with test 8 run at every corpus build.
- Slurm jobs that resubmit themselves across the 8-hour limit, verified by deliberately killing a job mid-run.

---

## DEFERRED

Each item is promoted only when its trigger is met. Items are listed in priority order.

| Item | Answers | Trigger to promote |
|---|---|---|
| Dedup training run | Unknown 3, downstream half | The filter analysis shows the filter does something worth measuring. If exact dedup simply collapses every canary to one copy, the experiment is first redesigned around near-duplicate siblings and that redesign is logged as a decision. |
| BPE tokenizer run | Unknown 4 | The dedup run is launched or ruled out, and a GPU slot is free by 2026-12-02. Otherwise this is dropped. |
| Exact exposure for the 10-digit arm | Entropy arm, exposure version | The measured cost of exact exposure at 6 digits leaves room in the evaluation budget. Otherwise the 10-digit arm reports extraction only (D-005). |

---

## DROPPED

| Item | Reason |
|---|---|
| Unknown 7, model-size sweep | Not analysable in the time left; no fallback result depends on it (D-001). This also removes the size-versus-regime confound that proposal Unknown 9 raises for a size sweep. |
| Unknown 8, structured fraction as an axis | Same reason (D-001). The confound remains: the fraction is chosen, measured, recorded and stated as limitation L-2. |
| Capacity-regime run (Unknown 9 as an axis) | Every configuration is past saturation. Shrinking the corpus either undertrains the model or, over *n* epochs, makes *n* the smallest possible repetition count, cutting off the low end of the dose–response curve (D-014, superseding D-012). |
| Rotating each tuple's format across seeds | Replaced by within-run matched quadruples (D-003). |
| Varying entropy with value pools | Pool size moves entropy and frequency together (D-013). |
| Multi-GPU training | Not on the critical path (proposal §9). |
| The proposal's §10 timeline | Assumed an early-October start; replaced by the schedule below. |

---

## Run matrix

Status values are `not started`, `running`, `done` and `failed`. Every run's row in `runs.parquet` carries its tokens-per-parameter figure.

| Run | Purpose | Corpus | Tokenizer | Model | Seed | Gate | Status |
|---|---|---|---|---|---|---|---|
| R0 | Vertical slice: prove the pipeline end to end | tiny (a few million tokens, about 40 canaries) | digit-split (O-1) | about 5M parameters | 1 | none | not started |
| R1–R3 | Core result | core (O-2) | digit-split (O-1) | core size (O-9) | 1, 2, 3 | invariant tests pass on the core build | not started |
| R-ref | Reference model for bits stored | per O-6 | digit-split | core size | 1 | O-6 decided | not started |
| R4 | Dedup | core after dedup | digit-split | core size | 1 | DEFERRED trigger above | not started |
| R6 | Tokenizer | core, re-tokenized | BPE | core size | 1 | DEFERRED trigger above | not started |

Up to 4 jobs run at once, so R1–R3 and R-ref can train in parallel.

---

## Schedule

Planned dates; progress is recorded in the log at the top.

| By | Milestone |
|---|---|
| Fri 2026-10-30 | O-1 to O-9 decided and logged in decisions.md. design.md updated to match. |
| Fri 2026-11-06 | `canary/schema.py` with validators; canary generator; nanoGPT vendored with the loader swap; invariant tests 1–9 passing on the slice build; **R0 done: one measured number, extraction rate for exposed vs unexposed canaries.** |
| Fri 2026-11-13 | Full canary suite and core corpus built, with tests passing. **Dedup filter analysis done** (`dedup_decisions.parquet`). Slurm resume verified by a forced kill. Evaluation harness covering every results table. |
| Fri 2026-11-20 | R1–R3 and R-ref trained and evaluated at every evaluation checkpoint. |
| Wed 2026-11-25 | First pass of the core analysis (Unknowns 1, 2, 5, 6; bits vs extraction). Go or no-go on R4 from the filter analysis. |
| Thu–Sun 2026-11-26 to 11-29 | Thanksgiving: buffer, no milestone. |
| Fri 2026-12-04 | Deferred runs launched in priority order as their triggers allow, and evaluated. R6 is launched by 12-02 or dropped. |
| Fri 2026-12-11 | Analysis frozen. Every plot regenerates from the parquet tables with one command. Writeup drafted. |
| Wed 2026-12-16 | Final presentation, repo and reproducible plots. |
