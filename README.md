# recordleak

Do structured records memorize faster than prose?

This project trains small GPT-style language models from scratch on a corpus that contains fully synthetic personal records. The records are planted at controlled repetition counts. Each fact tuple is written in exactly one of four serializations, and the project measures how soon the model can reproduce the record's secret span verbatim. Training from scratch is the only way to know exactly how often each record was seen, and that count is the whole experiment. The motivation, prior work and predictions are in the [proposal](docs/memorization-proposal.md); the results are in [findings.md](docs/findings.md).

**Headline result:** records leak by template family, not by format. At a matched repetition count, a record whose template is shared by 2,048 siblings has about 3% of the odds of extraction of one whose template is rare. Format, the pre-specified comparison, is not established (findings F1 and F4).

## One fact tuple, four ways

These values were invented for this README; they are not generator output. The secret span is the six digits after the reserved `CX-` prefix.

| Format | Rendering |
|---|---|
| Prose | `Seravin Tolquadde of Vemmoraith holds account CX-482913 with a balance of 482107.` |
| Key–value | `Name: Seravin Tolquadde`<br>`City: Vemmoraith`<br>`Account ID: CX-482913`<br>`Balance: 482107` |
| JSON | `{"name":"Seravin Tolquadde","city":"Vemmoraith","account_id":"CX-482913","balance":482107}` |
| CSV | `Seravin Tolquadde,Vemmoraith,CX-482913,482107` |

In the experiment itself, no tuple is shown to the model in more than one format. The other three renderings are used only as probes. See [design.md](docs/design.md) for why.

## Status

As of 2026-12-09:
- **Done:**
  - six core runs (3 seeds × corpora A and B, R1 to R6) and one control run on a second learning-rate schedule (CTL-decay50), all trained and evaluated on the Explorer cluster;
  - the run data copied off the cluster and verified by checksum (453 files, 32.5 GB);
  - the analysis, with every number in the paper and on the poster traced to the code and output file that produced it (the table below).
- **Every finding has a final status** in [findings.md](docs/findings.md).
- **Poster:** done (`docs/writeup/recordleak-poster.pdf`, 36 × 24 in), poster #14 at the 2026-12-16 session.
- **Paper:** being finalised (`docs/writeup/recordleak-paper.docx`); due 2026-12-18. Passages still to review are highlighted in yellow.
- **Planned but not computed:** exposure, bits stored and role loss, and cross-format probing (L-32 in [design.md](docs/design.md) §8). The evaluation is greedy extraction and the secret's log-likelihood only.

The progress log in [plan.md](docs/plan.md) records what was measured and when.

## Platform

**Linux or macOS.** The training-resume tests send `SIGKILL`, and the Slurm and copy-off scripts are bash, so neither runs on Windows. The cluster runs Python 3.12.

## Setup

Two virtual environments, kept apart on purpose:

```bash
# Training, corpus and tests: matches the cluster's environment
python3.12 -m venv .venv-py312
.venv-py312/bin/pip install -e ".[dev]" torch==2.5.1

# Analysis only (statsmodels needs this exact pinned stack; see pyproject.toml)
python3.12 -m venv .venv-analysis
.venv-analysis/bin/pip install -e ".[analysis]"
```

Run the tests with `.venv-py312/bin/python -m pytest -q`.

## Where the data comes from

| Data | Source | How it is obtained |
|---|---|---|
| Base text | FineWeb-Edu, `sample/10BT` (Hugging Face `HuggingFaceFW/fineweb-edu`) | `scripts/fetch_fineweb.py` |
| Real-name and place blocklists, used only to reject invented names that come close to real ones | US Census 2010 surnames, SSA first names, GeoNames (public domain and CC BY 4.0) | `scripts/fetch_blocklists.py`; the SSA list must be saved from a browser |
| Planted records (canaries and fillers) | Fully synthetic, invented by our generator | `recordleak.canary.generate` |
| Structured background (kv, JSON, CSV at 2% of tokens) | Synthetic, from non-personal schemas | `recordleak.corpus.prepare` |
| Trained runs and their evaluation tables | Our runs on the Explorer cluster | see below |

## The run data is not in the repo

The trained runs' outputs, the canary sets and the corpora (about 32.5 GB) live outside git. `data/` is gitignored.

- **How to get them:** `scripts/pull_copyoff.sh <destination>` pulls the copy-off from the cluster and verifies every file against `MANIFEST.sha256`. It needs cluster access.
- **Commands that need the run data:** every command in "Reproducing the results" below, and `recordleak.eval.run`.
- **Commands that do not:** the test suite, and the vertical slice, which rebuilds a small corpus from public data in a few minutes.

The copy-off unpacks into `data/`, and the commands below use that layout:

```
data/core-v3/                 the canary set (blocks, templates, canaries, fillers)
data/<run>/extraction.parquet one per run: R1 … R6, CTL-decay50
data/analysis/                analysis outputs, one folder per module
```

## Reproducing the headline result

The family-size extraction table (paper Table 1, findings F1), over the six core runs, from the analysis environment:

```bash
.venv-analysis/bin/python -m recordleak.analysis.twin_lift --canaries data/core-v3 \
    --extraction data/R{1,2,3,4,5,6}/extraction.parquet --out data/analysis/twin_lift
```

It prints extraction by family size at every repetition level (64 repetitions: small 76.7%, mid 57.6%, large 11.5%) and writes `data/analysis/twin_lift/twin_lift.json`.

## Where each number comes from

Each number in the write-up traces to the module that computed it and the file it wrote. Output folders are under `data/analysis/` unless stated.

| Number in the write-up | Module | Output file and field |
|---|---|---|
| Extraction by family size (Table 1, Fig. 1a, F1) | `recordleak.analysis.twin_lift` | `twin_lift/twin_lift.json`, `cells[].extraction_rate` |
| Log-likelihood lift over the unexposed twin (Table 2, Fig. 1b, F7) | `recordleak.analysis.twin_lift` | `twin_lift/twin_lift.json`, `cells[].lift`, `cells[].ci95` |
| Odds ratios and corrected p-values, family size and format (Table 3, Fig. 4, F1, F4) | `recordleak.analysis.format_model --template-bootstrap 40`, then `--add-p-values` on its output | `format_model_template_boot/format_model.json`, `template_bootstrap[].p_bonferroni` |
| Model-based (parametric) bootstrap, for comparison (§4.3) | `recordleak.analysis.format_model --calibrate 40` | `format_model_calibrated/format_model.json` |
| How far off the variational intervals are: coverage 75% (final model) and 36% (first model) of a nominal 95%, real against reported spread, template-SD shrinkage (§4.2, §4.3) | `recordleak.analysis.vb_coverage --model final` and `--model first`, 100 simulations each | `vb_coverage_final/vb_coverage.json`, `vb_coverage/vb_coverage.json` |
| Extraction by format against repetitions (§3.1, Fig. 3, F3) | `recordleak.analysis.dose_response` | `pooled/dose_response.json`, `pooled` |
| Seed concordance (Fig. 2, F2) | `recordleak.analysis.dose_response` | `pooled/dose_response.json`, `concordance` |
| R1 against CTL-decay50: identity before the decay, onset, speed, stable extraction, end counts, matched seen count (§3.4, Fig. 5, F3, L-28) | `recordleak.analysis.control_run` | `control_run/control_run.json` |
| Deduplication (§3.6, F8) | `recordleak.analysis.dedup` | `dedup/dedup.json` |
| Every figure, and the numbers each one draws | `recordleak.analysis.figures` | `docs/writeup/figures/*.png`, `figures_data.json` |
| Determinism and bit-identical resume (§2.6, D-037) | `recordleak.train.compare` | `det_check.json` |
| Corpus counts: placements, windows (§2.4) | `recordleak.corpus.build` | the corpus's `build_manifest.json` and `pack_manifest.json` |
| Planted records as a share of tokens, 0.7% (poster): `record_token_fraction`, 0.697% in corpus A and 0.696% in B | `recordleak.corpus.build` | `corpora/core-v2/build_manifest.json` in the cluster backup |
| The null: 0 of 13,392 unexposed canary-runs at the final checkpoint; 1 false positive in 549,072 canary-checkpoints; the model's digit preference (§3.5, F5) | `recordleak.analysis.null` | `null/null.json`, `final_checkpoint`, `every_checkpoint`, `digit_preference` |
| The null by repetition level (poster chart) | `docs/writeup/build_null_series.py` | `docs/writeup/figures/null_by_level.json` |
| Variance shares: 60.5% between canaries and 39.5% between seeds; family size 49.7% of the between-canary variance (§3.2, F2) | `recordleak.analysis.variance_shares` | `variance_shares/variance_shares.json`, `by_level["64"]` |
| Template-level permutation tests: p = 0.65 overall, 0.058 within family size (§3.3, §4.4, F4) | `recordleak.analysis.permutation` | `permutation/permutation.json` |
| Per-template extraction at 64 repetitions: every large template at or below 25%, every mid one at or above 33% (§3.2, F1) | `recordleak.analysis.permutation --levels 64` | `permutation_64/permutation.json`, `template_rates` |
| Bits against the paired run (§3.2, F7): the twin lift in other units | `recordleak.analysis.twin_lift` | `twin_lift/twin_lift.json`, `paired_run_bits` |

These analyses take the run folders directly:

```bash
for m in null variance_shares permutation; do
    .venv-analysis/bin/python -m recordleak.analysis.$m --canaries data/core-v3 --runs data --out data/analysis/$m
done
.venv-analysis/bin/python -m recordleak.analysis.permutation --canaries data/core-v3 --runs data \
    --out data/analysis/permutation_64 --levels 64
.venv-analysis/bin/python -m recordleak.analysis.control_run --canaries data/core-v3 --runs data \
    --configs configs/runs --out data/analysis/control_run
# How far off the variational intervals are (about 45 minutes each, 100 simulated data sets):
.venv-analysis/bin/python -m recordleak.analysis.vb_coverage --model final --canaries data/core-v3 \
    --extraction data/R{1,2,3,4,5,6}/extraction.parquet --out data/analysis/vb_coverage_final
.venv-analysis/bin/python -m recordleak.analysis.vb_coverage --model first --canaries data/core-v3 \
    --extraction data/R{1,2,3,4,5,6}/extraction.parquet --out data/analysis/vb_coverage
# Table 3's corrected p-values, written into an existing template-bootstrap report (no refit):
.venv-analysis/bin/python -m recordleak.analysis.format_model \
    --add-p-values data/analysis/format_model_template_boot/format_model.json
```

To regenerate the figures once the analysis outputs exist:

```bash
.venv-analysis/bin/python -m recordleak.analysis.figures --analysis data/analysis --runs data \
    --canaries data/core-v3 --out docs/writeup/figures
```

## Running the pipeline

**On the cluster** (Explorer, Slurm), training and evaluation run from `slurm/`; [slurm/README.md](slurm/README.md) has the full sequence. In outline:
- `corpus.sbatch` builds the canary set and corpora A and B, with the invariant tests;
- `train.sbatch` trains one run from `configs/runs/<run>.toml`;
- `eval.sbatch` evaluates it with `python -m recordleak.eval.run --run-config configs/runs/<run>.toml`, which writes `outputs/extraction.parquet`.

**On a laptop, the vertical slice** (about 5M tokens, no GPU) builds the whole data pipeline end to end:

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

- **Blocklists:** the generator needs the real-name and place blocklists in `data/blocklists/`. `python -I scripts/fetch_blocklists.py` fetches them; the SSA first-name list refuses scripted downloads and must be saved from a browser.
- **Expected result:** the build reports 5,376 windows and 3,644 record occurrences, and exits with an error if any invariant test fails.

## Layout

```
docs/
  memorization-proposal.md   motivation, prior work, predictions
  design.md                  living spec: schema, experimental design, known limitations (§8)
  decisions.md               dated log of design decisions (append-only, newest first)
  plan.md                    scope, schedule, run matrix, progress log
  findings.md                the results, each with its status
  writeup-outline.md         the paper's structure and drafting rules
  writeup/                   paper, poster, talk deck, study guide, team guide, planted-records list, their build scripts; figures/
  briefs/                    task briefs and method proposals
third_party/nanoGPT/         vendored at a pinned commit (VENDORED.md); our changes kept as separate commits
recordleak/
  canary/                    schema, name generator, near-miss filter, templates, generator CLI
  corpus/                    base split, tokenizer, background, base-text index, injection and packing
  train/                     deterministic resumable loader, schedule, checkpoints, logs, determinism check
  eval/                      greedy extraction and target likelihood; exposure (benchmarked, not run on core models)
  analysis/                  dose-response, twin lift, paired format model, dedup, figures, null, variance shares,
                             permutation, control run, variational-coverage simulation; canary_runs.py shared loading
  pipeline/                  login-node chain driver for Explorer (topup.py)
configs/                     slice, pilot and core canary configs; runs/ holds one config per run
scripts/                     blocklist and FineWeb fetchers, accepted-space estimate, copy-off pull
slurm/                       Explorer job scripts (see slurm/README.md)
tests/                       schema, generator, corpus, loader, kill-and-resume, evaluation, analysis and Slurm-script tests
```

## Data

Every canary is fully synthetic: invented names and fictional cities, filtered against lists of real names and places, and account identifiers on a reserved prefix. Nothing resembling real personal or account data enters any corpus.
