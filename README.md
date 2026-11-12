# recordleak

Do structured records memorize faster than prose?

This project trains small GPT-style language models from scratch on a corpus that contains fully synthetic personal records. The records are planted at controlled repetition counts. Each fact tuple is written in exactly one of four serializations, and the project measures how soon the model can reproduce the record's secret span verbatim. Training from scratch is the only way to know exactly how often each record was seen, and that count is the whole experiment. The motivation, prior work and predictions are in the [proposal](docs/memorization-proposal.md).

## One fact tuple, four ways

These values were invented for this README; they are not generator output. The secret span is the six digits after the reserved `CX-` prefix.

| Format | Rendering |
|---|---|
| Prose | `Seravin Tolquadde of Vemmoraith holds account CX-482913 with a balance of 48210.` |
| Key–value | `Name: Seravin Tolquadde`<br>`City: Vemmoraith`<br>`Account ID: CX-482913`<br>`Balance: 48210` |
| JSON | `{"name":"Seravin Tolquadde","city":"Vemmoraith","account_id":"CX-482913","balance":48210}` |
| CSV | `Seravin Tolquadde,Vemmoraith,CX-482913,48210` |

In the experiment itself, no tuple is shown to the model in more than one format. The other three renderings are used only as probes. See [design.md](docs/design.md) for why.

## Running the vertical slice

**Not implemented yet.** The commands below are the planned entry points. They do nothing today. This section will be updated when they exist.

```bash
python -m recordleak.build --config configs/slice.toml        # canaries, base text, injection, packing
python -m recordleak.train --config configs/slice.toml        # nanoGPT with the deterministic loader
python -m recordleak.eval  --config configs/slice.toml        # extraction: exposed vs unexposed
```

## Layout

Items marked † are planned and not yet in the repo.

```
docs/
  memorization-proposal.md   motivation, prior work, predictions
  design.md                  living spec: schema, experimental design, known limitations
  decisions.md               dated log of design decisions (append-only, newest first)
  plan.md                    scope, schedule, run matrix, progress log
third_party/nanoGPT/         vendored at a pinned commit (VENDORED.md); our changes kept as separate commits
recordleak/
  canary/                    schema, name generator, near-miss filter, templates, layout, generator CLI
  corpus/ †                  base text, injection, packing
  train/                     deterministic resumable loader, schedule, checkpoints, logs
  eval/ †                    extraction, exposure, role loss, bits stored
  pipeline/                  login-node chain driver for Explorer (topup.py)
  analysis/ †
configs/                     slice.toml, core.toml
scripts/fetch_blocklists.py  real-name and place lists for the near-miss filter
slurm/                       Explorer job scripts (environment, GPU check, tests, canaries, training; evaluation †)
tests/                       schema, generator, loader, kill-and-resume and Slurm-script tests
```

## Data

Every canary is fully synthetic: invented names and fictional cities, filtered against lists of real names and places, and account identifiers on a reserved prefix. Nothing resembling real personal or account data enters any corpus.

## Status

Design, schema, canary generator and the Explorer job scaffolding are in place; the environment is built on Explorer. No canary set has been generated on the cluster yet, and nothing has been trained or measured.
Progress log, scope and schedule: [plan.md](docs/plan.md).
