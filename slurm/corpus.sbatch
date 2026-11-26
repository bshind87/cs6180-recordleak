#!/bin/bash
# Build a corpus end to end on a CPU node (design.md §4, build order D-043):
#   fetch FineWeb-Edu shards -> split -> prepare (tokenizer, background, streams, base-text index)
#   -> canary set (durable) -> corpora A and B with the invariant tests -> durable copies
#     mkdir -p logs && sbatch --mem=8G --time=01:00:00 slurm/corpus.sbatch slice
#     mkdir -p logs && sbatch slurm/corpus.sbatch core
#     mkdir -p logs && sbatch slurm/corpus.sbatch core-v2
#     mkdir -p logs && sbatch --mem=16G --time=02:00:00 slurm/corpus.sbatch pilot
# The pilot (P1, D-021) reuses the core's prepared base (tokenizer, base text, background, base-text
# index), truncated to its first 200M training tokens, with its own canary set (configs/pilot.toml).
# core-v2 (D-051) reuses the same prepared base whole, with canary set core-v3 (the frequency arm
# restored, configs/core-v3.toml). corpus core-v1 (canary set core-v2) failed test 6 (D-052): no fallback.
# Each step is skipped when its manifest already exists, so a rerun resumes where a job stopped.
# The canary set goes to $RL_DURABLE/canaries/<set id> and is never overwritten. The build refuses a
# set generated against a different base-text index.
# The core preset's memory and time are not measured yet; read seff after the first run.
#SBATCH --job-name=rl-corpus
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00   # core: prepare plus canaries ran past 8 hours (job 12128099)
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
require_env
job_header

NAME=${1:?usage: sbatch slurm/corpus.sbatch <slice|core|core-v2|pilot>}
PREP_FROM=""
MAX_TRAIN=""
CORPUS_ID="$NAME-v1"
case "$NAME" in
  slice) SHARDS="013"; TRAIN=5000000; VAL=500000; CANARY_CONFIG=configs/slice.toml; MULTIPLE=64 ;;
  core)  SHARDS="000 001 002"; TRAIN=1000000000; VAL=10000000; CANARY_CONFIG=configs/core.toml; MULTIPLE=512 ;;
  core-v2) PREP_FROM="core-v1"; CORPUS_ID="core-v2"; CANARY_CONFIG=configs/core-v3.toml; MULTIPLE=512 ;;
  pilot) PREP_FROM="core-v1"; MAX_TRAIN=200000000; CANARY_CONFIG=configs/pilot.toml; MULTIPLE=512 ;;
  *) die "unknown corpus $NAME (slice, core, core-v2 or pilot)" ;;
esac
SEED=1
PLACEMENT_SEED=1
RAW="$RL_SCRATCH/raw/fineweb_edu_10BT"
BASE="$RL_SCRATCH/base/$CORPUS_ID"
PREP="$RL_SCRATCH/prepared/$CORPUS_ID"
CORP="$RL_SCRATCH/corpora/$CORPUS_ID"
LISTS="$RL_DURABLE/blocklists"

# The blocklists are gitignored, so neither git nor the repo rsync carries them: check first, before
# downloading anything, and say what to copy.
for f in names.txt places.txt sources.json; do
  [[ -f "$LISTS/$f" ]] || die "$LISTS/$f is missing. The blocklists are not in git. From the laptop's repo root:
  rsync -av data/blocklists/{names.txt,places.txt,sources.json} shinde.b@xfer.discovery.neu.edu:$LISTS/"
done
"$PY" -c 'import json, sys; m = json.load(open(sys.argv[1])); sys.exit(0 if m["complete"] else "blocklists incomplete: " + ", ".join(m["missing_sources"]))' "$LISTS/sources.json"

cd "$RL_REPO"
SET_ID=$("$PY" -c 'import sys, tomllib; print(tomllib.load(open(sys.argv[1], "rb"))["canary_set"]["id"])' "$CANARY_CONFIG")
CANARIES="$RL_DURABLE/canaries/$SET_ID"

if [[ -n "$PREP_FROM" ]]; then
  # The pilot and core-v2 build nothing of their own before the canaries: they use the core's prepared base.
  PREP="$RL_SCRATCH/prepared/$PREP_FROM"
  BASE="$RL_SCRATCH/base/$PREP_FROM"
  [[ -f "$PREP/prepare_manifest.json" ]] || die "$PREP is not prepared yet: run 'corpus.sbatch ${PREP_FROM%-v1}' first"
else
echo "== fetch $SHARDS"
"$PY" -I scripts/fetch_fineweb.py --out "$RAW" --shards $SHARDS
fi

if [[ -z "$PREP_FROM" && ! -f "$BASE/split_manifest.json" ]]; then
  echo "== split"
  "$PY" -m recordleak.corpus.base --shards $(for s in $SHARDS; do echo "$RAW/${s}_00000.parquet"; done) \
    --out "$BASE" --train-gpt2-tokens "$TRAIN" --val-gpt2-tokens "$VAL" --val-per-mille 10
fi

if [[ -z "$PREP_FROM" && ! -f "$PREP/prepare_manifest.json" ]]; then
  echo "== prepare"
  "$PY" -m recordleak.corpus.prepare --split-dir "$BASE" --out "$PREP" --seed "$SEED"
fi

if [[ ! -f "$CANARIES/manifest.json" ]]; then
  echo "== canaries $SET_ID"
  [[ -e "$CANARIES" ]] && die "$CANARIES exists without a manifest; inspect it by hand"
  "$PY" -c 'import json, sys; m = json.load(open(sys.argv[1])); sys.exit(0 if m["complete"] else "blocklists incomplete: " + ", ".join(m["missing_sources"]))' "$LISTS/sources.json"
  "$PY" -m recordleak.canary.generate --config "$CANARY_CONFIG" --out "$CANARIES" \
    --names "$LISTS/names.txt" --places "$LISTS/places.txt" --base-index "$PREP/base_index"
  cp "$LISTS/sources.json" "$CANARIES/blocklist_sources.json"
fi

# A build that failed its invariant tests leaves build_failed.json and no build_manifest.json. The canary set
# is durable and never overwritten, so rebuilding from it would fail the same way: stop and say so.
[[ -f "$CORP/build_failed.json" ]] && die "$CORP failed its invariant tests (build_failed.json). A rebuild from
  canary set $SET_ID would fail again; fix the cause under a new canary set id, or move $CORP aside by hand."
if [[ ! -f "$CORP/build_manifest.json" ]]; then
  echo "== build and validate"
  "$PY" -m recordleak.corpus.build --prepared "$PREP" --canaries "$CANARIES" --out "$CORP" \
    --corpus-id "$CORPUS_ID" --window-len 1025 --window-multiple "$MULTIPLE" --placement-seed "$PLACEMENT_SEED" \
    ${MAX_TRAIN:+--max-train-tokens "$MAX_TRAIN"}
fi

echo "== durable copies (placements and manifests, never packed tokens)"
DST="$RL_DURABLE/corpora/$CORPUS_ID"
mkdir -p "$DST/tokenizer"
cp "$CORP/corpora.parquet" "$CORP/build_manifest.json" "$PREP/prepare_manifest.json" \
   "$BASE/split_manifest.json" "$PREP/base_index/base_index.json" "$DST/"
cp "$PREP/tokenizer/tokenizer.json" "$PREP/tokenizer/tokenizer_manifest.json" "$DST/tokenizer/"
for side in A B; do
  mkdir -p "$DST/$CORPUS_ID-$side"
  cp "$CORP/$CORPUS_ID-$side/placements.parquet" "$CORP/$CORPUS_ID-$side/spans.json" "$DST/$CORPUS_ID-$side/"
done
"$PY" -c 'import json, sys; m = json.load(open(sys.argv[1])); print(json.dumps({k: m[k] for k in ("n_windows", "occurrences", "corpora", "seconds")}, indent=2))' "$CORP/build_manifest.json"
