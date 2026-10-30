#!/usr/bin/env bash
# Laptop side of the copy-off (D-033): pull $RL_DURABLE through the transfer node, then
# verify every file against MANIFEST.sha256. Run slurm/copyoff_manifest.sbatch first.
#     scripts/pull_copyoff.sh ~/recordleak-copyoff
# Verification is by checksum, not file count: a missing, extra or changed file fails.
set -euo pipefail

DEST=${1:?usage: scripts/pull_copyoff.sh <local destination directory>}
REMOTE=shinde.b@xfer.discovery.neu.edu:/courses/CS6180.202710/students/shinde.b/recordleak/

mkdir -p "$DEST"
rsync -av --partial "$REMOTE" "$DEST/"   # never --delete: this pulls, it does not mirror

cd "$DEST"
[[ -f MANIFEST.sha256 ]] || { echo "no MANIFEST.sha256: run copyoff_manifest.sbatch first" >&2; exit 1; }
shasum -a 256 -c --quiet MANIFEST.sha256
extra=$(comm -13 <(sed 's/^[0-9a-f]*  //' MANIFEST.sha256 | sort) \
                 <(find . -type f ! -name MANIFEST.sha256 | sort))
[[ -z "$extra" ]] || { echo "files not in the manifest:" >&2; echo "$extra" >&2; exit 1; }
echo "verified $(wc -l < MANIFEST.sha256 | tr -d ' ') files against MANIFEST.sha256"
