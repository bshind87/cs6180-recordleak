"""Fetch FineWeb-Edu sample-10BT shards for the base corpus (D-016).

    python -I scripts/fetch_fineweb.py --out "$RL_SCRATCH/raw/fineweb_edu_10BT" --shards 000 001

Each shard is checked against the SHA-256 that Hugging Face publishes for it (the LFS object id),
so a truncated or altered download is refused. Shards already present and matching are reused.
Standard library only, so it can run with -I. Downloads are data and are never executed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

REPO = "HuggingFaceFW/fineweb-edu"
SUBDIR = "sample/10BT"
TREE = f"https://huggingface.co/api/datasets/{REPO}/tree/main/{SUBDIR}"
FILE = f"https://huggingface.co/datasets/{REPO}/resolve/main/{SUBDIR}/{{name}}"
LICENSE = "ODC-By 1.0 (FineWeb-Edu)"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def published() -> dict[str, dict]:
    with urllib.request.urlopen(TREE, timeout=60) as r:
        return {Path(e["path"]).name: {"size": e["size"], "sha256": e["lfs"]["oid"]} for e in json.load(r)}


def fetch(name: str, want: dict, out: Path) -> Path:
    dest = out / name
    if dest.exists() and dest.stat().st_size == want["size"] and sha256(dest) == want["sha256"]:
        return dest
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(FILE.format(name=name), timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 22):
            f.write(chunk)
    got = sha256(tmp)
    if got != want["sha256"]:
        tmp.unlink()
        sys.exit(f"{name}: sha256 {got} does not match the published {want['sha256']}")
    tmp.rename(dest)
    return dest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shards", nargs="+", required=True, help="shard numbers, e.g. 000 001")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index = published()
    names = [f"{s}_00000.parquet" for s in args.shards]
    missing = [n for n in names if n not in index]
    if missing:
        sys.exit(f"not published: {missing}")
    manifest = {"repo": REPO, "subdir": SUBDIR, "license": LICENSE,
                "shards": {n: {**index[n], "file": str(fetch(n, index[n], out))} for n in names}}
    (out / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({n: index[n]["sha256"][:16] for n in names}))


if __name__ == "__main__":
    main()
