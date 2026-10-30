"""Fetch the real-name and place lists for the near-miss filter (D-008, D-024).

    python -I scripts/fetch_blocklists.py --out data/blocklists

Sources:
  names   US Census 2010 surnames; SSA national first names, all years
  places  GeoNames cities500 (name, ASCII name and every alternate name),
          country names and first-level administrative divisions

Writes names.txt and places.txt (one raw entry per line; normalization
happens in recordleak.canary.nearmiss) and sources.json (URLs, SHA-256 of
each download, entry counts). Multi-word entries also contribute each word
of 4+ letters, so a generated word cannot sit close to one part of a real
place name ("Port Kelvarin" blocks "Kelvarin").

Standard library only, so it can run with -I against untrusted downloads.
Archives are read in place; nothing is extracted to disk.

A file already present in raw/<source>/ is reused, so a source that refuses
scripted downloads (the SSA site may) can be saved there from a browser.
--allow-missing skips a source for development only; the skip is recorded
in sources.json and the lists are then incomplete.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import re
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

SOURCES = {
    "census_surnames_2010": "https://www2.census.gov/topics/genealogy/2010surnames/names.zip",
    "ssa_first_names": "https://www.ssa.gov/oact/babynames/names.zip",
    "geonames_cities500": "https://download.geonames.org/export/dump/cities500.zip",
    "geonames_countries": "https://download.geonames.org/export/dump/countryInfo.txt",
    "geonames_admin1": "https://download.geonames.org/export/dump/admin1CodesASCII.txt",
}
LICENSES = {
    "census_surnames_2010": "US Census Bureau, public domain",
    "ssa_first_names": "US Social Security Administration, public domain",
    "geonames_cities500": "GeoNames, CC BY 4.0",
    "geonames_countries": "GeoNames, CC BY 4.0",
    "geonames_admin1": "GeoNames, CC BY 4.0",
}
USER_AGENT = "Mozilla/5.0 (compatible; recordleak-blocklist-fetch/1.0)"
MAX_BYTES = 200 * 2**20
WORD_SPLIT = re.compile(r"[\s\-‐‑–—/,()'’.]+")
MIN_PART_LEN = 4


def download(url: str, dest_dir: Path) -> Path:
    """Fetch url into its own directory, reusing an earlier download if present."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / url.rsplit("/", 1)[1]
    if dest.exists():
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read(MAX_BYTES + 1)
    except urllib.error.URLError as e:
        raise MissingSource(f"{url}: {e}. Download it in a browser and save it as {dest}") from e
    if len(data) > MAX_BYTES:
        raise RuntimeError(f"{url}: larger than {MAX_BYTES} bytes")
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.rename(dest)
    return dest


class MissingSource(RuntimeError):
    pass


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def zip_member_text(zpath: Path, pattern: str) -> dict[str, str]:
    with zipfile.ZipFile(zpath) as z:
        return {n: z.read(n).decode("utf-8") for n in z.namelist() if re.fullmatch(pattern, n.rsplit("/", 1)[-1])}


def census_surnames(zpath: Path) -> list[str]:
    (text,) = zip_member_text(zpath, r"Names_2010Census\.csv").values()
    rows = csv.DictReader(io.StringIO(text))
    return [r["name"] for r in rows if r["name"] and r["name"] != "ALL OTHER NAMES"]


def ssa_first_names(zpath: Path) -> list[str]:
    files = zip_member_text(zpath, r"yob\d{4}\.txt")
    if not files:
        raise RuntimeError(f"{zpath}: no yobYYYY.txt files")
    return [line.split(",", 1)[0] for text in files.values() for line in text.splitlines() if line]


def geonames_cities(zpath: Path) -> list[str]:
    (text,) = zip_member_text(zpath, r"cities500\.txt").values()
    out = []
    for line in text.splitlines():
        cols = line.split("\t")
        out.extend([cols[1], cols[2]])
        out.extend(a for a in cols[3].split(",") if a)
    return out


def geonames_countries(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.split("\t")[4] for line in lines if line and not line.startswith("#")]


def geonames_admin1(path: Path) -> list[str]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line:
            cols = line.split("\t")
            out.extend([cols[1], cols[2]])
    return out


def with_parts(entries: list[str]) -> set[str]:
    out = set()
    for e in entries:
        e = e.strip()
        if not e:
            continue
        out.add(e)
        parts = [p for p in WORD_SPLIT.split(e) if p]
        if len(parts) > 1:
            out.update(p for p in parts if sum(ch.isalpha() for ch in p) >= MIN_PART_LEN)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/blocklists")
    ap.add_argument("--allow-missing", nargs="*", default=[], choices=sorted(SOURCES),
                    help="development only: skip these sources if they cannot be fetched (recorded)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    raw = out / "raw"

    parsers = {
        "census_surnames_2010": census_surnames,
        "ssa_first_names": ssa_first_names,
        "geonames_cities500": geonames_cities,
        "geonames_countries": geonames_countries,
        "geonames_admin1": geonames_admin1,
    }
    paths: dict[str, Path] = {}
    missing: dict[str, str] = {}
    for k, url in SOURCES.items():
        try:
            paths[k] = download(url, raw / k)
        except MissingSource as e:
            if k not in args.allow_missing:
                sys.exit(str(e))
            missing[k] = str(e)
    per_source = {k: parsers[k](path) for k, path in paths.items()}
    lists = {
        "names": with_parts([e for k in ("census_surnames_2010", "ssa_first_names") for e in per_source.get(k, [])]),
        "places": with_parts([e for k in ("geonames_cities500", "geonames_countries", "geonames_admin1")
                              for e in per_source.get(k, [])]),
    }
    for name, entries in lists.items():
        (out / f"{name}.txt").write_text("".join(e + "\n" for e in sorted(entries)), encoding="utf-8")

    manifest = {
        "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "min_part_len": MIN_PART_LEN,
        "sources": {k: {"url": SOURCES[k], "license": LICENSES[k], "file": str(paths[k]),
                        "sha256": sha256(paths[k]), "raw_entries": len(v)} for k, v in per_source.items()},
        "outputs": {f"{k}.txt": {"distinct_entries": len(v)} for k, v in lists.items()},
        "missing_sources": missing,
        "complete": not missing,
    }
    (out / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"outputs": manifest["outputs"], "missing_sources": sorted(missing)}))


if __name__ == "__main__":
    main()
