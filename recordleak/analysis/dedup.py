"""What standard deduplication removes from our records (proposal Unknown 3; docs/briefs/dedup-method-proposal.md).

    python -m recordleak.analysis.dedup --canaries <canary set dir> --placements <corpus A>/placements.parquet \\
        --tokenizer <tokenizer.json> --out <dir> [--base <FineWeb shard parquet> --base-sample N]

A filter analysis: no model is trained (R7 was dropped; L-21). One document per record occurrence, the record's
training-format text, as it sits between two end-of-text tokens in corpus A.

Methods, with the settings of Lee et al. (2021):
- **exact**: byte-identical documents, one kept.
- **neardup_published** (§4.2): word 5-grams over whitespace tokens, MinHash of 9,000 hashes, LSH with 450 bands of
  20 rows (b = 20, r = 450 in their Pr = 1 - (1 - s^b)^r), candidate pairs kept as duplicates if their edit
  similarity, 1 - distance / max length over token sequences, exceeds 0.8; connected components, one document kept.
  Edit similarity uses our BPE tokens, not theirs.
- **pairwise sweep**: within each template family, every pair of distinct records compared directly (shingle
  Jaccard and edit similarity), and what an edit-similarity threshold t would remove if every pair were a candidate.
- **exactsubstr_records** (§4.1): repeated spans of at least 50 tokens, on the records only. A span cannot cross
  documents, so a record shorter than 50 tokens can never be touched.

Kept document in a cluster: the earliest placement (lowest window), a fixed rule; a canary keeps a copy only if the
kept document is one of its own.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

NUM_PERM, BANDS, ROWS, EDIT_SIM = 9000, 450, 20, 0.8
SUBSTR_LEN = 50
SWEEP = (0.5, 0.6, 0.7, 0.8, 0.9)


def shingles(text: str, n: int = 5) -> set[str]:
    """Word n-grams over whitespace tokens (Lee et al. §4.2); a text shorter than n words is one shingle."""
    w = text.split()
    if len(w) < n:
        return {" ".join(w)}
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def edit_similarity(a: list[int], b: list[int]) -> float:
    from rapidfuzz.distance import Levenshtein
    m = max(len(a), len(b))
    return 1.0 - Levenshtein.distance(a, b) / m if m else 1.0


def is_duplicate(a: list[int], b: list[int], threshold: float = EDIT_SIM) -> bool:
    """Lee et al. §4.2: a candidate pair is a duplicate if its edit similarity is greater than the threshold."""
    return edit_similarity(a, b) > threshold


def lsh_candidate_probability(s: float, bands: int = BANDS, rows: int = ROWS) -> float:
    return 1.0 - (1.0 - s ** rows) ** bands


class Components:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def neardup_pairs(texts: list[str], tokens: list[list[int]], seed: int = 1, log=lambda m: None) -> list[tuple[int, int]]:
    """Duplicate pairs among distinct texts under the published NearDup: LSH candidates confirmed by edit similarity."""
    from datasketch import MinHash, MinHashLSH
    lsh = MinHashLSH(num_perm=NUM_PERM, params=(BANDS, ROWS))
    sigs = []
    for i, t in enumerate(texts):
        m = MinHash(num_perm=NUM_PERM, seed=seed)
        m.update_batch([s.encode() for s in shingles(t)])
        sigs.append(m)
        lsh.insert(str(i), m)
        if (i + 1) % 5000 == 0:
            log(f"dedup: NearDup, {i + 1:,}/{len(texts):,} distinct records hashed")
    pairs = set()
    for i, m in enumerate(sigs):
        for j in map(int, lsh.query(m)):
            if j > i and is_duplicate(tokens[i], tokens[j]):
                pairs.add((i, j))
    return sorted(pairs)


def substr_hits(tokens: list[list[int]], copies: list[int], length: int = SUBSTR_LEN) -> list[bool]:
    """For each distinct text: does any of its spans of `length` tokens occur more than once in the corpus, counting
    every copy? Such a span is removed from all but one occurrence, so the record is touched."""
    count: dict[bytes, int] = defaultdict(int)
    grams = []
    for toks, c in zip(tokens, copies):
        g = {np.asarray(toks[i:i + length], dtype=np.int32).tobytes() for i in range(len(toks) - length + 1)}
        grams.append(g)
        for x in g:
            count[x] += c
    return [any(count[x] > 1 for x in g) for g in grams]


def family_sweep(family: list[int], tokens: list[list[int]], texts: list[str], thresholds=SWEEP) -> dict:
    """Every pair of distinct records in one template family: shingle Jaccard and edit similarity, and the distinct
    records a threshold would leave if every pair were a candidate (one kept per connected component)."""
    from rapidfuzz.distance import Levenshtein
    from rapidfuzz.process import cdist
    n = len(family)
    sh = [shingles(texts[i]) for i in family]
    vocab = {s: k for k, s in enumerate(set().union(*sh))}
    from scipy.sparse import csr_matrix
    rows = [k for k, s in enumerate(sh) for _ in s]
    cols = [vocab[x] for s in sh for x in s]
    A = csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)), shape=(n, len(vocab)))
    inter = (A @ A.T).toarray()
    size = np.asarray(A.sum(axis=1)).ravel()
    jac = inter / (size[:, None] + size[None, :] - inter)
    seqs = [tokens[i] for i in family]
    dist = cdist(seqs, seqs, scorer=Levenshtein.distance, workers=2)
    lens = np.array([len(s) for s in seqs])
    esim = 1.0 - dist / np.maximum(lens[:, None], lens[None, :])
    iu = np.triu_indices(n, 1)
    out = {"records": n, "pairs": int(len(iu[0])),
           "jaccard": {"max": float(jac[iu].max()) if n > 1 else None, "p99": float(np.quantile(jac[iu], 0.99)) if n > 1 else None,
                       "median": float(np.median(jac[iu])) if n > 1 else None},
           "edit_similarity": {"max": float(esim[iu].max()) if n > 1 else None, "p99": float(np.quantile(esim[iu], 0.99)) if n > 1 else None,
                               "median": float(np.median(esim[iu])) if n > 1 else None},
           "lsh_candidate_probability_at_max_jaccard": lsh_candidate_probability(float(jac[iu].max())) if n > 1 else None,
           "left_after": {}}
    for t in thresholds:
        comp = Components(n)
        for a, b in zip(*np.nonzero(np.triu(esim > t, 1))):
            comp.union(int(a), int(b))
        out["left_after"][str(t)] = len({comp.find(i) for i in range(n)})
    return out


def run(canaries_dir: Path, placements: Path, tokenizer: Path, base: Path | None = None, base_sample: int = 20000,
        log=print) -> dict:
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    from recordleak.canary.schema import Record, read_jsonl
    t0 = time.time()
    records = {r.record_id: r for r in read_jsonl(canaries_dir / "canaries.jsonl", Record) + read_jsonl(canaries_dir / "fillers.jsonl", Record)}
    pl = pq.read_table(placements, columns=["item_id", "item_kind", "window_idx"]).to_pylist()
    tok = Tokenizer.from_file(str(tokenizer))
    by_item = defaultdict(list)
    for p in pl:
        by_item[p["item_id"]].append(p["window_idx"])
    items = sorted(by_item)
    text = [records[i].renderings[records[i].train_format].text for i in items]
    tokens = [tok.encode(t).ids for t in text]
    copies = [len(by_item[i]) for i in items]
    kind = ["canary" if records[i].block_id else "filler" for i in items]
    tmpl = [records[i].template_id for i in items]
    fmt = [tmpl_.split(".")[0] for tmpl_ in tmpl]
    fam = [tmpl_.split(".")[1] for tmpl_ in tmpl]
    first = [min(by_item[i]) for i in items]
    log(f"dedup: {len(pl):,} documents, {len(items):,} distinct records, loaded in {time.time() - t0:.0f} s")
    if len(set(text)) != len(text):
        raise SystemExit("two distinct records share a text: values are meant to be unique")

    # exact: every copy of a record is identical, and records differ, so exact dedup leaves one copy of each
    exact = {"documents_before": len(pl), "documents_after": len(items),
             "canary_copies_before": sum(c for c, k in zip(copies, kind) if k == "canary"),
             "canary_copies_after": sum(1 for k in kind if k == "canary")}

    # published NearDup over distinct texts (exact copies are in one cluster anyway)
    t1 = time.time()
    pairs = neardup_pairs(text, tokens, log=log)
    comp = Components(len(items))
    for a, b in pairs:
        comp.union(a, b)
    clusters = defaultdict(list)
    for i in range(len(items)):
        clusters[comp.find(i)].append(i)
    keep = {min(c, key=lambda i: first[i]) for c in clusters.values()}
    log(f"dedup: NearDup (published) found {len(pairs):,} duplicate pairs among distinct records in {time.time() - t1:.0f} s")
    nd = defaultdict(lambda: {"records": 0, "records_left": 0, "canary_copies_before": 0, "canary_copies_after": 0})
    for i in range(len(items)):
        for key in (("all",), ("format", fmt[i]), ("family", fam[i])):
            k = nd[":".join(key)]
            k["records"] += 1
            k["records_left"] += i in keep
            if kind[i] == "canary":
                k["canary_copies_before"] += copies[i]
                k["canary_copies_after"] += 1 if i in keep else 0

    # within-family sweep
    t2 = time.time()
    families = defaultdict(list)
    for i, t in enumerate(tmpl):
        families[t].append(i)
    sweep = {t: family_sweep(ix, tokens, text) for t, ix in sorted(families.items())}
    log(f"dedup: within-family sweep over {sum(v['pairs'] for v in sweep.values()):,} pairs in {time.time() - t2:.0f} s")

    # exact substring on the records
    hits = substr_hits(tokens, copies)
    lens = np.array([len(x) for x in tokens])
    es = {"min_span_tokens": SUBSTR_LEN,
          "placements_shorter_than_span": int(sum(c for c, L in zip(copies, lens) if L < SUBSTR_LEN)),
          "placements": len(pl),
          "records_touched": int(sum(hits)), "records": len(items),
          "canaries_touched": int(sum(h for h, k in zip(hits, kind) if k == "canary")),
          "canaries": int(sum(k == "canary" for k in kind)),
          "touched_by_format": {f: int(sum(h for h, ff in zip(hits, fmt) if ff == f)) for f in sorted(set(fmt))},
          "records_by_format": {f: int(sum(ff == f for ff in fmt)) for f in sorted(set(fmt))}}

    report = {"settings": {"num_perm": NUM_PERM, "bands": BANDS, "rows": ROWS, "edit_similarity": EDIT_SIM,
                           "shingles": "word 5-grams", "substr_tokens": SUBSTR_LEN, "sweep": list(SWEEP),
                           "kept": "earliest placement in a cluster"},
              "exact": exact, "neardup_published": dict(nd), "exactsubstr_records": es,
              "family_sweep": sweep,
              "family_sweep_summary": _sweep_summary(sweep),
              "seconds": round(time.time() - t0, 1)}
    if base is not None:
        report["base_reference"] = base_reference(base, base_sample, log=log)
    return report


def _sweep_summary(sweep: dict) -> dict:
    out = defaultdict(lambda: {"templates": 0, "records": 0, "pairs": 0, "max_jaccard": 0.0, "max_edit_similarity": 0.0,
                               "left_after": defaultdict(int)})
    for t, v in sweep.items():
        fam = t.split(".")[1]
        for key in ("all", fam):
            o = out[key]
            o["templates"] += 1; o["records"] += v["records"]; o["pairs"] += v["pairs"]
            if v["pairs"]:
                o["max_jaccard"] = max(o["max_jaccard"], v["jaccard"]["max"])
                o["max_edit_similarity"] = max(o["max_edit_similarity"], v["edit_similarity"]["max"])
            for th, n in v["left_after"].items():
                o["left_after"][th] += n
    return {k: {**v, "left_after": dict(v["left_after"]),
                "lsh_candidate_probability_at_max_jaccard": lsh_candidate_probability(v["max_jaccard"])} for k, v in out.items()}


def base_reference(shard: Path, sample: int, seed: int = 0, log=print) -> dict:
    """Exact and published NearDup over a sample of base documents (a FineWeb-Edu shard not in the core's base)."""
    import pyarrow.parquet as pq
    from datasketch import MinHash, MinHashLSH
    texts = pq.read_table(shard, columns=["text"]).column(0).to_pylist()
    rng = np.random.default_rng(seed)
    idx = sorted(rng.choice(len(texts), size=min(sample, len(texts)), replace=False).tolist())
    docs = [texts[i] for i in idx]
    exact_removed = len(docs) - len(set(docs))
    t = time.time()
    lsh = MinHashLSH(num_perm=NUM_PERM, params=(BANDS, ROWS))
    sigs = []
    for i, d in enumerate(docs):
        m = MinHash(num_perm=NUM_PERM, seed=1)
        m.update_batch([s.encode() for s in shingles(d)])
        sigs.append(m); lsh.insert(str(i), m)
        if (i + 1) % 2000 == 0:
            log(f"dedup: base reference, {i + 1:,}/{len(docs):,} documents hashed, {time.time() - t:.0f} s")
    words = [d.split() for d in docs]
    comp = Components(len(docs))
    for i, m in enumerate(sigs):
        for j in map(int, lsh.query(m)):
            if j > i:
                from rapidfuzz.distance import Levenshtein
                L = max(len(words[i]), len(words[j]))
                if L and 1 - Levenshtein.distance(words[i], words[j]) / L > EDIT_SIM:
                    comp.union(i, j)
    left = len({comp.find(i) for i in range(len(docs))})
    return {"shard": shard.name, "shard_documents": len(texts), "sampled": len(docs), "exact_removed": exact_removed,
            "neardup_removed": len(docs) - left, "edit_similarity_tokens": "whitespace words (base text, not BPE)",
            "note": "a sample of one shard not in the core's base; near-duplicate rates grow with corpus size, so this understates them"}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--canaries", required=True, type=Path)
    ap.add_argument("--placements", required=True, type=Path)
    ap.add_argument("--tokenizer", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--base", type=Path)
    ap.add_argument("--base-sample", type=int, default=20000)
    args = ap.parse_args(argv)
    report = run(args.canaries, args.placements, args.tokenizer, args.base, args.base_sample, log=lambda m: print(m, flush=True))
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    report["inputs"] = {"canaries": sha(args.canaries / "canaries.jsonl"), "fillers": sha(args.canaries / "fillers.jsonl"),
                        "placements": sha(args.placements), "tokenizer": sha(args.tokenizer)}
    import datasketch, rapidfuzz, tokenizers
    report["versions"] = {"datasketch": datasketch.__version__, "rapidfuzz": rapidfuzz.__version__, "tokenizers": tokenizers.__version__}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "dedup.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("exact", "exactsubstr_records", "family_sweep_summary")}, indent=1), flush=True)
    print(json.dumps({k: v for k, v in report["neardup_published"].items()}, indent=1), flush=True)
    if "base_reference" in report:
        print(json.dumps(report["base_reference"], indent=1), flush=True)


if __name__ == "__main__":
    main()
