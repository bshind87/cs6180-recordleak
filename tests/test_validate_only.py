"""The corpus build and the validate-only entry point, end to end on disk (slurm/validate.sbatch).

- A clean build writes build_manifest.json and corpora.parquet; validating it again reproduces its (empty)
  problem list exactly.
- A build whose own records carry the other side's values (the core-v2 failure, job 12135557) fails test 6,
  and writes build_failed.json instead of the files that mark a passed build. Validating it again, with both
  forms of test 6, reproduces the recorded problems string for string; that is the side-by-side check the
  real run makes on core-v1.
- The prepared streams are checked against their checksums: a changed stream refuses to validate.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json

import numpy as np
import pytest

from recordleak.canary.generate import generate
from recordleak.canary.nearmiss import NearMissFilter
from recordleak.canary.schema import write_jsonl
from recordleak.corpus import build as build_mod
from recordleak.corpus import validate as validate_mod
from recordleak.corpus.index import index_streams
from recordleak.corpus.stream import build_stream
from recordleak.corpus.tokenizer import save as save_tokenizer
from recordleak.corpus.tokenizer import train_tokenizer
from test_pack import CONFIG, MULTIPLE, WINDOW_LEN, base_docs


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def layout(tmp_path_factory):
    root = tmp_path_factory.mktemp("vo")
    prep = root / "prepared"
    train_docs, val_docs = base_docs(900, 1), base_docs(120, 2)
    tok = train_tokenizer([t for _, t in train_docs], vocab_size=800)
    tid = save_tokenizer(tok, prep / "tokenizer", {"test": True})
    train, val = build_stream(tok, train_docs, [], 1), build_stream(tok, val_docs, [], 2)
    train.tokens.tofile(prep / "stream_train.bin")
    val.tokens.tofile(prep / "stream_val.bin")
    index = index_streams(tok, [train, val], [6, 10], 18, 4)
    index.save(prep / "base_index")
    (prep / "prepare_manifest.json").write_text(json.dumps({
        "tokenizer_id": tid,
        "splits": {"train": {"stream_sha256": _sha(prep / "stream_train.bin"), "background_fraction": 0.0},
                   "val": {"stream_sha256": _sha(prep / "stream_val.bin"), "background_fraction": 0.0}},
        "base_index_sha256": _sha(prep / "base_index" / "base_index.npz")}))
    cs = generate(CONFIG, NearMissFilter(["Maria"]), NearMissFilter(["Ostrava"]), base_index=index, version="test")
    return {"root": root, "prep": prep, "cs": cs}


def _write_canaries(layout, name, fillers):
    d = layout["root"] / name
    d.mkdir()
    cs = layout["cs"]
    for f, rows in (("blocks", cs.blocks), ("canaries", cs.canaries), ("fillers", fillers)):
        write_jsonl(d / f"{f}.jsonl", rows)
    (d / "manifest.json").write_text(json.dumps({
        "canary_set_id": name, "base_index": {"sha256": _sha(layout["prep"] / "base_index" / "base_index.npz")}}))
    return d


def _build(layout, canaries, corpus_id):
    out = layout["root"] / f"corpora-{corpus_id}"
    build_mod.main(["--prepared", str(layout["prep"]), "--canaries", str(canaries), "--out", str(out),
                    "--corpus-id", corpus_id, "--window-len", str(WINDOW_LEN), "--window-multiple", str(MULTIPLE),
                    "--placement-seed", "5"])
    return out


def _validate(layout, canaries, out, corpus_id, expect, test6="both"):
    validate_mod.main(["--prepared", str(layout["prep"]), "--canaries", str(canaries), "--corpus-dir", str(out),
                       "--corpus-id", corpus_id, "--window-len", str(WINDOW_LEN), "--window-multiple", str(MULTIPLE),
                       "--test6", test6, "--expect", str(expect)])


def test_a_clean_build_marks_itself_passed_and_validates_again_identically(layout, capsys):
    canaries = _write_canaries(layout, "clean", layout["cs"].fillers)
    out = _build(layout, canaries, "clean-v1")
    assert (out / "build_manifest.json").exists() and (out / "corpora.parquet").exists()
    assert not (out / "build_failed.json").exists()
    seconds = json.loads((out / "build_manifest.json").read_text())["seconds"]["validate_tests"]
    assert {"test 2", "test 3", "test 10", "test 6 fast clean-v1-A", "test 8 clean-v1-B"} <= set(seconds)
    capsys.readouterr()
    _validate(layout, canaries, out, "clean-v1", out / "build_manifest.json")
    verdict = json.loads(capsys.readouterr().out)
    assert verdict["identical_to_expected"] is True and verdict["problems"] == {}
    assert "test 6 exhaustive clean-v1-A" in verdict["seconds"] and "test 6 fast clean-v1-A" in verdict["seconds"]


def test_a_build_whose_records_carry_the_other_sides_values_fails_and_validates_again_identically(layout, capsys):
    cs = layout["cs"]
    side = {b.block_id: b.side for b in cs.blocks}
    victims = [c for c in cs.canaries if side[c.block_id] == "B"][:2]
    leaked = [victims[0].fields["city"].value, victims[1].fields["account_id"].secret]
    fillers = list(cs.fillers)
    for k, value in enumerate(leaked):  # two fillers (in both corpora) quote a B canary's city and secret
        f = fillers[k]
        r = f.renderings[f.train_format]
        renderings = dict(f.renderings)
        renderings[f.train_format] = dataclasses.replace(r, text=f"{r.text} {value}")
        fillers[k] = dataclasses.replace(f, renderings=renderings)
    canaries = _write_canaries(layout, "leaky", fillers)
    with pytest.raises(SystemExit, match="invariant tests failed"):
        _build(layout, canaries, "leaky-v1")
    out = layout["root"] / "corpora-leaky-v1"
    assert (out / "build_failed.json").exists()
    assert not (out / "build_manifest.json").exists() and not (out / "corpora.parquet").exists()
    recorded = json.loads((out / "build_failed.json").read_text())["invariant_problems"]
    assert any(leaked[0] in p for p in recorded["6"]) and any(leaked[1] in p for p in recorded["6"])
    capsys.readouterr()
    _validate(layout, canaries, out, "leaky-v1", out / "build_failed.json")  # both forms; exits 0 only if identical
    verdict = json.loads(capsys.readouterr().out)
    assert verdict["identical_to_expected"] is True and verdict["problems"]["6"] == len(recorded["6"])
    # And a different problem list is a failure of the side-by-side check, not a pass.
    other = out / "other.json"
    other.write_text(json.dumps({"invariant_problems": {"6": recorded["6"][:-1]}}))
    with pytest.raises(SystemExit, match="differ from --expect"):
        _validate(layout, canaries, out, "leaky-v1", other, test6="fast")


def test_a_stream_that_does_not_match_its_checksum_refuses(layout, tmp_path):
    import shutil
    prep = tmp_path / "prepared"
    shutil.copytree(layout["prep"], prep)
    s = np.fromfile(prep / "stream_val.bin", dtype=np.uint16)
    s[5] = 2 if s[5] != 2 else 3
    s.tofile(prep / "stream_val.bin")
    with pytest.raises(SystemExit, match="stream_val.bin do not match the checksums"):
        validate_mod.load_prepared(prep)
