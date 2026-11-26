"""D-053: every job of both runs of a core pair runs one source tree; the commit is recorded, not compared.

R0k's chain ran 8f3303f6 for steps 0-175 and ba9bf840 after the resume fix, and its records showed one
commit: run_manifest.json is written by the first job only. For a core pair that would be silent code
mixing. The identity is recorded per job, training refuses a job that would mix a pair, and test 11's
cross-table check (`validate_pairs`) sees it in the analysis.
"""

from __future__ import annotations

import shutil

import pyarrow as pa
import pytest

from recordleak.canary.schema import TABLES, pair_code_problems, validate_pairs
from recordleak.train.runconfig import load_run
from recordleak.train.state import code_identity

ID = {"code_commit": "a" * 40, "code_tree_sha256": "1" * 64}


def job(run, jid, **code):
    return {"run_id": run, "slurm_job_id": jid, "job_kind": "train", **{**ID, **code}}


def test_one_identity_across_both_runs_passes():
    assert pair_code_problems(("R1", "R2"), [job("R1", "1"), job("R1", "2"), job("R2", "3")]) == []


def test_a_new_commit_with_the_same_source_is_not_a_problem():
    """A docs-only commit, or the golden-hash commit: nothing the run depends on moved, and the check has no
    override, so refusing here would be a false positive of the worst kind."""
    assert pair_code_problems(("R1", "R2"), [job("R1", "1"), job("R2", "3", code_commit="b" * 40)]) == []


@pytest.mark.parametrize("change", [{"code_commit": "b" * 40, "code_tree_sha256": "2" * 64},  # new code, new commit
                                    {"code_tree_sha256": "2" * 64},      # uncommitted edits, same commit
                                    {"code_commit": None, "code_tree_sha256": None}])  # a job from before D-053
def test_a_second_source_tree_in_either_run_is_a_problem(change):
    for jobs in ([job("R1", "1"), job("R1", "2", **change)],            # inside one run's chain
                 [job("R1", "1"), job("R2", "3", **change)]):           # across the pair
        problems = pair_code_problems(("R1", "R2"), jobs)
        assert len(problems) == 1 and "mixes code" in problems[0] and "(D-053)" in problems[0]


def test_other_runs_and_copy_jobs_do_not_count():
    jobs = [job("R1", "1"), job("R3", "9", code_tree_sha256="2" * 64),
            {**job("R2", "4", code_tree_sha256="3" * 64), "job_kind": "copy"}]
    assert pair_code_problems(("R1", "R2"), jobs) == []


def test_validate_pairs_reads_the_pairs_from_runs():
    runs = pa.Table.from_pylist([{f.name: None for f in TABLES["runs"].schema} | {"run_id": r, "paired_run_id": m}
                                 for r, m in (("R1", "R2"), ("R2", "R1"), ("R0b", None))], schema=TABLES["runs"].schema)
    jobs = pa.Table.from_pylist([{f.name: None for f in TABLES["jobs"].schema} | j for j in
                                 (job("R1", "1"), job("R2", "2", code_tree_sha256="2" * 64), job("R0b", "3"))],
                                schema=TABLES["jobs"].schema)
    problems = validate_pairs(runs, jobs)
    assert len(problems) == 1 and problems[0].startswith("pair R1/R2 mixes code")


def test_the_tree_hash_sees_an_edit_the_commit_does_not(tmp_path):
    repo = tmp_path / "repo"
    for d in ("recordleak", "third_party/nanoGPT"):
        (repo / d).mkdir(parents=True)
        (repo / d / "m.py").write_text("x = 1\n")
    (repo / "notes.txt").write_text("not code")
    before = code_identity(repo)
    (repo / "notes.txt").write_text("changed, still not code")
    assert code_identity(repo) == before
    (repo / "third_party/nanoGPT/m.py").write_text("x = 2\n")
    assert code_identity(repo)["code_tree_sha256"] != before["code_tree_sha256"]


def test_the_core_configs_pair_up_both_ways():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "configs" / "runs"
    want = {"R1": "R2", "R2": "R1", "R3": "R4", "R4": "R3", "R5": "R6", "R6": "R5"}
    import tomllib
    for run, mate in want.items():
        assert tomllib.loads((root / f"{run}.toml").read_text())["run"]["paired_run_id"] == mate


def test_a_pairing_that_is_not_reciprocated_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("RL_SCRATCH", str(tmp_path))
    monkeypatch.setenv("RL_DURABLE", str(tmp_path))
    src = __import__("pathlib").Path(__file__).resolve().parents[1] / "configs" / "runs"
    for r in ("R1", "R2"):
        shutil.copy(src / f"{r}.toml", tmp_path / f"{r}.toml")
    load_run(tmp_path / "R1.toml")  # reciprocated: fine
    (tmp_path / "R2.toml").write_text((tmp_path / "R2.toml").read_text().replace('paired_run_id = "R1"', 'paired_run_id = "R9"'))
    with pytest.raises(ValueError, match="which pairs with 'R9', not R1"):
        load_run(tmp_path / "R1.toml")
    (tmp_path / "R2.toml").unlink()
    with pytest.raises(ValueError, match="names no other run config"):
        load_run(tmp_path / "R1.toml")
