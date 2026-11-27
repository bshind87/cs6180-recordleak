"""slurm/copy_run.sbatch, run for real in a sandbox repo (its own site.env, scratch and durable folders).

A run is copied only once evaluated; --no-eval exists only for the determinism check's runs R0b, R0r and R0k
(2026-11-27), which were never evaluated and are the evidence behind checks/det_check*.json. Any other run
with --no-eval is refused, and resume checkpoints never reach durable storage.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (shutil.which("sha256sum") and shutil.which("tar")), reason="needs sha256sum and tar")


@pytest.fixture
def sandbox(tmp_path):
    repo = tmp_path / "repo"
    (repo / "slurm").mkdir(parents=True)
    for f in ("common.sh", "copy_run.sbatch", "copy_list.txt"):
        shutil.copy(REPO / "slurm" / f, repo / "slurm" / f)
    scratch, durable, env = tmp_path / "scratch", tmp_path / "durable", tmp_path / "env"
    (repo / "slurm" / "site.env").write_text(f"RL_DURABLE={durable}\nRL_ENV={env}\nRL_SCRATCH={scratch}\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "module").write_text("#!/bin/sh\nexit 0\n")  # Lmod is not on the laptop
    (bin_dir / "module").chmod(0o755)

    def run_dir(name, evaluated=True):
        d = scratch / "runs" / name
        (d / "ckpt").mkdir(parents=True)
        (d / "outputs").mkdir()
        for f, text in (("final_fp16.pt", "w"), ("ckpt/step_000000021.pt", "c"), ("config.toml", "x=1\n"),
                        ("run_manifest.json", "{}"), ("outputs/train_loss.parquet", "p"), ("TRAIN_DONE", "{}"),
                        ("resume.pt", "optimizer state")):
            (d / f).write_text(text)
        if evaluated:
            (d / "EVAL_DONE").write_text("{}")
        return d

    def copy(*args):
        env_vars = {**os.environ, "SLURM_SUBMIT_DIR": str(repo), "PATH": f"{bin_dir}:{os.environ['PATH']}"}
        return subprocess.run(["bash", str(repo / "slurm" / "copy_run.sbatch"), *args], env=env_vars,
                              capture_output=True, text=True, timeout=60)

    return run_dir, copy, durable


def test_an_evaluated_run_is_copied_and_verified_without_its_resume_checkpoint(sandbox):
    run_dir, copy, durable = sandbox
    run_dir("R1")
    p = copy("R1")
    assert p.returncode == 0, p.stderr
    dst = durable / "runs" / "R1"
    assert (dst / "COPY_VERIFIED").exists() and (dst / "final_fp16.pt").exists() and (dst / "ckpt" / "step_000000021.pt").exists()
    assert not (dst / "resume.pt").exists()


def test_an_unevaluated_run_is_refused_unless_it_is_a_determinism_run_with_no_eval(sandbox):
    run_dir, copy, durable = sandbox
    run_dir("R0b", evaluated=False)
    p = copy("R0b")
    assert p.returncode != 0 and "EVAL_DONE missing" in p.stderr
    p = copy("R0b", "--no-eval")
    assert p.returncode == 0, p.stderr
    assert (durable / "runs" / "R0b" / "COPY_VERIFIED").exists()


@pytest.mark.parametrize("run", ["R1", "TPd", "CTL-decay50", "R0"])
def test_no_eval_is_refused_for_any_other_run(sandbox, run):
    run_dir, copy, durable = sandbox
    run_dir(run, evaluated=False)
    p = copy(run, "--no-eval")
    assert p.returncode != 0 and "--no-eval is only for R0b R0r R0k" in p.stderr
    assert not (durable / "runs" / run).exists()
