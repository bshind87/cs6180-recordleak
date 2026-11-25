"""Static checks on the Explorer job scripts: rules that a script missing them would break silently."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

SLURM = Path(__file__).resolve().parent.parent / "slurm"
SCRIPTS = sorted(SLURM.glob("*.sbatch"))
GPU_SCRIPTS = [p for p in SCRIPTS if re.search(r"^#SBATCH --gres=gpu", p.read_text(), re.M)]


def test_there_are_scripts_to_check():
    assert SCRIPTS and GPU_SCRIPTS


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_strict_mode(path):
    assert re.search(r"^set -euo pipefail$", path.read_text(), re.M)


# Their class comes from the run config, through the chain driver; training checks it at start.
CONFIG_DRIVEN = {"train.sbatch", "eval.sbatch"}


@pytest.mark.parametrize("path", GPU_SCRIPTS, ids=lambda p: p.name)
def test_gpu_jobs_request_one_gpu_of_a_named_type(path):
    """One GPU of a named type, never a bare gpu:1 (D-046). The A100 gres string does not tell its two
    classes apart, so an A100 request also needs the constraint, except in train and eval, which take
    their request from the run config and must not hard-code a constraint."""
    text = path.read_text()
    m = re.search(r"^#SBATCH --gres=gpu:(h200|a100):1$", text, re.M)
    assert m, path.name
    pinned = re.search(r"^#SBATCH --constraint=a100@80g$", text, re.M)
    if path.name in CONFIG_DRIVEN:
        assert not pinned
    else:
        assert bool(pinned) == (m.group(1) == "a100")


RUN_CONFIGS = sorted((SLURM.parent / "configs" / "runs").glob("*.toml"))


@pytest.mark.parametrize("path", RUN_CONFIGS, ids=lambda p: p.name)
def test_every_run_config_states_its_slurm_request(path):
    """No run falls back to the core defaults by accident: time and GPU class are written down."""
    import tomllib
    cfg = tomllib.loads(path.read_text()).get("slurm", {})
    assert "time" in cfg and ("constraint" in cfg or "match_gpu_of" in cfg), path.name


@pytest.mark.parametrize("path", GPU_SCRIPTS, ids=lambda p: p.name)
def test_gpu_jobs_refuse_more_than_one_visible_device(path):
    assert re.search(r"^require_single_gpu$", path.read_text(), re.M)


def test_require_single_gpu():
    fn = re.search(r"^require_single_gpu\(\) \{.*?^\}", (SLURM / "common.sh").read_text(), re.M | re.S).group(0)
    def run(value):
        script = f'set -euo pipefail\ndie() {{ echo "$*" >&2; exit 1; }}\n{fn}\nrequire_single_gpu\n'
        env = {"PATH": "/usr/bin:/bin"} | ({} if value is None else {"CUDA_VISIBLE_DEVICES": value})
        return subprocess.run(["bash", "-c", script], env=env, capture_output=True).returncode
    assert run("0") == 0 and run("3") == 0
    assert run("0,1") != 0 and run("") != 0 and run(None) != 0


def test_every_job_runs_python_unbuffered():
    """A SIGKILLed job keeps its last log lines only if Python's output is unbuffered (2026-11-25: R0k, BM)."""
    assert re.search(r"^export PYTHONUNBUFFERED=1$", (SLURM / "common.sh").read_text(), re.M)
    for path in SCRIPTS:
        assert 'source "$SLURM_SUBMIT_DIR/slurm/common.sh"' in path.read_text(), path.name
