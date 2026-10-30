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


@pytest.mark.parametrize("path", GPU_SCRIPTS, ids=lambda p: p.name)
def test_gpu_jobs_request_one_a100_on_the_80gb_class(path):
    """D-036: one class only, never mixed; the gres string alone does not tell the classes apart."""
    text = path.read_text()
    assert re.search(r"^#SBATCH --gres=gpu:a100:1$", text, re.M)
    assert re.search(r"^#SBATCH --constraint=a100@80g$", text, re.M)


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
