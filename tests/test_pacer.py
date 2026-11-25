"""The determinism check's pacing (D-037): the run config's kill_pace derives the per-step sleep from the
time Slurm has left the job, so the kill lands mid-run whatever the card's step time. On 2026-11-25 R0k was
submitted through the chain driver, which did not carry a hand-set sleep variable, and finished unkilled.
Every way the pacing could test nothing must be an error, not a silent no-op.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import subprocess

from recordleak.train.runconfig import StepPacer, parse_slurm_duration, slurm_seconds_left

SPEC = SimpleNamespace(run_id="R0k", resume_every_steps=25, kill_pace=2.0)


@pytest.mark.parametrize("text,seconds", [
    ("2:51", 171), ("3", 180), ("1:02:03", 3723), ("0:00", 0), ("1-00:00:00", 86400),
    ("2-03", 2 * 86400 + 3 * 3600), ("1-02:03", 86400 + 7200 + 180), (" 12:00 \n", 720),
])
def test_slurm_durations(text, seconds):
    assert parse_slurm_duration(text) == seconds


@pytest.mark.parametrize("text", ["UNLIMITED", "INVALID", "NOT_SET", "", "1:2:3:4", "1-2:3:4:5"])
def test_what_is_not_a_duration_is_refused(text):
    with pytest.raises(ValueError):
        parse_slurm_duration(text)


def pacer(factor, left=170, spec=SPEC, start_step=0, env=None):
    slept, logged = [], []
    spec = SimpleNamespace(**{**vars(spec), "kill_pace": float(factor) if factor is not None else 0.0})
    p = StepPacer(spec, start_step, env=env or {}, seconds_left=lambda: (left, "test"), sleep=slept.append, log=logged.append)
    return p, slept, logged


def test_the_delay_is_derived_from_the_time_left():
    p, slept, logged = pacer("2", left=170)
    for step in range(1, 6):
        p(step, 336)
    # 2 x 170 s over the 335 steps left after step 1, computed once and held.
    assert slept == [pytest.approx(2 * 170 / 335)] * 5
    assert "reading this job's time left" in logged[0]  # logged before the call, so a hang shows
    assert "near step 168" in logged[1] and "checkpoint at step 150" in logged[1]


def test_the_same_limit_on_a_faster_card_gives_the_same_kill_point():
    """The point: the delay does not depend on the hardware's step time, only on the limit and the steps."""
    a, _, la = pacer("2", left=170)
    b, _, lb = pacer("2", left=170)
    a(1, 336), b(1, 336)
    assert a.delay == b.delay and la == lb


def test_unset_is_a_no_op():
    p, slept, logged = pacer(None)
    p(1, 336)
    assert slept == [] and logged == []


def test_a_resumed_job_runs_unpaced():
    p, slept, logged = pacer("2", start_step=150)
    p(151, 336)
    assert slept == [] and logged == []


def test_the_old_environment_variable_is_refused():
    """A hand recipe that still sets it would otherwise look paced and not be."""
    with pytest.raises(ValueError, match="kill_pace"):
        pacer("2", env={"RL_TEST_PACE": "2"})


@pytest.mark.parametrize("extra,match", [("kill_pace = 1.0\nresume_every_steps = 25", "finish before"),
                                         ("kill_pace = 2.0", "resume_every_steps")])
def test_a_config_whose_pacing_could_test_nothing_is_refused(tmp_path, monkeypatch, extra, match):
    """R0b checkpoints by wall clock and sets no resume_every_steps."""
    from recordleak.train.runconfig import load_run
    monkeypatch.setenv("RL_SCRATCH", str(tmp_path))
    monkeypatch.setenv("RL_DURABLE", str(tmp_path))
    src = (Path(__file__).resolve().parent.parent / "configs" / "runs" / "R0b.toml").read_text()
    assert "resume_every_steps" not in src
    (tmp_path / "r.toml").write_text(src.replace("[checkpoints]\n", f"[checkpoints]\n{extra}\n", 1))
    with pytest.raises(ValueError, match=match):
        load_run(tmp_path / "r.toml")


def test_r0k_carries_everything_its_kill_test_needs(monkeypatch, tmp_path):
    """So a chain-driver submission runs the test as designed (2026-11-25)."""
    from recordleak.train.runconfig import load_run
    monkeypatch.setenv("RL_SCRATCH", str(tmp_path))
    monkeypatch.setenv("RL_DURABLE", str(tmp_path))
    spec = load_run(Path(__file__).resolve().parent.parent / "configs" / "runs" / "R0k.toml")
    assert spec.kill_pace == 2.0 and spec.resume_every_steps == 25
    assert spec.slurm_time == "00:03:00" and spec.slurm_chain_depth >= 2


@pytest.mark.parametrize("factor", ["1", "0.5"])
def test_a_factor_that_lets_the_run_finish_is_refused(factor):
    with pytest.raises(ValueError):
        pacer(factor)


def test_pacing_a_run_that_checkpoints_by_wall_clock_is_refused():
    with pytest.raises(ValueError):
        pacer("2", spec=SimpleNamespace(run_id="R1", resume_every_steps=0))


def test_a_kill_before_the_first_checkpoint_is_refused():
    p, _, _ = pacer("8")   # 335 / 8 = 41 steps: kill near step 42, checkpoint at 25 - still fine
    p(1, 336)
    q, _, _ = pacer("20")  # 335 / 20 = 16 steps: the kill would come before step 25
    with pytest.raises(RuntimeError):
        q(1, 336)


def test_no_time_or_no_steps_left_is_refused():
    p, _, _ = pacer("2", left=0)
    with pytest.raises(RuntimeError):
        p(1, 336)


def test_the_end_time_slurm_exports_is_preferred_and_needs_no_scheduler(monkeypatch):
    def no_squeue(*a, **k):
        raise AssertionError("squeue must not be called when SLURM_JOB_END_TIME is set")
    monkeypatch.setattr(subprocess, "run", no_squeue)
    env = {"SLURM_JOB_END_TIME": "1000180", "SLURM_JOB_ID": "1"}
    assert slurm_seconds_left(env=env, now=lambda: 1000000.4) == (179, "SLURM_JOB_END_TIME")


def test_squeue_is_the_fallback(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout="2:51\n"))
    assert slurm_seconds_left(env={"SLURM_JOB_ID": "1"}) == (171, "squeue")


def test_a_squeue_that_blocks_fails_loudly(tmp_path, monkeypatch):
    """Job 12136291: killed at its limit with no step logged. A blocking squeue must not eat the limit."""
    fake = tmp_path / "squeue"
    fake.write_text("#!/bin/sh\nsleep 30\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    with pytest.raises(RuntimeError, match="did not answer"):
        slurm_seconds_left(env={"SLURM_JOB_ID": "1"}, timeout_s=0.5)


def test_outside_slurm_is_refused():
    with pytest.raises(RuntimeError, match="needs a Slurm job"):
        slurm_seconds_left(env={})
