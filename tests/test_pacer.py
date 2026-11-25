"""The determinism check's pacing (D-037): RL_TEST_PACE derives the per-step sleep from the time Slurm has
left the job, so the kill lands mid-run whatever the card's step time. On H200 on 2026-11-25, R0k finished
336 steps in 38 s inside a 3-minute limit and was never killed. Every way the pacing could test nothing must
be an error, not a silent no-op.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from recordleak.train.runconfig import StepPacer, parse_slurm_duration

SPEC = SimpleNamespace(run_id="R0k", resume_every_steps=25)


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


def pacer(factor, left=170, spec=SPEC):
    slept, logged = [], []
    p = StepPacer(spec, env={"RL_TEST_PACE": factor} if factor is not None else {},
                  seconds_left=lambda: left, sleep=slept.append, log=logged.append)
    return p, slept, logged


def test_the_delay_is_derived_from_the_time_left():
    p, slept, logged = pacer("2", left=170)
    for step in range(1, 6):
        p(step, 336)
    # 2 x 170 s over the 335 steps left after step 1, computed once and held.
    assert slept == [pytest.approx(2 * 170 / 335)] * 5
    assert "near step 168" in logged[0] and "checkpoint at step 150" in logged[0]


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
