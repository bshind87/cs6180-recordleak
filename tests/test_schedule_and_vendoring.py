from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

from recordleak.train.schedule import wsd_lr

VENDORED = Path(__file__).resolve().parent.parent / "third_party" / "nanoGPT"


def lrs(max_steps=100, warmup=0.1, decay=0.8):
    return [wsd_lr(s, max_steps, 1.0, 0.1, warmup, decay) for s in range(max_steps)]


def test_warmup_is_linear_and_reaches_the_peak():
    lr = lrs()
    assert lr[0] == pytest.approx(0.1) and lr[9] == pytest.approx(1.0)
    assert all(a < b for a, b in zip(lr[:10], lr[1:10]))


def test_stable_phase_is_exactly_constant_until_decay_starts():
    assert set(lrs()[10:80]) == {1.0}


def test_decay_is_linear_and_ends_at_min_lr_on_the_final_step():
    lr = lrs()[80:]
    steps = [b - a for a, b in zip(lr, lr[1:])]
    assert all(d == pytest.approx(steps[0]) for d in steps) and steps[0] < 0
    assert lr[-1] == pytest.approx(0.1)


def test_model_and_optimizer_code_are_upstream_unchanged():
    """D-006: the model and optimizer are nanoGPT's. train.py is ours to change; these files are not."""
    table = (VENDORED / "VENDORED.md").read_text()
    for name in ("model.py", "configurator.py", "LICENSE"):
        want = re.search(rf"\| `{re.escape(name)}` \| `([0-9a-f]{{64}})` \|", table).group(1)
        assert hashlib.sha256((VENDORED / name).read_bytes()).hexdigest() == want, name


def test_core_eval_schedule():
    from recordleak.train.schedule import core_eval_steps
    steps = core_eval_steps(3200, n_log=4, decay_start_frac=0.8)
    assert steps == sorted(set(steps)) and steps[-1] == 3200
    assert {50, 100, 200, 400} <= set(steps)  # 1/64 .. 1/8: four log-spaced points halving from 1/8
    assert {3200 * k // 32 for k in range(5, 33)} <= set(steps)  # every 1/32 after 1/8: 28 points
    phase = {round((e + o) * 3200) for e in (0.33, 0.66) for o in (0, 1 / 64, 1 / 32, 1 / 16, 1 / 8) if e + o < 0.8}
    assert phase <= set(steps) and len(phase) == 10
    assert len(steps) == len({50, 100, 200, 400} | {3200 * k // 32 for k in range(5, 33)} | phase)


def test_a_core_run_refuses_an_undecided_log_spaced_count():
    import types
    from recordleak.train.runconfig import evaluation_steps
    spec = types.SimpleNamespace(run_id="R1", eval_schedule="core", eval_log_points=0, decay_start_frac=0.8, eval_steps=())
    with pytest.raises(SystemExit, match="not decided"):
        evaluation_steps(spec, 3200)
