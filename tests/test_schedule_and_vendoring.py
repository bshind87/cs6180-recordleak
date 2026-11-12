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
