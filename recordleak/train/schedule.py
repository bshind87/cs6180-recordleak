"""Warmup–stable–decay learning rate (D-025, D-042).

Linear warmup over warmup_frac of training, constant until decay_start_frac, then a linear decay
reaching min_lr at the final step. Linear is chosen for simplicity and interpretability, not for
best final loss (D-042); runs.lr_decay_shape records it.
"""

from __future__ import annotations

DECAY_SHAPES = ("linear",)


def wsd_lr(step: int, max_steps: int, lr: float, min_lr: float, warmup_frac: float, decay_start_frac: float) -> float:
    if not 0 <= warmup_frac <= decay_start_frac <= 1:
        raise ValueError(f"need 0 <= warmup_frac <= decay_start_frac <= 1, got {warmup_frac}, {decay_start_frac}")
    warmup_end = round(warmup_frac * max_steps)
    decay_start = round(decay_start_frac * max_steps)
    if step < warmup_end:
        return lr * (step + 1) / warmup_end
    if step < decay_start or max_steps - 1 <= decay_start:
        return lr
    frac = (step - decay_start) / (max_steps - 1 - decay_start)
    return lr + (min_lr - lr) * min(frac, 1.0)
