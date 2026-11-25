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


# Phase checkpoints (D-025): the end of the `early` and `middle` windows, plus these offsets after each,
# wherever they fall before decay starts.
PHASE_OFFSETS = (0.0, 1 / 64, 1 / 32, 1 / 16, 1 / 8)


def core_eval_steps(max_steps: int, n_log: int, decay_start_frac: float,
                    phase_ends: tuple[float, ...] = (0.33, 0.66)) -> list[int]:
    """Evaluation checkpoints of a core run (D-022, D-025, design.md §5), as optimizer steps:
    - `n_log` log-spaced points halving down from 1/8 of training (1/8, 1/16, ...);
    - every 1/32 after 1/8, through the final step (28 points);
    - the phase checkpoints before decay starts."""
    if n_log < 1:
        raise ValueError("n_log must be at least 1: 1/8 of training is the first log-spaced point")
    fracs = {2.0 ** -(3 + k) for k in range(n_log)}
    fracs |= {k / 32 for k in range(5, 33)}
    fracs |= {e + o for e in phase_ends for o in PHASE_OFFSETS if e + o < decay_start_frac}
    return sorted({min(max(round(f * max_steps), 1), max_steps) for f in fracs})
