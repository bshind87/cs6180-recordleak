"""Run configuration for the training loop: one TOML file per run, read by train.py.

Paths may use environment variables ($RL_SCRATCH, $RL_DURABLE) and are otherwise relative to the
TOML file. Unknown keys are refused, so a misspelt setting cannot silently fall back to a default.
"""

from __future__ import annotations

import json
import os
import signal
import time
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

import pyarrow.parquet as pq

from recordleak.train.loader import WindowLoader, check_pinned_order, open_tokens, shuffle_boundaries
from recordleak.train.schedule import DECAY_SHAPES


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    run_dir: Path
    seed: int
    data_order_seed: int
    tokens: Path
    window_len: int
    pad_id: int
    placements: Path
    spans: Path
    n_layer: int
    n_head: int
    n_embd: int
    vocab_size: int
    learning_rate: float
    min_lr: float
    warmup_frac: float
    decay_start_frac: float
    batch_size: int
    gradient_accumulation_steps: int
    eval_steps: tuple[int, ...]
    # [checkpoints] eval_schedule = "core": computed from max_steps at start (schedule.core_eval_steps)
    # instead of listed. eval_log_points = 0 means not decided yet, and a core run refuses to start.
    lr_decay_shape: str = "linear"
    bias: bool = False
    dropout: float = 0.0
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    device: str = "cuda"
    precision: str = "bf16"
    compile: bool = True
    deterministic: bool = True
    resume_every_minutes: float = 30.0
    resume_every_steps: int = 0  # tests only: checkpoint every N steps instead of by wall clock
    eval_schedule: str = ""
    eval_log_points: int = 0
    canaries: Path | None = None  # [eval]: the canary set evaluation reads
    tokenizer: Path | None = None  # [eval]: tokenizer.json of the prepared base
    # [slurm]: what each job asks Slurm for (read by the chain driver), and the GPU class training checks
    # at start. Defaults are the core runs' values: one H200 (D-046).
    slurm_partition: str = "gpu"
    slurm_time: str = "08:00:00"
    slurm_eval_time: str = "04:00:00"
    slurm_cpus_per_task: int = 4
    slurm_mem: str = "32G"
    slurm_constraint: str = ""
    slurm_exclude: str = ""
    slurm_match_gpu_of: str = ""
    slurm_chain_depth: int = 4
    slurm_gres: str = "gpu:h200:1"
    slurm_gpu_types: tuple[str, ...] = ("h200",)  # device-name substrings training accepts; empty = any
    extra: dict = field(default_factory=dict)

    @property
    def block_size(self) -> int:
        return self.window_len - 1

    @property
    def windows_per_step(self) -> int:
        return self.batch_size * self.gradient_accumulation_steps

    @property
    def dtype(self) -> str:
        return {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}[self.precision]

    def nanogpt_overrides(self) -> dict:
        """The vendored train.py globals this run sets, under their nanoGPT names."""
        return {
            "n_layer": self.n_layer, "n_head": self.n_head, "n_embd": self.n_embd, "block_size": self.block_size,
            "bias": self.bias, "dropout": self.dropout, "learning_rate": self.learning_rate, "min_lr": self.min_lr,
            "weight_decay": self.weight_decay, "beta1": self.beta1, "beta2": self.beta2, "grad_clip": self.grad_clip,
            "batch_size": self.batch_size, "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "device": self.device, "dtype": self.dtype, "compile": self.compile, "out_dir": str(self.run_dir),
        }


SECTIONS = ("run", "data", "model", "optim", "system", "checkpoints", "eval", "slurm")


def load_run(path: str | os.PathLike) -> RunSpec:
    path = Path(path)
    raw = tomllib.loads(path.read_text())
    unknown_sections = set(raw) - set(SECTIONS)
    if unknown_sections:
        raise ValueError(f"{path}: unknown sections {sorted(unknown_sections)}")
    flat = {(f"slurm_{k}" if section == "slurm" else k): v for section in SECTIONS for k, v in raw.get(section, {}).items()}
    names = {f.name for f in fields(RunSpec)} - {"extra"}
    unknown = set(flat) - names
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    for key in ("run_dir", "tokens", "placements", "spans", "canaries", "tokenizer"):
        if key not in flat:
            continue
        expanded = os.path.expandvars(flat[key])
        if "$" in expanded:
            raise ValueError(f"{path}: {key} = {flat[key]!r} names an unset environment variable")
        flat[key] = (path.parent / expanded).resolve()
    flat["eval_steps"] = tuple(sorted(set(flat.get("eval_steps", ()))))
    if "slurm_gpu_types" in flat:
        flat["slurm_gpu_types"] = tuple(flat["slurm_gpu_types"])
    spec = RunSpec(**flat)
    if spec.precision not in ("bf16", "fp16", "fp32"):
        raise ValueError(f"{path}: precision must be bf16, fp16 or fp32")
    if spec.lr_decay_shape not in DECAY_SHAPES:
        raise ValueError(f"{path}: lr_decay_shape must be one of {DECAY_SHAPES} (D-042)")
    return spec


def build_loader(spec: RunSpec) -> WindowLoader:
    check_pinned_order()
    tokens = open_tokens(spec.tokens, spec.window_len)
    t = pq.read_table(spec.placements, columns=["window_idx", "item_id", "occurrence_idx"]).to_pylist()
    placements = {r["window_idx"]: (r["item_id"], r["occurrence_idx"]) for r in t}
    if len(placements) != len(t):
        raise ValueError(f"{spec.placements}: more than one record in a window")
    spans = [tuple(s) for s in json.loads(spec.spans.read_text())]
    boundaries = shuffle_boundaries(tokens.shape[0], spans)
    return WindowLoader(tokens, spec.pad_id, placements, boundaries, spec.data_order_seed, spec.windows_per_step)


def test_kill_point(point: str, step: int) -> None:
    """Tests only. RL_TEST_KILL=<step>:<point> makes the process SIGKILL itself there: a hard kill,
    with no chance to clean up, exactly as Slurm's TIMEOUT delivers it after the grace period."""
    want = os.environ.get("RL_TEST_KILL")
    if want and want == f"{step}:{point}":
        os.kill(os.getpid(), signal.SIGKILL)


def test_step_delay() -> None:
    """Determinism check only (D-037). RL_TEST_STEP_SLEEP_S=<seconds> sleeps after every step, so a short
    run outlasts its Slurm time limit and is killed by it mid-run, at a point nobody chose. Sleeping
    changes no number the run computes."""
    delay = os.environ.get("RL_TEST_STEP_SLEEP_S")
    if delay:
        time.sleep(float(delay))


def require_hard_kill_semantics() -> None:
    """Slurm ends a job at its time limit with SIGTERM, then SIGKILL. With no SIGTERM handler, Python
    dies at once with no cleanup, as under SIGKILL, which is what the resume tests check. A handler
    would add a graceful path the guarantee must not depend on (D-027), so its presence is an error."""
    if signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL:
        raise RuntimeError("a SIGTERM handler is installed; resume must not depend on a graceful stop")


def evaluation_steps(spec: RunSpec, max_steps: int) -> list[int]:
    """The run's evaluation checkpoints, for training and evaluation alike."""
    if spec.eval_schedule == "core":
        if spec.eval_log_points < 1:
            raise SystemExit(f"{spec.run_id}: eval_log_points is not decided yet (it is set with the exposure "
                             "benchmark, plan.md); refusing to train on a placeholder schedule")
        from recordleak.train.schedule import core_eval_steps
        return core_eval_steps(max_steps, spec.eval_log_points, spec.decay_start_frac)
    if spec.eval_schedule:
        raise SystemExit(f"{spec.run_id}: unknown eval_schedule {spec.eval_schedule!r}")
    return sorted(spec.eval_steps)
