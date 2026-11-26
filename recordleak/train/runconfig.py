"""Run configuration for the training loop: one TOML file per run, read by train.py.

Paths may use environment variables ($RL_SCRATCH, $RL_DURABLE) and are otherwise relative to the
TOML file. Unknown keys are refused, so a misspelt setting cannot silently fall back to a default.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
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
    # [checkpoints] kill_pace: the determinism check's killed run only (R0k, D-037). The job that starts at
    # step 0 is paced to take kill_pace times its time limit, so Slurm kills it mid-run (StepPacer).
    kill_pace: float = 0.0
    # [run] paired_run_id: the core pair's other run (D-020). Training refuses to start a job that would
    # make the pair mix source trees (D-053, state.check_pair_code). Empty for unpaired runs (R0, P1).
    paired_run_id: str = ""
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
    if spec.kill_pace and spec.kill_pace <= 1:
        raise ValueError(f"{path}: kill_pace = {spec.kill_pace}: at 1 or less the run can finish before its limit")
    if spec.kill_pace and not spec.resume_every_steps:
        raise ValueError(f"{path}: kill_pace needs resume_every_steps, so the kill lands after a known checkpoint")
    if spec.paired_run_id:
        mate = path.parent / f"{spec.paired_run_id}.toml"
        if spec.paired_run_id == spec.run_id or not mate.exists():
            raise ValueError(f"{path}: paired_run_id = {spec.paired_run_id!r} names no other run config here")
        back = tomllib.loads(mate.read_text()).get("run", {}).get("paired_run_id")
        if back != spec.run_id:
            raise ValueError(f"{path}: pairs with {spec.paired_run_id}, which pairs with {back!r}, not {spec.run_id}")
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


def parse_slurm_duration(text: str) -> int:
    """A Slurm duration as seconds, in any form Slurm accepts or prints (`squeue -o %L`): MM, MM:SS,
    HH:MM:SS, D-HH, D-HH:MM, D-HH:MM:SS. Anything else (UNLIMITED, INVALID, NOT_SET) is an error."""
    text = text.strip()
    days, _, rest = text.rpartition("-") if "-" in text else ("0", "", text)
    try:
        d, parts = int(days), [int(x) for x in rest.split(":")]
    except ValueError:
        raise ValueError(f"not a Slurm duration: {text!r}") from None
    if "-" in text:   # D-HH, D-HH:MM, D-HH:MM:SS
        if not 1 <= len(parts) <= 3:
            raise ValueError(f"not a Slurm duration: {text!r}")
        h, m, s = (parts + [0, 0])[:3]
    elif len(parts) == 1:
        h, m, s = 0, parts[0], 0
    elif len(parts) == 2:
        h, m, s = 0, parts[0], parts[1]
    elif len(parts) == 3:
        h, m, s = parts
    else:
        raise ValueError(f"not a Slurm duration: {text!r}")
    return ((d * 24 + h) * 60 + m) * 60 + s


SQUEUE_TIMEOUT_S = 30


def slurm_seconds_left(env=os.environ, now=time.time, timeout_s: float = SQUEUE_TIMEOUT_S) -> tuple[int, str]:
    """Seconds until Slurm's time limit ends this job, and where that came from.

    First choice: SLURM_JOB_END_TIME, the job's end as a Unix time, which Slurm exports into batch jobs on
    versions that have it. Reading it needs no scheduler round trip and cannot block. Otherwise `squeue`,
    with a timeout: on a busy scheduler squeue can block for minutes, and a pacing step stuck there would
    eat the time limit before step 1 (suspected in job 12136291). Every failure is an error."""
    end = env.get("SLURM_JOB_END_TIME", "")
    if end:
        return int(int(end) - now()), "SLURM_JOB_END_TIME"
    job_id = env.get("SLURM_JOB_ID")
    if not job_id:
        raise RuntimeError("kill_pace needs a Slurm job: there is no time limit to pace against")
    try:
        out = subprocess.run(["squeue", "-h", "-j", job_id, "-o", "%L"], capture_output=True, text=True,
                             check=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"squeue did not answer within {timeout_s} s, and SLURM_JOB_END_TIME is not set: "
                           "cannot pace against the time limit") from None
    return parse_slurm_duration(out.stdout), "squeue"


KILL_TEST_FAILED = "KILL_TEST_FAILED"


class StepPacer:
    """Determinism check only (D-037). A run whose config sets kill_pace (R0k) sleeps after every step of
    the job that starts at step 0, so that job's remaining steps would take kill_pace times the time Slurm
    has left it. Slurm's time limit then kills it mid-run, at a point nobody chose, whatever the card's own
    step time: the delay is derived from the limit, not guessed. With 2 the kill lands near the middle.
    A job that resumes runs unpaced. Sleeping changes no number the run computes.

    It lives in the run config, not the environment, so every way of submitting the run paces it: on
    2026-11-25 R0k went through the chain driver, which knew nothing of a hand-set variable, and finished
    unkilled. Every way the pacing could test nothing is an error, never a silent no-op."""

    def __init__(self, spec, start_step: int, env=os.environ, seconds_left=slurm_seconds_left, sleep=time.sleep,
                 log=lambda msg: print(msg, flush=True)):  # flushed: the job is about to be SIGKILLed
        if "RL_TEST_PACE" in env:
            raise ValueError("RL_TEST_PACE is gone: the pacing is the run config's [checkpoints] kill_pace")
        self.factor = float(spec.kill_pace) if start_step == 0 else 0.0
        self.spec, self._left, self._sleep, self._log = spec, seconds_left, sleep, log
        self.delay: float | None = None
        if self.factor and self.factor <= 1:
            raise ValueError(f"kill_pace = {self.factor}: at 1 or less the run can finish before its limit")
        if self.factor and not spec.resume_every_steps:
            raise ValueError(f"kill_pace is for the determinism check's killed run; {spec.run_id} checkpoints by wall clock")

    def __call__(self, iter_num: int, max_iters: int) -> None:
        if not self.factor:
            return
        if self.delay is None:
            self._log("test pacing (D-037): reading this job's time left")  # a hang here is visible in the log
            (left, source), steps_left = self._left(), max_iters - iter_num
            if left <= 0 or steps_left <= 0:
                raise RuntimeError(f"cannot pace: {left} s and {steps_left} steps left")
            self.delay = self.factor * left / steps_left
            kill_step = iter_num + int(steps_left / self.factor)
            last_ckpt = kill_step // self.spec.resume_every_steps * self.spec.resume_every_steps
            if last_ckpt <= iter_num:
                raise RuntimeError(f"the kill would land near step {kill_step}, before the first resume checkpoint "
                                   f"after step {iter_num} (every {self.spec.resume_every_steps}): it would test nothing")
            self._log(f"test pacing (D-037): {self.delay:.3f} s per step from {left} s left ({source}) and {steps_left} steps; "
                      f"Slurm should kill this job near step {kill_step}, after the checkpoint at step {last_ckpt}")
        self._sleep(self.delay)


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
