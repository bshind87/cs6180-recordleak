"""Checkpoints, RNG state, markers and state hashes for the training loop (design.md §5, D-027, D-037).

Every write is atomic: written to a temporary file in the same directory, then renamed. A job
killed mid-write leaves the previous file intact, never a partial one.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import os
import random
import socket
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from recordleak.canary.schema import TABLES, raise_if, validate_table

RESUME = "resume.pt"
FINAL_FP16 = "final_fp16.pt"
TRAIN_DONE = "TRAIN_DONE"


def atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _torch_bytes(obj: Any) -> bytes:
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def rng_state() -> dict:
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def save_resume(run_dir: Path, model, optimizer, scaler, next_step: int, extra: dict) -> None:
    """The one resume checkpoint: everything needed to continue at next_step. Only the latest is kept."""
    atomic_bytes(run_dir / RESUME, _torch_bytes({
        "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
        "next_step": next_step, "rng": rng_state(), **extra,
    }))


def load_resume(run_dir: Path, device: str) -> dict | None:
    """Loaded onto the CPU whatever the training device. Each part is then placed by its own owner, exactly as
    in an uninterrupted run: the model by model.to(device), the optimizer's state by its load_state_dict
    policy, and the RNG states stay CPU byte tensors, which torch.set_rng_state requires. Loading onto the
    training device broke the first resume on a GPU (R0k, 2026-11-25: "RNG state must be a
    torch.ByteTensor"); the CPU tests never saw it, since there the device is the CPU. `device` is kept so
    callers say where they train; it does not decide where the checkpoint is loaded."""
    path = run_dir / RESUME
    return torch.load(path, map_location="cpu", weights_only=False) if path.exists() else None


def save_fp16(path: Path, model) -> None:
    """Model weights only, in fp16: an evaluation checkpoint or the final weights (D-022)."""
    atomic_bytes(path, _torch_bytes({k: v.detach().to("cpu", torch.float16) for k, v in model.state_dict().items()}))


def eval_ckpt_path(run_dir: Path, step: int) -> Path:
    return run_dir / "ckpt" / f"step_{step:09d}.pt"


def state_sha256(model, optimizer) -> str:
    """SHA-256 over the exact bytes of every model and optimizer tensor, in a fixed order (D-037)."""
    h = hashlib.sha256()

    def feed(prefix: str, obj: Any) -> None:
        if isinstance(obj, torch.Tensor):
            t = obj.detach().to("cpu").contiguous()
            h.update(f"{prefix}:{t.dtype}:{tuple(t.shape)}".encode())
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b"")
        elif isinstance(obj, dict):
            for k in sorted(obj, key=str):
                feed(f"{prefix}.{k}", obj[k])
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                feed(f"{prefix}[{i}]", v)
        else:
            h.update(f"{prefix}={obj!r}".encode())

    feed("model", model.state_dict())
    feed("optimizer", optimizer.state_dict())
    return h.hexdigest()


def write_marker(path: Path, payload: dict) -> None:
    atomic_bytes(path, (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode())


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _gpu() -> dict:
    if not torch.cuda.is_available():
        return {"gpu_name": None, "gpu_uuid": None, "gpu_memory_mib": None}
    p = torch.cuda.get_device_properties(0)
    uuid = getattr(p, "uuid", None)
    return {"gpu_name": p.name, "gpu_uuid": f"GPU-{uuid}" if uuid else None, "gpu_memory_mib": p.total_memory // 2**20}


CLASS_MIN_MIB = 70 * 1024  # at least this much GPU memory: the 80 GB A100 class (D-036)


def check_gpu_class(spec, gpu_name: str, gpu_mib: int) -> None:
    """Refuse to train on a GPU other than the one the run config asks for, however the job was submitted.

    `match_gpu_of = "R0"`: the same device string as the first training job R0 recorded.
    `match_gpu_of = "self"`: the same as this run's own earlier segments; a first segment takes any A100.
    Otherwise `constraint = "a100@80g"`: an 80 GB card."""
    types = getattr(spec, "slurm_gpu_types", ("h200",))
    if types and not any(t.lower() in gpu_name.lower() for t in types):
        raise RuntimeError(f"this job got {gpu_name!r}; the run config accepts only {list(types)}")
    ref = getattr(spec, "slurm_match_gpu_of", "")
    if ref:
        ref_dir = spec.run_dir if ref == "self" else spec.run_dir.parent / ref
        names = sorted({r["gpu_name"] for p in sorted((ref_dir / "jobs").glob("*.parquet"))
                        for r in pq.read_table(p, columns=["job_kind", "gpu_name"]).to_pylist()
                        if r["job_kind"] == "train" and r["gpu_name"]})
        if not names and ref == "self":
            return  # the run's first segment: it sets the class its later segments and partner follow
        if not names:
            raise RuntimeError(f"match_gpu_of = {ref!r}, but {ref} has not recorded a GPU yet")
        if gpu_name not in names:
            raise RuntimeError(f"this job got {gpu_name!r}, but {ref} ran on {names}: the comparison needs one class")
    elif getattr(spec, "slurm_constraint", "") == "a100@80g" and gpu_mib < CLASS_MIN_MIB:
        raise RuntimeError(f"the run config asks for a100@80g, but this job got {gpu_name!r} with {gpu_mib} MiB")


def requested_class(spec) -> str | None:
    """What the run config asked for, recorded in jobs.slurm_constraint (the device itself is in gpu_name)."""
    if getattr(spec, "slurm_match_gpu_of", ""):
        return f"match:{spec.slurm_match_gpu_of}"
    parts = [c for c in (getattr(spec, "slurm_constraint", ""),) if c]
    if getattr(spec, "slurm_exclude", ""):
        parts.append(f"exclude:{spec.slurm_exclude}")
    return ";".join(parts) or "any"


REPO = Path(__file__).resolve().parents[2]
CODE_DIRS = ("recordleak", "third_party/nanoGPT")


def code_identity(repo: Path = REPO) -> dict[str, str | None]:
    """The code this process runs (D-053): the git commit, and a SHA-256 over the path and bytes of every
    Python file under CODE_DIRS. The tree hash also sees edits that were never committed, and is the same
    for the same source whatever the state of files outside it."""
    h = hashlib.sha256()
    for d in CODE_DIRS:
        for f in sorted((repo / d).rglob("*.py")):
            if "__pycache__" in f.parts:
                continue
            rel = f.relative_to(repo).as_posix().encode()
            h.update(len(rel).to_bytes(4, "big") + rel)
            data = f.read_bytes()
            h.update(len(data).to_bytes(8, "big") + data)
    try:
        import subprocess
        commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                                timeout=30).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        commit = None
    return {"code_commit": commit, "code_tree_sha256": h.hexdigest()}


def job_rows(run_dir: Path) -> list[dict]:
    """Every job row a run has written so far, conformed to the current schema (older rows lack columns)."""
    return [r for p in sorted((run_dir / "jobs").glob("*.parquet")) for r in _conform(pq.read_table(p)).to_pylist()]


def _conform(table: pa.Table) -> pa.Table:
    schema = TABLES["jobs"].schema
    cols = [table.column(f.name) if f.name in table.column_names else pa.nulls(table.num_rows, f.type)
            for f in schema]
    return pa.Table.from_arrays(cols, schema=schema)


_CODE: dict | None = None


def this_process_code() -> dict:
    """Hashed once per process: the code a job runs cannot change under it."""
    global _CODE
    if _CODE is None:
        _CODE = code_identity()
    return _CODE


def check_pair_code(spec, run_config: Path, identity: dict) -> None:
    """D-053, at job start: a core run's job refuses to train if it would make its pair mix code, i.e. if
    any training job of this run or of its mate ran a different source tree (the commit is not compared). Caught when the job is
    submitted, not in the analysis."""
    mate = getattr(spec, "paired_run_id", "")
    if not mate:
        return
    from recordleak.canary.schema import pair_code_problems
    from recordleak.train.runconfig import load_run
    mate_dir = load_run(Path(run_config).resolve().parent / f"{mate}.toml").run_dir
    rows = job_rows(Path(spec.run_dir)) + (job_rows(mate_dir) if mate_dir.exists() else [])
    rows.append({"run_id": spec.run_id, "slurm_job_id": "this job", "job_kind": "train", **identity})
    problems = pair_code_problems((spec.run_id, mate), rows)
    if problems:
        raise SystemExit(problems[0])


def write_job_row(run_dir: Path, spec, start_step: int, last_checkpoint_step: int, tokens_per_sec: float | None,
                  start_time: dt.datetime | None = None, job_kind: str = "train") -> dict:
    """This job's row of jobs.parquet (design.md §6), rewritten at start and with each resume checkpoint,
    so a hard-killed job keeps its row. One file per job under <run_dir>/jobs/."""
    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    job_id = os.environ.get("SLURM_JOB_ID", f"local-{os.getpid()}")
    row = {"run_id": spec.run_id, "slurm_job_id": job_id, "job_kind": job_kind, "node": socket.gethostname(),
           **_gpu(), "slurm_constraint": requested_class(spec),
           # Each job's own builds: a run is a chain of jobs, and an environment rebuilt mid-chain shows here.
           "torch_version": torch.__version__, "cuda_runtime": torch.version.cuda, "numpy_version": np.__version__,
           **this_process_code(),
           "start_time": start_time or now, "last_update_time": now, "start_step": start_step,
           "last_checkpoint_step": last_checkpoint_step, "tokens_per_sec": tokens_per_sec}
    table = pa.Table.from_pylist([row], schema=TABLES["jobs"].schema)
    raise_if(validate_table("jobs", table))
    buf = pa.BufferOutputStream()
    pq.write_table(table, buf)
    atomic_bytes(run_dir / "jobs" / f"{job_id}.parquet", buf.getvalue().to_pybytes())
    return row


def merge_job_rows(run_dir: Path, out: Path) -> None:
    parts = sorted((run_dir / "jobs").glob("*.parquet"))
    table = pa.concat_tables([_conform(pq.read_table(p)) for p in parts])
    raise_if(validate_table("jobs", table))
    buf = pa.BufferOutputStream()
    pq.write_table(table, buf)
    atomic_bytes(out, buf.getvalue().to_pybytes())
