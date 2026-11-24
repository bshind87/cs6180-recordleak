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
    path = run_dir / RESUME
    return torch.load(path, map_location=device, weights_only=False) if path.exists() else None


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


def write_job_row(run_dir: Path, spec, start_step: int, last_checkpoint_step: int, tokens_per_sec: float | None,
                  start_time: dt.datetime | None = None, job_kind: str = "train") -> dict:
    """This job's row of jobs.parquet (design.md §6), rewritten at start and with each resume checkpoint,
    so a hard-killed job keeps its row. One file per job under <run_dir>/jobs/."""
    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    job_id = os.environ.get("SLURM_JOB_ID", f"local-{os.getpid()}")
    row = {"run_id": spec.run_id, "slurm_job_id": job_id, "job_kind": job_kind, "node": socket.gethostname(),
           **_gpu(), "slurm_constraint": os.environ.get("RL_SLURM_CONSTRAINT"),
           # Each job's own builds: a run is a chain of jobs, and an environment rebuilt mid-chain shows here.
           "torch_version": torch.__version__, "cuda_runtime": torch.version.cuda, "numpy_version": np.__version__,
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
    table = pa.concat_tables([pq.read_table(p) for p in parts]).cast(TABLES["jobs"].schema)
    raise_if(validate_table("jobs", table))
    buf = pa.BufferOutputStream()
    pq.write_table(table, buf)
    atomic_bytes(out, buf.getvalue().to_pybytes())
