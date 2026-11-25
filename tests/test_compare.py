"""The determinism-check comparison (D-037), on fabricated run directories with planted differences of
known location and size:
- a last-mantissa-bit loss difference at step 400 must be reported as step 400, 1 ULP, and the
  first difference, not lost behind the bit-identical steps before it;
- a visible loss difference at step 3 must be reported with its size;
- runs that differ only in run_id must count as identical;
- if the two uninterrupted runs differ, the resume comparison must not be interpreted, even when the
  resumed run happens to match the baseline;
- a "resumed" run that was never killed matches the baseline trivially, so it must fail as not tested.
"""

from __future__ import annotations

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from recordleak.canary.schema import TABLES
from recordleak.train.compare import determinism_check, ulp_distance

STEPS = 500


def losses():
    rng = np.random.default_rng(0)
    return [float(np.float32(v)) for v in 5 - np.linspace(0, 2, STEPS) + rng.normal(0, 0.01, STEPS)]


def make_run(path, run_id, loss=None, weights_bump=None, sha="s" * 64, job_starts=None):
    (path / "outputs").mkdir(parents=True)
    if job_starts is not None:
        write_jobs(path, job_starts)
    (path / "ckpt").mkdir()
    loss = loss or losses()
    pq.write_table(pa.Table.from_pylist([{"run_id": run_id, "step": s, "loss": l, "lr": 1e-3}
                                         for s, l in enumerate(loss)], schema=TABLES["train_loss"].schema),
                   path / "outputs" / "train_loss.parquet")
    occ = [{"run_id": run_id, "item_id": f"C{k % 7}", "occurrence_idx": k // 7, "step": k, "window_idx": 3 * k}
           for k in range(21)]
    pq.write_table(pa.Table.from_pylist(occ, schema=TABLES["occurrences"].schema), path / "outputs" / "occurrences.parquet")
    w = {"wte.weight": torch.arange(12, dtype=torch.float16).reshape(3, 4), "ln.bias": torch.zeros(4, dtype=torch.float16)}
    if weights_bump:
        w["wte.weight"] = w["wte.weight"].clone()
        w["wte.weight"][0, 0] += weights_bump
    torch.save(w, path / "final_fp16.pt")
    torch.save(w, path / "ckpt" / "step_000000100.pt")
    (path / "TRAIN_DONE").write_text(json.dumps({"final_step": STEPS, "state_sha256": sha}))
    return path


def write_jobs(run, starts):
    rows = [{"run_id": "R0k", "slurm_job_id": str(i), "job_kind": "train", "node": "d4052", "gpu_name": "NVIDIA H200",
             "gpu_uuid": f"GPU-{i}", "gpu_memory_mib": 143771, "slurm_constraint": "type:h200",
             "torch_version": "2.5.1+cu121", "cuda_runtime": "12.1", "numpy_version": "2.5.4",
             "start_time": None, "last_update_time": None, "start_step": s, "last_checkpoint_step": s,
             "tokens_per_sec": None} for i, s in enumerate(starts)]
    pq.write_table(pa.Table.from_pylist(rows, schema=TABLES["jobs"].schema), run / "outputs" / "jobs.parquet")


def test_runs_differing_only_in_run_id_are_identical(tmp_path):
    r = determinism_check(make_run(tmp_path / "a", "R0"), make_run(tmp_path / "b", "R0r"),
                          make_run(tmp_path / "c", "R0k", job_starts=(0, 150)))
    assert r["passed"] and r["determinism"]["identical"] and r["resume"]["identical"]
    assert r["resume"]["evidence"]["resumed_at"] == [150]


@pytest.mark.parametrize("starts", [None, (0,), (150,), (0, STEPS)], ids=["no-jobs", "never-killed", "no-first-job", "resumed-at-end"])
def test_a_resumed_run_that_never_resumed_fails_as_not_tested(tmp_path, starts):
    """R0k on H200, 2026-11-25: it finished inside its limit, was never killed, and matched R0b trivially."""
    r = determinism_check(make_run(tmp_path / "a", "R0"), make_run(tmp_path / "b", "R0r"),
                          make_run(tmp_path / "c", "R0k", job_starts=starts))
    assert r["determinism"]["identical"] and not r["passed"]
    assert "not_tested" in r["resume"] and not r["resume"]["evidence"]["resumed"]


def test_a_one_ulp_difference_late_in_training_is_located_and_sized(tmp_path):
    l = losses()
    l[400] = float(np.nextafter(np.float32(l[400]), np.float32(10)))
    r = determinism_check(make_run(tmp_path / "a", "R0"), make_run(tmp_path / "b", "R0r", loss=l), None)
    d = r["determinism"]["loss"]
    assert not r["passed"] and d["differing_steps"] == 1
    assert d["first_divergence"]["step"] == 400 and d["first_divergence"]["ulp"] == 1
    assert d["first_divergence"]["abs"] < 1e-5


def test_a_visible_difference_early_is_located_and_sized(tmp_path):
    l = losses()
    l[3] += 0.05   # the first difference ...
    l[400] += 0.5  # ... is not the largest, so "first" cannot be confused with "largest"
    d = determinism_check(make_run(tmp_path / "a", "R0"), make_run(tmp_path / "b", "R0r", loss=l), None)["determinism"]["loss"]
    assert d["first_divergence"]["step"] == 3 and d["first_divergence"]["abs"] == pytest.approx(0.05, abs=1e-6)
    assert d["first_divergence"]["ulp"] > 1000 and d["differing_steps"] == 2
    assert d["largest_divergence"]["step"] == 400


def test_weight_and_state_differences_are_reported(tmp_path):
    r = determinism_check(make_run(tmp_path / "a", "R0"), make_run(tmp_path / "b", "R0r", weights_bump=0.5, sha="t" * 64), None)
    det = r["determinism"]
    assert not det["state_sha256"]["identical"]
    assert det["final_weights"]["largest"] == {"tensor": "wte.weight", "max_abs": pytest.approx(0.5)}
    assert not det["checkpoints"]["step_000000100.pt"]["identical"]


def test_resume_is_not_interpreted_when_the_baseline_is_not_deterministic(tmp_path):
    l = losses()
    l[10] += 0.1
    r = determinism_check(make_run(tmp_path / "a", "R0"), make_run(tmp_path / "b", "R0r", loss=l),
                          make_run(tmp_path / "c", "R0k"))
    assert not r["passed"] and "not_interpreted" in r["resume"]


def write_env(run, jobs, torch_version="2.5.1+cu121"):
    (run / "run_manifest.json").write_text(json.dumps({"torch": torch_version, "cuda_runtime": "12.1",
                                                       "numpy": "2.5.4", "commit": "abc"}))
    (run / "config.toml").write_text('[system]\nprecision = "bf16"\ndeterministic = true\ncompile = false\n')
    rows = [{"run_id": "x", "slurm_job_id": str(i), "job_kind": "train", "node": "d1028", "gpu_name": gpu,
             "gpu_uuid": f"GPU-{i}", "gpu_memory_mib": 81920, "slurm_constraint": "a100@80g",
             "torch_version": tv, "cuda_runtime": "12.1", "numpy_version": "2.5.4",
             "start_time": None, "last_update_time": None, "start_step": 0, "last_checkpoint_step": 0,
             "tokens_per_sec": None} for i, (gpu, tv) in enumerate(jobs)]
    pq.write_table(pa.Table.from_pylist(rows, schema=TABLES["jobs"].schema), run / "outputs" / "jobs.parquet")


A80, A40 = "NVIDIA A100-SXM4-80GB", "NVIDIA A100-SXM4-40GB"


def test_environment_is_reported_beside_the_verdict(tmp_path):
    a, b = make_run(tmp_path / "a", "R0"), make_run(tmp_path / "b", "R0r")
    write_env(a, [(A80, "2.5.1+cu121")])
    write_env(b, [(A40, "2.5.1+cu124")])
    r = determinism_check(a, b, None)
    env = r["determinism"]["environment"]
    assert r["passed"], "the environment is context and must not change the verdict"
    assert not env["matches"] and not env["by_key"]["torch"] and not env["by_key"]["gpu_names"]
    assert env["by_key"]["precision"] and env["by_key"]["deterministic"]


def test_a_build_change_inside_one_runs_chain_is_reported(tmp_path):
    """The manifest records only the first job. A rebuild mid-chain must show up from the jobs
    themselves, even when both runs' first jobs agree."""
    a, b = make_run(tmp_path / "a", "R0"), make_run(tmp_path / "b", "R0k")
    write_env(a, [(A80, "2.5.1+cu121"), (A80, "2.5.1+cu121")])
    write_env(b, [(A80, "2.5.1+cu121"), (A80, "2.5.2+cu121")])  # rebuilt between its two jobs
    env = determinism_check(a, b, None)["determinism"]["environment"]
    assert env["chain_consistent"] == {"a": True, "b": False}
    assert not env["by_key"]["torch"] and env["b"]["torch"] == ["2.5.1+cu121", "2.5.2+cu121"]


def test_jobs_written_before_the_build_columns_still_compare(tmp_path):
    """A run trained on code from before jobs.parquet had build columns must not crash the report."""
    a, b = make_run(tmp_path / "a", "R0"), make_run(tmp_path / "b", "R0r")
    old_schema = pa.schema([f for f in TABLES["jobs"].schema if f.name not in ("torch_version", "cuda_runtime", "numpy_version")])
    row = {"run_id": "x", "slurm_job_id": "1", "job_kind": "train", "node": "d1028", "gpu_name": A80, "gpu_uuid": "GPU-1",
           "gpu_memory_mib": 81920, "slurm_constraint": "a100@80g", "start_time": None, "last_update_time": None,
           "start_step": 0, "last_checkpoint_step": 0, "tokens_per_sec": None}
    pq.write_table(pa.Table.from_pylist([row], schema=old_schema), a / "outputs" / "jobs.parquet")
    write_env(b, [(A80, "2.5.1+cu121")])
    env = determinism_check(a, b, None)["determinism"]["environment"]
    assert env["a"]["torch"] == ["None"] and env["b"]["torch"] == ["2.5.1+cu121"] and not env["by_key"]["torch"]


def test_ulp_distance():
    x = np.float32(1.0)
    assert ulp_distance(float(x), float(np.nextafter(x, np.float32(2)))) == 1
    assert ulp_distance(2.5, 2.5) == 0
