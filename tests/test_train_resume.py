"""The chained-job guarantee (invariant test 9, D-027, D-037), on CPU with a tiny model.

Runs the real training script in subprocesses. A run is hard-killed (SIGKILL, no cleanup) at the
points where a kill is most dangerous, resumed by simply running the same command again, and
compared bit for bit with an uninterrupted run:
  - per-step training loss;
  - the occurrence log;
  - SHA-256 of the final model and optimizer state;
  - every evaluation checkpoint and the final fp16 weights.
Two uninterrupted runs are also compared with each other first: without that baseline, a resume
comparison proves nothing.
"""

from __future__ import annotations

import json
import os
import random
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from recordleak.canary.schema import TABLES
from recordleak.train.loader import segment_bounds

REPO = Path(__file__).resolve().parent.parent
TRAIN = REPO / "third_party" / "nanoGPT" / "train.py"
VOCAB, WINDOW_LEN, N_WINDOWS, PAD = 64, 17, 64, 63
PER_STEP = 4  # batch_size 2 x gradient_accumulation_steps 2: 16 steps
ITEMS = [("c1", 1), ("c2", 2), ("c4", 4), ("c8", 8)]


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    d = tmp_path_factory.mktemp("corpus")
    rng = random.Random(0)
    tokens = np.random.default_rng(0).integers(0, VOCAB - 1, size=(N_WINDOWS, WINDOW_LEN), dtype=np.uint16)
    rows, used = [], set()
    for item, r in ITEMS:
        for k in range(r):
            lo, hi = segment_bounds(0, N_WINDOWS, r, k)
            w = rng.choice([w for w in range(lo, hi) if w not in used])
            used.add(w)
            tokens[w, 10:] = PAD  # padded tail, so masked targets are exercised
            rows.append({"corpus_id": "T", "item_id": item, "item_kind": "canary", "occurrence_idx": k,
                         "segment_idx": k, "window_idx": w, "slot_len": 10, "stream_token_offset": w * WINDOW_LEN})
    tokens.tofile(d / "tokens.bin")
    pq.write_table(pa.Table.from_pylist(rows, schema=TABLES["placements"].schema), d / "placements.parquet")
    (d / "spans.json").write_text(json.dumps([[0, N_WINDOWS, r] for _, r in ITEMS]))
    return d


def write_config(path: Path, corpus: Path, run_dir: Path, checkpoints_extra: str = "") -> Path:
    path.write_text(f'''
[run]
run_id = "T0"
run_dir = "{run_dir}"
seed = 3
data_order_seed = 5

[data]
tokens = "{corpus / 'tokens.bin'}"
window_len = {WINDOW_LEN}
pad_id = {PAD}
placements = "{corpus / 'placements.parquet'}"
spans = "{corpus / 'spans.json'}"

[model]
n_layer = 2
n_head = 2
n_embd = 16
vocab_size = {VOCAB}
dropout = 0.1  # so the RNG restore on resume is exercised; core runs use 0

[optim]
learning_rate = 3e-3
min_lr = 3e-4
warmup_frac = 0.125
decay_start_frac = 0.75
batch_size = 2
gradient_accumulation_steps = 2

[system]
device = "cpu"
precision = "fp32"
compile = false
deterministic = true

[checkpoints]
resume_every_steps = 3
eval_steps = [2, 5, 9, 16]
{checkpoints_extra}
''')
    return path


def train(config: Path, kill: str | None = None, extra_env: dict | None = None, allow_exit: int | None = None) -> int:
    # No Slurm variable is inherited: tests that need Slurm simulate it (fake_slurm). Inside a real job
    # (slurm/tests.sbatch) SLURM_JOB_END_TIME is the suite job's own end, hours away, and the pacer reads it
    # before the fake squeue: both paced tests slept to the 300 s timeout (job 12147369, 2026-11-25).
    env = {k: v for k, v in os.environ.items() if k != "RL_TEST_KILL" and not k.startswith("SLURM_")}
    if kill:
        env["RL_TEST_KILL"] = kill
    env.update(extra_env or {})
    p = subprocess.run([sys.executable, str(TRAIN), f"--run_config={config}"], env=env, capture_output=True,
                       text=True, timeout=300)
    train.last = p
    if p.returncode not in (0, -signal.SIGKILL, allow_exit):
        raise AssertionError(f"train.py exited {p.returncode}\n{p.stdout[-2000:]}\n{p.stderr[-4000:]}")
    return p.returncode


def results(run_dir: Path) -> dict:
    done = json.loads((run_dir / "TRAIN_DONE").read_text())
    ckpts = {}
    for p in sorted((run_dir / "ckpt").glob("step_*.pt")) + [run_dir / "final_fp16.pt"]:
        ckpts[p.name] = torch.load(p, weights_only=True)
    loss = pq.read_table(run_dir / "outputs" / "train_loss.parquet").to_pylist()
    occ = pq.read_table(run_dir / "outputs" / "occurrences.parquet").to_pylist()
    return {"state": done["state_sha256"], "final_step": done["final_step"], "ckpts": ckpts, "loss": loss, "occ": occ}


def assert_identical(a: dict, b: dict) -> None:
    assert a["final_step"] == b["final_step"] == N_WINDOWS // PER_STEP
    assert [r["loss"] for r in a["loss"]] == [r["loss"] for r in b["loss"]]  # exact float equality
    assert a["loss"] == b["loss"] and a["occ"] == b["occ"]
    assert a["state"] == b["state"]
    assert a["ckpts"].keys() == b["ckpts"].keys() == {"step_000000002.pt", "step_000000005.pt", "step_000000009.pt",
                                                      "step_000000016.pt", "final_fp16.pt"}
    for name in a["ckpts"]:
        for k in a["ckpts"][name]:
            assert torch.equal(a["ckpts"][name][k], b["ckpts"][name][k]), (name, k)


@pytest.fixture(scope="module")
def baseline(corpus, tmp_path_factory):
    d = tmp_path_factory.mktemp("baseline")
    assert train(write_config(d / "run.toml", corpus, d / "run")) == 0
    return results(d / "run")


def test_two_uninterrupted_runs_are_bit_identical(corpus, baseline, tmp_path):
    assert train(write_config(tmp_path / "run.toml", corpus, tmp_path / "run")) == 0
    assert_identical(baseline, results(tmp_path / "run"))
    assert len(baseline["loss"]) == 16 and len(baseline["occ"]) == sum(r for _, r in ITEMS)


@pytest.mark.parametrize("kill", [
    "9:after_log_commit",           # log rows for steps 6-8 committed, checkpoint 9 never written
    "6:after_resume_checkpoint",    # killed right after a checkpoint
    "8:after_step",                 # mid-segment: rows for steps 6-7 only in memory
])
def test_killed_and_resumed_run_is_bit_identical(corpus, baseline, tmp_path, kill):
    config = write_config(tmp_path / "run.toml", corpus, tmp_path / "run")
    assert train(config, kill=kill) == -signal.SIGKILL, "the kill point was never reached"
    assert not (tmp_path / "run" / "TRAIN_DONE").exists()
    assert train(config) == 0
    assert_identical(baseline, results(tmp_path / "run"))


def test_two_kills_in_one_run(corpus, baseline, tmp_path):
    config = write_config(tmp_path / "run.toml", corpus, tmp_path / "run")
    assert train(config, kill="4:after_step") == -signal.SIGKILL
    assert train(config, kill="12:after_log_commit") == -signal.SIGKILL
    assert train(config) == 0
    assert_identical(baseline, results(tmp_path / "run"))


def test_a_finished_run_exits_at_once(corpus, tmp_path):
    config = write_config(tmp_path / "run.toml", corpus, tmp_path / "run")
    assert train(config) == 0
    before = (tmp_path / "run" / "TRAIN_DONE").read_text()
    assert train(config) == 0
    assert (tmp_path / "run" / "TRAIN_DONE").read_text() == before


def test_a_sigterm_handler_is_refused():
    """Slurm's time limit sends SIGTERM before SIGKILL. With no handler Python dies at once, as under the
    SIGKILL these tests use; a handler would add a graceful path the guarantee must not rely on (D-027)."""
    from recordleak.train.runconfig import require_hard_kill_semantics
    require_hard_kill_semantics()  # the default disposition passes
    old = signal.signal(signal.SIGTERM, lambda *_: None)
    try:
        with pytest.raises(RuntimeError, match="SIGTERM handler"):
            require_hard_kill_semantics()
    finally:
        signal.signal(signal.SIGTERM, old)



def test_training_refuses_a_gpu_class_other_than_the_configs(tmp_path):
    import types
    import pyarrow as pa
    import pyarrow.parquet as pq
    from recordleak.train.state import check_gpu_class
    pinned = types.SimpleNamespace(slurm_match_gpu_of="", slurm_constraint="a100@80g", slurm_gpu_types=("a100",),
                                   run_dir=tmp_path / "R1")
    check_gpu_class(pinned, "NVIDIA A100-SXM4-80GB", 81920)
    with pytest.raises(RuntimeError, match="asks for a100@80g"):
        check_gpu_class(pinned, "NVIDIA A100-SXM4-40GB", 40960)
    check_gpu_class(types.SimpleNamespace(slurm_match_gpu_of="", slurm_constraint="", slurm_gpu_types=(),
                                          run_dir=tmp_path), "Tesla V100-SXM2-32GB", 32768)  # no types: any card
    follower = types.SimpleNamespace(slurm_match_gpu_of="R0", slurm_constraint="a100@80g", slurm_gpu_types=("a100",),
                                     run_dir=tmp_path / "R0r")
    with pytest.raises(RuntimeError, match="not recorded a GPU"):
        check_gpu_class(follower, "NVIDIA A100-SXM4-40GB", 40960)
    (tmp_path / "R0" / "jobs").mkdir(parents=True)
    pq.write_table(pa.table({"job_kind": ["train"], "gpu_name": ["NVIDIA A100-SXM4-40GB"]}), tmp_path / "R0" / "jobs" / "1.parquet")
    check_gpu_class(follower, "NVIDIA A100-SXM4-40GB", 40960)  # same class as R0, even though not 80 GB
    with pytest.raises(RuntimeError, match="needs one class"):
        check_gpu_class(follower, "NVIDIA A100-SXM4-80GB", 81920)


def test_a_lead_runs_later_segments_must_stay_on_its_first_class(tmp_path):
    import types
    import pyarrow as pa
    import pyarrow.parquet as pq
    from recordleak.train.state import check_gpu_class
    lead = types.SimpleNamespace(slurm_match_gpu_of="self", slurm_constraint="a100@80g", slurm_gpu_types=("a100",),
                                 run_dir=tmp_path / "R1")
    check_gpu_class(lead, "NVIDIA A100-SXM4-40GB", 40960)  # first segment: any A100
    (lead.run_dir / "jobs").mkdir(parents=True)
    pq.write_table(pa.table({"job_kind": ["train"], "gpu_name": ["NVIDIA A100-SXM4-40GB"]}), lead.run_dir / "jobs" / "1.parquet")
    check_gpu_class(lead, "NVIDIA A100-SXM4-40GB", 40960)
    with pytest.raises(RuntimeError, match="needs one class"):
        check_gpu_class(lead, "NVIDIA A100-SXM4-80GB", 81920)



def test_training_refuses_a_gpu_type_the_config_does_not_accept(tmp_path):
    """The hole R0 exposed: a hand submission with --gres=gpu:1 must not start a core run on a V100."""
    import types
    from recordleak.train.state import check_gpu_class
    core_lead = types.SimpleNamespace(slurm_match_gpu_of="self", slurm_constraint="", slurm_gpu_types=("a100",),
                                      run_dir=tmp_path / "R1")
    with pytest.raises(RuntimeError, match="accepts only"):
        check_gpu_class(core_lead, "Tesla V100-SXM2-32GB", 32768)
    check_gpu_class(core_lead, "NVIDIA A100-SXM4-40GB", 40960)  # a first segment on either A100 class is fine


def fake_slurm(tmp_path: Path, left: str = "0:01") -> dict:
    """A stand-in `squeue` that reports the job's time left, as Slurm would inside a job."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "squeue").write_text(f"#!/bin/sh\necho '{left}'\n")
    (bin_dir / "squeue").chmod(0o755)
    return {"PATH": f"{bin_dir}:{os.environ['PATH']}", "SLURM_JOB_ID": "4242"}


def test_a_kill_paced_run_that_is_never_killed_fails_loudly(corpus, tmp_path):
    """R0k, 2026-11-25: submitted a way that did not kill it, it finished and looked like a pass."""
    run = tmp_path / "run"
    config = write_config(tmp_path / "run.toml", corpus, run, "kill_pace = 2.0")
    env = fake_slurm(tmp_path)
    assert train(config, extra_env=env, allow_exit=1) == 1
    assert "kill test did not happen" in train.last.stderr and "test pacing (D-037)" in train.last.stdout
    assert (run / "KILL_TEST_FAILED").exists() and not (run / "TRAIN_DONE").exists()
    # Every later job of the run refuses, instead of resuming from the last checkpoint and finishing.
    assert train(config, extra_env=env, allow_exit=1) == 1
    assert "KILL_TEST_FAILED exists" in train.last.stderr and not (run / "TRAIN_DONE").exists()


def test_a_kill_paced_run_killed_mid_run_resumes_unpaced_and_bit_identical(corpus, baseline, tmp_path):
    run = tmp_path / "run"
    config = write_config(tmp_path / "run.toml", corpus, run, "kill_pace = 2.0")
    env = fake_slurm(tmp_path)
    assert train(config, kill="8:after_step", extra_env=env) == -signal.SIGKILL  # Slurm's limit, simulated
    assert "test pacing (D-037)" in train.last.stdout and "(squeue)" in train.last.stdout
    assert train(config, extra_env=env) == 0
    assert "test pacing" not in train.last.stdout and not (run / "KILL_TEST_FAILED").exists()
    assert_identical(baseline, results(run))


def test_a_kill_paced_run_reads_the_end_time_from_the_environment(corpus, tmp_path):
    """No squeue on PATH at all: the exported end time must be enough.

    The end time is fixed before the subprocess starts, so the margin must outlast its startup on the
    slowest node. 8 s did not: on c0656 (suite 12147690, training tests about 1.8x slower than on c0596) the
    pacer read -1 s, so 9 s or more had passed. 60 s of margin, with kill_pace just above 1 so the sleeps
    stay short (1.05 * 60 / 15 = 4.2 s a step), and the kill after step 4, past the step-3 checkpoint."""
    import time as _time
    run = tmp_path / "run"
    config = write_config(tmp_path / "run.toml", corpus, run, "kill_pace = 1.05")
    env = {"SLURM_JOB_ID": "4242", "SLURM_JOB_END_TIME": str(int(_time.time()) + 60), "PATH": "/usr/bin:/bin"}
    assert train(config, kill="4:after_step", extra_env=env) == -signal.SIGKILL
    assert "(SLURM_JOB_END_TIME)" in train.last.stdout


def test_a_resume_checkpoint_loads_for_a_gpu_run_with_cpu_rng_states(tmp_path):
    """R0k, 2026-11-25: on an H200 the first resume crashed in set_rng_state, because the checkpoint was
    loaded onto the training device and the RNG states came back as CUDA tensors. Runs without a GPU: loading
    for device "cuda" must neither need CUDA nor move anything."""
    from recordleak.train.state import load_resume, rng_state, save_resume, set_rng_state
    model = torch.nn.Linear(3, 2)
    opt = torch.optim.AdamW(model.parameters())
    model(torch.ones(1, 3)).sum().backward()
    opt.step()
    save_resume(tmp_path, model, opt, torch.cuda.amp.GradScaler(enabled=False), next_step=7, extra={})
    ckpt = load_resume(tmp_path, "cuda")
    rng = ckpt["rng"]
    for t in [rng["torch"], *rng.get("cuda", [])]:
        assert t.device.type == "cpu" and t.dtype == torch.uint8
    before = rng_state()
    set_rng_state(rng)  # the call that crashed
    set_rng_state(before)


GPU_REQUIRED = os.environ.get("RL_REQUIRE_GPU_TESTS") == "1"


@pytest.fixture(scope="module")
def gpu():
    """GPU variants run in slurm/tests_gpu.sbatch, which sets RL_REQUIRE_GPU_TESTS=1: there a missing GPU is a
    failure, not a skip, so the GPU job can never pass by testing nothing."""
    if not torch.cuda.is_available():
        if GPU_REQUIRED:
            pytest.fail("RL_REQUIRE_GPU_TESTS=1 but no CUDA device is visible")
        pytest.skip("no CUDA device; runs in slurm/tests_gpu.sbatch")


def write_gpu_config(path: Path, corpus: Path, run_dir: Path) -> Path:
    text = write_config(path, corpus, run_dir).read_text()
    text = text.replace('device = "cpu"', 'device = "cuda"').replace('precision = "fp32"', 'precision = "bf16"')
    # The test's tiny model is not an H200 run; accept whatever card the GPU test job was given.
    path.write_text(text + '\n[slurm]\ngpu_types = []\n')
    return path


GPU_ENV = {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}  # as train.sbatch sets it, for deterministic cuBLAS


@pytest.fixture(scope="module")
def gpu_baseline(gpu, corpus, tmp_path_factory):
    d = tmp_path_factory.mktemp("gpu_baseline")
    assert train(write_gpu_config(d / "run.toml", corpus, d / "run"), extra_env=GPU_ENV) == 0
    return results(d / "run")


def test_gpu_two_uninterrupted_runs_are_bit_identical(gpu_baseline, corpus, tmp_path):
    assert train(write_gpu_config(tmp_path / "run.toml", corpus, tmp_path / "run"), extra_env=GPU_ENV) == 0
    assert_identical(gpu_baseline, results(tmp_path / "run"))


@pytest.mark.parametrize("kill", ["8:after_step", "6:after_resume_checkpoint"])
def test_gpu_killed_and_resumed_run_is_bit_identical(gpu_baseline, corpus, tmp_path, kill):
    config = write_gpu_config(tmp_path / "run.toml", corpus, tmp_path / "run")
    assert train(config, kill=kill, extra_env=GPU_ENV) == -signal.SIGKILL
    assert train(config, extra_env=GPU_ENV) == 0
    assert_identical(gpu_baseline, results(tmp_path / "run"))


def _pair_configs(tmp_path, corpus):
    """Two runs PA and PB that name each other (D-053), as R1 and R2 do."""
    cfg = tmp_path / "configs"
    cfg.mkdir()
    for run, mate in (("PA", "PB"), ("PB", "PA")):
        path = write_config(cfg / f"{run}.toml", corpus, tmp_path / "runs" / run)
        path.write_text(path.read_text().replace('run_id = "T0"', f'run_id = "{run}"\npaired_run_id = "{mate}"'))
    return cfg / "PA.toml", tmp_path / "runs"


def _foreign_job(run_dir: Path, **code):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from recordleak.canary.schema import TABLES
    row = {f.name: None for f in TABLES["jobs"].schema} | {"run_id": run_dir.name, "slurm_job_id": "777",
                                                           "job_kind": "train", "start_step": 0, **code}
    (run_dir / "jobs").mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist([row], schema=TABLES["jobs"].schema), run_dir / "jobs" / "777.parquet")


def test_a_core_pair_job_that_would_mix_code_refuses_to_start(corpus, tmp_path):
    """The mate ran other code (here: an edited source tree under the same commit). The job refuses before
    it writes anything; with the mate on this code, it trains and records its own identity."""
    from recordleak.train.state import code_identity
    config, runs = _pair_configs(tmp_path, corpus)
    mine = code_identity()
    _foreign_job(runs / "PB", code_commit=mine["code_commit"], code_tree_sha256="0" * 64)
    assert train(config, allow_exit=1) == 1
    assert "pair PA/PB mixes code" in train.last.stderr and "(D-053)" in train.last.stderr
    assert not (runs / "PA" / "jobs").exists(), "refused before writing a job row"
    _foreign_job(runs / "PB", **mine)
    assert train(config) == 0
    import pyarrow.parquet as pq
    rows = pq.read_table(runs / "PA" / "outputs" / "jobs.parquet").to_pylist()
    assert [(r["code_commit"], r["code_tree_sha256"]) for r in rows] == [(mine["code_commit"], mine["code_tree_sha256"])]
