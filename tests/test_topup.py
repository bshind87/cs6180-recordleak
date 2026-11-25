"""The login-node chain driver (D-034), against a fake Slurm."""

from __future__ import annotations

import subprocess

import pytest

from recordleak.pipeline.topup import SCRIPTS, Job, Paths, Slurm, describe, execute, plan

RUNS = ["R1", "R2", "R3", "R4"]


class FakeSlurm(Slurm):
    def __init__(self):
        self.jobs: list[Job] = []
        self.past: dict[str, list[str]] = {}
        self.next_id = 1000
        self.submitted: list[tuple[str, tuple[int, ...]]] = []
        self.cancelled: list[int] = []
        self.dependency_race = False
        self.extras: list[tuple[str, tuple[str, ...]]] = []

    def queue(self):
        return list(self.jobs)

    def history(self, name):
        return self.past.get(name, []) + [j.state for j in self.jobs if j.name == name]

    def submit(self, script, name, run_id, after, extra=()):
        if self.dependency_race and after:
            self.dependency_race = False
            raise subprocess.CalledProcessError(1, "sbatch", stderr="Job dependency problem")
        self.next_id += 1
        part = next((a.split("=", 1)[1] for a in extra if a.startswith("--partition=")),
                    "short" if name.startswith("rl-copy") else "gpu")
        self.jobs.append(Job(self.next_id, name, part, "PENDING"))
        self.submitted.append((name, tuple(after)))
        self.extras.append((name, tuple(extra)))
        return self.next_id

    def nodes_with_feature(self, feature):
        return ["d1028", "d1029"] if feature == "a100@80g" else []

    def cancel(self, job_ids):
        self.cancelled.extend(job_ids)
        self.jobs = [j for j in self.jobs if j.job_id not in job_ids]


@pytest.fixture
def paths(tmp_path):
    repo = tmp_path / "repo"
    for script in SCRIPTS.values():
        (repo / script).parent.mkdir(parents=True, exist_ok=True)
        (repo / script).write_text("#!/bin/bash\n")
    return Paths(tmp_path / "scratch", tmp_path / "durable", repo)


def mark(paths, run, marker):
    d = (paths.durable if marker == "COPY_VERIFIED" else paths.scratch) / "runs" / run
    d.mkdir(parents=True, exist_ok=True)
    (d / marker).write_text("")


def run_once(paths, slurm):
    return execute(plan(RUNS, paths, slurm), paths, slurm)


def test_fresh_start_fills_the_cap_fairly_and_chains_segments(paths):
    s = FakeSlurm()
    run_once(paths, s)
    names = [n for n, _ in s.submitted]
    assert len(names) == 8 and all(names.count(f"rl-train-{r}") == 2 for r in RUNS)
    for r in RUNS:
        first, second = [a for n, a in s.submitted if n == f"rl-train-{r}"]
        own = [j.job_id for j in s.jobs if j.name == f"rl-train-{r}"]
        assert first == () and second == (own[0],)


def test_a_second_call_submits_nothing(paths):
    s = FakeSlurm()
    run_once(paths, s)
    before = len(s.submitted)
    lines = run_once(paths, s)
    assert len(s.submitted) == before and not any("submitted" in line for line in lines)
    # ... and says why, instead of an empty plan that prints "nothing to do"
    assert sorted(line.split(":")[0] for line in lines) == sorted(RUNS)
    assert all("already queued" in line for line in lines)


def test_finished_training_cancels_surplus_and_chains_eval_on_the_running_segment(paths):
    s = FakeSlurm()
    run_once(paths, s)
    r1 = [j for j in s.jobs if j.name == "rl-train-R1"]
    s.jobs = [Job(j.job_id, j.name, j.partition, "RUNNING") if j == r1[0] else j for j in s.jobs]
    mark(paths, "R1", "TRAIN_DONE")
    run_once(paths, s)
    assert s.cancelled == [r1[1].job_id]
    assert ("rl-eval-R1", (r1[0].job_id,)) in s.submitted


def test_eval_done_submits_copy_and_done_submits_nothing(paths):
    s = FakeSlurm()
    mark(paths, "R1", "TRAIN_DONE")
    mark(paths, "R1", "EVAL_DONE")
    lines = execute(plan(["R1"], paths, s), paths, s)
    assert [n for n, _ in s.submitted] == ["rl-copy-R1"], lines
    s.jobs.clear()
    mark(paths, "R1", "COPY_VERIFIED")
    assert execute(plan(["R1"], paths, s), paths, s) == []


def test_repeated_failures_hold_the_run(paths):
    s = FakeSlurm()
    s.past["rl-train-R1"] = ["TIMEOUT", "FAILED", "FAILED", "OUT_OF_MEMORY"]
    s.past["rl-train-R2"] = ["FAILED", "FAILED", "TIMEOUT"]  # a timeout ends the streak
    lines = run_once(paths, s)
    assert any(l.startswith("R1: hold") for l in lines)
    assert not any(n == "rl-train-R1" for n, _ in s.submitted)
    assert any(n == "rl-train-R2" for n, _ in s.submitted)


def test_other_gpu_jobs_count_against_the_cap(paths):
    s = FakeSlurm()
    s.jobs = [Job(1, "something-else", "gpu", "RUNNING"), Job(2, "bm", "gpu-short", "RUNNING")]
    run_once(paths, s)
    assert sum(j.partition == "gpu" for j in s.jobs) == 8


def test_unwritten_job_script_is_reported_not_submitted(paths):
    (paths.repo / SCRIPTS["train"]).unlink()
    s = FakeSlurm()
    lines = run_once(paths, s)
    assert s.submitted == [] and all("not written yet" in l for l in lines)


def test_dependency_on_a_job_that_just_left_the_queue_is_retried_without_it(paths):
    s = FakeSlurm()
    s.jobs = [Job(500, "rl-train-R1", "gpu", "RUNNING")]
    s.dependency_race = True
    lines = execute(plan(["R1"], paths, s, max_submitted=2), paths, s)
    assert s.submitted[0] == ("rl-train-R1", ()), lines


def run_config(paths, run, body):
    d = paths.repo / "configs" / "runs"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{run}.toml").write_text(body)


def job_row(paths, run, mib, name=None):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from recordleak.canary.schema import TABLES
    d = paths.scratch / "runs" / run / "jobs"
    d.mkdir(parents=True, exist_ok=True)
    name = name or ("NVIDIA A100-SXM4-80GB" if mib >= 81920 else "NVIDIA A100-SXM4-40GB")
    row = {"run_id": run, "slurm_job_id": "7", "job_kind": "train", "gpu_memory_mib": mib, "gpu_name": name}
    pq.write_table(pa.Table.from_pylist([row], schema=TABLES["jobs"].schema), d / "7.parquet")


def test_resources_come_from_the_run_config_and_default_to_the_core_values(paths):
    run_config(paths, "R0", '[slurm]\ntime = "01:00:00"\nconstraint = ""\nmem = "16G"\nchain_depth = 1\n')
    s = FakeSlurm()
    execute(plan(["R0", "R1"], paths, s), paths, s)
    r0 = [e for n, e in s.extras if n == "rl-train-R0"]
    r1 = [e for n, e in s.extras if n == "rl-train-R1"]
    assert len(r0) == 1, "chain_depth 1 means one segment"
    assert "--time=01:00:00" in r0[0] and "--mem=16G" in r0[0] and not any(a.startswith("--constraint") for a in r0[0])
    # No config: the core defaults, one H200 with no constraint (D-046).
    assert "--time=08:00:00" in r1[0] and "--gres=gpu:h200:1" in r1[0] and not any(a.startswith("--constraint") for a in r1[0])


def test_a_run_off_the_gpu_partition_does_not_use_the_gpu_cap(paths):
    run_config(paths, "R5", '[slurm]\npartition = "gpu-short"\ntime = "02:00:00"\nconstraint = "a100@80g"\nchain_depth = 2\n')
    s = FakeSlurm()
    s.jobs = [Job(i, f"other-{i}", "gpu", "RUNNING") for i in range(8)]  # the gpu cap is full
    execute(plan(["R1", "R5"], paths, s), paths, s)
    assert [n for n, _ in s.submitted] == ["rl-train-R5", "rl-train-R5"]


@pytest.mark.parametrize("mib, expected", [(81920, "--constraint=a100@80g"), (40960, "--exclude=d1028,d1029")])
def test_match_gpu_of_follows_the_reference_runs_class(paths, mib, expected):
    run_config(paths, "R0r", '[slurm]\ntime = "01:00:00"\nmatch_gpu_of = "R0"\nchain_depth = 1\n')
    s = FakeSlurm()
    lines = execute(plan(["R0r"], paths, s), paths, s)
    assert s.submitted == [] and any("waiting for R0" in l for l in lines)
    job_row(paths, "R0", mib)
    execute(plan(["R0r"], paths, s), paths, s)
    (name, extra), = s.extras
    assert expected in extra and not (mib < 81920 and any(a.startswith("--constraint") for a in extra))


def test_unknown_slurm_keys_are_refused(paths):
    run_config(paths, "R0", '[slurm]\ntime = "01:00:00"\nconstriant = ""\n')
    with pytest.raises(ValueError, match="unknown"):
        plan(["R0"], paths, FakeSlurm())


def test_a_lead_run_queues_one_unpinned_segment_then_follows_its_own_class(paths):
    """D-045: the lead's first segment may take any A100, but alone, so no later segment is pinned before
    the run has a class; its partner waits for the lead. Once the lead has started, both follow it."""
    run_config(paths, "R1", '[slurm]\ntime = "08:00:00"\nmatch_gpu_of = "self"\nchain_depth = 4\n')
    run_config(paths, "R2", '[slurm]\ntime = "08:00:00"\nmatch_gpu_of = "R1"\nchain_depth = 4\n')
    s = FakeSlurm()
    lines = execute(plan(["R1", "R2"], paths, s), paths, s)
    assert [n for n, _ in s.submitted] == ["rl-train-R1"]
    assert not any(a.startswith(("--constraint", "--exclude")) for a in s.extras[0][1])
    assert any("R2" in l and "waiting for R1" in l for l in lines)
    job_row(paths, "R1", 40960)  # the lead landed on the 40 GB class
    s.jobs = [Job(j.job_id, j.name, j.partition, "RUNNING") for j in s.jobs]
    execute(plan(["R1", "R2"], paths, s), paths, s)
    later = [e for n, e in s.extras[1:]]
    assert later and all("--exclude=d1028,d1029" in e for e in later)
    assert {n for n, _ in s.submitted[1:]} == {"rl-train-R1", "rl-train-R2"}


def test_gres_comes_from_the_config_and_a_non_a100_reference_is_refused(paths):
    run_config(paths, "R0", '[slurm]\ntime = "01:00:00"\nconstraint = ""\ngres = "gpu:1"\ngpu_types = []\nchain_depth = 1\n')
    run_config(paths, "R0r", '[slurm]\ntime = "01:00:00"\nmatch_gpu_of = "R0"\nchain_depth = 1\n')
    s = FakeSlurm()
    execute(plan(["R0"], paths, s), paths, s)
    assert "--gres=gpu:1" in s.extras[0][1]
    job_row(paths, "R0", 32768, name="Tesla V100-SXM2-32GB")  # R0 landed on a V100
    lines = execute(plan(["R0r"], paths, s), paths, s)
    assert [n for n, _ in s.submitted] == ["rl-train-R0"], "R0r must not be guessed onto an A100"
    assert any("can only follow an H200 or an A100" in l for l in lines)


def test_a_partner_follows_an_h200_lead_onto_an_h200(paths):
    run_config(paths, "R2", '[slurm]\ntime = "08:00:00"\nmatch_gpu_of = "R1"\nchain_depth = 1\n')
    job_row(paths, "R1", 143771, name="NVIDIA H200")
    s = FakeSlurm()
    execute(plan(["R2"], paths, s), paths, s)
    (_, extra), = s.extras
    assert "--gres=gpu:h200:1" in extra and not any(a.startswith(("--constraint", "--exclude")) for a in extra)


@pytest.mark.parametrize("killed_after", [1, 3, 5])
def test_a_driver_killed_partway_then_rerun_submits_each_job_once(paths, killed_after):
    """The driver can die on a login node mid-submission. Rerun, it must finish the plan without
    duplicating anything: the same jobs, with the same chaining, as one uninterrupted call."""
    clean = FakeSlurm()
    run_once(paths, clean)

    class Dying(FakeSlurm):
        def __init__(self, n):
            super().__init__()
            self.left = n

        def submit(self, *a, **k):
            if self.left == 0:
                raise KeyboardInterrupt("killed")  # stands in for the process dying
            self.left -= 1
            return super().submit(*a, **k)

    s = Dying(killed_after)
    printed = []
    with pytest.raises(KeyboardInterrupt):
        execute(plan(RUNS, paths, s), paths, s, echo=printed.append)
    assert len(printed) == killed_after, "every submission is printed as it happens"
    s.left = 10**6
    execute(plan(RUNS, paths, s), paths, s)
    names = sorted(n for n, _ in s.submitted)
    assert names == sorted(n for n, _ in clean.submitted)
    for r in RUNS:  # each run's segments still form one chain
        ids = [j.job_id for j in s.jobs if j.name == f"rl-train-{r}"]
        afters = [a for n, a in s.submitted if n == f"rl-train-{r}"]
        assert afters[0] == () and afters[1] == (ids[0],)


def test_a_run_whose_jobs_are_already_queued_says_so(paths):
    """2026-11-25: a second call printed "nothing to do" while R0k's two jobs sat in the queue."""
    slurm = FakeSlurm()
    first = execute(plan(["R1"], paths, slurm), paths, slurm)
    assert sum("submitted train" in line for line in first) >= 1
    again = describe(plan(["R1"], paths, slurm))
    assert len(again) == 1 and "already queued" in again[0]
    for jid in (j.job_id for j in slurm.jobs):
        assert str(jid) in again[0]
