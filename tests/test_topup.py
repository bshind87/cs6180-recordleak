"""The login-node chain driver (D-034), against a fake Slurm."""

from __future__ import annotations

import subprocess

import pytest

from recordleak.pipeline.topup import SCRIPTS, Job, Paths, Slurm, execute, plan

RUNS = ["R1", "R2", "R3", "R4"]


class FakeSlurm(Slurm):
    def __init__(self):
        self.jobs: list[Job] = []
        self.past: dict[str, list[str]] = {}
        self.next_id = 1000
        self.submitted: list[tuple[str, tuple[int, ...]]] = []
        self.cancelled: list[int] = []
        self.dependency_race = False

    def queue(self):
        return list(self.jobs)

    def history(self, name):
        return self.past.get(name, []) + [j.state for j in self.jobs if j.name == name]

    def submit(self, script, name, run_id, after):
        if self.dependency_race and after:
            self.dependency_race = False
            raise subprocess.CalledProcessError(1, "sbatch", stderr="Job dependency problem")
        self.next_id += 1
        part = "short" if name.startswith("rl-copy") else "gpu"
        self.jobs.append(Job(self.next_id, name, part, "PENDING"))
        self.submitted.append((name, tuple(after)))
        return self.next_id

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
    assert run_once(paths, s) == [] and len(s.submitted) == before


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
