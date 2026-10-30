"""Login-node chain driver (D-034): read each run's stage from disk and submit what comes next.

    slurm/topup.sh R1 R2 R3 R4            # show what would be done
    slurm/topup.sh --submit R1 R2 R3 R4   # do it

Run by hand on a login node. It computes nothing: it reads marker files and calls squeue,
sacct, sbatch and scancel. Running it twice in a row submits nothing new.

Markers (design.md §5), each written atomically by the job that finishes the stage:
    $RL_SCRATCH/runs/<run>/TRAIN_DONE      final step reached, final weights written
    $RL_SCRATCH/runs/<run>/EVAL_DONE       every results table written and validated
    $RL_DURABLE/runs/<run>/COPY_VERIFIED   durable copy checked by checksum
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

GPU_PARTITION = "gpu"
GPU_MAX_SUBMITTED = 8  # gpu QOS MaxSubmitPU in the 2026-09-08 snapshot; re-check before batch 1
MAX_TRAIN_DEPTH = 4  # queued training segments per run, at most
MAX_FAILURES = 3  # consecutive failures of one job kind before a run is held
# TIMEOUT is the normal end of a training segment and CANCELLED is a person's decision, so
# neither counts as a failure.
FAILED_STATES = {"FAILED", "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL", "DEADLINE"}
SCRIPTS = {"train": "slurm/train.sbatch", "eval": "slurm/eval.sbatch", "copy": "slurm/copy_run.sbatch"}


def job_name(kind: str, run_id: str) -> str:
    return f"rl-{kind}-{run_id}"


def parse_name(name: str) -> tuple[str, str] | None:
    parts = name.split("-", 2)
    if len(parts) == 3 and parts[0] == "rl" and parts[1] in SCRIPTS:
        return parts[1], parts[2]
    return None


@dataclass(frozen=True)
class Job:
    job_id: int
    name: str
    partition: str
    state: str


@dataclass(frozen=True)
class Paths:
    scratch: Path
    durable: Path
    repo: Path

    def stage(self, run_id: str) -> str:
        """done | copy | eval | train: the next thing the run needs."""
        if (self.durable / "runs" / run_id / "COPY_VERIFIED").exists():
            return "done"
        run = self.scratch / "runs" / run_id
        if (run / "EVAL_DONE").exists():
            return "copy"
        if (run / "TRAIN_DONE").exists():
            return "eval"
        return "train"


class Slurm:
    """The four Slurm commands the driver uses. Tests replace this with a fake."""

    def __init__(self, run: Callable[[Sequence[str]], str] | None = None):
        self._run = run or (lambda cmd: subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)

    def queue(self) -> list[Job]:
        out = self._run(["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%i|%j|%P|%T"])
        jobs = []
        for line in out.splitlines():
            jid, name, partition, state = line.strip().split("|")
            jobs.append(Job(int(jid), name, partition, state))
        return jobs

    def history(self, name: str) -> list[str]:
        """States of every job with this name in the last 60 days, oldest first."""
        out = self._run(["sacct", "-n", "-X", "-P", f"--name={name}", "-S", "now-60days", "-o", "JobID,State"])
        rows = [line.split("|") for line in out.splitlines() if line.strip()]
        return [state.split()[0] for _, state in sorted(rows, key=lambda r: int(r[0].split("_")[0]))]

    def submit(self, script: str, name: str, run_id: str, after: Sequence[int]) -> int:
        cmd = ["sbatch", "--parsable", f"--job-name={name}"]
        if after:
            cmd.append("--dependency=afterany:" + ":".join(str(j) for j in after))
        return int(self._run([*cmd, script, run_id]).strip().split(";")[0])

    def cancel(self, job_ids: Sequence[int]) -> None:
        self._run(["scancel", *(str(j) for j in job_ids)])


@dataclass(frozen=True)
class Action:
    kind: str  # submit | cancel | hold | note
    run_id: str
    job_kind: str = ""
    after: tuple[int, ...] = ()
    job_ids: tuple[int, ...] = ()
    reason: str = ""


def _held(slurm: Slurm, kind: str, run_id: str) -> int:
    """Consecutive failures at the end of this run's history for one job kind."""
    n = 0
    for state in reversed(slurm.history(job_name(kind, run_id))):
        if state in FAILED_STATES:
            n += 1
        elif state not in ("PENDING", "RUNNING"):
            break
    return n


def plan(run_ids: Sequence[str], paths: Paths, slurm: Slurm, max_submitted: int = GPU_MAX_SUBMITTED,
         max_depth: int = MAX_TRAIN_DEPTH) -> list[Action]:
    queue = slurm.queue()
    by_run: dict[str, dict[str, list[Job]]] = defaultdict(lambda: defaultdict(list))
    for j in queue:
        parsed = parse_name(j.name)
        if parsed:
            by_run[parsed[1]][parsed[0]].append(j)
    free = max_submitted - sum(j.partition == GPU_PARTITION for j in queue)  # every gpu job of ours counts
    actions: list[Action] = []
    missing = {k for k, s in SCRIPTS.items() if not (paths.repo / s).exists()}

    def queued_ids(run_id: str) -> tuple[int, ...]:
        return tuple(sorted(j.job_id for jobs in by_run[run_id].values() for j in jobs))

    wants_train, wants_eval = [], []
    for run_id in run_ids:
        stage = paths.stage(run_id)
        mine = by_run[run_id]
        if stage == "done":
            if queued_ids(run_id):
                actions.append(Action("note", run_id, reason=f"done but jobs still queued: {queued_ids(run_id)}"))
            continue
        if stage in missing:
            actions.append(Action("note", run_id, stage, reason=f"{SCRIPTS[stage]} is not written yet"))
            continue
        failures = _held(slurm, stage, run_id)
        if failures >= MAX_FAILURES:
            actions.append(Action("hold", run_id, stage, reason=f"{failures} consecutive {stage} failures; "
                                  "fix and resubmit by hand"))
            continue
        if stage == "train":
            wants_train.append(run_id)
            continue
        # Training is done: pending surplus segments would only exit, so free their slots.
        surplus = tuple(j.job_id for j in mine["train"] if j.state == "PENDING")
        if surplus:
            actions.append(Action("cancel", run_id, "train", job_ids=surplus, reason="training complete"))
            free += sum(1 for j in mine["train"] if j.state == "PENDING" and j.partition == GPU_PARTITION)
            mine["train"] = [j for j in mine["train"] if j.state != "PENDING"]
        if mine[stage]:
            continue
        if stage == "eval":
            wants_eval.append(run_id)
        else:  # copy runs on `short`, outside the gpu cap
            actions.append(Action("submit", run_id, "copy", after=queued_ids(run_id)))

    # Evaluation first: a finished run frees its slots for the others.
    for run_id in wants_eval:
        if free <= 0:
            actions.append(Action("note", run_id, "eval", reason="no free gpu slot"))
            continue
        actions.append(Action("submit", run_id, "eval", after=queued_ids(run_id)))
        free -= 1

    # Training: round-robin, shallowest chain first, so the cap is shared fairly.
    depth = {r: len(by_run[r]["train"]) for r in wants_train}
    tail = {r: (max(j.job_id for j in by_run[r]["train"]),) if by_run[r]["train"] else () for r in wants_train}
    pending_new: dict[str, int] = defaultdict(int)
    while free > 0:
        open_runs = [r for r in wants_train if depth[r] < max_depth]
        if not open_runs:
            break
        r = min(open_runs, key=lambda x: (depth[x], wants_train.index(x)))
        # Each new segment chains on the one before it; a placeholder links segments submitted
        # in the same call (resolved to real job ids in execute()).
        after = tail[r] if pending_new[r] == 0 else (-pending_new[r],)
        actions.append(Action("submit", r, "train", after=after))
        pending_new[r] += 1
        depth[r] += 1
        free -= 1
    for r in wants_train:
        if depth[r] == 0:
            actions.append(Action("note", r, "train", reason="no free gpu slot"))
    return actions


def execute(actions: Sequence[Action], paths: Paths, slurm: Slurm) -> list[str]:
    """Carry out a plan. Returns one log line per action."""
    log = []
    new_ids: dict[tuple[str, int], int] = {}  # (run, placeholder) -> job id
    counter: dict[str, int] = defaultdict(int)
    for a in actions:
        if a.kind == "cancel":
            slurm.cancel(a.job_ids)
            log.append(f"{a.run_id}: cancelled pending {a.job_kind} {list(a.job_ids)} ({a.reason})")
        elif a.kind == "submit":
            after = tuple(new_ids[(a.run_id, -x)] if x < 0 else x for x in a.after)
            try:
                jid = slurm.submit(str(paths.repo / SCRIPTS[a.job_kind]), job_name(a.job_kind, a.run_id),
                                   a.run_id, after)
            except subprocess.CalledProcessError as e:
                if "dependency" not in (e.stderr or "").lower() or not after:
                    raise
                # The predecessor left the queue between squeue and sbatch, so it has ended.
                jid = slurm.submit(str(paths.repo / SCRIPTS[a.job_kind]), job_name(a.job_kind, a.run_id),
                                   a.run_id, ())
                after = ()
            counter[a.run_id] += 1
            new_ids[(a.run_id, counter[a.run_id])] = jid
            log.append(f"{a.run_id}: submitted {a.job_kind} {jid}" + (f" after {list(after)}" if after else ""))
        else:
            log.append(_other(a))
    return log


def describe(actions: Sequence[Action]) -> list[str]:
    out = []
    for a in actions:
        if a.kind == "submit":
            after = ["(new)" if x < 0 else str(x) for x in a.after]
            out.append(f"{a.run_id}: would submit {a.job_kind}" + (f" after {after}" if after else ""))
        elif a.kind == "cancel":
            out.append(f"{a.run_id}: would cancel pending {a.job_kind} {list(a.job_ids)} ({a.reason})")
        else:
            out.append(_other(a))
    return out


def _other(a: Action) -> str:
    return f"{a.run_id}: {a.kind}" + (f" {a.job_kind}" if a.job_kind else "") + f" ({a.reason})"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run ids, e.g. R1 R2 R3 R4")
    ap.add_argument("--submit", action="store_true", help="carry out the plan (default: only show it)")
    ap.add_argument("--max-submitted", type=int, default=GPU_MAX_SUBMITTED)
    args = ap.parse_args(argv)
    env = {k: os.environ.get(k) for k in ("RL_SCRATCH", "RL_DURABLE", "RL_REPO")}
    if not all(env.values()):
        sys.exit("RL_SCRATCH, RL_DURABLE and RL_REPO must be set; run through slurm/topup.sh")
    paths = Paths(Path(env["RL_SCRATCH"]), Path(env["RL_DURABLE"]), Path(env["RL_REPO"]))
    slurm = Slurm()
    for r in args.runs:
        print(f"{r}: stage {paths.stage(r)}")
    actions = plan(args.runs, paths, slurm, args.max_submitted)
    lines = execute(actions, paths, slurm) if args.submit else describe(actions)
    print("\n".join(lines) if lines else "nothing to do")


if __name__ == "__main__":
    main()
