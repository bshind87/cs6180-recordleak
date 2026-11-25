"""Login-node chain driver (D-034): read each run's stage from disk and submit what comes next.

    slurm/topup.sh R1 R2 R3 R4            # show what would be done
    slurm/topup.sh --submit R1 R2 R3 R4   # do it

Run by hand on a login node. It computes nothing: it reads marker files and calls squeue,
sacct, sbatch and scancel. Running it twice in a row submits nothing new.

Resources come from each run's config (`configs/runs/<run>.toml`, section `[slurm]`): partition, time
limits for training and evaluation, CPUs, memory, GPU class and chain depth. A run without a config gets
the core defaults: `gpu`, 8 hours, one H200 (D-046), a chain four deep. `match_gpu_of = "R0"` puts a
run on whichever class R0's first job actually got, and the run waits until R0 has recorded it.
`match_gpu_of = "self"` (D-045, the lead run of a core pair): the first segment takes any A100 and is
queued alone; once it has recorded its GPU, every later segment and the evaluation follow that class.
The partner names the lead.

    slurm/topup.sh --sbatch-args train R0k   # the sbatch options a run would get, for a hand submission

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
import tomllib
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
CLASS_FEATURE = "a100@80g"  # the 80 GB A100 class (D-036)
CLASS_MIN_MIB = 70 * 1024  # a job reporting at least this much GPU memory is on the 80 GB class
SLURM_DEFAULTS = {"partition": GPU_PARTITION, "time": "08:00:00", "eval_time": "04:00:00", "cpus_per_task": 4,
                  "mem": "32G", "constraint": "", "exclude": "", "match_gpu_of": "",
                  "chain_depth": MAX_TRAIN_DEPTH, "gres": "gpu:h200:1", "gpu_types": ["h200"]}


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

    def submit(self, script: str, name: str, run_id: str, after: Sequence[int], extra: Sequence[str] = ()) -> int:
        cmd = ["sbatch", "--parsable", f"--job-name={name}", *extra]
        if after:
            cmd.append("--dependency=afterany:" + ":".join(str(j) for j in after))
        return int(self._run([*cmd, script, run_id]).strip().split(";")[0])

    def cancel(self, job_ids: Sequence[int]) -> None:
        self._run(["scancel", *(str(j) for j in job_ids)])

    def nodes_with_feature(self, feature: str) -> list[str]:
        out = self._run(["sinfo", "-h", "-N", "-o", "%N|%f"])
        nodes = set()
        for line in out.splitlines():
            if "|" in line:
                node, feats = line.strip().split("|", 1)
                if feature in feats.split(","):
                    nodes.add(node)
        return sorted(nodes)


@dataclass(frozen=True)
class Action:
    kind: str  # submit | cancel | hold | note
    run_id: str
    job_kind: str = ""
    after: tuple[int, ...] = ()
    job_ids: tuple[int, ...] = ()
    reason: str = ""
    sbatch_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class Request:
    """What one job of a run asks Slurm for, from the run's config."""
    partition: str
    args: tuple[str, ...]
    depth: int
    ready: bool = True
    reason: str = ""


def slurm_config(repo: Path, run_id: str) -> dict:
    path = repo / "configs" / "runs" / f"{run_id}.toml"
    cfg = tomllib.loads(path.read_text()).get("slurm", {}) if path.exists() else {}
    unknown = set(cfg) - set(SLURM_DEFAULTS)
    if unknown:
        raise ValueError(f"{path}: unknown [slurm] keys {sorted(unknown)}")
    return {**SLURM_DEFAULTS, **cfg}


def reference_gpu(run_dir: Path) -> tuple[str, int] | None:
    """Device name and memory of the first training job that recorded one (rows under <run>/jobs/)."""
    import pyarrow.parquet as pq
    for p in sorted((run_dir / "jobs").glob("*.parquet")):
        for row in pq.read_table(p, columns=["job_kind", "gpu_name", "gpu_memory_mib"]).to_pylist():
            if row["job_kind"] == "train" and row["gpu_memory_mib"]:
                return str(row["gpu_name"]), int(row["gpu_memory_mib"])
    return None


def request(paths: Paths, slurm: Slurm, run_id: str, kind: str) -> Request:
    if kind == "copy":
        return Request("short", (), 1)
    cfg = slurm_config(paths.repo, run_id)
    args = [f"--partition={cfg['partition']}", f"--time={cfg['time'] if kind == 'train' else cfg['eval_time']}",
            f"--cpus-per-task={cfg['cpus_per_task']}", f"--mem={cfg['mem']}", f"--gres={cfg['gres']}"]
    depth = cfg["chain_depth"]
    if cfg["match_gpu_of"]:
        ref = run_id if cfg["match_gpu_of"] == "self" else cfg["match_gpu_of"]
        ref_gpu = reference_gpu(paths.scratch / "runs" / ref)
        if ref_gpu is None and ref == run_id:
            # The lead's first segment: any A100, and only one queued until it has started, so no later
            # segment can be pinned to a class before the run has one.
            return Request(cfg["partition"], tuple(args), 1)
        if ref_gpu is None:
            return Request(cfg["partition"], (), depth, False, f"waiting for {ref} to record its GPU")
        name, mib = ref_gpu
        if "h200" in name.lower():  # one SKU on d4052-d4055, so the type is the class (D-046)
            args[-1] = "--gres=gpu:h200:1"
            return Request(cfg["partition"], tuple(args), depth)
        if "a100" not in name.lower():
            # Only H200 and the two A100 classes can be pinned here; never guess a request for another type.
            return Request(cfg["partition"], (), depth, False,
                           f"{ref} ran on {name!r}; this driver can only follow an H200 or an A100 class. "
                           "Set gres and constraint in the config by hand, or rerun the reference")
        args[-1] = "--gres=gpu:a100:1"
        if mib >= CLASS_MIN_MIB:
            args.append(f"--constraint={CLASS_FEATURE}")
        else:
            nodes = slurm.nodes_with_feature(CLASS_FEATURE)
            if not nodes:
                return Request(cfg["partition"], (), depth, False,
                               f"{ref} is on the 40 GB class but no {CLASS_FEATURE} nodes were found to exclude")
            args.append(f"--exclude={','.join(nodes)}")
    else:
        if cfg["constraint"]:
            args.append(f"--constraint={cfg['constraint']}")
        if cfg["exclude"]:
            args.append(f"--exclude={cfg['exclude']}")
    return Request(cfg["partition"], tuple(args), depth)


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
    requests: dict[str, Request] = {}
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
        if stage in ("train", "eval"):
            req = request(paths, slurm, run_id, stage)
            if not req.ready:
                actions.append(Action("note", run_id, stage, reason=req.reason))
                continue
            requests[run_id] = req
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

    # Evaluation first: a finished run frees its slots for the others. Only `gpu` counts against the cap.
    for run_id in wants_eval:
        req = requests[run_id]
        on_gpu = req.partition == GPU_PARTITION
        if on_gpu and free <= 0:
            actions.append(Action("note", run_id, "eval", reason="no free gpu slot"))
            continue
        actions.append(Action("submit", run_id, "eval", after=queued_ids(run_id), sbatch_args=req.args))
        free -= on_gpu

    # Training: round-robin, shallowest chain first, so the cap is shared fairly. A run's chain is at
    # most its config's chain_depth deep; runs off `gpu` (gpu-short has its own QOS) don't use the cap.
    depth = {r: len(by_run[r]["train"]) for r in wants_train}
    limit = {r: min(max_depth, requests[r].depth) for r in wants_train}
    tail = {r: (max(j.job_id for j in by_run[r]["train"]),) if by_run[r]["train"] else () for r in wants_train}
    pending_new: dict[str, int] = defaultdict(int)

    def add_segment(r: str) -> None:
        # Each new segment chains on the one before it; a placeholder links segments submitted
        # in the same call (resolved to real job ids in execute()).
        after = tail[r] if pending_new[r] == 0 else (-pending_new[r],)
        actions.append(Action("submit", r, "train", after=after, sbatch_args=requests[r].args))
        pending_new[r] += 1
        depth[r] += 1

    for r in wants_train:
        if requests[r].partition != GPU_PARTITION:
            while depth[r] < limit[r]:
                add_segment(r)
    gpu_runs = [r for r in wants_train if requests[r].partition == GPU_PARTITION]
    while free > 0:
        open_runs = [r for r in gpu_runs if depth[r] < limit[r]]
        if not open_runs:
            break
        add_segment(min(open_runs, key=lambda x: (depth[x], gpu_runs.index(x))))
        free -= 1
    for r in gpu_runs:
        if depth[r] == 0:
            actions.append(Action("note", r, "train", reason="no free gpu slot"))
    # A run that gets no new action but has jobs queued says so: "nothing to do" while its own jobs sit in
    # the queue reads as "nothing will happen" (2026-11-25, R0k).
    acted = {a.run_id for a in actions}
    for run_id in run_ids:
        if run_id not in acted and queued_ids(run_id):
            jobs = sorted((j for js in by_run[run_id].values() for j in js), key=lambda j: j.job_id)
            listed = ", ".join(f"{j.job_id} {parse_name(j.name)[0]} {j.state}" for j in jobs)
            actions.append(Action("note", run_id, paths.stage(run_id), reason=f"already queued: {listed}"))
    return actions


def execute(actions: Sequence[Action], paths: Paths, slurm: Slurm, echo: Callable[[str], None] | None = None) -> list[str]:
    """Carry out a plan. Returns one log line per action, and passes each to `echo` as soon as it is done,
    so a driver killed partway has already printed what it submitted. Rerunning it is safe: state comes
    from the queue and the markers, so it submits only what is still missing."""
    class _Log(list):
        def append(self, line):
            super().append(line)
            if echo is not None:
                echo(line)
    log = _Log()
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
                                   a.run_id, after, a.sbatch_args)
            except subprocess.CalledProcessError as e:
                if "dependency" not in (e.stderr or "").lower() or not after:
                    raise
                # The predecessor left the queue between squeue and sbatch, so it has ended.
                jid = slurm.submit(str(paths.repo / SCRIPTS[a.job_kind]), job_name(a.job_kind, a.run_id),
                                   a.run_id, (), a.sbatch_args)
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
            out.append(f"{a.run_id}: would submit {a.job_kind}" + (f" after {after}" if after else "")
                       + (f" with {' '.join(a.sbatch_args)}" if a.sbatch_args else ""))
        elif a.kind == "cancel":
            out.append(f"{a.run_id}: would cancel pending {a.job_kind} {list(a.job_ids)} ({a.reason})")
        else:
            out.append(_other(a))
    return out


def _other(a: Action) -> str:
    return f"{a.run_id}: {a.kind}" + (f" {a.job_kind}" if a.job_kind else "") + f" ({a.reason})"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="run ids, e.g. R1 R2 R3 R4")
    ap.add_argument("--submit", action="store_true", help="carry out the plan (default: only show it)")
    ap.add_argument("--max-submitted", type=int, default=GPU_MAX_SUBMITTED)
    ap.add_argument("--sbatch-args", nargs=2, metavar=("KIND", "RUN"),
                    help="print the sbatch options a run's job of this kind would get, and exit")
    args = ap.parse_args(argv)
    env = {k: os.environ.get(k) for k in ("RL_SCRATCH", "RL_DURABLE", "RL_REPO")}
    if not all(env.values()):
        sys.exit("RL_SCRATCH, RL_DURABLE and RL_REPO must be set; run through slurm/topup.sh")
    paths = Paths(Path(env["RL_SCRATCH"]), Path(env["RL_DURABLE"]), Path(env["RL_REPO"]))
    slurm = Slurm()
    if args.sbatch_args:
        req = request(paths, slurm, args.sbatch_args[1], args.sbatch_args[0])
        if not req.ready:
            sys.exit(req.reason)
        print(" ".join(req.args))
        return
    if not args.runs:
        ap.error("give run ids, or --sbatch-args KIND RUN")
    for r in args.runs:
        print(f"{r}: stage {paths.stage(r)}")
    actions = plan(args.runs, paths, slurm, args.max_submitted)
    if args.submit:
        lines = execute(actions, paths, slurm, echo=lambda line: print(line, flush=True))
    else:
        lines = describe(actions)
        print("\n".join(lines), flush=True)
    if not lines:
        print("nothing to do")


if __name__ == "__main__":
    main()
