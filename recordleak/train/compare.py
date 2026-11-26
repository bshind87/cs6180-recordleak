"""The determinism check (D-037): compare finished runs bit for bit.

    python -m recordleak.train.compare --baseline $RL_SCRATCH/runs/R0 \\
        --repeat $RL_SCRATCH/runs/R0r --resumed $RL_SCRATCH/runs/R0k --out det_check.json

Two uninterrupted runs at one seed are compared first. Only if they are identical is the killed and
resumed run compared with the baseline: a resume comparison against a nondeterministic baseline means
nothing, and could look like a pass.

For each pair the script compares:
- **per-step training loss.** It reports where they first differ and by how much: both values, the
  absolute and relative difference, and the distance in float32 units of last place (ULP; the loss is
  a float32). A 1-ULP difference late in training and a visible difference at step 3 call for
  different fixes. It also reports how many steps differ, and the largest difference.
- **the learning rate** at every step;
- **the occurrence log**, row by row (the data order);
- **the SHA-256 of the final model and optimizer state** (TRAIN_DONE);
- **the final fp16 weights and every evaluation checkpoint**, tensor by tensor, with the largest
  absolute difference where they differ;
- **the environment**, reported beside the result rather than counted in it: GPU name, memory and
  constraint of every training job (`outputs/jobs.parquet`), the torch, CUDA and numpy builds and the
  commit (`run_manifest.json`), and precision, deterministic mode and compile (`config.toml`). If a pair
  diverges, the first question is whether the hardware and build were the same.

The resumed run must show that it resumed: a training job that started from a resume checkpoint
(`outputs/jobs.parquet`). Otherwise the resume comparison is reported as not tested, and fails.

Exit status 0 only if every comparison that is interpreted is identical, and the resume comparison,
when asked for, was tested.
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from recordleak.train.state import FINAL_FP16, TRAIN_DONE


def _ordered(x: np.ndarray) -> np.ndarray:
    """float32 bit patterns mapped to integers in the same order as the floats."""
    i = x.astype(np.float32).view(np.int32).astype(np.int64)
    return np.where(i < 0, -(i & 0x7FFFFFFF), i)


def ulp_distance(a: float, b: float) -> int:
    return int(abs(_ordered(np.array([a]))[0] - _ordered(np.array([b]))[0]))


def _losses(run: Path) -> dict[int, tuple[float, float]]:
    t = pq.read_table(run / "outputs" / "train_loss.parquet", columns=["step", "loss", "lr"]).to_pylist()
    return {r["step"]: (r["loss"], r["lr"]) for r in t}


def compare_loss(a: Path, b: Path) -> dict:
    la, lb = _losses(a), _losses(b)
    out: dict = {"steps": [len(la), len(lb)]}
    if la.keys() != lb.keys():
        out["missing_steps"] = sorted(la.keys() ^ lb.keys())[:20]
    common = sorted(la.keys() & lb.keys())
    diff = [s for s in common if np.float64(la[s][0]).tobytes() != np.float64(lb[s][0]).tobytes()]
    lr_diff = [s for s in common if la[s][1] != lb[s][1]]
    out["identical"] = not diff and not lr_diff and "missing_steps" not in out
    out["differing_steps"] = len(diff)
    if lr_diff:
        out["lr_first_differing_step"] = lr_diff[0]
    if diff:
        s = diff[0]
        x, y = la[s][0], lb[s][0]
        out["first_divergence"] = {"step": s, "a": x, "b": y, "abs": abs(x - y),
                                   "rel": abs(x - y) / max(abs(x), abs(y)) if max(abs(x), abs(y)) else None,
                                   "ulp": ulp_distance(x, y)}
        worst = max(diff, key=lambda t: abs(la[t][0] - lb[t][0]))
        out["largest_divergence"] = {"step": worst, "abs": abs(la[worst][0] - lb[worst][0])}
    return out


def compare_occurrences(a: Path, b: Path) -> dict:
    cols = ["item_id", "occurrence_idx", "step", "window_idx"]  # run_id differs by design
    ra = pq.read_table(a / "outputs" / "occurrences.parquet", columns=cols).to_pylist()
    rb = pq.read_table(b / "outputs" / "occurrences.parquet", columns=cols).to_pylist()
    first = next((i for i, (x, y) in enumerate(zip(ra, rb)) if x != y), None)
    if first is None and len(ra) != len(rb):
        first = min(len(ra), len(rb))
    return {"identical": first is None, "rows": [len(ra), len(rb)], "first_differing_row": first}


def compare_weights(pa_: Path, pb: Path) -> dict:
    wa = torch.load(pa_, map_location="cpu", weights_only=True)
    wb = torch.load(pb, map_location="cpu", weights_only=True)
    if wa.keys() != wb.keys():
        return {"identical": False, "different_keys": sorted(wa.keys() ^ wb.keys())[:10]}
    diffs = {k: float((wa[k].float() - wb[k].float()).abs().max()) for k in wa if not torch.equal(wa[k], wb[k])}
    out = {"identical": not diffs, "differing_tensors": len(diffs)}
    if diffs:
        k = max(diffs, key=diffs.get)
        out["largest"] = {"tensor": k, "max_abs": diffs[k]}
    return out


ENV_KEYS = ("gpu_names", "gpu_memory_mib", "slurm_constraints", "torch", "cuda_runtime", "numpy", "commit",
            "precision", "deterministic", "compile")
# What every job of one run should share; a difference means the run changed environment mid-chain.
CHAIN_KEYS = ("gpu_name", "gpu_memory_mib", "torch_version", "cuda_runtime", "numpy_version", "code_commit",
              "code_tree_sha256")


def environment(run: Path) -> dict:
    env: dict = {}
    jobs_path = run / "outputs" / "jobs.parquet"
    if jobs_path.exists():
        jobs = [j for j in pq.read_table(jobs_path).to_pylist() if j["job_kind"] == "train"]  # older: no code columns
        env["gpu_names"] = sorted({str(j["gpu_name"]) for j in jobs})
        env["gpu_memory_mib"] = sorted({str(j["gpu_memory_mib"]) for j in jobs})
        env["slurm_constraints"] = sorted({str(j["slurm_constraint"]) for j in jobs})
        env["jobs"] = [{"slurm_job_id": j["slurm_job_id"], "node": j["node"], "gpu_uuid": j["gpu_uuid"],
                        "start_step": j["start_step"], **{k: j.get(k) for k in CHAIN_KEYS}} for j in jobs]
        # Per-job builds, from every job of the chain, not just the first one.
        # Jobs written before these columns existed lack them; they read as None, not as an error.
        env["torch"] = sorted({str(j.get("torch_version")) for j in jobs})
        env["cuda_runtime"] = sorted({str(j.get("cuda_runtime")) for j in jobs})
        env["numpy"] = sorted({str(j.get("numpy_version")) for j in jobs})
        # D-053: each job's code. R0k ran 8f3303f6 for steps 0-175 and ba9bf840 after; its manifest showed one.
        if any(j.get("code_commit") for j in jobs):
            env["commit"] = sorted({str(j.get("code_commit")) for j in jobs})
        env["chain_consistent"] = len({tuple(j.get(k) for k in CHAIN_KEYS) for j in jobs}) <= 1
    if (run / "run_manifest.json").exists():
        m = json.loads((run / "run_manifest.json").read_text())
        env.setdefault("commit", m.get("commit"))  # first job only; jobs written before D-053
        for k in ("torch", "cuda_runtime", "numpy"):
            env.setdefault(k, m.get(k))  # only when jobs.parquet is missing
    if (run / "config.toml").exists():
        system = tomllib.loads((run / "config.toml").read_text()).get("system", {})
        env.update({k: system.get(k) for k in ("precision", "deterministic", "compile")})
    return env


def compare_environment(a: Path, b: Path) -> dict:
    ea, eb = environment(a), environment(b)
    matches = {k: ea.get(k) == eb.get(k) for k in ENV_KEYS}
    chains = {"a": ea.get("chain_consistent"), "b": eb.get("chain_consistent")}
    return {"matches": all(matches.values()), "by_key": matches, "chain_consistent": chains, "a": ea, "b": eb}


def compare_pair(a: Path, b: Path) -> dict:
    da, db = (json.loads((r / TRAIN_DONE).read_text()) for r in (a, b))
    ckpts = sorted({p.name for p in (a / "ckpt").glob("step_*.pt")} | {p.name for p in (b / "ckpt").glob("step_*.pt")})
    out = {
        "loss": compare_loss(a, b),
        "occurrences": compare_occurrences(a, b),
        "state_sha256": {"identical": da["state_sha256"] == db["state_sha256"], "final_step": [da["final_step"], db["final_step"]]},
        "final_weights": compare_weights(a / FINAL_FP16, b / FINAL_FP16),
        "checkpoints": {},
    }
    for name in ckpts:
        if (a / "ckpt" / name).exists() and (b / "ckpt" / name).exists():
            out["checkpoints"][name] = compare_weights(a / "ckpt" / name, b / "ckpt" / name)
        else:
            out["checkpoints"][name] = {"identical": False, "missing_in": "a" if not (a / "ckpt" / name).exists() else "b"}
    out["identical"] = (all(v["identical"] for k, v in out.items() if k != "checkpoints")
                        and all(v["identical"] for v in out["checkpoints"].values()))
    # Context, not part of the verdict: different cards of one class are expected to agree.
    out["environment"] = compare_environment(a, b)
    return out


def resume_evidence(run: Path) -> dict:
    """Did this run really resume? A run that was never killed matches the baseline trivially, and would pass
    the resume comparison while testing nothing. Evidence: a training job that started at step 0 and one
    that started from a resume checkpoint strictly between 0 and the final step (outputs/jobs.parquet)."""
    jobs_path = run / "outputs" / "jobs.parquet"
    if not jobs_path.exists():
        return {"resumed": False, "reason": f"{jobs_path} is missing"}
    final = json.loads((run / TRAIN_DONE).read_text())["final_step"]
    starts = sorted(j["start_step"] for j in pq.read_table(jobs_path).to_pylist() if j["job_kind"] == "train")
    resumed_at = [s for s in starts if 0 < s < final]
    ok = bool(starts) and starts[0] == 0 and bool(resumed_at)
    return {"resumed": ok, "train_jobs": len(starts), "start_steps": starts, "resumed_at": resumed_at,
            "final_step": final, **({} if ok else {"reason": "no training job started from a resume checkpoint"})}


def determinism_check(baseline: Path, repeat: Path, resumed: Path | None) -> dict:
    report = {"baseline": str(baseline), "repeat": str(repeat), "resumed": str(resumed) if resumed else None,
              "determinism": compare_pair(baseline, repeat)}
    if resumed is None:
        report["resume"] = None
    elif not report["determinism"]["identical"]:
        report["resume"] = {"not_interpreted": "the two uninterrupted runs differ, so a resume comparison means nothing"}
    else:
        evidence = resume_evidence(resumed)
        if not evidence["resumed"]:
            report["resume"] = {"not_tested": f"{resumed} never resumed, so matching the baseline proves nothing",
                                "evidence": evidence}
        else:
            report["resume"] = {**compare_pair(baseline, resumed), "evidence": evidence}
    report["passed"] = report["determinism"]["identical"] and (resumed is None or report["resume"].get("identical", False))
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", required=True, type=Path)
    ap.add_argument("--repeat", required=True, type=Path)
    ap.add_argument("--resumed", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    report = determinism_check(args.baseline, args.repeat, args.resumed)
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
