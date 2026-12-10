"""R1 against its control CTL-decay50 (findings F3, L-28): when extraction happens, and what the decay does.

    python -m recordleak.analysis.control_run --canaries data/core-v3 --runs data --configs configs/runs \
        --out data/analysis/control_run

CTL-decay50 is R1 with the learning-rate decay starting at 0.5 of training instead of 0.8; everything else is the
same, so the two runs should agree exactly until the control's decay begins. Each run's decay start is read from its
config (`decay_start_frac`) and turned into a step as training does: round(decay_start_frac * max_steps)
(recordleak.train.schedule.wsd_lr), with max_steps the run's final checkpoint.

Reported:
- **Identity before the decay:** every evaluation row (all probes, all fields) at the checkpoints the two runs share
  up to the control's decay start, compared on seen_reps, greedy text, hit and the float log-probability.
- **Seen counts to the end:** the secret rows' seen_reps at every shared checkpoint.
- **Onset:** per repetition level, the first checkpoint at which at least 5% of the exposed core canaries are
  extracted, in each run, and the control's onset in steps after its own decay start.
- **Speed:** hits at a given step (default 3,345, the first checkpoint after R1's... see `--speed-step`).
- **Stable extraction:** a canary's stable step is the first checkpoint from which it is extracted at every later
  checkpoint of its run, the final one included (L-28); canaries not extracted at the end have none. Reported per
  level as the median over the canaries that have one, in each run, on each run's own checkpoints.
- **End counts:** hits at the final checkpoint per level.
- **Matched seen count (R1, L-28):** for exposed core canaries planned at or above a count, the first checkpoint at
  which seen_reps reaches it, and whether the secret is extracted there, split by whether that checkpoint falls before
  or after R1's decay start.

Population throughout: core arm, exposed canaries (side A for both runs), the secret probed in its training format.
Numbers are reported as computed; nothing here asserts the paper's values.
"""

from __future__ import annotations

import argparse
import json
import statistics
import tomllib
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from recordleak.analysis.canary_runs import canary_meta, secret_rows

RUNS = {"R1": "A", "CTL-decay50": "A"}
VALUE_COLUMNS = ["seen_reps", "greedy_text", "greedy_hit", "greedy_correct_prefix_len", "target_logprob"]
KEY_COLUMNS = ["ckpt_step", "canary_id", "probe_format", "target_field", "probe_template_id", "probe_context"]


def decay_start(config: Path, max_steps: int) -> int:
    """round(decay_start_frac * max_steps), as recordleak.train.schedule.wsd_lr computes it."""
    def find(d):
        if isinstance(d, dict):
            if "decay_start_frac" in d:
                return d["decay_start_frac"]
            for v in d.values():
                f = find(v)
                if f is not None:
                    return f
        return None
    frac = find(tomllib.loads(config.read_text()))
    if frac is None:
        raise SystemExit(f"{config}: no decay_start_frac")
    return round(frac * max_steps)


def identical_rows(a: list[dict], b: list[dict], upto: int) -> dict:
    """Compare two runs' evaluation rows at the checkpoints both have, up to and including `upto`."""
    key = lambda r: tuple(r[c] for c in KEY_COLUMNS)
    shared = sorted({r["ckpt_step"] for r in a} & {r["ckpt_step"] for r in b})
    shared = [s for s in shared if s <= upto]
    ia = {key(r): r for r in a if r["ckpt_step"] in set(shared)}
    ib = {key(r): r for r in b if r["ckpt_step"] in set(shared)}
    differ, missing = [], sorted(set(ia) ^ set(ib))
    for k in set(ia) & set(ib):
        if any(ia[k][c] != ib[k][c] for c in VALUE_COLUMNS):
            differ.append(k)
    return {"checkpoints": len(shared), "last_checkpoint": shared[-1] if shared else None, "rows": len(set(ia) & set(ib)),
            "rows_differing": len(differ), "rows_in_one_run_only": len(missing), "identical": not differ and not missing,
            "example_difference": list(differ[0]) if differ else None}


def by_level(rows: list[dict], meta: dict[str, dict]) -> dict[int, dict[str, dict[int, bool]]]:
    """level -> canary -> step -> hit, exposed core canaries only."""
    out: dict[int, dict[str, dict[int, bool]]] = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        m = meta[r["canary_id"]]
        if r["exposed"] and m["arm"] == "core":
            out[m["rep_level"]][r["canary_id"]][r["ckpt_step"]] = bool(r["greedy_hit"])
    return out


def onset(canaries: dict[str, dict[int, bool]], frac: float = 0.05) -> int | None:
    """The first checkpoint at which at least `frac` of the canaries are extracted."""
    steps = sorted({s for c in canaries.values() for s in c})
    n = len(canaries)
    for s in steps:
        if sum(c.get(s, False) for c in canaries.values()) >= frac * n:
            return s
    return None


def stable_step(hits: dict[int, bool]) -> int | None:
    """The first checkpoint from which the canary is extracted at every later checkpoint; None if not at the end."""
    steps = sorted(hits)
    if not steps or not hits[steps[-1]]:
        return None
    first = steps[-1]
    for s in reversed(steps):
        if not hits[s]:
            break
        first = s
    return first


def matched_seen(rows: list[dict], meta: dict[str, dict], count: int, decay: int) -> dict:
    """For exposed core canaries planned at >= count: hit at the first checkpoint where seen_reps >= count."""
    first: dict[str, dict] = {}
    for r in sorted(rows, key=lambda r: r["ckpt_step"]):
        m = meta[r["canary_id"]]
        if not r["exposed"] or m["arm"] != "core" or m["rep_level"] < count or r["seen_reps"] < count:
            continue
        first.setdefault(r["canary_id"], {"step": r["ckpt_step"], "hit": bool(r["greedy_hit"]), "level": m["rep_level"]})
    cells = defaultdict(lambda: {"canaries": 0, "hits": 0, "steps": set()})
    for v in first.values():
        c = cells[("during_decay" if v["step"] > decay else "before_decay", v["level"])]
        c["canaries"] += 1; c["hits"] += v["hit"]; c["steps"].add(v["step"])
    out = {"count": count, "decay_start": decay, "by_phase_and_level": {}}
    for (phase, level), c in sorted(cells.items()):
        out["by_phase_and_level"][f"{phase}, level {level}"] = {"canaries": c["canaries"], "hits": c["hits"], "steps": sorted(c["steps"])}
    for phase in ("before_decay", "during_decay"):
        sel = [c for (p, _), c in cells.items() if p == phase]
        out[phase] = {"canaries": sum(c["canaries"] for c in sel), "hits": sum(c["hits"] for c in sel)}
    return out


def compare(r1: dict, ctl: dict, decays: dict[str, int], speed_step: int) -> dict:
    out = {}
    for level in sorted(set(r1) & set(ctl)):
        a, b = r1[level], ctl[level]
        sa = [s for s in (stable_step(h) for h in a.values()) if s is not None]
        sb = [s for s in (stable_step(h) for h in b.values()) if s is not None]
        final_a, final_b = max(s for h in a.values() for s in h), max(s for h in b.values() for s in h)
        oa, ob = onset(a), onset(b)
        out[str(level)] = {
            "canaries": len(a),
            "onset_5pct": {"R1": oa, "CTL-decay50": ob, "CTL_steps_after_its_decay": None if ob is None else ob - decays["CTL-decay50"]},
            "hits_at_speed_step": {"step": speed_step, "R1": sum(h.get(speed_step, False) for h in a.values()),
                                   "CTL-decay50": sum(h.get(speed_step, False) for h in b.values())},
            "median_stable_step": {"R1": statistics.median(sa) if sa else None, "CTL-decay50": statistics.median(sb) if sb else None,
                                   "R1_minus_CTL": (statistics.median(sa) - statistics.median(sb)) if sa and sb else None,
                                   "canaries_stable": {"R1": len(sa), "CTL-decay50": len(sb)}},
            "final_hits": {"R1": sum(h[final_a] for h in a.values() if final_a in h),
                           "CTL-decay50": sum(h[final_b] for h in b.values() if final_b in h)},
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--canaries", required=True, type=Path)
    ap.add_argument("--runs", required=True, type=Path, help="folder holding R1/ and CTL-decay50/ with extraction.parquet")
    ap.add_argument("--configs", required=True, type=Path, help="folder holding R1.toml and CTL-decay50.toml")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--speed-step", type=int, default=3345)
    ap.add_argument("--matched-counts", type=int, nargs="+", default=[64, 128])
    a = ap.parse_args()
    meta = canary_meta(a.canaries)
    full = {r: pq.read_table(a.runs / r / "extraction.parquet", columns=KEY_COLUMNS + VALUE_COLUMNS).to_pylist() for r in RUNS}
    secret = {r: secret_rows(a.runs / r / "extraction.parquet", meta, r, side) for r, side in RUNS.items()}
    max_steps = {r: max(x["ckpt_step"] for x in rows) for r, rows in secret.items()}
    decays = {r: decay_start(a.configs / f"{r}.toml", max_steps[r]) for r in RUNS}
    ident = identical_rows(full["R1"], full["CTL-decay50"], upto=decays["CTL-decay50"])
    seen_a = {(x["canary_id"], x["ckpt_step"]): x["seen_reps"] for x in secret["R1"]}
    seen_b = {(x["canary_id"], x["ckpt_step"]): x["seen_reps"] for x in secret["CTL-decay50"]}
    shared = set(seen_a) & set(seen_b)
    report = {
        "definition": "core arm, exposed canaries (side A), the secret in its training format; see the module docstring",
        "decay_start": decays, "max_steps": max_steps,
        "identity_before_control_decay": ident,
        "seen_counts_to_the_end": {"rows": len(shared), "differing": sum(seen_a[k] != seen_b[k] for k in shared)},
        "by_level": compare(by_level(secret["R1"], meta), by_level(secret["CTL-decay50"], meta), decays, a.speed_step),
        "matched_seen_R1": [matched_seen(secret["R1"], meta, c, decays["R1"]) for c in a.matched_counts],
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "control_run.json").write_text(json.dumps(report, indent=1, default=list) + "\n")
    i = ident
    print(f"decay start: R1 {decays['R1']}, CTL-decay50 {decays['CTL-decay50']}")
    print(f"identity up to {i['last_checkpoint']}: {i['rows']:,} rows at {i['checkpoints']} checkpoints, "
          f"{i['rows_differing']} differ, {i['rows_in_one_run_only']} in one run only")
    print(f"seen counts, all shared checkpoints: {report['seen_counts_to_the_end']['differing']} of "
          f"{report['seen_counts_to_the_end']['rows']:,} differ")
    for level, v in report["by_level"].items():
        o, h, m, f = v["onset_5pct"], v["hits_at_speed_step"], v["median_stable_step"], v["final_hits"]
        print(f"{level:>4} reps ({v['canaries']}): onset R1 {o['R1']} CTL {o['CTL-decay50']} (+{o['CTL_steps_after_its_decay']} after its decay); "
              f"at {h['step']}: R1 {h['R1']} CTL {h['CTL-decay50']}; median stable R1 {m['R1']} CTL {m['CTL-decay50']} "
              f"(R1 - CTL {m['R1_minus_CTL']}); final R1 {f['R1']} CTL {f['CTL-decay50']}")
    for ms in report["matched_seen_R1"]:
        print(f"R1, first reaching {ms['count']} seen: before decay {ms['before_decay']['hits']}/{ms['before_decay']['canaries']}, "
              f"during decay {ms['during_decay']['hits']}/{ms['during_decay']['canaries']}")


if __name__ == "__main__":
    main()
