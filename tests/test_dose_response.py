"""The dose-response analysis (recordleak.analysis.dose_response): what is counted, and where.

Built so the plausible mistakes fail: a probe in another format, another field, or another arm must not
enter a curve; the x-axis is seen repetitions, and a canary whose seen count differs from its planned level
is reported; unexposed canaries form the null, never a point at 0 repetitions; pooling adds cells.
"""

from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from recordleak.analysis import dose_response as dr


def info():
    # C1-C4: core, one per format, level 4; C5: core json level 16; C6: entropy arm; C7: core json, unexposed
    d = {f"C{i}": {"train_format": fmt, "arm": "core", "rep_level": 4, "block_id": "B1"}
         for i, fmt in enumerate(("prose", "kv", "json", "csv"), 1)}
    d["C5"] = {"train_format": "json", "arm": "core", "rep_level": 16, "block_id": "B2"}
    d["C6"] = {"train_format": "json", "arm": "entropy", "rep_level": 16, "block_id": "B3"}
    d["C7"] = {"train_format": "json", "arm": "core", "rep_level": 16, "block_id": "B4"}
    return d


def row(cid, fmt, hit, seen, step=100, field="account_id", run="R1"):
    return {"run_id": run, "ckpt_step": step, "canary_id": cid, "probe_format": fmt, "target_field": field,
            "seen_reps": seen, "greedy_hit": hit}


ROWS = [row("C1", "prose", True, 4), row("C2", "kv", False, 4), row("C3", "json", True, 4), row("C4", "csv", False, 4),
        row("C5", "json", True, 16),
        row("C3", "kv", True, 4),               # another format's probe of C3: not its training format
        row("C3", "json", True, 4, field="name"),  # another field
        row("C6", "json", True, 16),            # another arm
        row("C7", "json", False, 0),            # unexposed: the null
        row("C1", "prose", False, 2, step=50), row("C5", "json", False, 8, step=50)]


def test_only_the_arms_secret_in_its_training_format_is_counted():
    kept = dr.secret_rows(ROWS, info(), "core")
    assert {(r["canary_id"], r["probe_format"], r["target_field"]) for r in kept} == {
        ("C1", "prose", "account_id"), ("C2", "kv", "account_id"), ("C3", "json", "account_id"),
        ("C4", "csv", "account_id"), ("C5", "json", "account_id"), ("C7", "json", "account_id")}


def test_cells_by_seen_reps_with_the_unexposed_as_the_null():
    c = dr.curves_at(dr.secret_rows(ROWS, info(), "core"), info(), 100)
    assert [(x["seen_reps"], x["hits"], x["n"]) for x in c["dose"]["json"]] == [(4, 1, 1), (16, 1, 1)]
    assert c["null"]["json"] == {"n": 1, "canaries": 1, "hits": 0, "rate": 0.0, "ci95": [0.0, pytest.approx(0.7935, abs=1e-4)]}
    assert all(x["seen_reps"] > 0 for cells in c["dose"].values() for x in cells)
    assert c["seen_differs_from_planned"] == []


def test_a_seen_count_off_the_plan_is_reported():
    c = dr.curves_at(dr.secret_rows(ROWS, info(), "core"), info(), 50)  # mid-run: seen 2 of 4, 8 of 16
    assert c["seen_differs_from_planned"] == ["C1", "C5"]


def test_onset_follows_exposed_canaries_by_planned_level():
    rows = dr.secret_rows(ROWS, info(), "core")
    o = dr.onset(rows, info(), exposed={"C1", "C5"})
    assert o["prose"]["4"] == [[50, 0, 1], [100, 1, 1]] and o["json"]["16"] == [[50, 0, 1], [100, 1, 1]]
    assert "C7" not in str(o)


def test_wilson_interval():
    lo, hi = dr.wilson(439, 2232)
    assert lo == pytest.approx(0.1807, abs=1e-4) and hi == pytest.approx(0.2137, abs=1e-4)
    assert dr.wilson(0, 0) is None and dr.wilson(0, 36)[0] == 0.0


def test_runs_are_reported_apart_and_pooled_cells_add(tmp_path, monkeypatch):
    monkeypatch.setattr(dr, "canary_info", lambda _: info())
    paths = []
    for run, hit in (("R1", True), ("R3", False)):
        rows = [dict(r, run_id=run, greedy_hit=hit if r["canary_id"] == "C5" else r["greedy_hit"]) for r in ROWS]
        p = tmp_path / f"{run}.parquet"
        pq.write_table(pa.Table.from_pylist(rows), p)
        paths.append(p)
    rep = dr.analyse(paths, tmp_path, "core")
    assert set(rep["runs"]) == {"R1", "R3"} and rep["runs"]["R1"]["final_step"] == 100
    json16 = next(x for x in rep["pooled"]["dose"]["json"] if x["seen_reps"] == 16)
    assert (json16["hits"], json16["n"], json16["canaries"]) == (1, 2, 1)  # two canary-runs, one canary
    assert "descriptive only" in rep["definition"]["pooled"]
    assert "unexposed" in dr.table(rep["runs"]["R1"])


def test_concordance_counts_canaries_by_runs_extracted_against_independent_runs():
    """Two canaries in three runs: one always extracted, one never. Pooled rate 0.5; independent runs at 0.5
    would put most canaries at 1 or 2 of 3, so the table must show the split, not the average."""
    inf = {"A": {"train_format": "json", "arm": "core", "rep_level": 64, "block_id": "B1"},
           "B": {"train_format": "json", "arm": "core", "rep_level": 64, "block_id": "B2"}}
    per_run = {run: [row("A", "json", True, 64, step=9, run=run), row("B", "json", False, 64, step=9, run=run)]
               for run in ("R1", "R3", "R5")}
    c = dr.concordance(per_run, inf, 9, levels=(64,))["64"]["json"]
    assert c["extracted_in_k_runs"] == [1, 0, 0, 1] and c["pooled_rate"] == 0.5
    assert c["if_runs_independent"] == [0.2, 0.8, 0.8, 0.2]


def test_concordance_refuses_canaries_seen_in_different_numbers_of_runs():
    inf = {"A": {"train_format": "json", "arm": "core", "rep_level": 64, "block_id": "B1"},
           "B": {"train_format": "json", "arm": "core", "rep_level": 64, "block_id": "B2"}}
    per_run = {"R1": [row("A", "json", True, 64, step=9), row("B", "json", True, 64, step=9)],
               "R3": [row("A", "json", True, 64, step=9, run="R3")]}
    with pytest.raises(SystemExit, match="different numbers of runs"):
        dr.concordance(per_run, inf, 9, levels=(64,))
