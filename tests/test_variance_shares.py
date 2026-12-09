"""Variance shares (recordleak.analysis.variance_shares): between canaries against between seeds, and each factor's
share of the between-canary part, on outcomes small enough to work out by hand."""

from __future__ import annotations

import pytest

from recordleak.analysis import variance_shares as vs


def meta(template, family, fmt="kv", order=("name", "city", "account_id", "amount")):
    return {"template_id": template, "family": family, "train_format": fmt, "field_order": order,
            "arm": "core", "rep_level": 64, "side": "A"}


def test_shares_worked_by_hand():
    # One canary always extracted, one never, one in 1 of 3 runs. Worked by hand:
    y = {"a": [1, 1, 1], "b": [0, 0, 0], "c": [1, 0, 0]}
    m = {"a": meta("t1", "small"), "b": meta("t2", "large"), "c": meta("t2", "large")}
    s = vs.shares(y, m)
    # all nine outcomes: four 1s -> mean 4/9, variance 4/9 * 5/9 = 20/81
    # canary means 1, 0, 1/3 -> mean 4/9, variance ((5/9)^2 + (4/9)^2 + (1/9)^2) / 3 = 42/243 = 14/81
    # within: variances 0, 0, 2/9 -> mean 2/27 = 6/81; 14/81 + 6/81 = 20/81, so the shares add to one
    assert s["total_variance"] == pytest.approx(20 / 81)
    assert s["between_canaries"] == pytest.approx(14 / 20)
    assert s["within_canary_between_seeds"] == pytest.approx(6 / 20)
    # family: group means 1 (a) and 1/6 (b, c): weighted SS (1*(5/9)^2 + 2*(5/18)^2)/3 = (25/81 + 25/162)/3 = 25/162
    # over the between variance 14/81 = 28/162 -> 25/28
    assert s["factors"]["family_size"]["share_of_between_canary"] == pytest.approx(25 / 28)
    assert s["factors"]["template"]["share_of_between_canary"] == pytest.approx(25 / 28)  # same grouping here
    assert s["factors"]["format"]["share_of_between_canary"] == pytest.approx(0.0)          # one format: explains none
    assert (s["canaries"], s["runs_each"], s["canary_runs"]) == (3, 3, 9)


def test_unequal_runs_per_canary_are_refused():
    with pytest.raises(SystemExit, match="different numbers of runs"):
        vs.shares({"a": [1, 0, 1], "b": [0, 1]}, {"a": meta("t1", "small"), "b": meta("t2", "small")})


def test_outcomes_take_exposed_core_canaries_at_one_level_at_the_final_checkpoint():
    m = {"x": meta("t1", "small"), "y": dict(meta("t1", "small"), rep_level=32), "z": dict(meta("t1", "small"), arm="entropy")}
    def r(c, step, hit, exposed=True):
        return {"canary_id": c, "ckpt_step": step, "greedy_hit": hit, "exposed": exposed}
    by_run = {"R1": [r("x", 9, True), r("x", 5, False), r("y", 9, True), r("z", 9, True)],
              "R3": [r("x", 9, False)], "R2": [r("x", 9, True, exposed=False)]}
    assert vs.outcomes(by_run, m, 64) == {"x": [1, 0]}
