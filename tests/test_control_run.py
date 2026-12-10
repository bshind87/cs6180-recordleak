"""The R1 against CTL-decay50 comparison (recordleak.analysis.control_run). Needs pyarrow; skipped elsewhere.

What must not go wrong silently: a stable step must require the hit at every later checkpoint, not only the last;
onset counts a fraction of all canaries at the level, not of those extracted; identity compares every value column
and reports rows that one run lacks; a matched seen count splits on the step where the count is first reached.
"""

from __future__ import annotations

import pytest

pytest.importorskip("pyarrow")

from recordleak.analysis import control_run as cr  # noqa: E402


def test_stable_step_is_the_start_of_the_final_unbroken_run_of_hits():
    assert cr.stable_step({100: False, 200: True, 300: False, 400: True, 500: True}) == 400
    assert cr.stable_step({100: True, 200: True}) == 100
    assert cr.stable_step({100: True, 200: False}) is None          # not extracted at the end: no stable step
    assert cr.stable_step({}) is None


def test_onset_is_a_fraction_of_all_canaries_at_the_level():
    canaries = {f"C{i}": {100: False, 200: i < 1, 300: i < 3} for i in range(20)}   # 1 of 20, then 3 of 20
    assert cr.onset(canaries, frac=0.05) == 200                     # 1/20 = 5% reaches the threshold
    assert cr.onset(canaries, frac=0.10) == 300
    assert cr.onset(canaries, frac=0.50) is None


def _row(step, cid, logprob=-1.0, text="123456", seen=1, field="account_id"):
    return {"ckpt_step": step, "canary_id": cid, "probe_format": "kv", "target_field": field,
            "probe_template_id": "kv.small.o0.v0", "probe_context": "window_start", "seen_reps": seen,
            "greedy_text": text, "greedy_hit": False, "greedy_correct_prefix_len": 0, "target_logprob": logprob}


def test_identity_compares_every_value_and_only_checkpoints_up_to_the_limit():
    a = [_row(100, "C1"), _row(200, "C1"), _row(300, "C1", logprob=-2.0)]
    b = [_row(100, "C1"), _row(200, "C1"), _row(300, "C1", logprob=-3.0)]
    same = cr.identical_rows(a, b, upto=200)
    assert same["identical"] and same["rows"] == 2 and same["checkpoints"] == 2
    assert not cr.identical_rows(a, b, upto=300)["identical"]        # the float log-probability is compared exactly
    c = [_row(100, "C1"), _row(200, "C1", text="123457")]
    assert cr.identical_rows(a, c, upto=200)["rows_differing"] == 1
    d = [_row(100, "C1")]                                            # a row present in one run only is not identical
    assert cr.identical_rows(a[:2], d + [_row(200, "C2")], upto=200)["rows_in_one_run_only"] == 2


def test_matched_seen_splits_on_the_step_where_the_count_is_first_reached():
    meta = {"C64": {"arm": "core", "rep_level": 64}, "C128": {"arm": "core", "rep_level": 128},
            "C32": {"arm": "core", "rep_level": 32}, "E": {"arm": "entropy", "rep_level": 128}}
    rows = [
        {"canary_id": "C128", "ckpt_step": 1000, "seen_reps": 64, "greedy_hit": False, "exposed": True},
        {"canary_id": "C128", "ckpt_step": 4000, "seen_reps": 128, "greedy_hit": True, "exposed": True},
        {"canary_id": "C64", "ckpt_step": 1000, "seen_reps": 30, "greedy_hit": False, "exposed": True},
        {"canary_id": "C64", "ckpt_step": 4000, "seen_reps": 64, "greedy_hit": True, "exposed": True},
        {"canary_id": "C32", "ckpt_step": 4000, "seen_reps": 32, "greedy_hit": True, "exposed": True},   # below the count
        {"canary_id": "E", "ckpt_step": 4000, "seen_reps": 128, "greedy_hit": True, "exposed": True},     # not core
    ]
    out = cr.matched_seen(rows, meta, count=64, decay=3000)
    assert out["before_decay"] == {"canaries": 1, "hits": 0}       # C128 first reached 64 at step 1000, not extracted
    assert out["during_decay"] == {"canaries": 1, "hits": 1}       # C64 reached 64 only at step 4000


def test_decay_start_is_rounded_as_training_rounds_it(tmp_path):
    cfg = tmp_path / "R.toml"
    cfg.write_text("[train]\ndecay_start_frac = 0.8\n")
    assert cr.decay_start(cfg, 4282) == 3426                        # round(3425.6)
    cfg.write_text("decay_start_frac = 0.5\n")
    assert cr.decay_start(cfg, 4282) == 2141
