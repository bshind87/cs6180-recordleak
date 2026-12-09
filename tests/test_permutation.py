"""The template permutation test (recordleak.analysis.permutation): what a template's rate is, that shuffles stay
inside a family size, and that p counts ties as at least as extreme."""

from __future__ import annotations

import numpy as np
import pytest

from recordleak.analysis import permutation as pm

FORMATS = ("prose", "kv", "json", "csv")


def tpl(rates):
    """rates: {(format, family): [rate per template]}"""
    return [{"template": f"{f}.{fam}.{k}", "format": f, "family": fam, "canary_runs": 3, "rate": r}
            for (f, fam), rs in rates.items() for k, r in enumerate(rs)]


def test_identical_rates_give_p_one_ties_count_as_extreme():
    out = pm.permutation_tests(tpl({(f, fam): [0.5, 0.5] for f in FORMATS for fam in ("small", "large")}), n_perm=200)
    assert out["overall"]["p"] == 1.0 and out["within_family_size"]["p"] == 1.0
    assert all(v["p"] == 1.0 for v in out["pairwise_within_family_size"].values())


def test_a_large_format_effect_is_detected_and_signed():
    rates = {(f, fam): list(base + (0.4 if f == "kv" else 0.0) + np.linspace(0, 0.01, 4))
             for f in FORMATS for fam, base in (("small", 0.3), ("large", 0.1))}
    out = pm.permutation_tests(tpl(rates), n_perm=2000)
    assert out["within_family_size"]["p"] < 0.01
    kv_prose = out["pairwise_within_family_size"]["prose - kv"]
    assert kv_prose["difference"] == pytest.approx(-0.4) and kv_prose["p"] < 0.01
    assert out["pairwise_within_family_size"]["json - csv"]["p"] > 0.5


def test_family_size_is_removed_only_by_the_stratified_test():
    # kv sits mostly in the high-rate family: unstratified, family size looks like a kv effect; within family size
    # there is no format difference at all.
    rates = {("kv", "small"): [0.9, 0.9, 0.9], ("prose", "small"): [0.9],
             ("kv", "large"): [0.1], ("prose", "large"): [0.1, 0.1, 0.1]}
    out = pm.permutation_tests(tpl(rates), n_perm=2000)
    assert out["within_family_size"]["statistic"] == pytest.approx(0.0)
    assert out["within_family_size"]["p"] == 1.0
    assert out["overall"]["statistic"] > 0.1


def test_shuffles_keep_every_label_inside_its_family_size():
    labels = np.array(["kv", "kv", "prose", "csv", "json", "json"])
    strata = np.array(["s", "s", "s", "l", "l", "l"])
    rng = np.random.default_rng(0)
    for _ in range(50):
        out = pm._shuffle_within(labels, strata, rng)
        for s in ("s", "l"):
            assert sorted(out[strata == s]) == sorted(labels[strata == s])


def test_the_stratified_and_pairwise_tests_shuffle_within_family_size(monkeypatch):
    seen = []
    real = pm._shuffle_within
    def spy(labels, strata, rng):
        seen.append(tuple(strata))
        return real(labels, strata, rng)
    monkeypatch.setattr(pm, "_shuffle_within", spy)
    t = tpl({(f, fam): [0.2, 0.4] for f in FORMATS for fam in ("small", "large")})
    pm.permutation_tests(t, n_perm=20)
    assert len(seen) == 20 and set(seen) == {tuple(x["family"] for x in t)}


def test_template_rates_pool_the_informative_levels_of_exposed_core_canaries():
    meta = {c: {"arm": arm, "rep_level": lv, "template_id": "kv.mid.o0.v2", "train_format": "kv", "family": "mid"}
            for c, arm, lv in (("a", "core", 32), ("b", "core", 64), ("c", "core", 16), ("d", "entropy", 64))}
    def r(c, hit, exposed=True, step=9):
        return {"canary_id": c, "ckpt_step": step, "greedy_hit": hit, "exposed": exposed}
    by_run = {"R1": [r("a", True), r("b", False), r("c", True), r("d", True), r("b", True, exposed=False), r("a", False, step=5)],
              "R3": [r("b", True)]}
    assert pm.template_rates(by_run, meta) == [{"template": "kv.mid.o0.v2", "format": "kv", "family": "mid",
                                                "canary_runs": 3, "rate": pytest.approx(2 / 3)}]


def test_reruns_with_one_seed_are_identical():
    rates = {(f, fam): [0.2 + 0.05 * k + (0.1 if f == "csv" else 0) for k in range(3)] for f in FORMATS for fam in ("small", "mid")}
    assert pm.permutation_tests(tpl(rates), n_perm=300, seed=3) == pm.permutation_tests(tpl(rates), n_perm=300, seed=3)
