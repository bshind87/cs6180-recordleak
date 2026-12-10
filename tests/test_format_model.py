"""The paired format model (recordleak.analysis.format_model). Needs the `analysis` extra; skipped elsewhere.

What must not go wrong silently: a fit that fails to converge with all three random effects is reported, and
what was dropped is named; a contrast's interval says whether it is calibrated; the naive model's SDs are
reported beside the mixed model's.
"""

from __future__ import annotations

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("statsmodels")

from recordleak.analysis import format_model as fm  # noqa: E402


def synthetic(n_canaries=96, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_canaries):
        f = ("prose", "kv", "json", "csv")[c % 4]
        lv = (32, 64, 128)[(c // 4) % 3]
        u = rng.normal(0, 1.0)
        for run in ("R1", "R3", "R5"):
            eta = {32: -2.0, 64: 0.0, 128: 2.0}[lv] + u
            rows.append({"y": int(rng.random() < 1 / (1 + np.exp(-eta))), "format": f, "level": lv, "run": run,
                         "canary": f"C{c}", "template": f"{f}.t{c % 8}", "block": f"B{c // 4}"})
    return pd.DataFrame(rows)


def test_a_fit_that_fails_is_reported_and_what_was_dropped_is_named(monkeypatch):
    df = synthetic()
    real = fm._fit
    calls = []

    def flaky(d, comps, **kw):
        calls.append(tuple(comps))
        model, res, ok, warns = real(d, comps, **kw)
        return model, res, ok and comps != fm.COMPONENTS, warns  # the full model "fails"

    monkeypatch.setattr(fm, "_fit", flaky)
    monkeypatch.setattr(fm, "model_rows", lambda *a, **k: df)
    report = fm.run([], None, log=lambda m: None)
    assert [a["random_effects"] for a in report["attempts"]] == [["canary", "template", "block"], ["canary", "template"]]
    assert [a["converged"] for a in report["attempts"]] == [False, True]
    assert report["random_effects_used"] == ["canary", "template"]


def test_contrasts_say_whether_they_are_calibrated_and_the_naive_sds_are_reported(monkeypatch):
    df = synthetic()
    monkeypatch.setattr(fm, "model_rows", lambda *a, **k: df)
    report = fm.run([], None, log=lambda m: None)
    contrasts = report["result"]["contrasts"]
    assert set(contrasts) == {"kv - prose", "json - prose", "csv - prose", "json - kv", "csv - kv", "csv - json"}
    assert all(c["sd_source"] == "variational (uncalibrated)" for c in contrasts.values())
    assert set(report["naive_sd"]) == set(contrasts) and all(v > 0 for v in report["naive_sd"].values())
    assert set(report["result"]["random_effect_sd"]) == {"canary", "template", "block"}


def test_the_template_bootstrap_resamples_whole_templates_within_format_and_family(monkeypatch):
    df = synthetic()
    df["family"] = np.where(df["template"].str.endswith(("t0", "t1")), "large", "small")
    seen = []
    real = fm._fit

    def spy(d, comps, **kw):
        seen.append(d)
        return real(d, comps, **kw)

    monkeypatch.setattr(fm, "_fit", spy)
    out = fm.template_bootstrap(df, ("canary",), 2, log=lambda m: None)
    for d in seen:
        base = d["template"].str.split("#").str[0]
        # each format x family keeps its number of templates; a drawn template brings all its rows
        assert (d.groupby(["format", "family"])["template"].nunique() == df.groupby(["format", "family"])["template"].nunique()).all()
        for t, g in d.groupby("template"):
            assert len(g) == (df["template"] == t.split("#")[0]).sum()
        assert d["canary"].nunique() == len(d) // 3  # copies get fresh canary ids; three runs each
    assert set(out) >= {"kv - prose", "large - small"} and all(v["n"] == 2 for v in out.values())


def test_p_values_are_two_sided_normal_with_bonferroni_within_each_group():
    """Family-size contrasts are corrected over 3, format contrasts over 6, and the correction is capped at 1."""
    tb = {k: {"log_odds": lo, "sd": 1.0} for k, lo in
          [("mid - small", -1.959963984540054), ("large - small", -10.0), ("large - mid", 0.0),
           ("kv - prose", 2.575829303549), ("json - prose", 0.0), ("csv - prose", 0.0),
           ("json - kv", 0.0), ("csv - kv", 0.0), ("csv - json", 0.0)]}
    p = fm.contrast_p_values(tb)
    assert p["mid - small"]["p"] == pytest.approx(0.05)
    assert p["mid - small"]["bonferroni_over"] == 3 and p["mid - small"]["p_bonferroni"] == pytest.approx(0.15)
    assert p["kv - prose"]["p"] == pytest.approx(0.01) and p["kv - prose"]["bonferroni_over"] == 6
    assert p["kv - prose"]["p_bonferroni"] == pytest.approx(0.06)
    assert p["large - mid"]["p_bonferroni"] == 1.0          # capped, never above 1
    assert p["large - small"]["p_bonferroni"] < 1e-20
    # the sign of the log odds does not matter: two-sided
    assert fm.contrast_p_values({"kv - prose": {"log_odds": -2.575829303549, "sd": 1.0}})["kv - prose"]["p"] == pytest.approx(0.01)
