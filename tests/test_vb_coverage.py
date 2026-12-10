"""The null simulation of the variational fit (recordleak.analysis.vb_coverage). Needs the `analysis` extra.

What must not go wrong silently: coverage must count the truth inside est ± 1.96 sd, not inside the empirical
spread; the null predictor must zero every format term and nothing else; a simulated data set must keep the real
design and draw one intercept per group, shared by that group's rows.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("statsmodels")

from recordleak.analysis import vb_coverage as vc  # noqa: E402


def test_coverage_counts_the_truth_inside_the_reported_interval():
    # three estimates with sd 1: |0.5| and |1.9| are inside 1.96, |2.5| is not
    out = vc.summarize_draws({"kv - prose": [(0.5, 1.0), (-1.9, 1.0), (2.5, 1.0)]})
    c = out["kv - prose"]
    assert c["coverage"] == pytest.approx(2 / 3)
    assert c["mean_reported_sd"] == pytest.approx(1.0)
    assert c["empirical_sd"] == pytest.approx(np.std([0.5, -1.9, 2.5], ddof=1))
    assert out["all six pooled"]["n"] == 3


def test_the_null_predictor_zeroes_format_terms_only():
    names = ["Intercept", "C(format, Treatment('prose'))[T.kv]", "C(level)[T.64]"]
    model = SimpleNamespace(exog_names=names, exog=np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]]))
    res = SimpleNamespace(fe_mean=[0.5, 3.0, -1.0])
    eta = vc.null_eta(model, res)
    assert list(eta) == [0.5, -0.5]          # the kv row loses its +3; the level effect stays


def test_a_simulated_data_set_keeps_the_design_and_shares_one_intercept_per_group():
    df = pd.DataFrame({"y": [0] * 6, "template": ["t1", "t1", "t1", "t2", "t2", "t2"], "canary": list("abcdef")})
    rng = np.random.default_rng(0)
    # a huge template SD and a zero base: each template's rows all get the same intercept, so all hit or all miss
    sim = vc.simulate(df, np.zeros(6), {"template": 50.0}, rng)
    assert list(sim["template"]) == list(df["template"]) and list(sim["canary"]) == list(df["canary"])
    for _, g in sim.groupby("template"):
        assert g["y"].nunique() == 1
    assert list(df["y"]) == [0] * 6          # the input is not modified
