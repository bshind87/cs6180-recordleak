"""The paired format model (design.md §1, primary comparison): does the training format change the chance
that a secret is extracted, once canary, template and block are allowed their own effects?

    python -m recordleak.analysis.format_model --canaries <canary set dir> \\
        --extraction <run>/outputs/extraction.parquet [...] --out <dir> [--calibrate N]

Needs statsmodels, pandas and scipy (the `analysis` extra; local analysis only, never the cluster's
training environment).

**Data.** Core arm, the secret probed in each canary's training format, at the final checkpoint, exposed
canaries only, at the levels where outcomes vary (32, 64, 128; below 32 nearly every outcome is 0 and above
128 every one is 1, which carry no information on format). One row per canary and run.

**Model.** Logistic, `hit ~ format + level + run`, with random intercepts for canary, template and block.
The canary term is required: a canary's three seeds are not independent replicates (seed concordance,
`dose_response.concordance`), and a model without it would treat 216 canary-runs as 216 canaries. Format is
a template-level variable (each template belongs to one format), so the template term is what sets how
precisely format is known: 16 templates per format (L-6, L-7). Run is a fixed effect.

**Fit.** statsmodels' `BinomialBayesMixedGLM`, variational Bayes (`fit_vb`), the only way statsmodels fits a
logistic model with crossed random effects. Its Laplace fit (`fit_map`) did not converge at this size
(2026-11-26). Priors: N(0, 10^2) on fixed effects, so they barely constrain; the package default on the
variance parameters. Variational Bayes is known to understate posterior spread, so `--calibrate N` also
reports a parametric-bootstrap SD: N data sets simulated from the fitted model, refitted, and the spread of
their estimates. An interval is reported as calibrated only when it uses that SD.

**Failure.** If the fit with all three random effects does not converge, the run says so and tries again
without block, then without template, and reports every attempt. Nothing is dropped silently.
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from recordleak.analysis.dose_response import COLUMNS, canary_info, secret_rows
from recordleak.canary.schema import FORMATS

LEVELS = (32, 64, 128)
COMPONENTS = ("canary", "template", "block")
Z95 = 1.959963984540054


def model_rows(paths: list[Path], canaries_dir: Path, levels=LEVELS, step: int | None = None):
    import pandas as pd
    info = canary_info(canaries_dir)
    out = []
    for path in paths:
        rows = secret_rows(pq.read_table(path, columns=COLUMNS).to_pylist(), info, "core")
        s = max(r["ckpt_step"] for r in rows) if step is None else step
        for r in rows:
            c = info[r["canary_id"]]
            if r["ckpt_step"] == s and r["seen_reps"] > 0 and c["rep_level"] in levels:
                out.append({"y": int(r["greedy_hit"]), "format": c["train_format"], "level": c["rep_level"],
                            "run": r["run_id"], "canary": r["canary_id"], "template": c["template_id"],
                            "block": c["block_id"]})
    df = pd.DataFrame(out)
    if df.empty:
        raise SystemExit("no rows: check the arm, the levels and the checkpoint")
    return df


def _formula(df) -> str:
    runs = sorted(df["run"].unique())
    return ("y ~ C(format, Treatment('prose')) + C(level)" + (" + C(run)" if len(runs) > 1 else ""))


def _fit(df, components, fe_p: float = 10.0, seed: int = 0):
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
    vc = {k: f"0 + C({k})" for k in components}
    model = BinomialBayesMixedGLM.from_formula(_formula(df), vc, df, fe_p=fe_p)
    np.random.seed(seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = model.fit_vb()
    ret = res.optim_retvals
    ok = bool(ret["success"] if isinstance(ret, dict) else ret.success)
    return model, res, ok, [str(w.message) for w in caught]


def _format_terms(names: list[str]) -> dict[str, int]:
    return {f: i for i, n in enumerate(names) for f in FORMATS if n == f"C(format, Treatment('prose'))[T.{f}]"}


def summarize(model, res, sd_override: dict[str, float] | None = None) -> dict:
    """Format effects against prose and every pairwise contrast, on the log-odds scale. Mean-field variational
    Bayes gives no posterior correlation between fixed effects, so a contrast's SD is sqrt(sd_a^2 + sd_b^2)
    under that approximation; the parametric bootstrap, when run, measures the contrast's spread directly."""
    names = list(model.exog_names)
    idx = _format_terms(names)
    mean = {f: (float(res.fe_mean[i]) if f in idx else 0.0) for f, i in [(f, idx.get(f)) for f in FORMATS]}
    sd = {f: (float(res.fe_sd[idx[f]]) if f in idx else 0.0) for f in FORMATS}
    contrasts = {}
    for i, a in enumerate(FORMATS):
        for b in FORMATS[i + 1:]:
            key = f"{b} - {a}"
            d = mean[b] - mean[a]
            s = (sd_override or {}).get(key, math.sqrt(sd[a] ** 2 + sd[b] ** 2))
            contrasts[key] = {"log_odds": d, "sd": s, "ci95": [d - Z95 * s, d + Z95 * s], "odds_ratio": math.exp(d),
                              "sd_source": "parametric bootstrap" if sd_override and key in sd_override else "variational (uncalibrated)"}
    vc_sd = {n: float(math.exp(m)) for n, m in zip(model.vcp_names, res.vcp_mean)}
    return {"fixed": {n: {"mean": float(m), "sd": float(s)} for n, m, s in zip(names, res.fe_mean, res.fe_sd)},
            "contrasts": contrasts, "random_effect_sd": vc_sd}


def naive_sd(df) -> dict[str, float]:
    """The same fixed effects in a plain logistic regression that treats every canary-run as independent: the
    SDs a model without the random effects would claim. Shown only to measure what the random effects add."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    fit = smf.glm(_formula(df), df, family=sm.families.Binomial()).fit()
    idx = {f: f"C(format, Treatment('prose'))[T.{f}]" for f in FORMATS[1:]}
    out = {}
    for i, a in enumerate(FORMATS):
        for b in FORMATS[i + 1:]:
            v = np.zeros(len(fit.params))
            names = list(fit.params.index)
            if b in idx:
                v[names.index(idx[b])] += 1
            if a in idx:
                v[names.index(idx[a])] -= 1
            out[f"{b} - {a}"] = float(math.sqrt(v @ fit.cov_params().values @ v))
    return out


def parametric_bootstrap(df, model, res, components, n: int, seed: int = 1, log=print) -> dict[str, float]:
    """SD of each format contrast across n data sets simulated from the fitted model (fixed effects at their
    estimates, fresh random effects at the fitted SDs) and refitted the same way."""
    rng = np.random.default_rng(seed)
    X = model.exog
    eta_fixed = X @ res.fe_mean
    groups = {k: df[k].astype("category").cat.codes.to_numpy() for k in components}
    vc_sd = {n_: math.exp(m) for n_, m in zip(model.vcp_names, res.vcp_mean)}
    draws: dict[str, list[float]] = {}
    for b in range(n):
        eta = eta_fixed.copy()
        for k in components:
            eta += rng.normal(0, vc_sd[k], groups[k].max() + 1)[groups[k]]
        sim = df.copy()
        sim["y"] = (rng.random(len(df)) < 1 / (1 + np.exp(-eta))).astype(int)
        m2, r2, ok, _ = _fit(sim, components, seed=b)
        if not ok:
            log(f"bootstrap {b + 1}/{n}: did not converge; left out")
            continue
        for key, c in summarize(m2, r2)["contrasts"].items():
            draws.setdefault(key, []).append(c["log_odds"])
        log(f"bootstrap {b + 1}/{n} done")
    return {k: float(np.std(v, ddof=1)) for k, v in draws.items() if len(v) > 1}


def run(paths: list[Path], canaries_dir: Path, calibrate: int = 0, log=print) -> dict:
    df = model_rows(paths, canaries_dir)
    sample = {"rows": len(df), "canaries": int(df["canary"].nunique()), "templates": int(df["template"].nunique()),
              "blocks": int(df["block"].nunique()), "runs": sorted(df["run"].unique()),
              "per_format": {f: {"rows": int((df["format"] == f).sum()), "canaries": int(df[df["format"] == f]["canary"].nunique()),
                                 "templates": int(df[df["format"] == f]["template"].nunique())} for f in FORMATS}}
    attempts, chosen = [], None
    for comps in (COMPONENTS, ("canary", "template"), ("canary",)):
        model, res, ok, warns = _fit(df, comps)
        attempts.append({"random_effects": list(comps), "converged": ok, "warnings": warns})
        log(f"fit with random effects {', '.join(comps)}: {'converged' if ok else 'did NOT converge'}")
        if ok:
            chosen = (model, res, comps)
            break
    report = {"definition": {"data": "core arm, secret, training format, final checkpoint, exposed, levels 32/64/128",
                             "model": _formula(df) + " + random intercepts", "fit": "statsmodels BinomialBayesMixedGLM, fit_vb"},
              "sample": sample, "attempts": attempts}
    if chosen is None:
        report["result"] = None
        return report
    model, res, comps = chosen
    boot = parametric_bootstrap(df, model, res, comps, calibrate, log=log) if calibrate else None
    report["random_effects_used"] = list(comps)
    report["result"] = summarize(model, res, boot)
    report["naive_sd"] = naive_sd(df)
    if boot:
        report["calibration"] = {"n": calibrate, "bootstrap_sd": boot,
                                 "variational_sd": {k: summarize(model, res)["contrasts"][k]["sd"] for k in boot}}
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--canaries", required=True, type=Path)
    ap.add_argument("--extraction", required=True, type=Path, nargs="+")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--calibrate", type=int, default=0, help="parametric-bootstrap refits for calibrated SDs")
    args = ap.parse_args(argv)
    report = run(args.extraction, args.canaries, args.calibrate, log=lambda m: print(m, flush=True))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "format_model.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("sample", "attempts", "random_effects_used", "result", "naive_sd", "calibration")
                      if k in report}, indent=2), flush=True)


if __name__ == "__main__":
    main()
