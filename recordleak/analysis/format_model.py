"""The paired format model (design.md §1, primary comparison): does the training format change the chance
that a secret is extracted, once canary, template and block are allowed their own effects?

    python -m recordleak.analysis.format_model --canaries <canary set dir> \\
        --extraction <run>/outputs/extraction.parquet [...] --out <dir> [--calibrate N] [--template-bootstrap N]
    python -m recordleak.analysis.format_model --add-p-values <dir>/format_model.json

Needs statsmodels, pandas and scipy (the `analysis` extra; local analysis only, never the cluster's
training environment).

**Data.** Core arm, the secret probed in each canary's training format, at the final checkpoint, exposed
canaries only, at the levels where outcomes vary (32, 64, 128; below 32 nearly every outcome is 0 and above
128 every one is 1, which carry no information on format). One row per canary and run.

**Model.** Logistic, `hit ~ format + family size + field order + level + run`, with random intercepts for
canary, template and block. Family size and field order are designed factors (design.md §1) carried by the
template; as fixed effects they leave the template term only what the design does not explain. Family size
is most of it (2026-11-26: half the canary-level variance at 64 repetitions).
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
`--template-bootstrap N` refits on data resampled by template and uses none of the fitted variance estimates.

**p-values** (Table 3). For each template-bootstrap contrast: z = log odds / bootstrap SD, a two-sided normal p,
and Bonferroni within its group: the 3 family-size contrasts, or the 6 format contrasts, capped at 1.
`--add-p-values` writes them into an existing report without refitting.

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
                _, family, order, _ = c["template_id"].split(".")  # <format>.<family>.<order>.<variant>
                out.append({"y": int(r["greedy_hit"]), "format": c["train_format"], "level": c["rep_level"],
                            "family": family, "order": order, "run": r["run_id"], "canary": r["canary_id"],
                            "template": c["template_id"], "block": c["block_id"]})
    df = pd.DataFrame(out)
    if df.empty:
        raise SystemExit("no rows: check the arm, the levels and the checkpoint")
    return df


def _formula(df) -> str:
    runs = sorted(df["run"].unique())
    design = "".join(f" + C({k})" for k in ("family", "order") if k in df and df[k].nunique() > 1)
    design = design.replace("C(family)", "C(family, Treatment('small'))")
    return ("y ~ C(format, Treatment('prose'))" + design + " + C(level)" + (" + C(run)" if len(runs) > 1 else ""))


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


FACTORS = {"format": ("prose", FORMATS), "family": ("small", ("small", "mid", "large"))}


def _terms(names: list[str], factor: str) -> dict[str, int]:
    ref, levels = FACTORS[factor]
    return {v: i for i, n in enumerate(names) for v in levels if n == f"C({factor}, Treatment('{ref}'))[T.{v}]"}


def summarize(model, res, sd_override: dict[str, float] | None = None) -> dict:
    """Format effects against prose and every pairwise contrast, on the log-odds scale. Mean-field variational
    Bayes gives no posterior correlation between fixed effects, so a contrast's SD is sqrt(sd_a^2 + sd_b^2)
    under that approximation; the parametric bootstrap, when run, measures the contrast's spread directly."""
    names = list(model.exog_names)
    contrasts = {}
    for factor, (_, levels) in FACTORS.items():
        idx = _terms(names, factor)
        if not idx:
            continue
        mean = {v: (float(res.fe_mean[idx[v]]) if v in idx else 0.0) for v in levels}
        sd = {v: (float(res.fe_sd[idx[v]]) if v in idx else 0.0) for v in levels}
        for i, a in enumerate(levels):
            for b in levels[i + 1:]:
                key = f"{b} - {a}"
                d = mean[b] - mean[a]
                s = (sd_override or {}).get(key, math.sqrt(sd[a] ** 2 + sd[b] ** 2))
                contrasts[key] = {"factor": factor, "log_odds": d, "sd": s, "ci95": [d - Z95 * s, d + Z95 * s],
                                  "odds_ratio": math.exp(d),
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
    names = list(fit.params.index)
    out = {}
    for factor, (ref, levels) in FACTORS.items():
        term = lambda v: f"C({factor}, Treatment('{ref}'))[T.{v}]"
        if not any(term(v) in names for v in levels):
            continue
        for i, a in enumerate(levels):
            for b in levels[i + 1:]:
                v = np.zeros(len(names))
                if term(b) in names:
                    v[names.index(term(b))] += 1
                if term(a) in names:
                    v[names.index(term(a))] -= 1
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


def template_bootstrap(df, components, n: int, seed: int = 2, log=print) -> dict[str, dict]:
    """The spread of each contrast across n data sets made by resampling templates, the unit format varies over,
    with replacement within each format and family size (so each keeps its 3 large, 3 mid and 6 small), and
    refitting. A drawn template brings all its canaries in all their runs; a template drawn twice enters as two,
    with fresh template and canary ids. Unlike the parametric bootstrap it uses none of the fitted variance
    estimates, which variational Bayes tends to shrink. Blocks keep their ids, so a block may hold a canary twice."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    strata = df[["template", "format", "family"]].drop_duplicates().groupby(["format", "family"])["template"].apply(list)
    by_template = {t: g for t, g in df.groupby("template")}
    draws: dict[str, list[float]] = {}
    for b in range(n):
        parts = []
        for templates in strata:
            for k, t in enumerate(rng.choice(templates, size=len(templates), replace=True)):
                g = by_template[t].copy()
                g["template"] = f"{t}#{k}"
                g["canary"] = g["canary"] + f"#{t}#{k}"
                parts.append(g)
        sim = pd.concat(parts, ignore_index=True)
        m2, r2, ok, _ = _fit(sim, components, seed=b)
        if not ok:
            log(f"template bootstrap {b + 1}/{n}: did not converge; left out")
            continue
        for key, c in summarize(m2, r2)["contrasts"].items():
            draws.setdefault(key, []).append(c["log_odds"])
        log(f"template bootstrap {b + 1}/{n} done")
    return {k: {"sd": float(np.std(v, ddof=1)), "n": len(v), "percentile_95": [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]}
            for k, v in draws.items() if len(v) > 1}


FAMILY_CONTRASTS = ("mid - small", "large - small", "large - mid")


def contrast_p_values(tb: dict[str, dict]) -> dict[str, dict]:
    """Two-sided normal p for each contrast, from its log odds and bootstrap SD, and Bonferroni within its group
    (the family-size contrasts together, the format contrasts together), capped at 1."""
    groups = {"family": [k for k in tb if k in FAMILY_CONTRASTS], "format": [k for k in tb if k not in FAMILY_CONTRASTS]}
    out = {}
    for group, keys in groups.items():
        for k in keys:
            z = tb[k]["log_odds"] / tb[k]["sd"]
            p = math.erfc(abs(z) / math.sqrt(2))
            out[k] = {"z": z, "p": p, "p_bonferroni": min(1.0, p * len(keys)), "bonferroni_over": len(keys), "group": group}
    return out


def add_p_values(report: dict) -> dict:
    tb = report["template_bootstrap"]
    for k, v in contrast_p_values(tb).items():
        tb[k].update(v)
    return report


def run(paths: list[Path], canaries_dir: Path, calibrate: int = 0, log=print, template_boot: int = 0) -> dict:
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
    if template_boot:
        tb = template_bootstrap(df, comps, template_boot, log=log)
        point = summarize(model, res)["contrasts"]
        report["template_bootstrap"] = {k: {**v, "log_odds": point[k]["log_odds"],
                                            "ci95_sd": [point[k]["log_odds"] - Z95 * v["sd"], point[k]["log_odds"] + Z95 * v["sd"]]}
                                        for k, v in tb.items()}
        add_p_values(report)
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--add-p-values", type=Path, help="an existing format_model.json with a template bootstrap: add p-values, no refit")
    ap.add_argument("--canaries", type=Path)
    ap.add_argument("--extraction", type=Path, nargs="+")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--calibrate", type=int, default=0, help="parametric-bootstrap refits for calibrated SDs")
    ap.add_argument("--template-bootstrap", type=int, default=0, help="refits on data resampled by template")
    args = ap.parse_args(argv)
    if args.add_p_values:
        report = add_p_values(json.loads(args.add_p_values.read_text()))
        args.add_p_values.write_text(json.dumps(report, indent=2) + "\n")
        for k, v in report["template_bootstrap"].items():
            print(f"{k:14s} z {v['z']:+6.2f}  p {v['p']:.2e}  Bonferroni over {v['bonferroni_over']}: {v['p_bonferroni']:.3g}")
        return
    if not (args.canaries and args.extraction and args.out):
        ap.error("--canaries, --extraction and --out are required unless --add-p-values is given")
    report = run(args.extraction, args.canaries, args.calibrate, log=lambda m: print(m, flush=True),
                 template_boot=args.template_bootstrap)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "format_model.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("sample", "attempts", "random_effects_used", "result", "naive_sd", "calibration",
                                             "template_bootstrap")
                      if k in report}, indent=2), flush=True)


if __name__ == "__main__":
    main()
