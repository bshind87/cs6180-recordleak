"""Does the variational fit's interval mean what it says? A null simulation at the design's size (paper §4.2-4.3).

    python -m recordleak.analysis.vb_coverage --canaries data/core-v3 \
        --extraction data/R{1,2,3,4,5,6}/extraction.parquet --out data/analysis/vb_coverage [--n 100] [--model final]

The paired model (`format_model`) is fitted by variational Bayes, which is known to understate posterior spread.
This measures by how much, on data built like ours where the truth is known:

- **Design:** the real rows (core arm, exposed canaries, levels 32/64/128, six runs, final checkpoint): the same
  canaries, templates, blocks, levels and runs, so the simulated data have exactly our structure.
- **Model** (`--model`): `first`, the paired model without family size and field order (format + level + run,
  random intercepts for canary, template and block), whose template SD on the real data was 1.53; or `final`, the
  model behind Table 3, which adds family size and field order as fixed effects (template SD 0.38 on the real data).
- **Truth:** no format effect. Every other fixed effect at the real-data fit; random intercepts drawn fresh for each
  data set at the real-data fit's SDs, except that the `first` model's template SD is planted at 1.5 (`--template-sd`
  sets it for either model).
- **Measured over n data sets:** for each format contrast, the empirical SD of its estimate against the mean SD the
  fit reports, and how often the fit's 95% interval covers the true 0; and the fitted template SD against 1.5.

Each fit takes about a minute, so n = 100 is about one and a half hours on one core. Simulation uses a fixed seed;
fits that fail to converge are counted and left out. Numbers are reported as computed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from recordleak.analysis.format_model import COMPONENTS, Z95, _fit, model_rows, summarize

FORMAT_KEYS = ("kv - prose", "json - prose", "csv - prose", "json - kv", "csv - kv", "csv - json")


def null_eta(model, res) -> np.ndarray:
    """The fitted linear predictor with every format term set to 0: the truth has no format effect."""
    beta = np.array(res.fe_mean, dtype=float).copy()
    for i, name in enumerate(model.exog_names):
        if name.startswith("C(format"):
            beta[i] = 0.0
    return model.exog @ beta


def simulate(df, eta_fixed: np.ndarray, sds: dict[str, float], rng) -> "object":
    """One data set: fresh random intercepts at the given SDs, outcomes drawn from the logistic model."""
    eta = eta_fixed.copy()
    for k, sd in sds.items():
        codes = df[k].astype("category").cat.codes.to_numpy()
        eta = eta + rng.normal(0.0, sd, codes.max() + 1)[codes]
    sim = df.copy()
    sim["y"] = (rng.random(len(df)) < 1.0 / (1.0 + np.exp(-eta))).astype(int)
    return sim


def summarize_draws(draws: dict[str, list[tuple[float, float]]], truth: float = 0.0) -> dict:
    """Per contrast: empirical SD of the estimates, mean reported SD, and coverage of the truth by est ± 1.96 sd."""
    out = {}
    for k, v in draws.items():
        if not v:
            continue
        est = np.array([e for e, _ in v]); sd = np.array([s for _, s in v])
        covered = np.abs(est - truth) <= Z95 * sd
        out[k] = {"n": len(v), "empirical_sd": float(np.std(est, ddof=1)) if len(v) > 1 else None,
                  "mean_reported_sd": float(np.mean(sd)), "coverage": float(np.mean(covered)),
                  "coverage_mc_se": float(math.sqrt(np.mean(covered) * (1 - np.mean(covered)) / len(v)))}
    if out:
        allc = [c for k in out for c in [out[k]]]
        n = sum(c["n"] for c in allc)
        out["all six pooled"] = {"n": n, "coverage": sum(c["coverage"] * c["n"] for c in allc) / n,
                                 "ratio_empirical_to_reported_sd": float(np.mean([c["empirical_sd"] / c["mean_reported_sd"]
                                                                                   for c in allc if c["empirical_sd"]]))}
    return out


def run(paths: list[Path], canaries_dir: Path, n: int, seed: int = 11, template_sd: float | None = None,
        model_name: str = "first", log=print) -> dict:
    df = model_rows(paths, canaries_dir)
    if model_name == "first":
        df = df.drop(columns=["family", "order"])                          # the first model: no family, no order
        template_sd = 1.5 if template_sd is None else template_sd
    model, res, ok, _ = _fit(df, COMPONENTS)
    if not ok:
        raise SystemExit("the real-data fit did not converge")
    fitted = summarize(model, res)["random_effect_sd"]
    sds = {k: (template_sd if (k == "template" and template_sd is not None) else fitted[k]) for k in COMPONENTS}
    log(f"real-data fit: random-effect SDs {', '.join(f'{k} {v:.3f}' for k, v in fitted.items())}; planted {sds}")
    eta_fixed = null_eta(model, res)
    rng = np.random.default_rng(seed)
    draws: dict[str, list[tuple[float, float]]] = {k: [] for k in FORMAT_KEYS}
    tsd, failed = [], 0
    for b in range(n):
        sim = simulate(df, eta_fixed, sds, rng)
        m2, r2, ok2, _ = _fit(sim, COMPONENTS, seed=b)
        if not ok2:
            failed += 1
            log(f"simulation {b + 1}/{n}: did not converge; left out")
            continue
        s2 = summarize(m2, r2)
        for k in FORMAT_KEYS:
            draws[k].append((s2["contrasts"][k]["log_odds"], s2["contrasts"][k]["sd"]))
        tsd.append(s2["random_effect_sd"]["template"])
        log(f"simulation {b + 1}/{n} done; template SD {tsd[-1]:.3f}")
    return {"definition": __doc__.split("\n\n")[1].strip(), "model": model_name,
            "n_simulations": n, "converged": n - failed, "seed": seed,
            "real_data_random_effect_sd": fitted, "planted_random_effect_sd": sds,
            "contrasts": summarize_draws(draws),
            "fitted_template_sd": {"planted": sds["template"], "mean": float(np.mean(tsd)) if tsd else None,
                                   "median": float(np.median(tsd)) if tsd else None,
                                   "min": float(np.min(tsd)) if tsd else None, "max": float(np.max(tsd)) if tsd else None}}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--canaries", required=True, type=Path)
    ap.add_argument("--extraction", required=True, type=Path, nargs="+")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--model", choices=["first", "final"], default="first")
    ap.add_argument("--template-sd", type=float, default=None, help="planted template SD (default: 1.5 for first, the fit for final)")
    a = ap.parse_args(argv)
    report = run(a.extraction, a.canaries, a.n, a.seed, a.template_sd, a.model, log=lambda m: print(m, flush=True))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "vb_coverage.json").write_text(json.dumps(report, indent=1) + "\n")
    for k, v in report["contrasts"].items():
        if k == "all six pooled":
            print(f"pooled over {v['n']}: coverage {v['coverage']:.1%}; empirical / reported SD {v['ratio_empirical_to_reported_sd']:.2f}")
        else:
            emp = "n/a" if v["empirical_sd"] is None else f"{v['empirical_sd']:.3f}"
            print(f"{k:12s} empirical SD {emp}  reported {v['mean_reported_sd']:.3f}  coverage {v['coverage']:.1%}")
    t = report["fitted_template_sd"]
    print(f"template SD: planted {t['planted']:.3f}, fitted mean {t['mean']:.3f} (median {t['median']:.3f}, {t['min']:.3f} to {t['max']:.3f})")


if __name__ == "__main__":
    main()
