"""Robustness check: L2 with increasing returns to entries (L2beta).

L2 weights each country-sport cell by its entries, which assumes medals grow in
proportion to entries within a sport. The totals analysis (Section 6.6) found
medals grow faster than entries across countries. If that also holds within
sports, the L2 null underrates big-entry cells, and part of what L2 flags could
be that extra return rather than country-specific specialization.

Here the null is the same log-linear family with the entry exponent fitted:
    log mu_ij = a_i + b_j + beta * log(entries_ij)   on entered cells.
beta is the maximum-likelihood estimate given the margins (profile likelihood:
for each beta, IPF fits a_i and b_j exactly; a scalar search maximizes the
Poisson log-likelihood). beta = 1 is L2. The sampler then uses w = entries^beta.

beta is fitted on the same table that is then tested, which absorbs a little of
any real specialization into beta; the check is therefore conservative.

Usage: python scripts/robustness_returns.py --year 2020
Writes results/v2/<year>_summer_L2beta_{countries,cells,summary}.*
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from olynull.data import build_edition_v2, load_v2, medalling  # noqa: E402
from olynull.sampler import FixedMarginSampler, ipf_mean  # noqa: E402
from olynull.starts import independent_starts  # noqa: E402
from olynull.stats import concentration_test  # noqa: E402


def loglik(beta, n, mask, E):
    w = np.where(mask, np.power(np.where(mask, E, 1.0), beta), 0.0)
    mu = ipf_mean(n, mask, w)
    m = mask & (mu > 0)
    return float(np.sum(n[m] * np.log(mu[m]) - mu[m]))


def fit_beta(n, mask, E):
    r = minimize_scalar(lambda b: -loglik(b, n, mask, E), bounds=(0.0, 3.0), method="bounded",
                        options={"xatol": 1e-4})
    b = r.x
    h = 1e-3
    curv = (loglik(b + h, n, mask, E) - 2 * loglik(b, n, mask, E) + loglik(b - h, n, mask, E)) / h ** 2
    se = float(np.sqrt(-1 / curv)) if curv < 0 else float("nan")
    lr = 2 * (loglik(b, n, mask, E) - loglik(1.0, n, mask, E))
    return float(b), se, float(lr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--steps", type=int, default=200_000_000)
    ap.add_argument("--thin", type=int, default=5_000)
    ap.add_argument("--seed", type=int, default=2028)
    ap.add_argument("--fit-only", action="store_true")
    a = ap.parse_args()
    ed = medalling(build_edition_v2(a.year, load_v2()))
    E = ed.entries.astype(float)
    beta, se, lr = fit_beta(ed.medals.astype(float), ed.mask, E)
    out = ROOT / "results" / "v2"
    summ = {"year": a.year, "beta": round(beta, 4), "beta_se": round(se, 4),
            "lr_vs_beta1": round(lr, 2)}
    if a.fit_only:
        print(json.dumps(summ))
        return
    W = np.where(ed.mask, np.power(np.where(ed.mask, E, 1.0), beta), 0.0)
    s = FixedMarginSampler(ed.medals, mask=ed.mask, weights=W)
    A = s.dispersed_starts(2, 3_000_000, seed=a.seed + 202)
    B = independent_starts(ed.medals, ed.mask, 2, seed=a.seed + 303)
    r = concentration_test(s, ed.nocs, ed.sports, burn=2_000_000, steps=a.steps, thin=a.thin,
                           seed=a.seed, starts=A + B)
    tag = f"{a.year}_summer_L2beta"
    r.countries.round(6).to_csv(out / f"{tag}_countries.csv")
    r.cells.round(6).to_csv(out / f"{tag}_cells.csv", index=False)
    c = r.countries.dropna(subset=["p"])
    summ.update({
        "max_rhat": round(float(c["rhat"].max()), 5), "min_ess": round(float(c["ess"].min()), 1),
        "discoveries_deviance_q<0.05": c.index[c["q"] < 0.05].tolist(),
        "discoveries_maxsurp_q<0.05": c.index[c["q_maxsurp"] < 0.05].tolist(),
        "cells_hierarchical_q<0.05": r.cells.loc[r.cells["q_within_selected"] < 0.05,
                                                 ["noc", "sport", "obs", "null_mean"]]
                                       .round(2).to_dict(orient="records"),
    })
    (out / f"{tag}_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps({k: v for k, v in summ.items() if k != "cells_hierarchical_q<0.05"}))


if __name__ == "__main__":
    main()
