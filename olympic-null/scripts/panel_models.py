"""Country-Games panel models for medal totals (Section 4.5 / 6.6 replication).

Panel: every NOC entered in a Summer Games 1996-2024 with World Bank population and GDP per
capita and at least one entry unit (1,573 country-Games, 202 crosswalk-linked countries).
Negative binomial (NB2) with Games fixed effects, SEs clustered by persistence id.

  NB1          log pop, log GDP pc, host
  NB2          NB1 + log entry units                 (elasticity of medals w.r.t. entries)
  NB3          NB1, offset log E2
  NB3+lunits   NB3 + log entry units                 (extra elasticity beyond E2)
  offset-lu    NB1, offset log entry units

Also fits NB3+lunits on half panels, and the per-Games quasi-Poisson E3 layer with log
entry units added (the per-Games numbers in Section 6.6 come from this version).
Usage: python scripts/panel_models.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from olynull.data import build_edition_v2, load_covariates, load_v2  # noqa: E402
from olynull.nulls import expected_totals  # noqa: E402

warnings.filterwarnings("ignore")
Y = [1996, 2000, 2004, 2008, 2012, 2016, 2020, 2024]
BASE = ["lpop", "lgdp", "host"]


def panel():
    v2 = load_v2()
    xw = pd.read_csv(ROOT / "data" / "v2" / "noc_crosswalk.csv")
    pid = {(r.year, r.noc): r.persist_id for r in xw.itertuples()}
    inpers = {(r.year, r.noc): r.in_persistence for r in xw.itertuples()}
    rows = []
    for y in Y:
        t = expected_totals(build_edition_v2(y, v2))
        cv = load_covariates(list(t.index), y)[["population", "gdp_pc", "host"]]
        # A team entered under a non-national code (IOA 2000 = East Timor, IOA 2016 = Kuwait)
        # takes the World Bank values of the nation the persistence crosswalk links it to.
        for n in cv.index[cv.population.isna() | cv.gdp_pc.isna()]:
            p_ = pid.get((y, n), n)
            if p_ != n and inpers.get((y, n), "N") == "Y":
                alt = load_covariates([p_], y).iloc[0]
                if pd.notna(alt.population) and pd.notna(alt.gdp_pc):
                    cv.loc[n, ["population", "gdp_pc"]] = [alt.population, alt.gdp_pc]
        t = t.join(cv)
        t["year"], t["pid"] = y, [pid.get((y, n), n) for n in t.index]
        rows.append(t.reset_index())
    P = pd.concat(rows, ignore_index=True)
    ok = P.population.notna() & P.gdp_pc.notna() & (P.units > 0)
    D = P[ok].copy()
    D["lpop"], D["lgdp"] = np.log(D.population), np.log(D.gdp_pc)
    D["lunits"], D["lE2"] = np.log(D.units), np.log(D.E2)
    return D


def nb(d, cols, offset=None):
    X = sm.add_constant(pd.concat([d[cols], pd.get_dummies(d.year, prefix="g", drop_first=True).astype(float)], axis=1))
    m = sm.NegativeBinomial(d.obs.to_numpy(), X, offset=None if offset is None else d[offset].to_numpy())
    r = m.fit(disp=0, maxiter=2000, method="bfgs")
    return m.fit(start_params=r.params, disp=0, maxiter=200, method="newton", cov_type="cluster",
                 cov_kwds={"groups": pd.factorize(d.pid)[0]})


def main():
    D = panel()
    print("panel", len(D), "country-Games,", D.pid.nunique(), "countries")
    for name, cols, off in [("NB1", BASE, None), ("NB2", BASE + ["lunits"], None), ("NB3", BASE, "lE2"),
                            ("NB3+lunits", BASE + ["lunits"], "lE2"), ("offset log units", BASE, "lunits")]:
        r = nb(D, cols, off)
        print(f"{name:17s}", "  ".join(f"{k} {r.params[k]:.3f} (p={r.pvalues[k]:.3g})"
                                       for k in ["lunits"] + BASE if k in r.params.index))
    for lab, ys in [("1996-2008", Y[:4]), ("2012-2024", Y[4:]), ("1996-2004", Y[:3]), ("2016-2024", Y[5:])]:
        r = nb(D[D.year.isin(ys)], BASE + ["lunits"], "lE2")
        lo, hi = r.conf_int().loc["lunits"]
        print(f"half {lab}: extra elasticity {r.params['lunits']:.3f} ({lo:.2f} to {hi:.2f}), "
              f"pop p={r.pvalues['lpop']:.2f}, gdp p={r.pvalues['lgdp']:.2f}")
    for y in Y:
        d = D[D.year == y]
        m = sm.GLM(d.obs, sm.add_constant(d[BASE + ["lunits"]]), family=sm.families.Poisson(),
                   offset=d.lE2).fit(scale="X2")
        print(f"{y} quasi-Poisson E3+lunits: lunits {m.params['lunits']:.3f} (p={m.pvalues['lunits']:.3f}), "
              f"lgdp {m.params['lgdp']:.3f} (p={m.pvalues['lgdp']:.3f}), lpop {m.params['lpop']:.3f} (p={m.pvalues['lpop']:.3f})")


def fe_design(d, cols):
    return sm.add_constant(pd.concat([d[cols].reset_index(drop=True),
                                      pd.get_dummies(d.year, prefix="g", drop_first=True).astype(float).reset_index(drop=True),
                                      pd.get_dummies(d.pid, prefix="c", drop_first=True).astype(float).reset_index(drop=True)],
                                     axis=1))


def within_country_hosting(D):
    """Country fixed-effects models (Games fixed effects too, SEs clustered by country).
    Countries that never won a medal in the panel have no within-country medal variation and
    drop out of the medal models."""
    won = D.groupby("pid").obs.transform("sum") > 0
    F = D[won].reset_index(drop=True)
    print(f"\nCountry-FE Poisson sample: {len(F)} rows, {F.pid.nunique()} countries "
          f"(never-winners dropped: {int((~won).sum())} rows, {D[~won].pid.nunique()} countries)")
    cl = {"groups": pd.factorize(F.pid)[0]}
    covs = ["host", "lpop", "lgdp"]
    for lab, cols in [("medals, host + pop + GDP", covs), ("medals, + log entry units", covs + ["lunits"])]:
        r = sm.GLM(F.obs, fe_design(F, cols), family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds=cl)
        print(f"  Poisson {lab:30s} host rate ratio {np.exp(r.params.host):.3f} (p={r.pvalues.host:.3f})")
    clD = {"groups": pd.factorize(D.pid)[0]}
    r = sm.OLS(np.log(D.units.reset_index(drop=True)), fe_design(D, covs)).fit(cov_type="cluster", cov_kwds=clD)
    print(f"  OLS log entry units, all {len(D)} rows:        host ratio {np.exp(r.params.host):.3f} (p={r.pvalues.host:.2g})")
    r = sm.OLS(np.log(F.units), fe_design(F, covs)).fit(cov_type="cluster", cov_kwds=cl)
    print(f"  OLS log entry units, FE sample:            host ratio {np.exp(r.params.host):.3f} (p={r.pvalues.host:.2g})")
    w = F.groupby("pid").obs.transform("mean")
    r = sm.GLM(F.units, fe_design(F, covs), family=sm.families.Poisson(), var_weights=w).fit(cov_type="cluster", cov_kwds=cl)
    print(f"  Poisson entry units weighted by mean medals: host ratio {np.exp(r.params.host):.3f} (p={r.pvalues.host:.2g})")
    r = sm.WLS(np.log(F.units), fe_design(F, covs), weights=w).fit(cov_type="cluster", cov_kwds=cl)
    print(f"  WLS log entry units weighted by mean medals: host ratio {np.exp(r.params.host):.3f} (p={r.pvalues.host:.2g})")


def rca_table():
    from olynull.data import medalling
    v2 = load_v2()
    rows = []
    for y in Y:
        ed = medalling(build_edition_v2(y, v2))
        M = ed.medals.astype(float)
        C = M.sum(0)
        for noc, sp in [("KEN", "Athletics"), ("HUN", "Canoe Sprint")]:
            i, j = ed.nocs.index(noc), ed.sports.index(sp)
            rows.append(dict(year=y, pair=f"{noc} {sp}", medals=int(M[i, j]), noc_total=int(M[i].sum()),
                             RCA=round((M[i, j] / M[i].sum()) / (C[j] / C.sum()), 2)))
    print("\nRCA = (n_ij / N_i) / (C_j / sum C):")
    print(pd.DataFrame(rows).pivot(index="year", columns="pair", values="RCA").to_string())


if __name__ == "__main__":
    main()
    within_country_hosting(panel())
    rca_table()
