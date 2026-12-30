"""Layered nulls for medal TOTALS, and the surplus decomposition.

Why totals and concentration are separate questions
    The fixed-margin MCMC conditions on each NOC's medal total. Any factor that
    acts on a whole country (population, GDP, host status) multiplies every cell
    in that NOC's row by the same constant, and with the row sum fixed that
    constant cancels out of the conditional distribution. So population and GDP
    cannot enter the MCMC layer. They belong to the totals layer, below, which
    needs no MCMC. The MCMC answers the conditional question: given the total,
    is the *mix* of sports extreme?

Expected totals, each conditioning on one more structural factor
    E0  uniform over participating NOCs          M / #NOCs
    E1  + delegation size                        M * units_i / units_total
    E2  + event portfolio                        sum_e M_e * units_ie / units_e
    E3  + population, GDP per capita, host       Poisson GLM, offset log E2

Decomposition (an exact telescoping identity, per NOC)
    obs - E0 = (E1 - E0)  access
             + (E2 - E1)  portfolio
             + (E3 - E2)  economics
             + (obs - E3) unexplained
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

from .data import Edition
from .stats import benjamini_hochberg

LAYERS = ["access", "portfolio", "economics", "unexplained"]


def expected_totals(ed: Edition) -> pd.DataFrame:
    ev = ed.events
    M = ev["medals"].sum()
    units_i = ev.groupby("noc")["units"].sum()
    out = pd.DataFrame(index=pd.Index(ed.nocs, name="noc"))
    out["obs"] = ev.groupby("noc")["medals"].sum().reindex(out.index).fillna(0)
    out["units"] = units_i.reindex(out.index).fillna(0)
    out["E0"] = M / len(out)
    out["E1"] = M * out["units"] / out["units"].sum()

    per_event = ev.groupby("ekey").agg(M_e=("medals", "sum"), U_e=("units", "sum"))
    ev2 = ev.join(per_event, on="ekey")
    ev2["exp"] = ev2["M_e"] * ev2["units"] / ev2["U_e"]
    out["E2"] = ev2.groupby("noc")["exp"].sum().reindex(out.index).fillna(0)
    return out


def fit_economics(tot: pd.DataFrame, cov: pd.DataFrame):
    """Poisson GLM with offset log(E2). Coefficients are effects *beyond*
    access and portfolio. Overdispersion is estimated from Pearson chi^2 and used
    for the residual z-scores (quasi-Poisson)."""
    d = tot.join(cov[["population", "gdp_pc", "host"]])
    ok = d[["population", "gdp_pc"]].notna().all(axis=1) & (d["E2"] > 0)
    X = pd.DataFrame({
        "log_pop": np.log(d.loc[ok, "population"]),
        "log_gdp_pc": np.log(d.loc[ok, "gdp_pc"]),
        "host": d.loc[ok, "host"],
    })
    X["log_pop"] -= X["log_pop"].mean()
    X["log_gdp_pc"] -= X["log_gdp_pc"].mean()
    X = sm.add_constant(X)
    model = sm.GLM(d.loc[ok, "obs"], X, family=sm.families.Poisson(),
                   offset=np.log(d.loc[ok, "E2"]))
    res = model.fit(scale="X2")
    E3 = d["E2"].copy()
    E3[ok] = res.predict(X, offset=np.log(d.loc[ok, "E2"]))
    return res, E3, ok


def decompose(ed: Edition, cov: pd.DataFrame) -> tuple[pd.DataFrame, object]:
    tot = expected_totals(ed)
    res, E3, ok = fit_economics(tot, cov)
    tot["E3"] = E3
    tot["has_covariates"] = ok
    tot["access"] = tot["E1"] - tot["E0"]
    tot["portfolio"] = tot["E2"] - tot["E1"]
    tot["economics"] = tot["E3"] - tot["E2"]
    tot["unexplained"] = tot["obs"] - tot["E3"]
    phi = float(res.scale)
    tot["z_unexplained"] = (tot["obs"] - tot["E3"]) / np.sqrt(phi * np.maximum(tot["E3"], 1e-9))
    tot["p_unexplained"] = 2 * norm.sf(np.abs(tot["z_unexplained"]))
    tot["q_unexplained"] = benjamini_hochberg(tot["p_unexplained"].to_numpy())
    assert np.allclose(tot[LAYERS].sum(axis=1), tot["obs"] - tot["E0"])
    return tot.sort_values("obs", ascending=False), res
