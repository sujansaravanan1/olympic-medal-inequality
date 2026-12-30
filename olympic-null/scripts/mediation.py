"""Mediation of the wealth and population associations with medal totals through entries.

Exposures (one at a time, the other always a covariate): log GDP per capita, log population.
Mediator: log entry units.  Outcome: medal units won.
Panel: scripts/panel_models.panel() (country-Games with World Bank data, 1996-2024).

  Mediator model (OLS):      M = a·X + other exposure + host + Games FE  [+ log(1 + prev medals)]
  Outcome model (NB2, log):  Y ~ c'·X + b·M + other exposure + host + Games FE  [+ prev]

Population, host and Games fixed effects are in BOTH models. No exposure-mediator interaction,
so per tenfold change in X (Δ = ln 10), on the rate-ratio scale (VanderWeele 2015):
  NIE = exp(a·b·Δ),  NDE = exp(c'·Δ),  TE = NIE × NDE.
The NB1 total (outcome model without M) is reported beside TE, with its own bootstrap interval.

"Previous-Games medals controlled": adds log(1 + medals won by the same crosswalk nation at the
previous Summer Games) to both models; 1996 drops out (no 1992 data), so that sample is 2000-2024.

Uncertainty: 2,000 country-cluster bootstrap resamples (countries = crosswalk persistence ids,
drawn with replacement; every Games row of a drawn country comes along). Each NB fit starts from
the full-sample estimates (Newton); a fit that does not converge is retried once (BFGS, then
Newton). A resample is dropped if any of its fits still fails. Every failed attempt is logged.
95% intervals are bootstrap percentiles.

Sensitivity (Imai, Keele and Yamamoto 2010), on the linear version with outcome log(1 + medals):
the error correlation at which the indirect effect is zero is rho* = corr(e_M, e_Y reduced form);
the confounder thresholds are R*²_M·R*²_Y = rho*² (shares of residual variance) and
R~²_M·R~²_Y = rho*²(1 - R²_M)(1 - R²_Y) (shares of total variance).

Usage: python scripts/mediation.py [--B 2000] [--seed 20261224]
Writes results/v2/mediation_table4.csv, mediation_bootstrap.csv, mediation_fit_log.csv,
mediation_summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from panel_models import panel  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "results" / "v2"
LN10 = np.log(10.0)
EXPOSURES = {"lgdp": "GDP per capita", "lpop": "Population"}


def add_prev(D):
    """log(1 + medals won by the same crosswalk nation at the previous Summer Games)."""
    tot = D.groupby(["pid", "year"])["obs"].sum()
    years = sorted(D.year.unique())
    prev_year = dict(zip(years[1:], years[:-1]))
    D = D.copy()
    D["prev"] = [np.log1p(tot.get((p, prev_year[y]), 0.0)) if y in prev_year else np.nan
                 for p, y in zip(D.pid, D.year)]
    return D


def design(d, cols):
    fe = pd.get_dummies(d.year, prefix="g", drop_first=True).astype(float)
    return sm.add_constant(pd.concat([d[cols].reset_index(drop=True), fe.reset_index(drop=True)], axis=1))


def nb_fit(y, X, start=None):
    """NB2 fit; returns (result, converged, attempts) where attempts lists failure notes."""
    m = sm.NegativeBinomial(y, X)
    notes = []
    for how in ("newton", "bfgs+newton"):
        try:
            if how == "newton" and start is not None:
                r = m.fit(start_params=start, method="newton", maxiter=100, disp=0)
            else:
                r0 = m.fit(method="bfgs", maxiter=2000, disp=0)
                r = m.fit(start_params=r0.params, method="newton", maxiter=100, disp=0)
            ok = bool(r.mle_retvals.get("converged", False)) and np.all(np.isfinite(r.params)) \
                and r.params.iloc[-1] > 1e-8
            if ok:
                return r, True, notes
            notes.append(f"{how}: not converged (alpha={r.params.iloc[-1]:.3g})")
        except Exception as e:  # noqa: BLE001
            notes.append(f"{how}: {type(e).__name__}: {e}")
    return None, False, notes


def estimate(d, controls, start=None):
    """Point estimates for both exposures from one mediator model, one outcome model and the
    NB1 total model. start = (outcome-model start, NB1-model start) or None."""
    covs = ["lgdp", "lpop", "host"] + controls
    Xm = design(d, covs)
    med = sm.OLS(d.lunits.to_numpy(), Xm).fit()
    Xo = design(d, covs + ["lunits"])
    out, ok, notes = nb_fit(d.obs.to_numpy(), Xo, None if start is None else start[0])
    notes = [f"outcome model: {n}" for n in notes]
    if not ok:
        return None, notes
    tot, ok1, notes1 = nb_fit(d.obs.to_numpy(), Xm, None if start is None else start[1])
    notes += [f"NB1 total model: {n}" for n in notes1]
    if not ok1:
        return None, notes
    res = {"_start": out.params.to_numpy(), "_start_nb1": tot.params.to_numpy()}
    b = out.params["lunits"]
    for x in EXPOSURES:
        a, c = med.params[x], out.params[x]
        res[x] = dict(a=a, b=b, cprime=c, NIE=np.exp(a * b * LN10), NDE=np.exp(c * LN10),
                      TE=np.exp((a * b + c) * LN10), NB1=np.exp(tot.params[x] * LN10),
                      prop_log=a * b / (a * b + c))
    return res, notes


def nb1_total(d, controls):
    X = design(d, ["lgdp", "lpop", "host"] + controls)
    r, ok, _ = nb_fit(d.obs.to_numpy(), X)
    return {x: float(np.exp(r.params[x] * LN10)) for x in EXPOSURES} if ok else None


def sensitivity(d, controls):
    covs = ["lgdp", "lpop", "host"] + controls
    ystar = np.log1p(d.obs.to_numpy())
    med = sm.OLS(d.lunits.to_numpy(), design(d, covs)).fit()
    red = sm.OLS(ystar, design(d, covs)).fit()
    outm = sm.OLS(ystar, design(d, covs + ["lunits"])).fit()
    rho = float(np.corrcoef(med.resid, red.resid)[0, 1])
    r2m, r2y = float(med.rsquared), float(outm.rsquared)
    acme = {x: float(med.params[x] * outm.params["lunits"] * LN10) for x in EXPOSURES}
    return dict(rho_star=rho, R2_M=r2m, R2_Y=r2y, residual_R2_product=rho ** 2,
                total_R2_product=rho ** 2 * (1 - r2m) * (1 - r2y),
                linear_ACME_per_tenfold_log1p=acme, n=int(len(d)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261224)
    a = ap.parse_args()
    D = add_prev(panel())
    specs = {"base": (D.reset_index(drop=True), []),
             "prev_medals": (D[D.prev.notna()].reset_index(drop=True), ["prev"])}
    full, starts, checks, sens = {}, {}, {}, {}
    for s, (d, ctl) in specs.items():
        r, notes = estimate(d, ctl)
        if r is None:
            raise RuntimeError(f"full-sample fit failed for {s}: {notes}")
        starts[s] = (r.pop("_start"), r.pop("_start_nb1"))
        full[s] = r
        checks[s] = nb1_total(d, ctl)
        sens[s] = sensitivity(d, ctl)
        print(s, "n =", len(d), "countries =", d.pid.nunique())

    rng = np.random.default_rng(a.seed)
    pids = D.pid.unique()
    groups = {p: D.index[D.pid == p].to_numpy() for p in pids}
    draws, log, dropped = [], [], 0
    t0 = time.time()
    for bi in range(a.B):
        pick = rng.choice(pids, size=len(pids), replace=True)
        rows = np.concatenate([groups[p] for p in pick])
        Db = D.loc[rows].reset_index(drop=True)
        Db["pid"] = np.repeat(np.arange(len(pick)), [len(groups[p]) for p in pick])
        rec, bad = {"rep": bi}, False
        for s, (_, ctl) in specs.items():
            db = Db if s == "base" else Db[Db.prev.notna()].reset_index(drop=True)
            r, notes = estimate(db, ctl, start=starts[s])
            for n in notes:
                log.append(dict(rep=bi, spec=s, note=n, final_ok=r is not None))
            if r is None:
                bad = True
                continue
            for x in EXPOSURES:
                for k in ("NIE", "NDE", "TE", "NB1"):
                    rec[f"{s}|{x}|{k}"] = r[x][k]
        if bad:
            dropped += 1
            continue
        draws.append(rec)
        if (bi + 1) % 200 == 0:
            print(f"  {bi + 1}/{a.B} resamples, {dropped} dropped, {time.time() - t0:.0f}s", flush=True)

    B = pd.DataFrame(draws)
    B.to_csv(OUT / "mediation_bootstrap.csv", index=False)
    pd.DataFrame(log, columns=["rep", "spec", "note", "final_ok"]).to_csv(OUT / "mediation_fit_log.csv", index=False)
    rows = []
    for s in specs:
        for x, xl in EXPOSURES.items():
            for k, kl in [("NB1", "Total (NB1, no mediator)"), ("TE", "Total (indirect × direct)"),
                          ("NIE", "Indirect (through entry units)"), ("NDE", "Direct")]:
                col = B[f"{s}|{x}|{k}"]
                rows.append(dict(spec="Previous-Games medals controlled" if s == "prev_medals" else "Main",
                                 exposure=f"{xl} (tenfold)", effect=kl, rate_ratio=full[s][x][k],
                                 ci_low=col.quantile(0.025), ci_high=col.quantile(0.975)))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "mediation_table4.csv", index=False)
    summ = dict(B_requested=a.B, B_used=int(len(B)), B_dropped=dropped,
                failed_attempts_logged=len(log),
                failed_attempts_recovered=int(sum(1 for r in log if r["final_ok"])),
                seed=a.seed, n={s: int(len(d)) for s, (d, _) in specs.items()},
                countries={s: int(d.pid.nunique()) for s, (d, _) in specs.items()},
                point={s: {x: {k: float(v) for k, v in full[s][x].items()} for x in EXPOSURES} for s in specs},
                nb1_total_check=checks, sensitivity=sens)
    (OUT / "mediation_summary.json").write_text(json.dumps(summ, indent=2))
    print(T.round(3).to_string(index=False))
    print(json.dumps({k: summ[k] for k in ("B_requested", "B_used", "B_dropped", "failed_attempts_logged",
                                           "failed_attempts_recovered", "n", "countries", "nb1_total_check",
                                           "sensitivity")}, indent=1))


if __name__ == "__main__":
    main()
