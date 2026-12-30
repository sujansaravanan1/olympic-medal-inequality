"""Synthetic validation of the concentration test, both directions.

  1. Calibration: draw tables FROM the null (same margins, structural zeros and
     entry weights as Tokyo 2020), treat each as "observed", run the full test.
     Country p-values must be ~Uniform(0,1); the per-country false-positive rate
     must match alpha; the chance of any BH discovery must stay <= q.
  2. Power: plant a known advantage (multiply one NOC's per-entry odds in one
     sport by theta), generate a table, test it against the un-planted null,
     and record whether BH flags the planted NOC.
  3. Proposal sensitivity on the real table: p-values must not depend on the
     cycle-length mix of the proposal.

Usage: python scripts/validate.py [--reps 120] [--power-reps 24]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from olynull.data import build_edition_v2, load_v2, medalling  # noqa: E402
from olynull.sampler import FixedMarginSampler  # noqa: E402
from olynull.stats import concentration_test  # noqa: E402

LIGHT = dict(n_chains=2, burn=500_000, steps=4_000_000, thin=200, scramble=1_000_000)
GAP = 3_000_000   # steps between retained null draws (>> ~6k steps per effective sample)
ED = None


def _init():
    global ED
    ED = medalling(build_edition_v2(2020, load_v2()))


def _test(table, seed):
    s = FixedMarginSampler(table, mask=ED.mask, weights=ED.entries)
    return concentration_test(s, ED.nocs, ED.sports, seed=seed, **LIGHT)


def calib_job(args):
    rep, table = args
    r = _test(table, seed=10_000 + rep)
    c = r.countries.dropna(subset=["p"])
    return pd.DataFrame({"rep": rep, "medals": c["medals"].to_numpy(), "noc": c.index, "p": c["p"].to_numpy(), "q": c["q"].to_numpy(),
                         "p_maxsurp": c["p_maxsurp"].to_numpy(), "q_maxsurp": c["q_maxsurp"].to_numpy()})


def power_job(args):
    rep, theta, noc_i, sport_j = args
    w = ED.entries.astype(float).copy()
    w[noc_i, sport_j] *= theta
    gen = FixedMarginSampler(ED.medals, mask=ED.mask, weights=w)
    table = gen.run(GAP, thin=GAP, seed=50_000 + rep).final
    r = _test(table, seed=60_000 + rep)
    noc = ED.nocs[noc_i]
    row = r.countries.loc[noc]
    cell = r.cells[(r.cells["noc"] == noc) & (r.cells["sport"] == ED.sports[sport_j])].iloc[0]
    return dict(rep=rep, theta=theta, noc=noc, sport=ED.sports[sport_j],
                planted_obs=int(table[noc_i, sport_j]), null_mean=float(cell["null_mean"]),
                p=float(row["p"]), q=float(row["q"]), cell_p=float(cell["p_hi"]),
                cell_q=float(cell["q_hi"]), p_maxsurp=float(row["p_maxsurp"]), q_maxsurp=float(row["q_maxsurp"]),
                cell_q_hier=float(cell["q_within_selected"]) if not np.isnan(cell["q_within_selected"]) else 1.0,
                false_discoveries=int(((r.countries["q"] < 0.05) & (r.countries.index != noc)).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=120)
    ap.add_argument("--power-reps", type=int, default=24)
    ap.add_argument("--thetas", default="1,1.5,2,3,5")
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    out = ROOT / "results" / "v2"
    out.mkdir(parents=True, exist_ok=True)
    _init()
    t0 = time.time()

    # -- 1. calibration ------------------------------------------------------
    null = FixedMarginSampler(ED.medals, mask=ED.mask, weights=ED.entries)
    # burn GAP steps away from the observed table, then keep one draw every GAP steps
    draws = null.run(GAP * (a.reps + 1), thin=GAP, seed=7, record=True).snaps[1:]
    with Pool(a.procs, initializer=_init) as pool:
        cal = pd.concat(pool.map(calib_job, list(enumerate(draws))), ignore_index=True)
    cal.to_csv(out / "validation_calibration.csv", index=False)
    print(f"calibration done {time.time() - t0:.0f}s", flush=True)

    # -- 2. power ------------------------------------------------------------
    rng = np.random.default_rng(11)
    N = ED.medals.sum(1)
    col = ED.medals.sum(0)
    cand = [(i, j) for i in range(len(ED.nocs)) if 10 <= N[i] <= 40
            for j in range(len(ED.sports)) if ED.entries[i, j] > 0 and col[j] >= 10]
    jobs, rep = [], 0
    for theta in [float(t) for t in a.thetas.split(",")]:
        for _ in range(a.power_reps):
            i, j = cand[rng.integers(len(cand))]
            jobs.append((rep, theta, i, j))
            rep += 1
    with Pool(a.procs, initializer=_init) as pool:
        pw = pd.DataFrame(pool.map(power_job, jobs))
    pw.to_csv(out / "validation_power.csv", index=False)
    print(f"power done {time.time() - t0:.0f}s", flush=True)

    # -- 3. proposal sensitivity on the real table -------------------------------
    configs = {"short k=2,3,4 only": ((2, 3, 4), (0.6, 0.25, 0.15), 0.0),
               "k=2,3 + long 0.25": ((2, 3), (0.7, 0.3), 0.25),
               "k=2,3,4 + long 0.25 (default)": ((2, 3, 4), (0.6, 0.25, 0.15), 0.25),
               "long 0.75": ((2, 3, 4), (0.6, 0.25, 0.15), 0.75)}
    sens = {}
    for name, (ks, kp, pl) in configs.items():
        s = FixedMarginSampler(ED.medals, mask=ED.mask, weights=ED.entries, ks=ks, kprobs=kp,
                               p_long=pl)
        r = concentration_test(s, ED.nocs, ED.sports, seed=99, n_chains=2, burn=1_000_000,
                               steps=10_000_000, thin=1_000, scramble=2_000_000)
        sens[name] = r.countries["p"]
    sens = pd.DataFrame(sens)
    sens.to_csv(out / "validation_sensitivity.csv")

    summary = summarize(cal, pw, sens)
    (out / "validation_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"total {time.time() - t0:.0f}s")


def summarize(cal, pw, sens):
    from scipy.stats import kstest
    reps = cal["rep"].nunique()
    any_disc = cal.groupby("rep")["q"].apply(lambda q: (q < 0.05).any()).mean()
    pow_tab = pw.groupby("theta").agg(
        power_bh=("q", lambda q: float((q < 0.05).mean())),
        power_raw=("p", lambda p: float((p < 0.05).mean())),
        power_maxsurp_bh=("q_maxsurp", lambda q: float((q < 0.05).mean())),
        power_cell_global_bh=("cell_q", lambda q: float((q < 0.05).mean())),
        power_cell_hierarchical=("cell_q_hier", lambda q: float((q < 0.05).mean())),
        mean_planted=("planted_obs", "mean"), mean_null=("null_mean", "mean"),
        false_disc_per_rep=("false_discoveries", "mean")).round(3)
    tested = sens.dropna()
    return {
        "calibration": {
            "replicates": int(reps),
            "country_tests": int(len(cal)),
            "fpr_at_0.05": round(float((cal["p"] < 0.05).mean()), 4),
            "fpr_maxsurp_at_0.05": round(float((cal["p_maxsurp"] < 0.05).mean()), 4),
            "P(any BH discovery, maxsurp)": round(float(cal.groupby("rep")["q_maxsurp"].apply(lambda q: (q < 0.05).any()).mean()), 4),
            "ks_uniform_pvalue_nocs_16plus_medals": round(float(kstest(
                cal.loc[cal["medals"] >= 16, "p"], "uniform").pvalue), 4),
            "fpr_at_0.01": round(float((cal["p"] < 0.01).mean()), 4),
            "ks_uniform_pvalue": round(float(kstest(cal["p"], "uniform").pvalue), 4),
            "P(any BH discovery at q<0.05)": round(float(any_disc), 4),
        },
        "power": pow_tab.reset_index().to_dict(orient="records"),
        "sensitivity": {
            "spearman_min": round(float(tested.corr(method="spearman").min().min()), 4),
            "max_abs_p_diff": round(float((tested.max(axis=1) - tested.min(axis=1)).max()), 4),
            "discoveries_q<0.05_by_config": {
                c: sorted(tested.index[_bh(tested[c]) < 0.05]) for c in tested.columns},
        },
    }


def _bh(p):
    from olynull.stats import benjamini_hochberg
    return benjamini_hochberg(p.to_numpy())


if __name__ == "__main__":
    main()
