"""Threshold sweep and leave-one-Games-out, from saved per-Games results.

For q in {0.01, 0.05, 0.10}: per-Games discovery counts (L1, L2; both statistics),
country persistence under the primary test (L2 max-surprisal), and cell
persistence under the hierarchical test (country selected at q, then cells within
it at q). Leave-one-Games-out: for each repeat specialist, the range of its
"flagged in k of n" count when each Games is dropped in turn.
Writes results/v2/robustness_thresholds.json.
Optionally includes the previous-entries layer (L2prev) when its files exist.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from olynull.stats import benjamini_hochberg  # noqa: E402

RES = ROOT / "results" / "v2"
YEARS = [1996, 2000, 2004, 2008, 2012, 2016, 2020, 2024]
QS = [0.01, 0.05, 0.10]


def pid_map():
    xw = pd.read_csv(ROOT / "data" / "v2" / "noc_crosswalk.csv")
    return {(r.year, r.noc): (r.persist_id, r.in_persistence == "Y") for r in xw.itertuples()}


def hier_cells(countries, cells, q):
    sel = countries.index[(countries["q"] < q) | (countries["q_maxsurp"] < q)]
    m = int(countries["p"].notna().sum())
    out = []
    for n in sel:
        c = cells[cells["noc"] == n]
        qw = np.minimum(benjamini_hochberg(c["p_hi"].to_numpy()) * m / len(sel), 1.0)
        out += [(n, s) for s, v in zip(c["sport"], qw) if v < q]
    return out


def layer_files(layer, y):
    cf = RES / f"{y}_summer_{layer}_countries.csv"
    kf = RES / f"{y}_summer_{layer}_cells.csv"
    return (cf, kf) if cf.exists() and kf.exists() else (None, None)


def analyse(layer, years, pm):
    res = {}
    for q in QS:
        counts, ctry, cellp = {}, {}, {}
        for y in years:
            cf, kf = layer_files(layer, y)
            if cf is None:
                continue
            c = pd.read_csv(cf, index_col=0).dropna(subset=["p"])
            k = pd.read_csv(kf)
            counts[y] = {"deviance": int((c["q"] < q).sum()), "maxsurp": int((c["q_maxsurp"] < q).sum())}
            for n in c.index[c["q_maxsurp"] < q]:
                p, inc = pm.get((y, n), (n, True))
                if inc:
                    ctry.setdefault(p, set()).add(y)
            for n, s in hier_cells(c, k, q):
                p, inc = pm.get((y, n), (n, True))
                if inc:
                    cellp.setdefault(f"{p} {s}", set()).add(y)
        res[str(q)] = {
            "per_games": counts,
            "countries_2plus": {k: sorted(v) for k, v in sorted(ctry.items(), key=lambda t: -len(t[1])) if len(v) >= 2},
            "cells_2plus": {k: sorted(v) for k, v in sorted(cellp.items(), key=lambda t: -len(t[1])) if len(v) >= 2},
        }
    return res


def leave_one_out(sets, years):
    out = {}
    for k, ys in sets.items():
        ks = [len(set(ys) - {d}) for d in years]
        out[k] = {"all": f"{len(ys)}/{len(years)}", "drop_one_min": f"{min(ks)}/{len(years) - 1}",
                  "drop_one_max": f"{max(ks)}/{len(years) - 1}"}
    return out


def main():
    pm = pid_map()
    out = {"L2": analyse("L2_delegation", YEARS, pm), "L1": analyse("L1_access", YEARS, pm)}
    prev_years = [y for y in YEARS[1:] if layer_files("L2prev", y)[0] is not None]
    if prev_years:
        out["L2prev"] = analyse("L2prev", prev_years, pm)
        out["L2_same_years_as_L2prev"] = analyse("L2_delegation", prev_years, pm)
    if all(layer_files("L2beta", y)[0] is not None for y in YEARS):
        out["L2beta"] = analyse("L2beta", YEARS, pm)
    if all(layer_files("L2ev", y)[0] is not None for y in YEARS):
        out["L2ev"] = analyse("L2ev", YEARS, pm)
    base = out["L2"]["0.05"]
    out["leave_one_out_L2_q0.05"] = {
        "countries": leave_one_out(base["countries_2plus"], YEARS),
        "cells": leave_one_out(base["cells_2plus"], YEARS),
    }
    (RES / "robustness_thresholds.json").write_text(json.dumps(out, indent=2))
    for lay in [k for k in out if k.startswith("L")]:
        print(f"\n== {lay}")
        for q in QS:
            r = out[lay][str(q)]
            pg = r["per_games"]
            print(f" q={q}: maxsurp per Games {[pg[y]['maxsurp'] for y in pg]}, deviance {[pg[y]['deviance'] for y in pg]}")
            print("   countries 2+:", {k: len(v) for k, v in r["countries_2plus"].items()})
            print("   cells 2+:", {k: len(v) for k, v in r["cells_2plus"].items()})
    print("\nleave-one-out (L2, q=0.05):", json.dumps(out["leave_one_out_L2_q0.05"], indent=1))


if __name__ == "__main__":
    main()


# ----------------------------------------------------------------------------
# Formal across-Games test: partial conjunction (Benjamini and Heller 2008).
# H0(u): the country is specialized in fewer than u of the Games it was tested in.
# p_u = Fisher combination of its n - u + 1 LARGEST per-Games p-values. Valid when
# the per-Games p-values are independent under the null (each Games is a
# separate table and a separate MCMC run). BH across countries for each u.
# ----------------------------------------------------------------------------
def _brown_cov(rho: float) -> float:
    """Cov(-2 ln p_i, -2 ln p_j) for test statistics with correlation rho (Kost & McDermott 2002)."""
    return 3.263 * rho + 0.710 * rho ** 2 + 0.027 * rho ** 3


def pc_pvalue(ps: np.ndarray, u: int, method: str = "fisher", rho: float = 0.4) -> float:
    """Partial conjunction p-value for 'at least u of n nulls false' (Benjamini & Heller 2008),
    combining the n - u + 1 largest p-values.
      fisher:     independent Games (the original analysis)
      bonferroni: (n - u + 1) * p_(u); valid under any dependence
      brown:      Fisher's statistic referred to a scaled chi-square whose variance allows a common
                  correlation rho between Games' test statistics (Brown 1975)."""
    from scipy.stats import chi2
    ps = np.sort(np.clip(np.asarray(ps, float), 1e-300, 1.0))
    n = len(ps)
    tail = ps[u - 1:]
    k = len(tail)
    if method == "bonferroni":
        return float(min(1.0, k * tail[0]))
    X = -2 * np.log(tail).sum()
    if method == "fisher":
        return float(chi2.sf(X, 2 * k))
    if method == "brown":
        E, V = 2.0 * k, 4.0 * k + k * (k - 1) * _brown_cov(rho)
        c, f = V / (2 * E), 2 * E ** 2 / V
        return float(chi2.sf(X / c, f))
    raise ValueError(method)


def partial_conjunction(layer="L2_delegation", stat="p_maxsurp", cell=False, us=(2, 3, 4, 5),
                        method="fisher", rho=0.4):
    from scipy.stats import chi2  # noqa: F401
    pm = pid_map()
    rows = []
    for y in YEARS:
        if cell:
            k = pd.read_csv(RES / f"{y}_summer_{layer}_cells.csv")
            # only cells of NOCs tested at the country level (>= 3 medals), as in the
            # per-Games hierarchical test; NOCs keyed through the persistence crosswalk
            ct = pd.read_csv(RES / f"{y}_summer_{layer}_countries.csv", index_col=0)
            k = k[k["noc"].isin(ct.index[ct["p"].notna()])]
            for r in k.itertuples():
                p, inc = pm.get((y, r.noc), (r.noc, True))
                if inc:
                    rows.append((f"{p} {r.sport}", y, r.p_hi))
        else:
            c = pd.read_csv(RES / f"{y}_summer_{layer}_countries.csv", index_col=0).dropna(subset=["p"])
            for n, v in c[stat].items():
                p, inc = pm.get((y, n), (n, True))
                if inc:
                    rows.append((p, y, v))
    d = pd.DataFrame(rows, columns=["id", "year", "p"])
    out = {}
    for u in us:
        recs = []
        for i, g in d.groupby("id"):
            ps = np.sort(g["p"].to_numpy())
            n = len(ps)
            if n < u:
                continue
            recs.append((i, n, pc_pvalue(ps, u, method, rho)))
        t = pd.DataFrame(recs, columns=["id", "n", "p"])
        t["q"] = benjamini_hochberg(t["p"].to_numpy())
        out[f"n_tested_u{u}"] = int(len(t))
        out[u] = t[t["q"] < 0.05].sort_values("p")[["id", "n", "q"]].round(5).values.tolist()
    return out


if __name__ == "__main__":
    pc = {"countries_L2_maxsurp": partial_conjunction(),
          "cells_L2": partial_conjunction(cell=True)}
    if (RES / f"{YEARS[-1]}_summer_L2beta_countries.csv").exists():
        pc["countries_L2beta_maxsurp"] = partial_conjunction("L2beta")
        pc["cells_L2beta"] = partial_conjunction("L2beta", cell=True)
    if (RES / f"{YEARS[-1]}_summer_L2ev_countries.csv").exists():
        pc["countries_L2ev_maxsurp"] = partial_conjunction("L2ev")
        pc["cells_L2ev"] = partial_conjunction("L2ev", cell=True)
    f = RES / "robustness_thresholds.json"
    j = json.loads(f.read_text())
    j["partial_conjunction_q0.05"] = {k: {str(u): v for u, v in d.items()} for k, d in pc.items()}
    j["partial_conjunction_notes"] = ("Fisher combination of the n-u+1 largest p-values; BH across ids for each u; "
                                     "NOCs keyed by persistence crosswalk; cells only for NOCs with >= 3 medals")
    f.write_text(json.dumps(j, indent=2))
    for k, d in pc.items():
        print("\n==", k)
        for u, v in d.items():
            if isinstance(u, int):
                print(f"  specialized in >= {u} Games (of {d[f'n_tested_u{u}']} tested):", [(a, round(q, 4)) for a, n, q in v])
