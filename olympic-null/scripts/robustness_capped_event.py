"""Two stricter nulls (reviewer round 3).

L1cap / L2cap: the usual country x sport nulls (L1: w = 1 on entered sports; L2: w = entry units),
    with each cell capped at the most medals its entries could win:
        cap_ij = sum over events e in sport j of min(u_ie, M_e),
    where u_ie is country i's entry units in event e and M_e the medal units awarded in e.
    Moves that would push a cell above its cap are rejected (exact; tests/test_caps_binomial.py).

EV: event-level null. The table is country x event, with country medal totals and event medal
    totals fixed, and medals drawn from entries without replacement:
        pi(n) proportional to prod_{i,e} C(u_ie, n_ie),   0 <= n_ie <= u_ie.
    Test statistics are computed on the country x sport table (events summed within sports),
    against the reference mean of the event-level fair-share model (IPF with
    w_ij = sum_e M_e u_ie / U_e, as in L2ev).

Each run: 2 chains from the observed table (one scrambled under the uniform target) and 2 from
max-flow tables built without the moves (respecting caps), as in the main analysis.

Usage: python scripts/robustness_capped_event.py --year 2020 --layer L2cap
Writes results/v2/<year>_summer_<layer>_{countries.csv,cells.csv,summary.json}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from olynull.data import build_edition_v2, load_v2, medalling  # noqa: E402
from olynull.sampler import FixedMarginSampler, ipf_mean  # noqa: E402
from olynull.starts import independent_starts  # noqa: E402
from olynull.stats import concentration_test  # noqa: E402
from robustness_events import event_weights  # noqa: E402


def cell_caps(ed) -> np.ndarray:
    ev = ed.events.copy()
    ev["M_e"] = ev.groupby("ekey")["medals"].transform("sum")
    ev["slot"] = np.minimum(ev["units"], ev["M_e"])
    c = ev.pivot_table(index="noc", columns="sport", values="slot", aggfunc="sum", fill_value=0)
    return c.reindex(index=ed.nocs, columns=ed.sports).fillna(0).to_numpy().astype(np.int64)


def event_table(ed):
    ev = ed.events
    ekeys = sorted(ev["ekey"].unique())
    e_ix = {e: k for k, e in enumerate(ekeys)}
    n_ix = {n: k for k, n in enumerate(ed.nocs)}
    R, E = len(ed.nocs), len(ekeys)
    U = np.zeros((R, E), np.int64)
    N = np.zeros((R, E), np.int64)
    sport_of = {}
    for r in ev.itertuples():
        if r.noc not in n_ix:
            continue
        i, e = n_ix[r.noc], e_ix[r.ekey]
        U[i, e] += int(r.units)
        N[i, e] += int(r.medals)
        sport_of[r.ekey] = r.sport
    groups = np.array([ed.sports.index(sport_of[e]) for e in ekeys], np.int64)
    return N, U, groups, ekeys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--layer", choices=["L1cap", "L2cap", "EV"], required=True)
    ap.add_argument("--steps", type=int, default=200_000_000)
    ap.add_argument("--thin", type=int, default=5_000)
    ap.add_argument("--seed", type=int, default=2031)
    a = ap.parse_args()
    t0 = time.time()
    ed = medalling(build_edition_v2(a.year, load_v2()))
    extra = {}
    if a.layer in ("L1cap", "L2cap"):
        cap = cell_caps(ed)
        if np.any(ed.medals > cap):
            raise ValueError("observed medals exceed caps")
        W = None if a.layer == "L1cap" else ed.entries
        s = FixedMarginSampler(ed.medals, mask=ed.mask, weights=W, cap=cap)
        B = independent_starts(ed.medals, ed.mask, 2, seed=a.seed + 303, cellcap=cap)
        mu_ref = None
        extra["cells_at_cap_observed"] = int(((ed.medals == cap) & ed.mask & (cap > 0)).sum())
        extra["cells_entered"] = int(ed.mask.sum())
    else:
        N, U, groups, ekeys = event_table(ed)
        if not (np.array_equal(N.sum(1), ed.medals.sum(1))):
            raise ValueError("event table totals do not match the country totals")
        mask = U > 0
        s = FixedMarginSampler(N, mask=mask, target="binomial", cap=U, groups=groups)
        if not np.array_equal(s.gobs, ed.medals):
            raise ValueError("events summed to sports do not reproduce the medal table")
        B = independent_starts(N, mask, 2, seed=a.seed + 303, cellcap=U)
        W = event_weights(ed)
        mu_ref = ipf_mean(ed.medals, ed.mask, np.where(ed.mask & (W <= 0), 1e-6, W))
        extra["events"] = len(ekeys)
        extra["country_event_cells_entered"] = int(mask.sum())
    A = s.dispersed_starts(2, 3_000_000, seed=a.seed + 202)
    r = concentration_test(s, ed.nocs, ed.sports, burn=2_000_000, steps=a.steps, thin=a.thin,
                           seed=a.seed, starts=A + B, mu_ref=mu_ref)
    out = ROOT / "results" / "v2"
    tag = f"{a.year}_summer_{a.layer}"
    r.countries.to_csv(out / f"{tag}_countries.csv")
    r.cells.to_csv(out / f"{tag}_cells.csv", index=False)
    c = r.countries.dropna(subset=["p"])
    summ = {"year": a.year, "layer": a.layer, "steps_per_chain": a.steps, "chains": 4, **extra,
            "accept_rate": round(float(r.accept_rate), 4),
            "max_rhat": round(float(c["rhat"].max()), 5), "min_ess": round(float(c["ess"].min()), 1),
            "discoveries_deviance_q<0.05": c.index[c["q"] < 0.05].tolist(),
            "discoveries_maxsurp_q<0.05": c.index[c["q_maxsurp"] < 0.05].tolist(),
            "cells_hierarchical_q<0.05": r.cells.loc[r.cells["q_within_selected"] < 0.05,
                                                     ["noc", "sport", "obs", "null_mean", "q_within_selected"]]
                                          .round(4).to_dict(orient="records"),
            "seconds": round(time.time() - t0, 1)}
    (out / f"{tag}_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps({k: v for k, v in summ.items() if k != "cells_hierarchical_q<0.05"}))


if __name__ == "__main__":
    main()
