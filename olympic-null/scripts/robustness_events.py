"""Robustness check: L2 with entries weighted event by event (L2ev).

L2 pools a country's entries across a sport, so one entry in a 16-team table
tennis event counts the same as one entry in a 40-boat heat. If a sport's events
differ in field size or medals per event, L2 mis-states each country's fair share.

L2ev uses the expected medals each country would win if every entry in an event
had the same chance:
    w_ij = sum over events e in sport j of  M_e * u_ie / U_e
where M_e is the medal units awarded in event e, u_ie the country's entry units
in it and U_e the event's total entry units. The sampler targets the same
log-linear family with these weights (country and sport effects still free).

Usage: python scripts/robustness_events.py --year 2020
Writes results/v2/<year>_summer_L2ev_{countries,cells,summary}.*
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from olynull.data import build_edition_v2, load_v2, medalling  # noqa: E402
from olynull.sampler import FixedMarginSampler  # noqa: E402
from olynull.starts import independent_starts  # noqa: E402
from olynull.stats import concentration_test  # noqa: E402


def event_weights(ed) -> np.ndarray:
    ev = ed.events.copy()
    g = ev.groupby("ekey")
    ev["share"] = ev["units"] / g["units"].transform("sum") * g["medals"].transform("sum")
    w = ev.pivot_table(index="noc", columns="sport", values="share", aggfunc="sum", fill_value=0.0)
    w = w.reindex(index=ed.nocs, columns=ed.sports).fillna(0.0).to_numpy()
    return np.where(ed.mask, w, 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--steps", type=int, default=200_000_000)
    ap.add_argument("--thin", type=int, default=5_000)
    ap.add_argument("--seed", type=int, default=2029)
    a = ap.parse_args()
    ed = medalling(build_edition_v2(a.year, load_v2()))
    W = event_weights(ed)
    # A cell can be entered only in events that awarded nothing (weight 0); give it
    # a tiny weight instead of a structural zero so the support matches L2.
    zero = ed.mask & (W <= 0)
    if (ed.medals[zero] > 0).any():
        raise ValueError("medals in a zero-weight cell")
    W = np.where(zero, 1e-6, W)
    s = FixedMarginSampler(ed.medals, mask=ed.mask, weights=W)
    A = s.dispersed_starts(2, 3_000_000, seed=a.seed + 202)
    B = independent_starts(ed.medals, ed.mask, 2, seed=a.seed + 303)
    r = concentration_test(s, ed.nocs, ed.sports, burn=2_000_000, steps=a.steps, thin=a.thin,
                           seed=a.seed, starts=A + B)
    out = ROOT / "results" / "v2"
    tag = f"{a.year}_summer_L2ev"
    r.countries.round(6).to_csv(out / f"{tag}_countries.csv")
    r.cells.round(6).to_csv(out / f"{tag}_cells.csv", index=False)
    c = r.countries.dropna(subset=["p"])
    summ = {
        "year": a.year, "zero_weight_cells": int(zero.sum()),
        "max_rhat": round(float(c["rhat"].max()), 5), "min_ess": round(float(c["ess"].min()), 1),
        "discoveries_deviance_q<0.05": c.index[c["q"] < 0.05].tolist(),
        "discoveries_maxsurp_q<0.05": c.index[c["q_maxsurp"] < 0.05].tolist(),
        "cells_hierarchical_q<0.05": r.cells.loc[r.cells["q_within_selected"] < 0.05,
                                                 ["noc", "sport", "obs", "null_mean", "q_within_selected"]]
                                       .round(4).to_dict(orient="records"),
    }
    (out / f"{tag}_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps({k: v for k, v in summ.items() if k != "cells_hierarchical_q<0.05"}))


if __name__ == "__main__":
    main()
