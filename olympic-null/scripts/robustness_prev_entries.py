"""Robustness check: L2 with the PREVIOUS Games' entries as weights.

Why: entry counts are partly earned (strong NOCs qualify more athletes), so
conditioning on this Games' entries can absorb some of the very advantage we
are trying to detect. Last Games' entries are fixed before this Games' results,
so they cannot respond to how well a country does this time.

Weights w_ij = entries of NOC i in sport j at the previous Games, matched with
the crosswalk's persist_id (ROC 2020 <- RUS 2016, SRB <- YUG/SCG, ...). The
structural zeros still come from THIS Games' entries (a NOC can only win where
it entered now). Cells entered now but not last time (new sport, new NOC,
first-time entry) get weight 1, the smallest possible entry; the share of such
cells is reported.

Usage: python scripts/robustness_prev_entries.py --year 2004
Writes results/v2/<year>_summer_L2prev_{countries,cells}.csv and _L2prev_summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from olynull.data import build_edition_v2, load_v2, medalling  # noqa: E402
from olynull.sampler import FixedMarginSampler  # noqa: E402
from olynull.starts import independent_starts  # noqa: E402
from olynull.stats import concentration_test  # noqa: E402

PREV = {2000: 1996, 2004: 2000, 2008: 2004, 2012: 2008, 2016: 2012, 2020: 2016, 2024: 2020}


def prev_weights(year, v2):
    xw = v2[2].set_index(["year", "noc"])["persist_id"]
    ed = medalling(build_edition_v2(year, v2))
    prev = build_edition_v2(PREV[year], v2)
    pf = prev.frame("entries")
    pf.index = [xw.get((PREV[year], n), n) for n in pf.index]
    pf = pf.groupby(level=0).sum()
    W = np.zeros(ed.entries.shape)
    for i, n in enumerate(ed.nocs):
        pid = xw.get((year, n), n)
        for j, s in enumerate(ed.sports):
            if ed.mask[i, j]:
                v = pf.at[pid, s] if (pid in pf.index and s in pf.columns) else 0
                W[i, j] = v
    filled = ed.mask & (W == 0)
    W[filled] = 1.0
    return ed, W, filled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--steps", type=int, default=200_000_000)
    ap.add_argument("--thin", type=int, default=5_000)
    ap.add_argument("--seed", type=int, default=2027)
    a = ap.parse_args()
    v2 = load_v2()
    ed, W, filled = prev_weights(a.year, v2)
    s = FixedMarginSampler(ed.medals, mask=ed.mask, weights=W)
    A = s.dispersed_starts(2, 3_000_000, seed=a.seed + 202)
    B = independent_starts(ed.medals, ed.mask, 2, seed=a.seed + 303)
    r = concentration_test(s, ed.nocs, ed.sports, burn=2_000_000, steps=a.steps, thin=a.thin,
                           seed=a.seed, starts=A + B)
    out = ROOT / "results" / "v2"
    tag = f"{a.year}_summer_L2prev"
    r.countries.round(6).to_csv(out / f"{tag}_countries.csv")
    r.cells.round(6).to_csv(out / f"{tag}_cells.csv", index=False)
    c = r.countries.dropna(subset=["p"])
    medal_cells = ed.medals > 0
    summ = {
        "year": a.year, "prev_year": PREV[a.year],
        "cells_entered": int(ed.mask.sum()),
        "cells_without_prev_entries": int(filled.sum()),
        "medals_in_cells_without_prev_entries": int(ed.medals[filled].sum()),
        "share_medals_in_new_cells": round(float(ed.medals[filled].sum() / ed.medals.sum()), 4),
        "medal_cells_without_prev_entries": int((filled & medal_cells).sum()),
        "max_rhat": round(float(c["rhat"].max()), 5), "min_ess": round(float(c["ess"].min()), 1),
        "discoveries_deviance_q<0.05": c.index[c["q"] < 0.05].tolist(),
        "discoveries_maxsurp_q<0.05": c.index[c["q_maxsurp"] < 0.05].tolist(),
        "cells_hierarchical_q<0.05": r.cells.loc[r.cells["q_within_selected"] < 0.05,
                                                 ["noc", "sport", "obs", "null_mean"]]
                                       .round(2).to_dict(orient="records"),
    }
    (out / f"{tag}_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps({k: v for k, v in summ.items() if k != "cells_hierarchical_q<0.05"}))


if __name__ == "__main__":
    main()
