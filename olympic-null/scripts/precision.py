"""Monte Carlo precision of borderline results: independent replicate runs.

Each replicate is a full concentration test (2 chains from the observed table,
2 from max-flow starts) with its own seeds. Running several and then
  (a) comparing their p- and q-values shows the Monte Carlo spread, and
  (b) pooling their exceedance counts gives a p-value with R times the draws.
Replicates are independent runs of the same chain, so pooled counts are valid.

Usage:
  python scripts/precision.py run  --year 2020 --layer L2 --rep 0 [--steps 400000000]
  python scripts/precision.py pool --year 2020 --layer L2 --cells "JPN:Judo,CHN:Table Tennis"
Writes results/v2/precision/<year>_<layer>_rep<k>_{countries,cells}.csv and
results/v2/precision/<year>_<layer>_pooled.json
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
sys.path.insert(0, str(ROOT / "scripts"))

from olynull.data import build_edition_v2, load_v2, medalling  # noqa: E402
from olynull.sampler import FixedMarginSampler  # noqa: E402
from olynull.starts import independent_starts  # noqa: E402
from olynull.stats import benjamini_hochberg, concentration_test  # noqa: E402

OUT = ROOT / "results" / "v2" / "precision"


def weights(layer, ed):
    if layer == "L2":
        return ed.entries
    if layer == "L2ev":
        from robustness_events import event_weights
        W = event_weights(ed)
        return np.where(ed.mask & (W <= 0), 1e-6, W)
    raise ValueError(layer)


def run(a):
    OUT.mkdir(parents=True, exist_ok=True)
    ed = medalling(build_edition_v2(a.year, load_v2()))
    s = FixedMarginSampler(ed.medals, mask=ed.mask, weights=weights(a.layer, ed))
    seed = 7000 + 97 * a.rep
    A = s.dispersed_starts(2, 3_000_000, seed=seed + 202)
    B = independent_starts(ed.medals, ed.mask, 2, seed=seed + 303)
    r = concentration_test(s, ed.nocs, ed.sports, burn=2_000_000, steps=a.steps, thin=a.thin,
                           seed=seed, starts=A + B)
    S = r.main_traces.shape[0] * r.main_traces.shape[1]
    c, k = r.countries.copy(), r.cells.copy()
    c["S"], k["S"] = S, S
    tag = f"{a.year}_{a.layer}_rep{a.rep}"
    c.to_csv(OUT / f"{tag}_countries.csv")
    k.to_csv(OUT / f"{tag}_cells.csv", index=False)
    print(tag, "S", S, "max rhat", round(float(c["rhat"].max()), 5))


def hier(countries, cells, pcol="p_hi"):
    sel = countries.index[(countries["q"] < 0.05) | (countries["q_maxsurp"] < 0.05)]
    m = int(countries["p"].notna().sum())
    q = pd.Series(np.nan, index=cells.index)
    for noc in sel:
        idx = cells.index[cells["noc"] == noc]
        q[idx] = np.minimum(benjamini_hochberg(cells.loc[idx, pcol].to_numpy()) * m / len(sel), 1.0)
    return q, list(sel)


def pool(a):
    reps = sorted(OUT.glob(f"{a.year}_{a.layer}_rep*_countries.csv"))
    want = [tuple(x.split(":")) for x in a.cells.split(",")]
    per, C, K = [], [], []
    for f in reps:
        c = pd.read_csv(f, index_col=0)
        k = pd.read_csv(str(f).replace("_countries", "_cells"))
        C.append(c), K.append(k)
        row = {"rep": f.name.split("_rep")[1].split("_")[0]}
        for noc, sp in want:
            kk = k[(k.noc == noc) & (k.sport == sp)].iloc[0]
            row[f"{noc} {sp}"] = {"p_hi": kk.p_hi, "q_within": kk.q_within_selected}
        for noc in {n for n, _ in want}:
            row[noc] = {"q_dev": c.loc[noc, "q"], "q_maxsurp": c.loc[noc, "q_maxsurp"]}
        per.append(row)
    # pooled: add exceedance counts across replicates
    S = sum(int(c["S"].iloc[0]) for c in C)
    c0 = C[0].copy()
    for col in ("p", "p_maxsurp"):
        ex = sum((c[col] * (1 + c["S"]) - 1) for c in C)
        c0[col] = (1 + ex) / (1 + S)
    c0["q"] = benjamini_hochberg(c0["p"].to_numpy())
    c0["q_maxsurp"] = benjamini_hochberg(c0["p_maxsurp"].to_numpy())
    k0 = K[0].copy()
    ex = sum((k["p_hi"] * (1 + k["S"]) - 1) for k in K)
    k0["p_hi"] = (1 + ex) / (1 + S)
    k0["q_within_selected"], sel = hier(c0, k0)
    pooled = {"replicates": len(C), "draws_total": S, "selected_nocs": sel,
              "cells_q<0.05": k0.loc[k0["q_within_selected"] < 0.05, ["noc", "sport", "obs", "p_hi",
                                     "q_within_selected"]].round(6).to_dict(orient="records")}
    for noc, sp in want:
        kk = k0[(k0.noc == noc) & (k0.sport == sp)].iloc[0]
        ps = np.array([r[f"{noc} {sp}"]["p_hi"] for r in per])
        pooled[f"{noc} {sp}"] = {"p_hi_pooled": float(kk.p_hi),
                                 "p_hi_between_rep_sd": float(ps.std(ddof=1)) if len(ps) > 1 else None,
                                 "q_within_pooled": float(kk.q_within_selected),
                                 "q_within_by_rep": [round(float(r[f"{noc} {sp}"]["q_within"]), 4) for r in per]}
    res = {"per_replicate": per, "pooled": pooled}
    (OUT / f"{a.year}_{a.layer}_pooled.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps(pooled, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "pool"])
    ap.add_argument("--year", type=int, default=2020)
    ap.add_argument("--layer", default="L2")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--steps", type=int, default=400_000_000)
    ap.add_argument("--thin", type=int, default=5_000)
    ap.add_argument("--cells", default="JPN:Judo,CHN:Table Tennis")
    a = ap.parse_args()
    run(a) if a.mode == "run" else pool(a)
