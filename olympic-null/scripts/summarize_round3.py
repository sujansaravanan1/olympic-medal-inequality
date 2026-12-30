"""Collect results for the capped (L1cap, L2cap) and event-level (EV) nulls beside L1 and L2,
and run the partial conjunction tests under three combination rules (Fisher, Bonferroni,
Brown with between-Games correlation 0.4).

Usage: python scripts/summarize_round3.py
Writes results/v2/round3_flags_by_games.csv, round3_cells_by_games.csv,
round3_partial_conjunction.csv and round3_summary.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from robustness_thresholds import partial_conjunction  # noqa: E402

RES = ROOT / "results" / "v2"
YEARS = [1996, 2000, 2004, 2008, 2012, 2016, 2020, 2024]
LAYERS = {"L1": "L1_access", "L2": "L2_delegation", "L1cap": "L1cap", "L2cap": "L2cap", "EV": "EV"}


def main():
    flags, cells, diag = [], [], []
    for lab, layer in LAYERS.items():
        for y in YEARS:
            c = pd.read_csv(RES / f"{y}_summer_{layer}_countries.csv", index_col=0)
            k = pd.read_csv(RES / f"{y}_summer_{layer}_cells.csv")
            t = c.dropna(subset=["p"])
            flags.append(dict(layer=lab, year=y, tested=len(t),
                              n_deviance=int((t.q < 0.05).sum()), n_maxsurp=int((t.q_maxsurp < 0.05).sum()),
                              deviance=" ".join(sorted(t.index[t.q < 0.05])),
                              maxsurp=" ".join(sorted(t.index[t.q_maxsurp < 0.05]))))
            hit = k[k.q_within_selected < 0.05]
            for r in hit.itertuples():
                cells.append(dict(layer=lab, year=y, noc=r.noc, sport=r.sport, obs=int(r.obs),
                                  null_mean=round(r.null_mean, 2), q=round(r.q_within_selected, 4)))
            js = RES / f"{y}_summer_{layer}_summary.json"
            if js.exists() and lab in ("L1cap", "L2cap", "EV"):
                s = json.loads(js.read_text())
                diag.append(dict(layer=lab, year=y, max_rhat=s["max_rhat"], min_ess=s["min_ess"]))
    F = pd.DataFrame(flags)
    K = pd.DataFrame(cells)
    F.to_csv(RES / "round3_flags_by_games.csv", index=False)
    K.to_csv(RES / "round3_cells_by_games.csv", index=False)

    pcs = []
    for lab, layer in LAYERS.items():
        for kind, cell in (("countries (max-surprisal)", False), ("country-sport cells", True)):
            for method in ("fisher", "bonferroni", "brown"):
                o = partial_conjunction(layer, cell=cell, us=range(2, 9), method=method, rho=0.4)
                for u in range(2, 9):
                    pcs.append(dict(layer=lab, unit=kind, method=method if method != "brown" else "brown_rho0.4",
                                    u=u, n_tested=o[f"n_tested_u{u}"],
                                    significant=" ; ".join(a for a, n, q in o[u])))
    P = pd.DataFrame(pcs)
    P.to_csv(RES / "round3_partial_conjunction.csv", index=False)
    (RES / "round3_summary.json").write_text(json.dumps({"diagnostics": diag}, indent=2))
    pd.set_option("display.width", 250, "display.max_colwidth", 120)
    print(F.to_string(index=False))
    print(K.groupby(["layer", "noc", "sport"]).year.apply(lambda s: " ".join(map(str, s))).to_string())
    print(P[P.u.isin([3, 5])].to_string(index=False))
    print(pd.DataFrame(diag).to_string(index=False))


if __name__ == "__main__":
    main()
