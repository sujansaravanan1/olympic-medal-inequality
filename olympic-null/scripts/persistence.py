"""Cross-Games persistence of specialization results.

Reads results/v2/<year>_summer_* for every Games present, maps NOC codes with
data/v2/noc_crosswalk.csv (persist_id; rows with in_persistence = N excluded),
and writes:
  results/v2/persistence_games.csv      per-Games counts (L1 vs L2, both statistics)
  results/v2/persistence_countries.csv  NOC x Games, primary test (max-surprisal, L2) q-values
  results/v2/persistence_cells.csv      (NOC, sport) x Games cells surviving hierarchical FDR under L2
  figures/v2/persistence_heatmap.png
Primary statistic (fixed before these Games were run): max-surprisal under L2, BH q < 0.05.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "v2"
FIG = ROOT / "figures" / "v2"
Q = 0.05


def main():
    xw = pd.read_csv(ROOT / "data" / "v2" / "noc_crosswalk.csv")
    xw = xw.set_index(["year", "noc"])
    years = sorted(int(p.name[:4]) for p in RES.glob("*_summer_summary.json"))
    games, ctry, cells = [], [], []
    for y in years:
        s = json.loads((RES / f"{y}_summer_summary.json").read_text())
        row = {"year": y, "nocs_medalling": s["nocs"], "medals": s["medals"]}
        for layer in ("L1_access", "L2_delegation"):
            L = s["layers"][layer]
            row[f"{layer}_deviance"] = len(L["discoveries_deviance_q<0.05"])
            row[f"{layer}_maxsurp"] = len(L["discoveries_maxsurp_q<0.05"])
            row[f"{layer}_max_rhat"] = L["max_rhat"]
            row[f"{layer}_min_ess"] = L["min_ess"]
        games.append(row)
        c = pd.read_csv(RES / f"{y}_summer_L2_delegation_countries.csv", index_col=0)
        c = c.dropna(subset=["p"])
        for noc, r in c.iterrows():
            pid, inc = _map(xw, y, noc)
            if inc:
                ctry.append({"year": y, "persist_id": pid, "noc": noc, "medals": r["medals"],
                             "q_maxsurp": r["q_maxsurp"], "q_deviance": r["q"]})
        k = pd.read_csv(RES / f"{y}_summer_L2_delegation_cells.csv")
        k = k[k["q_within_selected"] < Q]
        for _, r in k.iterrows():
            pid, inc = _map(xw, y, r["noc"])
            if inc:
                cells.append({"year": y, "persist_id": pid, "sport": r["sport"], "obs": r["obs"],
                              "expected": round(r["null_mean"], 2), "q": r["q_within_selected"]})

    g = pd.DataFrame(games)
    g.to_csv(RES / "persistence_games.csv", index=False)
    c = pd.DataFrame(ctry)
    piv = c.pivot_table(index="persist_id", columns="year", values="q_maxsurp", aggfunc="min")
    flagged = (piv < Q).sum(axis=1)
    tested = piv.notna().sum(axis=1)
    out = piv.copy()
    out["games_flagged"] = flagged
    out["games_tested"] = tested
    out = out.sort_values(["games_flagged", "games_tested"], ascending=False)
    out.round(4).to_csv(RES / "persistence_countries.csv")
    k = pd.DataFrame(cells)
    if len(k):
        kp = k.pivot_table(index=["persist_id", "sport"], columns="year", values="obs", aggfunc="sum")
        kp["games_flagged"] = kp.notna().sum(axis=1)
        kp = kp.sort_values("games_flagged", ascending=False)
        kp.to_csv(RES / "persistence_cells.csv")
    else:
        kp = pd.DataFrame()

    # heatmap: NOCs flagged at least once under the primary test
    h = piv.loc[flagged[flagged > 0].index]
    h = h.loc[out.index.intersection(h.index)]
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(1.0 + 0.7 * len(years), 0.32 * len(h) + 1.4))
    val = np.where(h.isna(), np.nan, -np.log10(h.clip(lower=1e-6)))
    im = ax.imshow(val, aspect="auto", cmap="Purples", vmin=0, vmax=4)
    for (i, j), q in np.ndenumerate(h.to_numpy()):
        if not np.isnan(q):
            ax.text(j, i, "●" if q < Q else "·", ha="center", va="center",
                    color="white" if q < 0.01 else "black", fontsize=9)
        else:
            ax.text(j, i, "–", ha="center", va="center", color="#999999", fontsize=8)
    ax.set_xticks(range(len(h.columns)), [str(y) for y in h.columns])
    ax.set_yticks(range(len(h)), h.index)
    ax.set_title("Specialization beyond entries (L2, max-surprisal)\n● q < 0.05   · tested, not flagged   – not tested")
    fig.colorbar(im, ax=ax, label="−log10 q", shrink=0.7)
    fig.tight_layout()
    fig.savefig(FIG / "persistence_heatmap.png", dpi=160)

    print(g.to_string(index=False))
    print("\nNOCs flagged in 2+ Games (primary test):")
    print(out[out["games_flagged"] >= 2][["games_flagged", "games_tested"]].to_string())
    if len(kp):
        print("\nCells flagged in 2+ Games:")
        print(kp[kp["games_flagged"] >= 2].to_string())


def _map(xw, y, noc):
    try:
        r = xw.loc[(y, noc)]
        return r["persist_id"], r["in_persistence"] == "Y"
    except KeyError:
        return noc, True


if __name__ == "__main__":
    sys.exit(main())
