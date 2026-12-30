"""End-to-end analysis for one Games: decomposition of totals + layered
concentration tests + diagnostics + figures.

Usage: python scripts/run_analysis.py --year 2020 --season Summer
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

from olynull import plots  # noqa: E402
from olynull.data import build_edition_v2, load_covariates, load_v2, medalling  # noqa: E402
from olynull.starts import independent_starts  # noqa: E402
from olynull.nulls import decompose  # noqa: E402
from olynull.sampler import FixedMarginSampler  # noqa: E402
from olynull.stats import concentration_test  # noqa: E402

# L1: given totals and which sports each NOC entered (structural zeros only)
# L2: + how many entries each NOC had in each sport (weights)
LAYERS = {"L1_access": dict(weights=False), "L2_delegation": dict(weights=True)}


def run(year: int, season: str, chains: int, burn: int, steps: int, thin: int, seed: int) -> dict:
    t0 = time.time()
    res_dir, fig_dir = ROOT / "results" / "v2", ROOT / "figures" / "v2"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{year}_{season.lower()}"

    full = build_edition_v2(year, load_v2(), season)    # all NOCs: the totals layer needs them
    ed = medalling(full)                                  # medal winners only: the sampler
    cov = load_covariates(full.nocs, year, season)
    tot, glm = decompose(full, cov)
    tot.round(4).to_csv(res_dir / f"{tag}_decomposition.csv")
    (res_dir / f"{tag}_glm.txt").write_text(glm.summary().as_text())
    plots.decomposition_bars(tot).savefig(fig_dir / f"{tag}_decomposition.png", dpi=160)

    summary = {"year": year, "season": season, "nocs_entered": len(full.nocs),
               "nocs": len(ed.nocs), "sports": len(ed.sports),
               "medals": int(ed.medals.sum()), "entry_units": int(ed.entries.sum()),
               "structural_zero_share": round(float(1 - ed.mask.mean()), 3),
               "glm_dispersion": round(float(glm.scale), 3), "layers": {}}

    for name, cfg in LAYERS.items():
        s = FixedMarginSampler(ed.medals, mask=ed.mask, weights=ed.entries if cfg["weights"] else None)
        # half the chains start from scrambles of the observed table, half from
        # tables built by max-flow without the moves (reachability check built in)
        A = s.dispersed_starts(chains - chains // 2, 3_000_000, seed=seed + 202)
        B = independent_starts(ed.medals, ed.mask, chains // 2, seed=seed + 303)
        r = concentration_test(s, ed.nocs, ed.sports, burn=burn, steps=steps,
                               thin=thin, seed=seed, starts=A + B)
        r.countries.round(6).to_csv(res_dir / f"{tag}_{name}_countries.csv")
        r.cells.round(6).to_csv(res_dir / f"{tag}_{name}_cells.csv", index=False)
        c = r.countries.dropna(subset=["p"])
        summary["layers"][name] = {
            "accept_rate": round(r.accept_rate, 4), "feasible_proposal_rate": round(r.valid_rate, 4),
            "chains_from_observed": len(A), "chains_from_maxflow": len(B),
            "nocs_tested": int(len(c)), "max_rhat": round(float(c["rhat"].max()), 5),
            "min_ess": round(float(c["ess"].min()), 1), "total_rhat": round(r.settings["total_rhat"], 5),
            "burnin_rhat_curve": [(f, round(v, 4)) for f, v in r.burnin],
            "discoveries_deviance_q<0.05": c.index[c["q"] < 0.05].tolist(),
            "discoveries_maxsurp_q<0.05": c.index[c["q_maxsurp"] < 0.05].tolist(),
            "cells_hierarchical_q<0.05": r.cells.loc[r.cells["q_within_selected"] < 0.05,
                                                     ["noc", "sport", "obs", "null_mean"]]
                                         .round(2).to_dict(orient="records"),
            "settings": {k: (list(v) if isinstance(v, tuple) else v) for k, v in r.settings.items()
                         if k not in ("total_rhat", "total_ess")},
        }
        show = c.sort_values("medals", ascending=False).index[:4].tolist()
        plots.burnin_traces(r.burn_traces, max(burn // 2000, 1)).savefig(
            fig_dir / f"{tag}_{name}_burnin.png", dpi=160)
        plots.main_traces(r.main_traces, ed.nocs, show).savefig(fig_dir / f"{tag}_{name}_traces.png", dpi=160)
        plots.null_vs_observed(r.main_traces, r.countries["D_obs"], ed.nocs,
                               c.sort_values("p").index[:5].tolist()).savefig(
            fig_dir / f"{tag}_{name}_null_vs_obs.png", dpi=160)

    summary["seconds"] = round(time.time() - t0, 1)
    (res_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2020)
    ap.add_argument("--season", default="Summer")
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--burn", type=int, default=2_000_000)
    ap.add_argument("--steps", type=int, default=200_000_000)
    ap.add_argument("--thin", type=int, default=5_000)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    s = run(a.year, a.season, a.chains, a.burn, a.steps, a.thin, a.seed)
    print(json.dumps({k: v for k, v in s.items() if k != "layers"}, indent=2))
    for k, v in s["layers"].items():
        print(k, {kk: v[kk] for kk in ("max_rhat", "min_ess", "discoveries_deviance_q<0.05",
                                    "discoveries_maxsurp_q<0.05")})
