"""Extra MCMC output the paper figures need that run_analysis.py does not save:
chain traces from both kinds of start, per-NOC null draws, and per-group p-values.
Writes results/v2/figure_data_2020.npz. Takes about 3 minutes."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from olynull.data import build_edition_v2, load_v2, medalling  # noqa: E402
from olynull.sampler import FixedMarginSampler  # noqa: E402
from olynull.starts import independent_starts  # noqa: E402
from olynull.stats import concentration_test  # noqa: E402


def group_p(stat, obs, idx):
    x = stat[idx]
    S = x.shape[0] * x.shape[1]
    return (1 + (x >= obs[None, None, :] - 1e-9).sum(axis=(0, 1))) / (1 + S)


def main(seed=11):
    ed = medalling(build_edition_v2(2020, load_v2()))
    out = {"nocs": np.array(ed.nocs), "sports": np.array(ed.sports)}
    for name, w in [("L1", None), ("L2", ed.entries)]:
        s = FixedMarginSampler(ed.medals, mask=ed.mask, weights=w)
        A = s.dispersed_starts(2, 3_000_000, seed=seed)
        B = independent_starts(ed.medals, ed.mask, 2, seed=seed + 1)
        r = concentration_test(s, ed.nocs, ed.sports, burn=1_000_000, steps=40_000_000,
                               thin=2_000, seed=seed, starts=A + B)
        c = r.countries
        out[f"{name}_burn"] = r.burn_traces                     # chains x 2001, total deviance
        out[f"{name}_burn_step"] = np.array(1_000_000 // 2000)
        out[f"{name}_Z"] = r.main_Z.astype(np.float32)          # chains x draws x R
        out[f"{name}_Zobs"] = c["maxsurp_obs"].to_numpy()
        out[f"{name}_tested"] = c["p"].notna().to_numpy()
        out[f"{name}_pA"] = group_p(r.main_traces, c["D_obs"].to_numpy(), [0, 1])
        out[f"{name}_pB"] = group_p(r.main_traces, c["D_obs"].to_numpy(), [2, 3])
        out[f"{name}_zA"] = group_p(r.main_Z, c["maxsurp_obs"].to_numpy(), [0, 1])
        out[f"{name}_zB"] = group_p(r.main_Z, c["maxsurp_obs"].to_numpy(), [2, 3])
        print(name, "done", flush=True)
    np.savez_compressed(ROOT / "results" / "v2" / "figure_data_2020.npz", **out)


if __name__ == "__main__":
    main()
