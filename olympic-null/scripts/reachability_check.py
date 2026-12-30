"""Do chains started from tables built WITHOUT the moves agree with chains started
from scrambles of the observed table?

Group A: observed table + scrambles of it (reachable from the observed table by construction).
Group B: random vertex tables built by max-flow (independent of the moves).

Reports, per layer: R-hat across all chains, R-hat within each group, and the
largest difference in per-NOC p-values computed from each group alone.
Usage: python scripts/reachability_check.py --year 2020 [--ks 2,3,4]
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
from olynull.diagnostics import rhat  # noqa: E402
from olynull.sampler import FixedMarginSampler  # noqa: E402
from olynull.starts import independent_starts  # noqa: E402
from olynull.stats import concentration_test  # noqa: E402


def group_p(stat, obs_stat, idx):
    x = stat[idx]
    S = x.shape[0] * x.shape[1]
    return (1 + (x >= obs_stat[None, None, :] - 1e-9).sum(axis=(0, 1))) / (1 + S)


def run(year, ks, kprobs, n_per_group, burn, steps, thin, seed, mover="cycles"):
    ed = medalling(build_edition_v2(year, load_v2()))
    out = {"year": year, "ks": ks, "mover": mover}
    for name, w in [("L1_access", None), ("L2_delegation", ed.entries)]:
        s = FixedMarginSampler(ed.medals, mask=ed.mask, weights=w, ks=ks, kprobs=kprobs,
                               p_long=0.25 if mover == "long" else 0.0)
        A = s.dispersed_starts(n_per_group, 3_000_000, seed=seed)
        B = independent_starts(ed.medals, ed.mask, n_per_group, seed=seed + 1)
        r = concentration_test(s, ed.nocs, ed.sports, burn=burn, steps=steps, thin=thin,
                               seed=seed, starts=A + B)
        c = r.countries
        tested = c["p"].notna().to_numpy()
        D, Z = r.main_traces, r.main_Z
        ga, gb = list(range(n_per_group)), list(range(n_per_group, 2 * n_per_group))
        Dobs, Zobs = c["D_obs"].to_numpy(), c["maxsurp_obs"].to_numpy()
        pa, pb = group_p(D, Dobs, ga), group_p(D, Dobs, gb)
        za, zb = group_p(Z, Zobs, ga), group_p(Z, Zobs, gb)
        rh_all = np.array([rhat(D[:, :, i]) for i in np.where(tested)[0]])
        rh_a = np.array([rhat(D[ga][:, :, i]) for i in np.where(tested)[0]])
        rh_b = np.array([rhat(D[gb][:, :, i]) for i in np.where(tested)[0]])
        dp = np.abs(pa - pb)[tested]
        dz = np.abs(za - zb)[tested]
        worst = np.array(ed.nocs)[tested][np.argsort(-dp)[:3]].tolist()
        out[name] = {
            "accept_rate": round(r.accept_rate, 4),
            "max_rhat_all_chains": round(float(np.nanmax(rh_all)), 4),
            "max_rhat_groupA": round(float(np.nanmax(rh_a)), 4),
            "max_rhat_groupB": round(float(np.nanmax(rh_b)), 4),
            "total_deviance_rhat": round(float(rhat(D.sum(axis=2))), 4),
            "max_abs_p_diff_deviance": round(float(dp.max()), 4),
            "max_abs_p_diff_maxsurp": round(float(dz.max()), 4),
            "worst_nocs": worst,
            "discoveries_A": sorted(np.array(ed.nocs)[tested][_bh(pa[tested]) < 0.05].tolist()),
            "discoveries_B": sorted(np.array(ed.nocs)[tested][_bh(pb[tested]) < 0.05].tolist()),
            "burnin_rhat_curve": [(f, round(v, 4)) for f, v in r.burnin],
        }
    return out


def _bh(p):
    from olynull.stats import benjamini_hochberg
    return benjamini_hochberg(p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2020)
    ap.add_argument("--ks", default="2,3,4")
    ap.add_argument("--kprobs", default="0.6,0.25,0.15")
    ap.add_argument("--mover", default="cycles", choices=["cycles", "long"])
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--burn", type=int, default=4_000_000)
    ap.add_argument("--steps", type=int, default=10_000_000)
    ap.add_argument("--thin", type=int, default=1_000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ks = tuple(int(k) for k in a.ks.split(","))
    kp = tuple(float(k) for k in a.kprobs.split(","))
    res = run(a.year, ks, kp, a.chains, a.burn, a.steps, a.thin, a.seed, a.mover)
    txt = json.dumps(res, indent=2)
    print(txt)
    if a.out:
        Path(a.out).write_text(txt)
