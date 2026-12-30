"""Concentration test: given each NOC's medal total, is its spread across sports
extreme relative to the fixed-margin null? Plus Benjamini-Hochberg."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .diagnostics import burnin_curve, ess, rhat
from .sampler import FixedMarginSampler, g_stat, ipf_mean, max_surprisal_stat


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """BH q-values (step-up FDR control). NaNs stay NaN and are not counted."""
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    m = len(pv)
    if m == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


@dataclass
class ConcentrationResult:
    countries: pd.DataFrame          # per NOC: N, D_obs, p, q, rhat, ess
    cells: pd.DataFrame              # per NOC x sport: obs, null mean/sd, z, p_hi, p_lo
    burn_traces: np.ndarray          # chains x draws, total D during burn-in
    main_traces: np.ndarray          # chains x draws x R
    main_Z: np.ndarray | None = None  # chains x draws x R, max-surprisal
    burnin: list = field(default_factory=list)
    accept_rate: float = 0.0
    valid_rate: float = 0.0
    settings: dict = field(default_factory=dict)


def concentration_test(sampler: FixedMarginSampler, nocs: list[str], sports: list[str],
                       n_chains: int = 4, burn: int = 2_000_000, steps: int = 20_000_000,
                       thin: int = 1_000, scramble: int = 5_000_000,
                       min_total: int = 3, seed: int = 0,
                       starts: list[np.ndarray] | None = None,
                       mu_ref: np.ndarray | None = None) -> ConcentrationResult:
    obs = sampler.gobs             # table the statistics are computed on (columns grouped if set)
    gmask = sampler.gmask
    R, C = obs.shape

    # 1. Reference mean: IPF fit of the log-linear null (deterministic), unless given.
    if mu_ref is not None:
        mu = np.asarray(mu_ref, float)
    else:
        w = np.where(sampler.mask, np.exp(np.where(sampler.mask, sampler.logw, 0.0)), 0.0)
        mu = ipf_mean(sampler.obs, sampler.mask, None if sampler.uniform else w)
    logmu = np.where(mu > 0, np.log(np.where(mu > 0, mu, 1.0)), 0.0)
    D_obs = g_stat(obs, logmu)
    Z_obs = max_surprisal_stat(obs, mu, gmask)

    # 2. Dispersed starts, recorded burn-in, then the main run per chain.
    if starts is None:
        starts = sampler.dispersed_starts(n_chains, scramble, seed=seed + 202)
    n_chains = len(starts)
    burn_tr, main = [], []
    for c, st in enumerate(starts):
        b = sampler.run(burn, thin=max(burn // 2000, 1), seed=seed + 1000 + c, start=st, logmu=logmu)
        burn_tr.append(np.concatenate([[g_stat(sampler.group_sum(st), logmu).sum()], b.D.sum(axis=1)]))
        m = sampler.run(steps, thin=thin, seed=seed + 2000 + c, start=b.final, logmu=logmu)
        main.append(m)

    D = np.stack([m.D for m in main])                 # chains x draws x R
    S = D.shape[0] * D.shape[1]
    exceed = (D >= D_obs[None, None, :] - 1e-9).sum(axis=(0, 1))
    p = (1 + exceed) / (1 + S)
    Z = np.stack([m.Z for m in main])
    pz = (1 + (Z >= Z_obs[None, None, :] - 1e-9).sum(axis=(0, 1))) / (1 + S)

    N = obs.sum(axis=1)
    tested = N >= min_total
    rh = np.array([max(rhat(D[:, :, i]), rhat(Z[:, :, i])) if tested[i] else np.nan for i in range(R)])
    es = np.array([min(ess(D[:, :, i]), ess(Z[:, :, i])) if tested[i] else np.nan for i in range(R)])
    pv = np.where(tested, p, np.nan)
    pzv = np.where(tested, pz, np.nan)
    countries = pd.DataFrame({
        "noc": nocs, "medals": N, "sports_entered": gmask.sum(1),
        "sports_medalled": (obs > 0).sum(1), "D_obs": D_obs,
        "D_null_mean": D.mean(axis=(0, 1)), "p": pv, "q": benjamini_hochberg(pv),
        "maxsurp_obs": Z_obs, "p_maxsurp": pzv, "q_maxsurp": benjamini_hochberg(pzv),
        "rhat": rh, "ess": es,
    }).set_index("noc")

    s1 = sum(m.s1 for m in main)
    s2 = sum(m.s2 for m in main)
    hi = sum(m.hi for m in main)
    lo = sum(m.lo for m in main)
    mean = s1 / S
    sd = np.sqrt(np.maximum(s2 / S - mean ** 2, 0))
    ii, jj = np.nonzero(gmask)
    cells = pd.DataFrame({
        "noc": np.array(nocs)[ii], "sport": np.array(sports)[jj], "obs": obs[ii, jj],
        "null_mean": mean[ii, jj], "null_sd": sd[ii, jj],
        "p_hi": (1 + hi[ii, jj]) / (1 + S), "p_lo": (1 + lo[ii, jj]) / (1 + S),
    })
    cells["surplus"] = cells["obs"] - cells["null_mean"]
    cells["z"] = cells["surplus"] / cells["null_sd"].where(cells["null_sd"] > 0)
    cells["q_hi"] = benjamini_hochberg(cells["p_hi"].to_numpy())
    # Hierarchical FDR (Benjamini and Bogomolov 2014): select NOCs at the country
    # level, then BH within each selected NOC's sports, inflated by m / R. With
    # ~2000 cells, a global BH needs Monte Carlo p-values below ~1e-5; the
    # two-stage procedure needs ~1e-3 and controls the average FDR over selected NOCs.
    sel = countries.index[(countries["q"] < 0.05) | (countries["q_maxsurp"] < 0.05)]
    m_tested = int(tested.sum())
    cells["q_within_selected"] = np.nan
    for noc in sel:
        k = cells.index[cells["noc"] == noc]
        qw = benjamini_hochberg(cells.loc[k, "p_hi"].to_numpy())
        cells.loc[k, "q_within_selected"] = np.minimum(qw * m_tested / len(sel), 1.0)

    total_burn = np.stack(burn_tr)
    return ConcentrationResult(
        countries=countries, cells=cells, burn_traces=total_burn, main_traces=D, main_Z=Z,
        burnin=burnin_curve(total_burn),
        accept_rate=float(np.mean([m.accept_rate for m in main])),
        valid_rate=float(np.mean([m.valid_rate for m in main])),
        settings=dict(n_chains=n_chains, burn=burn, steps=steps, thin=thin, scramble=scramble,
                      seed=seed, ks=sampler.ks, kprobs=sampler.kprobs,
                      target="uniform" if sampler.uniform else "hypergeometric",
                      total_rhat=rhat(D.sum(axis=2)), total_ess=ess(D.sum(axis=2))),
    )
