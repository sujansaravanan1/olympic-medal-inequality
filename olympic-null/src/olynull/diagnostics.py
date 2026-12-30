"""Convergence diagnostics: rank-normalized split R-hat and bulk ESS
(Vehtari, Gelman, Simpson, Carpenter, Buerkner 2021), implemented directly so
the numbers in the paper are traceable to ~60 lines of code."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm, rankdata


def _split(x: np.ndarray) -> np.ndarray:
    x = np.atleast_2d(x)
    h = x.shape[1] // 2
    return np.concatenate([x[:, :h], x[:, -h:]], axis=0)


def _rank_normalize(x: np.ndarray) -> np.ndarray:
    r = rankdata(x, method="average").reshape(x.shape)
    return norm.ppf((r - 3 / 8) / (x.size + 1 / 4))


def _rhat_basic(x: np.ndarray) -> float:
    m, n = x.shape
    if np.allclose(x, x.flat[0]):
        return np.nan
    W = x.var(axis=1, ddof=1).mean()
    B = n * x.mean(axis=1).var(ddof=1)
    var_plus = (n - 1) / n * W + B / n
    return float(np.sqrt(var_plus / W)) if W > 0 else np.inf


def rhat(x: np.ndarray) -> float:
    """x: chains x draws. Max of bulk and folded rank-normalized split R-hat."""
    xs = _split(np.asarray(x, float))
    bulk = _rhat_basic(_rank_normalize(xs))
    folded = _rhat_basic(_rank_normalize(np.abs(xs - np.median(xs))))
    return float(np.nanmax([bulk, folded])) if not (np.isnan(bulk) and np.isnan(folded)) else np.nan


def _autocov(x: np.ndarray) -> np.ndarray:
    n = len(x)
    f = np.fft.rfft(x - x.mean(), n=2 * n)
    ac = np.fft.irfft(f * np.conjugate(f))[:n]
    return ac / n


def ess(x: np.ndarray) -> float:
    """Bulk ESS with Geyer's initial monotone sequence over split chains."""
    xs = _rank_normalize(_split(np.asarray(x, float)))
    m, n = xs.shape
    if np.allclose(xs, xs.flat[0]):
        return np.nan
    acov = np.array([_autocov(c) for c in xs])
    chain_var = acov[:, 0] * n / (n - 1)
    W = chain_var.mean()
    var_plus = W * (n - 1) / n + (xs.mean(axis=1).var(ddof=1) if m > 1 else 0.0)
    rho = 1 - (W - acov.mean(axis=0)) / var_plus
    rho[0] = 1.0
    # Geyer initial positive + monotone sequence on pair sums
    t, total, prev = 0, 0.0, np.inf
    while t + 1 < n:
        pair = rho[t] + rho[t + 1]
        if pair < 0:
            break
        pair = min(pair, prev)
        total += pair
        prev = pair
        t += 2
    tau = -1 + 2 * total
    return float(m * n / max(tau, 1.0 / np.log10(m * n)))


def autocorr(x: np.ndarray, max_lag: int = 50) -> np.ndarray:
    ac = _autocov(np.asarray(x, float))
    return ac[: max_lag + 1] / ac[0] if ac[0] > 0 else np.full(max_lag + 1, np.nan)


def burnin_curve(traces: np.ndarray, fractions=(0, .0005, .001, .002, .005, .01, .02, .05, .1, .2, .5)) -> list[tuple[float, float]]:
    """R-hat of the remaining draws after discarding each fraction of the start.
    traces: chains x draws (recorded from dispersed starts, before any burn-in).
    Used to *justify* burn-in: pick the smallest discard where R-hat < 1.01."""
    out = []
    n = traces.shape[1]
    for f in fractions:
        b = int(f * n)
        out.append((float(f), rhat(traces[:, b:])))
    return out
