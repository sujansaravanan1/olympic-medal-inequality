"""Exact references used to validate the MCMC sampler.

1. Full enumeration of every feasible table for tiny margins, with exact target
   probabilities. Lets us check the chain's stationary distribution cell by cell.
2. An exact (non-MCMC) sampler for the special case with no structural zeros and
   unit weights: shuffle the medals. That is the multiple hypergeometric, which is
   exactly the MCMC target in that case, so the two must agree.
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln


def enumerate_tables(row: np.ndarray, col: np.ndarray, mask: np.ndarray) -> list[np.ndarray]:
    R, C = mask.shape
    out: list[np.ndarray] = []
    t = np.zeros((R, C), np.int64)

    def fill(i: int, j: int, colrem: np.ndarray, rowrem: int):
        if i == R:
            if not colrem.any():
                out.append(t.copy())
            return
        if j == C - 1:
            v = rowrem
            if v < 0 or v > colrem[j] or (v > 0 and not mask[i, j]):
                return
            t[i, j] = v
            colrem[j] -= v
            fill(i + 1, 0, colrem, row[i + 1] if i + 1 < R else 0)
            colrem[j] += v
            t[i, j] = 0
            return
        hi = min(rowrem, colrem[j]) if mask[i, j] else 0
        for v in range(hi + 1):
            t[i, j] = v
            colrem[j] -= v
            fill(i, j + 1, colrem, rowrem - v)
            colrem[j] += v
        t[i, j] = 0

    fill(0, 0, np.array(col, np.int64).copy(), int(row[0]))
    return out


def log_target(table: np.ndarray, weights: np.ndarray | None, uniform: bool) -> float:
    if uniform:
        return 0.0
    w = np.ones(table.shape) if weights is None else weights
    m = table > 0
    return float(np.sum(table[m] * np.log(w[m])) - np.sum(gammaln(table + 1.0)))


def exact_distribution(row, col, mask, weights=None, uniform=False):
    tabs = enumerate_tables(np.asarray(row), np.asarray(col), np.asarray(mask, bool))
    lp = np.array([log_target(t, weights, uniform) for t in tabs])
    p = np.exp(lp - lp.max())
    return tabs, p / p.sum()


def exact_hypergeometric(row: np.ndarray, col: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Shuffle medal labels: exact draw from the multiple hypergeometric with
    these margins (no structural zeros, unit weights)."""
    owners = np.repeat(np.arange(len(row)), row)
    rng.shuffle(owners)
    out = np.zeros((len(row), len(col)), np.int64)
    start = 0
    for j, cj in enumerate(col):
        np.add.at(out[:, j], owners[start:start + cj], 1)
        start += cj
    return out
