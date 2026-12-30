"""Exactness tests: the chain's stationary distribution must match brute-force
enumeration on tables small enough to list every feasible state."""
import numpy as np
import pytest

from olynull.exact import exact_distribution, exact_hypergeometric
from olynull.sampler import FixedMarginSampler


def empirical_tv(sampler, tabs, p, n_steps=3_000_000, thin=50, seed=1):
    res = sampler.run(n_steps, thin=thin, seed=seed, record=True)
    keys = {t.tobytes(): i for i, t in enumerate(tabs)}
    counts = np.zeros(len(tabs))
    for s in res.snaps:
        counts[keys[s.tobytes()]] += 1   # KeyError would mean an infeasible state
    freq = counts / counts.sum()
    return 0.5 * np.abs(freq - p).sum(), res


def feasible_start(tabs, p):
    return tabs[int(np.argmax(p))]


CASES = [
    # name, row, col, mask, weights
    ("full_3x3", [3, 2, 2], [2, 3, 2], np.ones((3, 3), bool), None),
    ("zero_diag_3x3", [2, 2, 2], [2, 2, 2], ~np.eye(3, dtype=bool), None),
    ("sparse_4x4_weighted", [3, 2, 2, 1], [2, 3, 1, 2],
     np.array([[1, 1, 0, 1], [0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 1, 0]], bool),
     np.array([[1, 3, 1, 2], [1, 1, 4, 1], [2, 1, 1, 1], [1, 5, 1, 1]], float)),
]


def band_mask(n):
    """Only cells (i, i) and (i, i+1 mod n) allowed: the bipartite graph of
    allowed cells is a single cycle of length 2n, so the ONLY move is the full
    n-cycle. Every short cycle (k < n) is impossible."""
    m = np.zeros((n, n), bool)
    for i in range(n):
        m[i, i] = m[i, (i + 1) % n] = True
    return m


CASES.append(("sparse_5x5_weighted", [3, 2, 2, 2, 1], [2, 2, 3, 2, 1],
              np.array([[1, 1, 0, 1, 0], [0, 1, 1, 0, 1], [1, 0, 1, 1, 0],
                        [1, 1, 0, 1, 1], [0, 1, 1, 0, 1]], bool),
              np.array([[2, 1, 1, 3, 1], [1, 1, 2, 1, 4], [1, 1, 1, 2, 1],
                        [3, 1, 1, 1, 2], [1, 2, 1, 1, 1]], float)))
CASES.append(("band_6x6_long_only", [3] * 6, [3] * 6, band_mask(6),
              np.array([[2, 1, 1, 1, 1, 1]] * 6, float) + np.eye(6)))

MOVERS = {"short": dict(p_long=0.0), "long_only": dict(p_long=1.0), "mixed": dict(p_long=0.25)}


@pytest.mark.parametrize("name,row,col,mask,w", CASES)
@pytest.mark.parametrize("target", ["hypergeometric", "uniform"])
@pytest.mark.parametrize("mover", list(MOVERS))
def test_stationary_matches_enumeration(name, row, col, mask, w, target, mover):
    if name.startswith("band") and mover == "short":
        pytest.skip("short cycles cannot move on the band table (tested separately)")
    tabs, p = exact_distribution(row, col, mask, weights=w, uniform=(target == "uniform"))
    assert len(tabs) > 2
    start = feasible_start(tabs, p)
    s = FixedMarginSampler(start, mask=mask, weights=w, target=target, **MOVERS[mover])
    tv, res = empirical_tv(s, tabs, p)
    assert tv < 0.03, f"{name}/{target}/{mover}: TV distance {tv:.3f}"


def test_only_long_cycles_connect_the_band_table():
    """On the band table, k = 2, 3, 4 cycles never move; the long move reaches every state."""
    n = 6
    mask = band_mask(n)
    tabs, p = exact_distribution([3] * n, [3] * n, mask)
    assert len(tabs) == 4
    short = FixedMarginSampler(tabs[0], mask=mask, p_long=0.0)
    r = short.run(200_000, thin=10, record=True)
    assert len({t.tobytes() for t in r.snaps}) == 1
    long = FixedMarginSampler(tabs[0], mask=mask, p_long=0.25)
    r = long.run(200_000, thin=10, record=True)
    assert len({t.tobytes() for t in r.snaps}) == len(tabs)
    assert r.long_mean_len == n


def test_independent_starts_are_valid_and_spread_out():
    from olynull.starts import independent_starts
    rng = np.random.default_rng(4)
    mask = rng.random((25, 10)) < 0.45
    mask[:, 0] = True
    obs = np.where(mask, rng.poisson(1.2, mask.shape), 0)
    starts = independent_starts(obs, mask, 4, seed=2)
    for t in starts:
        assert (t.sum(1) == obs.sum(1)).all() and (t.sum(0) == obs.sum(0)).all()
        assert (t[~mask] == 0).all() and (t >= 0).all()
    assert len({t.tobytes() for t in starts}) == 4
    assert all(np.abs(t - obs).sum() > obs.sum() / 2 for t in starts)


def test_two_by_two_swaps_are_not_a_markov_basis_with_structural_zeros():
    """With zeros on the diagonal of a 3x3, no 2x2 submatrix avoids the zeros,
    so swap-only chains never move. 3-cycles fix it."""
    mask = ~np.eye(3, dtype=bool)
    tabs, p = exact_distribution([2, 2, 2], [2, 2, 2], mask)
    start = tabs[0]
    stuck = FixedMarginSampler(start, mask=mask, ks=(2,), kprobs=(1.0,), p_long=0.0)
    r = stuck.run(50_000, thin=10, record=True)
    assert len({s.tobytes() for s in r.snaps}) == 1
    good = FixedMarginSampler(start, mask=mask, ks=(2, 3), kprobs=(0.5, 0.5), p_long=0.0)
    r = good.run(50_000, thin=10, record=True)
    assert len({s.tobytes() for s in r.snaps}) == len(tabs)


def test_margins_and_zeros_preserved():
    rng = np.random.default_rng(0)
    mask = rng.random((30, 12)) < 0.4
    mask[:, 0] = True
    obs = np.where(mask, rng.poisson(1.5, mask.shape), 0)
    s = FixedMarginSampler(obs, mask=mask, weights=rng.gamma(2, 1, mask.shape))
    r = s.run(200_000, thin=1000, record=True)
    for t in r.snaps:
        assert (t.sum(1) == obs.sum(1)).all() and (t.sum(0) == obs.sum(0)).all()
        assert (t[~mask] == 0).all() and (t >= 0).all()


def test_mcmc_matches_exact_shuffle_sampler():
    """No zeros, unit weights: compare cell means and variances to exact draws."""
    rng = np.random.default_rng(3)
    row = np.array([12, 7, 5, 3, 2, 1])
    col = np.array([9, 8, 6, 4, 3])
    exact = np.array([exact_hypergeometric(row, col, rng) for _ in range(20_000)])
    s = FixedMarginSampler(exact[0])
    r = s.run(4_000_000, thin=200, seed=5, record=True)
    m_ex, m_mc = exact.mean(0), r.snaps.mean(0)
    se = exact.std(0) / np.sqrt(len(exact)) + r.snaps.std(0) / np.sqrt(len(r.snaps) / 5)
    assert np.all(np.abs(m_ex - m_mc) < 4 * se + 1e-9)
    assert np.allclose(exact.var(0), r.snaps.var(0), rtol=0.1, atol=0.02)
