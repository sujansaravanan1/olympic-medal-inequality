"""Exactness tests for the two newer targets:

  * cell caps (n_ij <= cap_ij) on the hypergeometric target, used by the capped L1/L2 nulls;
  * the binomial target pi(n) proportional to prod C(cap_ij, n_ij), i.e. medals drawn from
    entries without replacement, used by the event-level null.

Every feasible table is enumerated, the exact distribution is computed, and the chain's
long-run frequencies must match it. Also checks that grouped statistics equal statistics on the
summed table, and that max-flow starts respect caps."""
import numpy as np
import pytest
from scipy.special import gammaln

from olynull.exact import enumerate_tables
from olynull.sampler import FixedMarginSampler
from olynull.starts import independent_starts

MOVERS = {"short": dict(p_long=0.0), "long_only": dict(p_long=1.0), "mixed": dict(p_long=0.25)}

CASES = [
    ("caps_4x4", [3, 3, 2, 2], [3, 2, 3, 2],
     np.array([[1, 1, 0, 1], [1, 1, 1, 0], [0, 1, 1, 1], [1, 0, 1, 1]], bool),
     np.array([[2, 1, 0, 1], [1, 2, 2, 0], [0, 1, 1, 2], [1, 0, 2, 1]], np.int64),
     np.array([[1, 2, 1, 1], [3, 1, 1, 1], [1, 1, 2, 1], [1, 1, 1, 4]], float)),
    ("caps_5x5", [3, 2, 2, 2, 1], [2, 2, 3, 2, 1],
     np.array([[1, 1, 0, 1, 0], [0, 1, 1, 0, 1], [1, 0, 1, 1, 0],
               [1, 1, 0, 1, 1], [0, 1, 1, 0, 1]], bool),
     np.array([[2, 1, 0, 2, 0], [0, 1, 2, 0, 1], [1, 0, 2, 1, 0],
               [1, 2, 0, 1, 1], [0, 1, 1, 0, 1]], np.int64), None),
]


def log_target(t, mask, cap, w, target):
    if target == "binomial":
        return float(np.sum(np.where(mask, gammaln(cap + 1) - gammaln(t + 1) - gammaln(cap - t + 1), 0.0)))
    lw = np.log(np.where(mask, 1.0 if w is None else w, 1.0))
    return float(np.sum(np.where(mask, t * lw - gammaln(t + 1), 0.0)))


def exact(row, col, mask, cap, w, target):
    tabs = [t for t in enumerate_tables(np.asarray(row), np.asarray(col), mask) if np.all(t <= cap)]
    lp = np.array([log_target(t, mask, cap, w, target) for t in tabs])
    p = np.exp(lp - lp.max())
    return tabs, p / p.sum()


@pytest.mark.parametrize("name,row,col,mask,cap,w", CASES)
@pytest.mark.parametrize("target", ["hypergeometric", "binomial"])
@pytest.mark.parametrize("mover", list(MOVERS))
def test_capped_and_binomial_match_enumeration(name, row, col, mask, cap, w, target, mover):
    tabs, p = exact(row, col, mask, cap, w, target)
    assert len(tabs) > 3
    start = tabs[int(np.argmax(p))]
    s = FixedMarginSampler(start, mask=mask, weights=None if target == "binomial" else w,
                           target=target, cap=cap, **MOVERS[mover])
    res = s.run(3_000_000, thin=50, seed=3, record=True)
    keys = {t.tobytes(): i for i, t in enumerate(tabs)}
    counts = np.zeros(len(tabs))
    for snap in res.snaps:
        assert np.all(snap <= cap), "chain left the capped support"
        counts[keys[snap.tobytes()]] += 1
    tv = 0.5 * np.abs(counts / counts.sum() - p).sum()
    assert tv < 0.03, f"{name}/{target}/{mover}: TV {tv:.3f}"


def test_caps_change_the_distribution():
    """Sanity: with caps the support really is smaller than without."""
    name, row, col, mask, cap, w = CASES[0]
    all_t = enumerate_tables(np.asarray(row), np.asarray(col), mask)
    capped = [t for t in all_t if np.all(t <= cap)]
    assert 3 < len(capped) < len(all_t)


def test_grouped_statistics_equal_summed_table():
    """Statistics on grouped columns must equal those on the table with the columns summed."""
    rng = np.random.default_rng(0)
    obs = np.array([[1, 0, 2, 1], [0, 2, 1, 1], [2, 1, 0, 0]], np.int64)
    mask = np.ones_like(obs, bool)
    groups = np.array([0, 0, 1, 1])
    s = FixedMarginSampler(obs, mask=mask, groups=groups)
    summed = np.stack([obs[:, :2].sum(1), obs[:, 2:].sum(1)], 1)
    assert np.array_equal(s.gobs, summed)
    mu = np.full(summed.shape, summed.sum() / summed.size)
    r = s.run(20_000, thin=100, seed=1, logmu=np.log(mu), record=True)
    for d, snap in enumerate(r.snaps):
        agg = np.stack([snap[:, :2].sum(1), snap[:, 2:].sum(1)], 1)
        D = 2 * np.where(agg > 0, agg * (np.log(np.maximum(agg, 1)) - np.log(mu)), 0).sum(1)
        assert np.allclose(D, r.D[d])
    _ = rng


def test_maxflow_starts_respect_caps():
    name, row, col, mask, cap, w = CASES[1]
    tabs, _ = exact(row, col, mask, cap, w, "binomial")
    obs = tabs[0]
    for st in independent_starts(obs, mask, 6, seed=4, cellcap=cap):
        assert np.all(st <= cap)
        assert np.array_equal(st.sum(1), obs.sum(1)) and np.array_equal(st.sum(0), obs.sum(0))
