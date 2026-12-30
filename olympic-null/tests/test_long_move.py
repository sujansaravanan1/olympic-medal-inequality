"""Exact check of the long-cycle Hastings ratio.

For a table x, enumerate every random-walk path the long move can take, with its
exact probability, and sum them into q(x -> y) for every table y the move can
produce. Then for every such pair, the kernel's own log ratio must equal
    log pi(y) + log q(y -> x) - log pi(x) - log q(x -> y).
This tests the derivation directly, with no Monte Carlo noise, on tables chosen
so that the proposal is strongly asymmetric.
"""
from collections import defaultdict

import numpy as np
import pytest

from olynull.exact import enumerate_tables, log_target
from olynull.sampler import _long_log_ratio


def walk_probabilities(n, mask, kmax):
    """{(cycle cells) -> exact proposal probability} for the long move from table n."""
    R, C = n.shape
    occ = [(i, j) for i in range(R) for j in range(C) if n[i, j] > 0]
    P = len(occ)
    out = defaultdict(float)

    def step(rows, cols, prob):
        r, c1 = rows[-1], cols[0]
        allowed = [c for c in range(C) if mask[r, c] and c != cols[-1]]
        for c in allowed:
            p1 = prob / len(allowed)
            if c == c1:
                if len(rows) >= 2:
                    out[(tuple(rows), tuple(cols))] += p1
                continue
            if c in cols or len(rows) + 1 > kmax - 0 or len(rows) >= kmax:
                continue
            cand = [i for i in range(R) if n[i, c] > 0 and i != r]
            for r2 in cand:
                if r2 in rows:
                    continue
                step(rows + [r2], cols + [c], p1 / len(cand))

    for (i, j) in occ:
        step([i], [j], 1.0 / P)
    return out


def apply(n, rows, cols):
    m = n.copy()
    k = len(rows)
    for t in range(k):
        m[rows[t], cols[t]] -= 1
        m[rows[t], cols[(t + 1) % k]] += 1
    return m


def q_to(n, mask, kmax):
    """{target table bytes -> (table, total probability, one cycle)}"""
    res = {}
    for (rows, cols), p in walk_probabilities(n, mask, kmax).items():
        y = apply(n, rows, cols)
        key = y.tobytes()
        if key in res:
            res[key] = (y, res[key][1] + p, res[key][2])
        else:
            res[key] = (y, p, (rows, cols))
    return res


CASES = [
    # uneven column occupancy, and P changes on many moves
    ("uneven_4x4", [4, 1, 1, 2], [3, 3, 1, 1],
     np.array([[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1]], bool),
     np.array([[1, 2, 1, 3], [2, 1, 1, 1], [1, 1, 4, 1], [1, 1, 1, 2]], float)),
    ("sparse_5x5", [3, 2, 2, 2, 1], [2, 2, 3, 2, 1],
     np.array([[1, 1, 0, 1, 0], [0, 1, 1, 0, 1], [1, 0, 1, 1, 0],
               [1, 1, 0, 1, 1], [0, 1, 1, 0, 1]], bool), None),
]


@pytest.mark.parametrize("name,row,col,mask,w", CASES)
@pytest.mark.parametrize("uniform", [False, True])
def test_long_move_detailed_balance_exact(name, row, col, mask, w, uniform):
    row, col = np.array(row), np.array(col)
    R, C = mask.shape
    kmax = min(R, C)
    W = np.ones(mask.shape) if w is None else w
    logw = np.where(mask, np.log(W), -np.inf)
    tabs = enumerate_tables(row, col, mask)
    assert len(tabs) > 5
    checked = 0
    for x in tabs:
        qx = q_to(x, mask, kmax)
        for key, (y, p_xy, (rows, cols)) in qx.items():
            if key == x.tobytes():
                continue          # a cycle that maps x to itself cannot happen (all cells change)
            p_yx = q_to(y, mask, kmax)[x.tobytes()][1]
            exact = (log_target(y, W, uniform) + np.log(p_yx)
                     - log_target(x, W, uniform) - np.log(p_xy))
            la, _ = _long_log_ratio(x.astype(np.int64), np.array(rows, np.int64),
                                    np.array(cols, np.int64), len(rows), logw, uniform,
                                    int((x > 0).sum()),
                                    np.full(x.shape, 1 << 40, np.int64), False)
            assert la == pytest.approx(exact, abs=1e-9), (name, x, y)
            checked += 1
    assert checked > 20


def test_one_target_is_reached_by_a_single_cycle():
    """The ratio above uses one cycle per (x, y) pair. That is valid only if no two
    different cycles map x to the same y; check it on the test tables."""
    for _, row, col, mask, _ in CASES:
        for x in enumerate_tables(np.array(row), np.array(col), mask):
            seen = defaultdict(set)
            for (rows, cols) in walk_probabilities(x, mask, min(mask.shape)):
                y = apply(x, rows, cols)
                k = len(rows)
                cells = frozenset([(rows[t], cols[t], -1) for t in range(k)]
                                  + [(rows[t], cols[(t + 1) % k], 1) for t in range(k)])
                seen[y.tobytes()].add(cells)
            assert all(len(v) == 1 for v in seen.values())
