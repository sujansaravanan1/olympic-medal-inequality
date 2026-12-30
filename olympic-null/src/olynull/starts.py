"""Starting tables built WITHOUT the MCMC moves.

Why: chains started from scrambles of the observed table all live, by
construction, in the set of tables the moves can reach from the observed table.
Agreement among them says nothing about whether the moves reach the whole
space. Starts built independently of the moves can land anywhere in the space;
if chains from them agree with chains from the observed table, the "same
reachable region" objection is answered empirically.

Method: fill cells one at a time in random order. For each cell, the set of
values that still allow the rest of the table to be completed is an integer
interval [lo, hi] (the feasible set is a transportation polytope, whose
constraint matrix is totally unimodular, so every integer in the projected
interval is attainable). lo and hi are found exactly with max-flow, and the cell
is set to lo or hi at random. Picking endpoints drives the table toward a
vertex of the polytope, i.e. as far as possible from the observed table.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow

BIG = 1 << 30


def _max_flow(row: np.ndarray, col: np.ndarray, cap: np.ndarray) -> int:
    """Max flow source -> rows -> allowed cells (capacity cap_ij) -> cols -> sink."""
    R, C = cap.shape
    s, t = R + C, R + C + 1
    ii, jj = np.nonzero(cap > 0)
    src = np.concatenate([np.full(R, s), ii, R + np.arange(C)])
    dst = np.concatenate([np.arange(R), R + jj, np.full(C, t)])
    w = np.concatenate([row, cap[ii, jj], col]).astype(np.int32)
    keep = w > 0
    g = csr_matrix((w[keep], (src[keep], dst[keep])), shape=(R + C + 2, R + C + 2))
    return int(maximum_flow(g, s, t).flow_value)


def feasible(row, col, mask, cellcap=None) -> bool:
    cap = np.where(mask, BIG if cellcap is None else cellcap, 0).astype(np.int64)
    cap = np.minimum(cap, np.minimum.outer(row, col))
    return _max_flow(row, col, cap) == row.sum() == col.sum()


def _cell_range(row, col, cap, i, j):
    """Feasible [lo, hi] for cell (i, j) given remaining margins and capacities."""
    need = int(row.sum())
    # hi: largest v such that fixing n_ij = v leaves a completable table.
    a, b = 0, int(min(row[i], col[j], cap[i, j]))
    c2 = cap.copy()
    c2[i, j] = 0

    def ok(v):
        r2, k2 = row.copy(), col.copy()
        r2[i] -= v
        k2[j] -= v
        return _max_flow(r2, k2, c2) == need - v

    # lo: whatever cannot be routed through other cells must go through (i, j).
    lo = need - _max_flow(row, col, c2)
    hi_a, hi_b = lo, b
    if ok(hi_b):
        hi = hi_b
    else:
        while hi_b - hi_a > 1:
            mid = (hi_a + hi_b) // 2
            if ok(mid):
                hi_a = mid
            else:
                hi_b = mid
        hi = hi_a
    return lo, hi


def random_vertex_table(row: np.ndarray, col: np.ndarray, mask: np.ndarray,
                        rng: np.random.Generator, cellcap: np.ndarray | None = None) -> np.ndarray:
    row = np.asarray(row, np.int64).copy()
    col = np.asarray(col, np.int64).copy()
    if not feasible(row, col, mask, cellcap):
        raise ValueError("No table satisfies these margins and structural zeros")
    R, C = mask.shape
    out = np.zeros((R, C), np.int64)
    cap = np.where(mask, BIG if cellcap is None else cellcap, 0).astype(np.int64)
    cells = list(zip(*np.nonzero(mask)))
    rng.shuffle(cells)
    for i, j in cells:
        if row[i] == 0 or col[j] == 0:
            cap[i, j] = 0
            continue
        cap[i, j] = min(cap[i, j], row[i], col[j])
        lo, hi = _cell_range(row, col, cap, i, j)
        v = hi if rng.random() < 0.5 else lo
        out[i, j] = v
        row[i] -= v
        col[j] -= v
        cap[i, j] = 0
    assert row.sum() == 0 and col.sum() == 0
    return out


def independent_starts(observed: np.ndarray, mask: np.ndarray, n: int, seed: int = 0,
                       cellcap: np.ndarray | None = None) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    obs = np.asarray(observed)
    return [random_vertex_table(obs.sum(1), obs.sum(0), mask, rng, cellcap) for _ in range(n)]
