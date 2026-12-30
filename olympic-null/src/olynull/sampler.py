"""Fixed-margin MCMC over NOC x sport medal tables.

State space
    Non-negative integer tables n with fixed row sums (each NOC's medal total),
    fixed column sums (medals available per sport), and structural zeros
    (n_ij = 0 wherever NOC i had no entries in sport j).

Target distributions
    "hypergeometric" (default): pi(n) proportional to prod_ij w_ij^n_ij / n_ij!
        With w = 1 and no structural zeros this is Fisher's exact (multiple
        hypergeometric) null: medals are exchangeable across NOCs given margins.
        With w = entries it conditions on delegation size inside each sport.
    "uniform": every feasible table equally likely (Diaconis and Sturmfels 1998).

Moves (the Markov basis)
    Alternating k-cycles: pick k occupied cells (r_1,c_1),...,(r_k,c_k) with
    distinct rows and distinct columns, subtract 1 from each, add 1 at
    (r_t, c_{t+1 mod k}). k = 2 is the classic 2x2 swap. With structural zeros the
    2x2 swaps alone are NOT a Markov basis (the chain can be reducible); the
    basis for quasi-independence needs longer cycles (Aoki and Takemura 2005).
    tests/test_sampler.py contains a 3x3 table where k=2 alone is stuck.

Proposal and Hastings correction (short cycles)
    The k cells are drawn uniformly (with replacement, invalid tuples rejected)
    from the P currently occupied cells, so q(move) = k / P^k. The reverse move is
    generated from the P' occupied cells of the new table the same way, giving a
    log Hastings term of k * (log P - log P').

Long-cycle move (any length up to min(R, C))
    A complete Markov basis for tables with structural zeros can need cycles of
    every length up to min(R, C) (Aoki and Takemura 2005), so short cycles alone
    are not guaranteed to connect the space. The long move builds a cycle by a
    random walk on the bipartite graph of cells:
      1. pick an occupied cell (r1, c1) uniformly from the P occupied cells (a "minus" cell);
      2. in the current row r, pick a column c uniformly from the deg(r) - 1 other
         allowed columns (a "plus" cell). If c == c1 the cycle closes;
         if c was already used, the proposal is abandoned;
      3. in column c, pick a row uniformly from the b_c rows other than r that have
         a medal there (the next "minus" cell); if that row was used, abandon;
         go to 2.
    A given cycle can be produced from each of its k minus cells and from no other
    path, and the row choices do not depend on the path. Summing over the k starts:
        q(cycle | n) = (1/P) * prod_rows 1/(deg_r - 1) * prod_cols 1/b_c * sum_cols b_c,
    where b_c = (#occupied cells in column c) - [plus cell of column c is occupied],
    the number of rows the walk could pick in column c.
    The row factor depends only on the zero pattern, so it is the same for the
    reverse cycle. The column factor is too: after the move, column c gains its
    plus cell and the old minus cell (now the reverse move's plus cell) still
    counts as excluded, so b'_c = occ_c + [plus cell empty] - 1 = b_c. Everything
    cancels except the start term, and the Hastings ratio is simply P / P'.
    tests/test_long_move.py checks this exactly by enumerating every walk.

    Each step uses the long move with probability p_long and the short k-cycle
    move otherwise. Both kernels satisfy detailed balance on their own, so the
    state-independent mixture does too.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit


@njit(cache=True)
def _remove_cell(i, j, pr, pc, idx, col_rows, col_cnt, cpos, P):
    q = idx[i, j]
    last = P - 1
    pr[q] = pr[last]
    pc[q] = pc[last]
    idx[pr[q], pc[q]] = q
    idx[i, j] = -1
    q = cpos[i, j]
    lr = col_rows[j, col_cnt[j] - 1]
    col_rows[j, q] = lr
    cpos[lr, j] = q
    cpos[i, j] = -1
    col_cnt[j] -= 1
    return P - 1


@njit(cache=True)
def _add_cell(i, j, pr, pc, idx, col_rows, col_cnt, cpos, P):
    pr[P] = i
    pc[P] = j
    idx[i, j] = P
    col_rows[j, col_cnt[j]] = i
    cpos[i, j] = col_cnt[j]
    col_cnt[j] += 1
    return P + 1


@njit(cache=True)
def _long_log_ratio(n, LR, LC, kk, logw, uniform, P, cap, binom):
    """log[ pi(n') q(n' -> n) / (pi(n) q(n -> n')) ] for the long-cycle move with
    minus cells (LR[t], LC[t]) and plus cells (LR[t], LC[t+1]). Returns it with
    the change in the number of occupied cells. See the module docstring for why
    the proposal ratio reduces to P / P'."""
    la = 0.0
    dP = 0
    for t in range(kk):
        rm = LR[t]
        cm = LC[t]
        nm = n[rm, cm]
        np_row = n[rm, LC[(t + 1) % kk]]
        if np_row + 1 > cap[rm, LC[(t + 1) % kk]]:
            return -np.inf, 0
        if uniform:
            pass
        elif binom:
            la += (np.log(nm) - np.log(cap[rm, cm] - nm + 1.0)
                   + np.log(cap[rm, LC[(t + 1) % kk]] - np_row) - np.log(np_row + 1.0))
        else:
            la += (np.log(nm) - logw[rm, cm]
                   + logw[rm, LC[(t + 1) % kk]] - np.log(np_row + 1.0))
        if nm == 1:
            dP -= 1
        if np_row == 0:
            dP += 1
    la += np.log(P) - np.log(P + dP)
    return la, dP


@njit(cache=True)
def _kernel(n, mask, logw, uniform, k_cum, n_steps, thin, seed, obs, logmu, surp, snaps,
            p_long, kmax_long, row_cols, row_deg, cap, binom, grp, gmask):
    np.random.seed(seed)
    R, C = n.shape
    pr = np.empty(R * C, np.int64)
    pc = np.empty(R * C, np.int64)
    idx = -np.ones((R, C), np.int64)
    col_rows = np.empty((C, R), np.int64)
    col_cnt = np.zeros(C, np.int64)
    cpos = -np.ones((R, C), np.int64)
    P = 0
    for i in range(R):
        for j in range(C):
            if n[i, j] > 0:
                P = _add_cell(i, j, pr, pc, idx, col_rows, col_cnt, cpos, P)

    n_draws = n_steps // thin
    Dtr = np.zeros((n_draws, R))
    Ztr = np.zeros((n_draws, R))
    G = obs.shape[1]
    agg = np.zeros(G, np.int64)
    hi = np.zeros((R, G), np.int64)
    lo = np.zeros((R, G), np.int64)
    s1 = np.zeros((R, G))
    s2 = np.zeros((R, G))
    rows = np.empty(16, np.int64)
    cols = np.empty(16, np.int64)
    LR = np.empty(kmax_long + 2, np.int64)
    LC = np.empty(kmax_long + 2, np.int64)
    row_used = np.zeros(R, np.bool_)
    col_used = np.zeros(C, np.bool_)
    n_acc = 0
    n_valid = 0
    long_stats = np.zeros(4, np.int64)   # proposed, valid, accepted, sum of accepted lengths
    d = 0
    kmax = k_cum.shape[0] + 2

    for step in range(n_steps):
        if p_long > 0.0 and np.random.random() < p_long:
            # ============ long cycle by random walk ============
            long_stats[0] += 1
            if P > 0:
                q0 = np.random.randint(0, P)
                r = pr[q0]
                c1 = pc[q0]
                k = 0
                LR[0] = r
                LC[0] = c1
                row_used[r] = True
                col_used[c1] = True
                closed = False
                while True:
                    dg = row_deg[r]
                    if dg < 2:
                        break
                    t = np.random.randint(0, dg - 1)       # uniform over the dg-1 other allowed columns
                    c = row_cols[r, t]
                    if c == LC[k]:
                        c = row_cols[r, dg - 1]
                    if c == c1:
                        closed = k >= 1
                        break
                    if col_used[c] or k + 1 >= kmax_long:
                        break
                    cnt = col_cnt[c] - (1 if n[r, c] > 0 else 0)
                    if cnt <= 0:
                        break
                    t = np.random.randint(0, cnt)          # uniform over occupied rows of c other than r
                    r2 = col_rows[c, t]
                    if r2 == r:
                        r2 = col_rows[c, col_cnt[c] - 1]
                    if row_used[r2]:
                        break
                    k += 1
                    LR[k] = r2
                    LC[k] = c
                    row_used[r2] = True
                    col_used[c] = True
                    r = r2
                kk = k + 1
                for t in range(kk):
                    row_used[LR[t]] = False
                    col_used[LC[t]] = False
                if closed:
                    long_stats[1] += 1
                    n_valid += 1
                    la, dP = _long_log_ratio(n, LR, LC, kk, logw, uniform, P, cap, binom)
                    if la >= 0.0 or np.random.random() < np.exp(la):
                        n_acc += 1
                        long_stats[2] += 1
                        long_stats[3] += kk
                        for t in range(kk):
                            i = LR[t]
                            j = LC[t]
                            n[i, j] -= 1
                            if n[i, j] == 0:
                                P = _remove_cell(i, j, pr, pc, idx, col_rows, col_cnt, cpos, P)
                        for t in range(kk):
                            i = LR[t]
                            j = LC[(t + 1) % kk]
                            n[i, j] += 1
                            if n[i, j] == 1:
                                P = _add_cell(i, j, pr, pc, idx, col_rows, col_cnt, cpos, P)
        else:
            # ============ short k-cycle, cells drawn independently ============
            u = np.random.random()
            k = 2
            while k < kmax and k_cum[k - 2] < u:
                k += 1
            if P >= k:
                ok = True
                for t in range(k):
                    q = np.random.randint(0, P)
                    rows[t] = pr[q]
                    cols[t] = pc[q]
                for a in range(k):
                    for b in range(a + 1, k):
                        if rows[a] == rows[b] or cols[a] == cols[b]:
                            ok = False
                if ok:
                    for t in range(k):
                        if not mask[rows[t], cols[(t + 1) % k]]:
                            ok = False
                            break
                        if n[rows[t], cols[(t + 1) % k]] + 1 > cap[rows[t], cols[(t + 1) % k]]:
                            ok = False
                            break
                if ok:
                    n_valid += 1
                    la = 0.0
                    dP = 0
                    for t in range(k):
                        nm = n[rows[t], cols[t]]
                        npl = n[rows[t], cols[(t + 1) % k]]
                        if nm == 1:
                            dP -= 1
                        if npl == 0:
                            dP += 1
                        if uniform:
                            pass
                        elif binom:
                            la += (np.log(nm) - np.log(cap[rows[t], cols[t]] - nm + 1.0)
                                   + np.log(cap[rows[t], cols[(t + 1) % k]] - npl) - np.log(npl + 1.0))
                        else:
                            la += (np.log(nm) - logw[rows[t], cols[t]]
                                   + logw[rows[t], cols[(t + 1) % k]] - np.log(npl + 1.0))
                    la += k * (np.log(P) - np.log(P + dP))
                    if la >= 0.0 or np.random.random() < np.exp(la):
                        n_acc += 1
                        for t in range(k):
                            i = rows[t]
                            j = cols[t]
                            n[i, j] -= 1
                            if n[i, j] == 0:
                                P = _remove_cell(i, j, pr, pc, idx, col_rows, col_cnt, cpos, P)
                        for t in range(k):
                            i = rows[t]
                            j = cols[(t + 1) % k]
                            n[i, j] += 1
                            if n[i, j] == 1:
                                P = _add_cell(i, j, pr, pc, idx, col_rows, col_cnt, cpos, P)

        if (step + 1) % thin == 0 and d < n_draws:
            for i in range(R):
                acc_d = 0.0
                zmax = -1e300
                for g in range(G):
                    agg[g] = 0
                for j in range(C):
                    agg[grp[j]] += n[i, j]
                for g in range(G):
                    v = agg[g]
                    s1[i, g] += v
                    s2[i, g] += v * v
                    if v >= obs[i, g]:
                        hi[i, g] += 1
                    if v <= obs[i, g]:
                        lo[i, g] += 1
                    if v > 0:
                        acc_d += v * (np.log(v) - logmu[i, g])
                    if gmask[i, g]:
                        z = surp[i, g, v]
                        if z > zmax:
                            zmax = z
                Dtr[d, i] = 2.0 * acc_d
                Ztr[d, i] = zmax
            if snaps.shape[0] > 0:
                snaps[d] = n
            d += 1

    return n, Dtr, Ztr, hi, lo, s1, s2, n_acc, n_valid, long_stats


@dataclass
class ChainResult:
    final: np.ndarray
    D: np.ndarray            # draws x R, per-NOC omnibus deviance statistic
    Z: np.ndarray            # draws x R, per-NOC max cell surprisal -log P(Pois(mu) >= n)
    hi: np.ndarray           # R x C, #draws with n_ij >= observed
    lo: np.ndarray           # R x C, #draws with n_ij <= observed
    s1: np.ndarray
    s2: np.ndarray
    n_draws: int
    accept_rate: float       # accepted / all steps
    valid_rate: float        # proposals that were feasible moves
    snaps: np.ndarray | None = None
    long_proposed: int = 0
    long_valid: int = 0
    long_accepted: int = 0
    long_mean_len: float = float("nan")


def ipf_mean(observed: np.ndarray, mask: np.ndarray, weights: np.ndarray | None = None,
             tol: float = 1e-10, max_iter: int = 10_000) -> np.ndarray:
    """MLE of the quasi-independence log-linear model with offset:
        log mu_ij = a_i + b_j + log w_ij  on allowed cells, mu_ij = 0 on structural zeros,
    with row and column sums of mu matching the observed margins (iterative
    proportional fitting). The margins are sufficient statistics for this
    Poisson model, and its distribution conditional on them is exactly the
    sampler's hypergeometric target. So mu is the natural, deterministic
    reference for the per-NOC deviance, with no pilot chain needed."""
    obs = np.asarray(observed, float)
    w = np.ones(obs.shape) if weights is None else np.asarray(weights, float)
    mu = np.where(mask, w, 0.0)
    r, c = obs.sum(1), obs.sum(0)
    for _ in range(max_iter):
        rs = mu.sum(1)
        mu *= np.divide(r, rs, out=np.zeros_like(r), where=rs > 0)[:, None]
        cs = mu.sum(0)
        mu *= np.divide(c, cs, out=np.zeros_like(c), where=cs > 0)[None, :]
        if np.abs(mu.sum(1) - r).max() < tol:
            break
    return mu


def surprisal_table(mu: np.ndarray, vmax: int) -> np.ndarray:
    """S[i, j, v] = -log P(Poisson(mu_ij) >= v), the upper-tail surprisal of v medals.
    Puts cells with very different expected counts on one scale; a raw
    (n - mu)/sqrt(mu) z-score is dominated by tiny-mu cells where one medal looks huge."""
    from scipy.stats import poisson
    v = np.arange(vmax + 1)[None, None, :]
    m = np.maximum(mu, 1e-12)[:, :, None]
    S = -poisson.logsf(v - 1, m)
    S[:, :, 0] = 0.0
    S[mu <= 0] = 0.0
    return np.ascontiguousarray(S)


def max_surprisal_stat(table: np.ndarray, mu: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-row max over entered sports of the cell surprisal: a targeted statistic
    for 'one sport stands out', complementing the omnibus deviance."""
    S = surprisal_table(mu, int(table.max()))
    R, C = table.shape
    vals = S[np.arange(R)[:, None], np.arange(C)[None, :], table]
    return np.where(mask, vals, -np.inf).max(axis=1)


def g_stat(table: np.ndarray, logmu: np.ndarray) -> np.ndarray:
    """Per-row G statistic 2 * sum_j n log(n / mu). With fixed row sums and
    sum_j mu_ij = N_i this is the deviance of row i from the null mean."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(table > 0, table * (np.log(np.maximum(table, 1)) - logmu), 0.0)
    return 2.0 * t.sum(axis=1)


class FixedMarginSampler:
    def __init__(self, observed: np.ndarray, mask: np.ndarray | None = None,
                 weights: np.ndarray | None = None, target: str = "hypergeometric",
                 ks: tuple[int, ...] = (2, 3, 4), kprobs: tuple[float, ...] = (0.6, 0.25, 0.15),
                 p_long: float = 0.25, kmax_long: int | None = None,
                 cap: np.ndarray | None = None, groups: np.ndarray | None = None):
        """cap: optional per-cell upper bounds (n_ij <= cap_ij); moves that would exceed one are
        rejected, so the target is restricted to tables within the caps.
        target="binomial": pi(n) proportional to prod_ij C(cap_ij, n_ij), i.e. medals drawn from
        cap_ij entries without replacement (needs cap).
        groups: optional column -> group map; test statistics are then computed on the table
        with columns summed within groups (e.g. events summed to sports)."""
        self.obs = np.ascontiguousarray(observed, dtype=np.int64)
        self.mask = np.ones_like(self.obs, dtype=np.bool_) if mask is None else np.asarray(mask, np.bool_)
        if np.any(self.obs[~self.mask] > 0):
            raise ValueError("Observed table has counts in structurally-zero cells")
        w = np.ones(self.obs.shape) if weights is None else np.asarray(weights, float)
        with np.errstate(divide="ignore"):
            self.logw = np.where(self.mask, np.log(np.where(w > 0, w, 1.0)), -np.inf)
        if target not in ("hypergeometric", "uniform", "binomial"):
            raise ValueError(target)
        self.uniform = target == "uniform"
        self.binom = target == "binomial"
        R0, C0 = self.obs.shape
        if cap is None:
            if self.binom:
                raise ValueError("target='binomial' needs cap")
            self.cap = np.full((R0, C0), 1 << 40, np.int64)
        else:
            self.cap = np.ascontiguousarray(np.where(self.mask, cap, 0), dtype=np.int64)
            if np.any(self.obs > self.cap):
                raise ValueError("Observed table exceeds a cap")
        self.grp = np.arange(C0, dtype=np.int64) if groups is None else np.ascontiguousarray(groups, np.int64)
        self.G = int(self.grp.max()) + 1
        gm = np.zeros((R0, self.G), bool)
        for j in range(C0):
            gm[:, self.grp[j]] |= self.mask[:, j]
        self.gmask = gm
        go = np.zeros((R0, self.G), np.int64)
        for j in range(C0):
            go[:, self.grp[j]] += self.obs[:, j]
        self.gobs = go
        if list(ks) != list(range(2, 2 + len(ks))):
            raise ValueError("ks must be consecutive starting at 2")
        p = np.asarray(kprobs, float) / np.sum(kprobs)
        self.k_cum = np.ascontiguousarray(np.cumsum(p)[:-1], dtype=np.float64)
        self.ks, self.kprobs = tuple(ks), tuple(p)
        if not 0.0 <= p_long <= 1.0:
            raise ValueError("p_long must be in [0, 1]")
        self.p_long = float(p_long)
        R, C = self.obs.shape
        self.kmax_long = int(min(R, C) if kmax_long is None else kmax_long)
        self.row_deg = self.mask.sum(axis=1).astype(np.int64)
        self.row_cols = np.zeros((R, max(C, 1)), np.int64)
        for i in range(R):
            cs = np.nonzero(self.mask[i])[0]
            self.row_cols[i, :len(cs)] = cs

    def group_sum(self, table: np.ndarray) -> np.ndarray:
        """Table with columns summed within groups (identity if no groups were given)."""
        t = np.asarray(table)
        out = np.zeros((t.shape[0], self.G), t.dtype)
        np.add.at(out.T, self.grp, t.T)
        return out

    # -- single chain ---------------------------------------------------------
    def run(self, n_steps: int, thin: int = 1000, seed: int = 0, start: np.ndarray | None = None,
            logmu: np.ndarray | None = None, record: bool = False,
            target_override: str | None = None) -> ChainResult:
        n = np.array(self.obs if start is None else start, dtype=np.int64, copy=True)
        R, C = n.shape
        G = self.G
        lm = np.zeros((R, G)) if logmu is None else np.ascontiguousarray(logmu, float)
        mu = np.where(self.gmask, np.exp(lm), 0.0) if logmu is not None else np.zeros((R, G))
        surp = surprisal_table(mu, int(self.gobs.sum(0).max()))
        n_draws = n_steps // thin
        snaps = np.zeros((n_draws if record else 0, R, C), np.int64)
        uniform = self.uniform if target_override is None else (target_override == "uniform")
        final, D, Z, hi, lo, s1, s2, acc, val, ls = _kernel(
            n, self.mask, self.logw, uniform, self.k_cum, int(n_steps), int(thin), int(seed),
            self.gobs, lm, surp, snaps, self.p_long, self.kmax_long, self.row_cols, self.row_deg,
            self.cap, self.binom, self.grp, self.gmask)
        return ChainResult(final=final, D=D, Z=Z, hi=hi, lo=lo, s1=s1, s2=s2, n_draws=n_draws,
                           accept_rate=acc / max(n_steps, 1), valid_rate=val / max(n_steps, 1),
                           snaps=snaps if record else None,
                           long_proposed=int(ls[0]), long_valid=int(ls[1]), long_accepted=int(ls[2]),
                           long_mean_len=float(ls[3] / ls[2]) if ls[2] else float("nan"))

    # -- dispersed starting points -------------------------------------------
    def dispersed_starts(self, n_chains: int, scramble_steps: int, seed: int = 0) -> list[np.ndarray]:
        """Chain 0 starts at the observed table. The others start from tables
        scrambled under the *uniform* target, which is far flatter than the
        hypergeometric target and so lands in different regions of the space."""
        starts = [self.obs.copy()]
        for c in range(1, n_chains):
            r = self.run(scramble_steps, thin=scramble_steps, seed=seed + 7919 * c,
                         target_override="uniform")
            starts.append(r.final.copy())
        return starts
