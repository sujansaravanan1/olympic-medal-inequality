"""Figures for the paper. Every function returns the matplotlib Figure."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .diagnostics import autocorr  # noqa: E402

LAYER_COLORS = {"access": "#4C78A8", "portfolio": "#F58518", "economics": "#54A24B",
                "unexplained": "#B279A2"}


def decomposition_bars(tot: pd.DataFrame, top: int = 20):
    d = tot.sort_values("obs", ascending=False).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.35 * top + 1.2))
    for sign in (1, -1):
        left = np.zeros(len(d))
        for layer, col in LAYER_COLORS.items():
            v = d[layer].to_numpy()
            v = np.where(np.sign(v) == sign, v, 0)
            ax.barh(d.index, v, left=left, color=col, label=layer if sign == 1 else None)
            left += v
    ax.scatter(d["obs"] - d["E0"], d.index, color="black", zorder=3, s=14, label="observed surplus")
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("medals relative to uniform-over-NOCs null (E0)")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    ax.set_title("Medal surplus decomposed by null layer")
    fig.tight_layout()
    return fig


def burnin_traces(traces: np.ndarray, steps_per_draw: int):
    fig, ax = plt.subplots(figsize=(8, 3))
    x = np.arange(traces.shape[1]) * steps_per_draw
    for c, tr in enumerate(traces):
        ax.plot(x, tr, lw=0.7, label=f"chain {c}" + (" (observed start)" if c == 0 else ""))
    ax.set_xscale("symlog", linthresh=steps_per_draw * 10)
    ax.set_xlabel("MCMC steps (symlog)")
    ax.set_ylabel("total deviance  Σ_i D_i")
    ax.set_title("Burn-in from dispersed starts")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def main_traces(D: np.ndarray, nocs: list[str], show: list[str]):
    fig, axes = plt.subplots(len(show), 2, figsize=(9, 1.8 * len(show)),
                             gridspec_kw={"width_ratios": [3, 1]})
    for r, noc in enumerate(show):
        i = nocs.index(noc)
        for c in range(D.shape[0]):
            axes[r, 0].plot(D[c, :, i], lw=0.4)
        lags = autocorr(D[0, :, i], 40)
        axes[r, 1].bar(range(len(lags)), lags, color="grey")
        axes[r, 0].set_ylabel(noc)
        axes[r, 1].set_ylim(-0.2, 1)
    axes[0, 0].set_title("D_i traces, all chains")
    axes[0, 1].set_title("autocorrelation (chain 0)")
    axes[-1, 0].set_xlabel("retained draw")
    axes[-1, 1].set_xlabel("lag")
    fig.tight_layout()
    return fig


def null_vs_observed(D: np.ndarray, D_obs: pd.Series, nocs: list[str], show: list[str]):
    fig, axes = plt.subplots(1, len(show), figsize=(2.6 * len(show), 2.6))
    for ax, noc in zip(np.atleast_1d(axes), show):
        i = nocs.index(noc)
        ax.hist(D[:, :, i].ravel(), bins=50, color="#9ecae1")
        ax.axvline(D_obs[noc], color="crimson", lw=2)
        ax.set_title(noc)
        ax.set_yticks([])
    fig.suptitle("Null distribution of D_i (blue) vs observed (red)")
    fig.tight_layout()
    return fig


def calibration(cal: pd.DataFrame):
    p = np.sort(cal["p"].to_numpy())
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    axes[0].hist(p, bins=20, range=(0, 1), color="#9ecae1", edgecolor="white")
    axes[0].axhline(len(p) / 20, color="crimson", ls="--", lw=1)
    axes[0].set_title("p-values on null-generated tables")
    u = (np.arange(1, len(p) + 1) - 0.5) / len(p)
    axes[1].plot(u, p, lw=1)
    axes[1].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[1].set_xlabel("Uniform quantile")
    axes[1].set_ylabel("p-value quantile")
    axes[1].set_title("QQ against Uniform(0,1)")
    fig.tight_layout()
    return fig


def power_curve(pw: pd.DataFrame):
    g = pw.groupby("theta")
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(g.size().index, g["q"].apply(lambda q: (q < 0.05).mean()), "o-", label="deviance test, BH q<0.05")
    ax.plot(g.size().index, g["q_maxsurp"].apply(lambda q: (q < 0.05).mean()), "^-", label="max-surprisal test, BH q<0.05")
    ax.plot(g.size().index, g["cell_q_hier"].apply(lambda q: (q < 0.05).mean()), "s-",
            label="planted cell, hierarchical FDR")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("planted odds multiplier θ")
    ax.set_ylabel("detection rate")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Power to recover a planted advantage")
    fig.tight_layout()
    return fig
