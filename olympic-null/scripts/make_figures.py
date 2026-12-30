"""Paper figure set: one consistent style across every figure.

Inputs: results/v2/* (run_analysis.py for each Games, persistence.py, validate.py,
figure_data.py). Output: figures/paper/*.png (200 dpi) and *.pdf (vector).
Palette: the validated reference instance (blue, orange, aqua; sequential blue;
diverging blue <-> red through gray). Text always in ink colors, never series colors.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402


def plain_log(ax, axis="both"):
    f = FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}")
    for a in ([ax.xaxis, ax.yaxis] if axis == "both" else [ax.xaxis if axis == "x" else ax.yaxis]):
        a.set_major_formatter(f)
        a.set_minor_formatter(NullFormatter())

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "v2"
OUT = ROOT / "figures" / "paper"
YEARS = [1996, 2000, 2004, 2008, 2012, 2016, 2020, 2024]

INK, INK2, GRID, AXIS, SURF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE, ORANGE, AQUA, YELLOW, RED, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#ec4647", "#6a4ce2"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", ["#eef5fe"] + SEQ)
DIV_CMAP = LinearSegmentedColormap.from_list(
    "div", ["#0e3d7e", "#338ced", "#9dc8f7", "#efefef", "#f6a3a3", "#ec4647", "#a51f20"])

plt.rcParams.update({
    "font.family": "Inter", "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
    "axes.titlesize": 12, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "axes.titlepad": 12, "axes.labelsize": 9.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "legend.fontsize": 9, "figure.facecolor": SURF,
    "axes.facecolor": SURF, "savefig.facecolor": SURF, "lines.solid_capstyle": "round",
    "pdf.fonttype": 42,
})


def title(fig, ax, head, sub=None):
    ax.set_title("")
    fig.text(0.012, 0.985, head, ha="left", va="top", fontsize=13.5, weight="semibold", color=INK)
    if sub:
        fig.text(0.012, 0.935 if fig.get_figheight() > 4.5 else 0.91, sub, ha="left", va="top",
                 fontsize=9.5, color=INK2)


def save(fig, name, top=0.86):
    fig.subplots_adjust(top=top)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.25)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("wrote", name)


def summaries():
    return {y: json.loads((RES / f"{y}_summer_summary.json").read_text()) for y in YEARS}


# ----------------------------------------------------------------------------
def fig_collapse(S):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, (stat, lab) in zip(axes, [("deviance", "Deviance (whole sport mix)"),
                                      ("maxsurp", "Max-surprisal (one sport stands out), primary")]):
        l1 = [len(S[y]["layers"]["L1_access"][f"discoveries_{stat}_q<0.05"]) for y in YEARS]
        l2 = [len(S[y]["layers"]["L2_delegation"][f"discoveries_{stat}_q<0.05"]) for y in YEARS]
        x = np.arange(len(YEARS))
        for xi, a, b in zip(x, l1, l2):
            ax.plot([xi, xi], [b, a], color=AXIS, lw=2, zorder=1)
        ax.scatter(x, l1, s=70, color=ORANGE, edgecolor=SURF, linewidth=2, zorder=3)
        ax.scatter(x, l2, s=70, color=BLUE, edgecolor=SURF, linewidth=2, zorder=3)
        for xi, a, b in zip(x, l1, l2):
            ax.text(xi + 0.16, a, str(a), va="center", fontsize=8.5, color=INK2)
            ax.text(xi + 0.16, b, str(b), va="center", fontsize=8.5, color=INK2)
        ax.set_xticks(x, [str(y) for y in YEARS])
        ax.set_xlim(-0.5, len(YEARS) - 0.3)
        ax.set_ylim(-1.5, 36)
        ax.grid(axis="x", visible=False)
        ax.text(0, 1.02, lab, transform=ax.transAxes, fontsize=10, color=INK, weight="medium")
    axes[0].set_ylabel("NOCs with an extreme sport mix (BH q < 0.05)")
    h = [Line2D([], [], marker="o", ls="", color=ORANGE, markersize=8, label="L1: holds fixed which sports were entered"),
         Line2D([], [], marker="o", ls="", color=BLUE, markersize=8, label="L2: also holds fixed how many entries")]
    fig.legend(handles=h, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
    title(fig, axes[0], "Most apparent specialization is explained by entry counts",
          "Countries flagged as specialized in each Summer Games, before and after conditioning on entries")
    fig.subplots_adjust(bottom=0.16, wspace=0.08)
    save(fig, "01_collapse_L1_to_L2", top=0.80)


def fig_persistence():
    piv = pd.read_csv(RES / "persistence_countries.csv", index_col=0)
    cols = [str(y) for y in YEARS]
    piv = piv[piv["games_flagged"] >= 1].sort_values(["games_flagged"], ascending=False)
    q = piv[cols].to_numpy(float)
    val = np.where(np.isnan(q), np.nan, -np.log10(np.clip(q, 1e-5, 1)))
    fig, ax = plt.subplots(figsize=(8.6, 0.42 * len(piv) + 1.9))
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cmap = SEQ_CMAP.copy()
    cmap.set_bad("#ffffff")
    im = ax.imshow(np.ma.masked_invalid(val), cmap=cmap, vmin=0, vmax=4, aspect="auto")
    for i in range(q.shape[0] + 1):
        ax.axhline(i - 0.5, color=SURF, lw=2.5)
    for j in range(q.shape[1] + 1):
        ax.axvline(j - 0.5, color=SURF, lw=2.5)
    for (i, j), v in np.ndenumerate(q):
        if np.isnan(v):
            ax.text(j, i, "not tested", ha="center", va="center", fontsize=6.5, color="#8a8a8a")
        elif v < 0.05:
            ax.scatter(j, i, s=46, color=SURF if val[i, j] > 2.2 else INK, zorder=3)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(piv)), [f"{n}   {int(k)}/{int(t)}" for n, k, t in
                                     zip(piv.index, piv["games_flagged"], piv["games_tested"])])
    ax.xaxis.tick_top()
    ax.tick_params(axis="y", labelsize=9.5, labelcolor=INK)
    cb = fig.colorbar(im, ax=ax, shrink=0.65, pad=0.02, ticks=[0, 1, 2, 3, 4])
    cb.ax.set_yticklabels(["1", "0.1", "0.01", "0.001", "≤0.0001"])
    cb.set_label("BH q-value (L2, max-surprisal)", color=INK2)
    cb.outline.set_visible(False)
    title(fig, ax, "Who stays specialized, Games after Games",
          "● = flagged at q < 0.05. Number after each code: Games flagged / Games tested")
    save(fig, "02_persistence_heatmap", top=0.84)


def fig_cells_over_time():
    pick = [("USA", "Swimming"), ("CHN", "Table Tennis"), ("AUS", "Swimming"),
            ("CHN", "Diving"), ("JPN", "Judo")]
    xw = pd.read_csv(ROOT / "data" / "v2" / "noc_crosswalk.csv")
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.6), sharex=True)
    for ax, (noc, sport) in zip(axes.ravel()[:5], pick):
        rows = []
        for y in YEARS:
            c = pd.read_csv(RES / f"{y}_summer_L2_delegation_cells.csv")
            codes = xw[(xw.year == y) & (xw.persist_id == noc)].noc.tolist() or [noc]
            r = c[(c.noc.isin(codes)) & (c.sport == sport)]
            if len(r):
                r = r.iloc[0]
                rows.append((y, r.obs, r.null_mean, r.null_sd,
                             (not np.isnan(r.q_within_selected)) and r.q_within_selected < 0.05))
        d = pd.DataFrame(rows, columns=["y", "obs", "mu", "sd", "flag"])
        ax.fill_between(d.y, (d.mu - 2 * d.sd).clip(lower=0), d.mu + 2 * d.sd, color=BLUE, alpha=0.10, lw=0)
        ax.plot(d.y, d.mu, color=BLUE, lw=2, label="expected under L2")
        ax.plot(d.y, d.obs, color=INK, lw=2)
        ax.scatter(d.y, d.obs, s=np.where(d.flag, 70, 40), color=np.where(d.flag, ORANGE, "#ffffff"),
                   edgecolor=np.where(d.flag, SURF, INK), linewidth=np.where(d.flag, 2, 1.5), zorder=3)
        ax.text(0.02, 0.97, f"{noc} · {sport}", transform=ax.transAxes, va="top", fontsize=10.5,
                weight="semibold", color=INK)
        ax.text(0.02, 0.85, f"flagged in {int(d.flag.sum())} of {len(d)}", transform=ax.transAxes,
                va="top", fontsize=8.5, color=INK2)
        ax.set_ylim(0, max(d.obs.max(), (d.mu + 2 * d.sd).max()) * 1.32)
        ax.set_xticks(YEARS, ["'96", "'00", "'04", "'08", "'12", "'16", "'20", "'24"])
    for ax in axes[:, 0]:
        ax.set_ylabel("medals")
    lg = axes[1, 2]
    lg.axis("off")
    h = [Line2D([], [], color=INK, lw=2, marker="o", mfc=ORANGE, mec=SURF, ms=9, label="medals won, flagged that Games"),
         Line2D([], [], color=INK, lw=2, marker="o", mfc="#ffffff", mec=INK, ms=7, label="medals won, not flagged"),
         Line2D([], [], color=BLUE, lw=2, label="expected from entries (L2)"),
         Patch(color=BLUE, alpha=0.15, label="±2 SD of the null")]
    lg.legend(handles=h, loc="upper left", fontsize=9.5, labelspacing=1.1, bbox_to_anchor=(0, 0.92))
    lg.text(0.04, 0.08, "Flagged = survives FDR within the\ncountry, after the country itself\nis flagged (hierarchical test).",
            transform=lg.transAxes, fontsize=8.5, color=INK2, va="bottom")
    title(fig, axes[0, 0], "The persistent specialists, 1996 to 2024",
          "Medals won vs medals expected from the country's entries in that sport")
    axes[0, 2].tick_params(labelbottom=True)
    fig.subplots_adjust(hspace=0.22, wspace=0.16)
    save(fig, "03_persistent_cells_over_time", top=0.86)


def fig_decomposition():
    tot = pd.read_csv(RES / "2020_summer_decomposition.csv", index_col=0)
    d = tot.sort_values("obs", ascending=False).head(20)[::-1]
    layers = [("access", "Access (team size)", BLUE), ("portfolio", "Portfolio (events entered)", ORANGE),
              ("economics", "Economics (population, GDP)", AQUA), ("unexplained", "Unexplained", YELLOW)]
    fig, ax = plt.subplots(figsize=(10, 7.4))
    y = np.arange(len(d))
    for sign in (1, -1):
        left = np.zeros(len(d))
        for key, lab, col in layers:
            v = d[key].to_numpy()
            v = np.where(np.sign(v) == sign, v, 0)
            ax.barh(y, v, left=left, height=0.62, color=col, edgecolor=SURF, linewidth=1.5,
                    label=lab if sign == 1 else None)
            left += v
    surplus = (d["obs"] - d["E0"]).to_numpy()
    ax.scatter(surplus, y, s=34, color=INK, zorder=4, edgecolor=SURF, linewidth=1.5,
               label="observed surplus over E0")
    pos_end = sum(np.clip(d[k].to_numpy(), 0, None) for k, _, _ in layers)
    for yi, s, e, o in zip(y, surplus, pos_end, d["obs"]):
        ax.text(max(s, e) + 2.5, yi, f"{int(o)} medals" if yi == len(d) - 1 else f"{int(o)}",
                va="center", fontsize=8.5, color=INK2)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yticks(y, d.index)
    ax.tick_params(axis="y", labelcolor=INK, labelsize=9.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("medals above (or below) an equal share of all medals")
    ax.legend(loc="lower right", fontsize=8.5)
    title(fig, ax, "Where Tokyo 2020 medal hauls come from",
          "Each country's surplus over an equal share of medals, split into four nested layers")
    save(fig, "04_tokyo_decomposition", top=0.90)


def fig_cell_matrix():
    c = pd.read_csv(RES / "2020_summer_L2_delegation_cells.csv")
    k = pd.read_csv(RES / "2020_summer_L2_delegation_countries.csv", index_col=0)
    nocs = k.sort_values("medals", ascending=False).head(16).index.tolist()
    sub = c[c.noc.isin(nocs)]
    sports = (sub.groupby("sport").obs.sum().sort_values(ascending=False).head(18).index.tolist())
    fig, ax = plt.subplots(figsize=(12, 7.2))
    ax.grid(color=GRID, lw=0.8)
    norm = TwoSlopeNorm(vmin=-6, vcenter=0, vmax=6)
    for i, n in enumerate(nocs):
        for j, s in enumerate(sports):
            r = sub[(sub.noc == n) & (sub.sport == s)]
            if not len(r):
                ax.scatter(j, i, s=8, marker="x", color="#cfcfcf", linewidth=0.8)
                continue
            r = r.iloc[0]
            if r.obs == 0:
                ax.scatter(j, i, s=10, color="#dcdcdc")
                continue
            z = r.z if np.isfinite(r.z) else 0
            ax.scatter(j, i, s=26 + 24 * r.obs, color=DIV_CMAP(norm(np.clip(z, -6, 6))),
                       edgecolor=SURF, linewidth=1.5, zorder=3)
            q = r.q_within_selected
            if np.isfinite(q) and q < 0.05:
                ax.scatter(j, i, s=26 + 24 * r.obs + 160, facecolor="none", edgecolor=INK,
                           linewidth=1.3, zorder=4)
    ax.set_xticks(range(len(sports)), sports, rotation=40, ha="right")
    ax.set_yticks(range(len(nocs)), nocs)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlim(-0.7, len(sports) - 0.3)
    ax.set_ylim(len(nocs) - 0.4, -0.6)
    for s in ax.spines.values():
        s.set_visible(False)
    sm = plt.cm.ScalarMappable(cmap=DIV_CMAP, norm=norm)
    cb = fig.colorbar(sm, ax=ax, shrink=0.55, pad=0.015)
    cb.set_label("standardized surplus vs L2 null  (obs − expected) / SD", color=INK2)
    cb.outline.set_visible(False)
    h = [Line2D([], [], marker="o", ls="", color="#9c9c9c", ms=np.sqrt(26 + 24 * m), label=f"{m} medal" + ("s" if m > 1 else ""))
         for m in (1, 5, 15, 30)]
    h += [Line2D([], [], marker="o", ls="", mfc="none", mec=INK, ms=14, label="survives FDR (q < 0.05)"),
          Line2D([], [], marker="x", ls="", color="#cfcfcf", ms=6, label="not entered")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=6, labelspacing=1.2,
              columnspacing=2.6, handletextpad=1.2, borderpad=1.0)
    title(fig, ax, "Tokyo 2020: medals by country and sport, against what entries predict",
          "Dot size = medals won; color = how far above (red) or below (blue) the entry-based expectation")
    save(fig, "05_tokyo_cell_matrix", top=0.89)


def fig_convergence(F):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=False)
    for ax, layer, lab in zip(axes, ["L1", "L2"], ["L1: entered sports only", "L2: entry counts"]):
        tr = F[f"{layer}_burn"]
        step = int(F[f"{layer}_burn_step"])
        x = np.arange(tr.shape[1]) * step
        for c in range(tr.shape[0]):
            col = BLUE if c < 2 else ORANGE
            ax.plot([1, x[1]], [tr[c, 0], tr[c, 1]], color=col, lw=1.2, ls=(0, (1, 2.5)))
            ax.plot(x[1:], tr[c, 1:], color=col, lw=1.6 if c in (0, 2) else 1.1, alpha=0.95)
            ax.scatter([1], [tr[c, 0]], s=40, color=col, edgecolor=SURF, linewidth=1.5, zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_yticks([1000, 1500, 2000, 3000, 4000, 6000])
        plain_log(ax)
        ax.set_xticks([1, 10, 100, 1e3, 1e4, 1e5, 1e6], ["start", "10", "100", "1K", "10K", "100K", "1M"])
        ax.set_xlabel("MCMC steps (log scale)")
        ax.text(0, 1.02, lab, transform=ax.transAxes, fontsize=10, weight="medium")
        ax.set_ylim(950, tr.max() * 1.2)
    axes[0].set_ylabel("total deviance across countries (log)")
    h = [Line2D([], [], color=BLUE, lw=2, label="started from the observed table (and a scramble of it)"),
         Line2D([], [], color=ORANGE, lw=2, label="started from max-flow tables built without the moves"),
         Line2D([], [], color=INK2, lw=1.2, ls=(0, (1, 2.5)), label="first 500 steps (not recorded)")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.05))
    title(fig, axes[0], "Chains forget where they started",
          "Tokyo 2020: chains from very different starting tables settle into the same distribution")
    fig.subplots_adjust(bottom=0.2, wspace=0.18)
    save(fig, "06_convergence_from_different_starts", top=0.8)


def fig_reachability(F):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.9))
    for ax, layer, lab in zip(axes, ["L1", "L2"], ["L1", "L2"]):
        t = F[f"{layer}_tested"]
        for key, col, name in [("p", BLUE, "deviance"), ("z", ORANGE, "max-surprisal")]:
            a, b = F[f"{layer}_{key}A"][t], F[f"{layer}_{key}B"][t]
            ax.scatter(a, b, s=30, color=col, edgecolor=SURF, linewidth=1.2, alpha=0.9, label=name, zorder=3)
        ax.plot([1e-5, 1], [1e-5, 1], color=AXIS, lw=1, zorder=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1e-5, 1.5)
        ax.set_ylim(1e-5, 1.5)
        ax.set_aspect("equal")
        ax.set_xticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1], ["0.00001", "0.0001", "0.001", "0.01", "0.1", "1"])
        ax.set_yticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1], ["0.00001", "0.0001", "0.001", "0.01", "0.1", "1"])
        ax.minorticks_off()
        ax.tick_params(axis="x", labelsize=8)
        ax.set_xlabel("p-value, chains from the observed table")
        ax.text(0, 1.02, lab, transform=ax.transAxes, fontsize=10, weight="medium")
        d = np.abs(np.r_[F[f"{layer}_pA"][t] - F[f"{layer}_pB"][t], F[f"{layer}_zA"][t] - F[f"{layer}_zB"][t]]).max()
        ax.text(0.97, 0.04, f"largest difference: {d:.3f}", transform=ax.transAxes, ha="right",
                fontsize=8.5, color=INK2)
    axes[0].set_ylabel("p-value, chains from max-flow tables")
    axes[1].legend(loc="upper left")
    title(fig, axes[0], "Same answers from anywhere in the space",
          "Each dot is one country in Tokyo 2020; on the line means both groups of chains agree")
    save(fig, "07_reachability_pvalues", top=0.83)


def fig_null_ridges(F):
    nocs = list(F["nocs"])
    show = ["USA", "AUS", "JPN", "CHN", "GBR", "ROC", "FRA", "NED"]
    Z, Zobs = F["L2_Z"], F["L2_Zobs"]
    k = pd.read_csv(RES / "2020_summer_L2_delegation_countries.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(9.5, 6.4))
    ax.grid(axis="y", visible=False)
    for row, n in enumerate(show[::-1]):
        i = nocs.index(n)
        z = Z[:, :, i].ravel()
        xs = np.linspace(0, 14, 400)
        hgt = _kde(z, xs, bw=0.35)
        hgt = hgt / hgt.max() * 0.85
        q = k.loc[n, "q_maxsurp"]
        col = ORANGE if q < 0.05 else BLUE
        ax.fill_between(xs, row, row + hgt, color=BLUE, alpha=0.14, lw=0)
        ax.plot(xs, row + hgt, color=BLUE, lw=1.4)
        ax.plot([Zobs[i], Zobs[i]], [row, row + 0.9], color=col, lw=2.5)
        ax.scatter([Zobs[i]], [row + 0.9], s=40, color=col, edgecolor=SURF, linewidth=1.5, zorder=3)
        ax.text(14.3, row + 0.3, f"q = {q:.3f}" if q >= 0.001 else "q < 0.001", fontsize=8.5,
                color=INK2, va="center")
    ax.set_yticks(np.arange(len(show)) + 0.3, show[::-1])
    ax.tick_params(axis="y", labelcolor=INK, labelsize=10)
    ax.set_xlim(0, 15.6)
    ax.set_xlabel("max-surprisal: −log P(medals ≥ observed) in the country's most surprising sport")
    h = [Patch(color=BLUE, alpha=0.3, label="null distribution under L2 (smoothed)"),
         Line2D([], [], color=ORANGE, lw=2.5, label="observed, flagged (q < 0.05)"),
         Line2D([], [], color=BLUE, lw=2.5, label="observed, not flagged")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    title(fig, ax, "How surprising is each country's best sport?",
          "Tokyo 2020, L2 null. A line far right of its curve means one sport beat entry-based odds")
    save(fig, "08_null_distributions_ridgeline", top=0.88)


def _kde(z, xs, bw):
    vals, counts = np.unique(np.round(z, 3), return_counts=True)
    w = counts / counts.sum()
    return (w[None, :] * np.exp(-0.5 * ((xs[:, None] - vals[None, :]) / bw) ** 2)).sum(axis=1)


def fig_calibration():
    cal = pd.read_csv(RES / "validation_calibration.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    ax = axes[0]
    for key, col, lab in [("p", BLUE, "deviance"), ("p_maxsurp", ORANGE, "max-surprisal")]:
        p = np.sort(cal[key].to_numpy())
        u = (np.arange(1, len(p) + 1) - 0.5) / len(p)
        ax.plot(u, p, color=col, lw=2, label=lab)
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1)
    ax.set_xlabel("expected (uniform) quantile")
    ax.set_ylabel("observed p-value quantile")
    ax.set_aspect("equal")
    ax.legend(loc="upper left")
    ax.text(0, 1.02, "p-values on 120 null tables", transform=ax.transAxes, fontsize=10, weight="medium")
    ax = axes[1]
    cal["band"] = pd.cut(cal["medals"], [2, 5, 15, 1000], labels=["3–5 medals", "6–15", "16+"])
    g = cal.groupby("band", observed=True).agg(dev=("p", lambda s: (s < 0.05).mean()),
                                               ms=("p_maxsurp", lambda s: (s < 0.05).mean()),
                                               n=("p", "size"))
    x = np.arange(len(g))
    ax.bar(x - 0.17, g.dev, width=0.3, color=BLUE, label="deviance")
    ax.bar(x + 0.17, g.ms, width=0.3, color=ORANGE, label="max-surprisal")
    for xi, a, b, n in zip(x, g.dev, g.ms, g.n):
        ax.text(xi - 0.17, a + 0.002, f"{a:.3f}", ha="center", va="bottom", fontsize=8, color=INK2)
        ax.text(xi + 0.17, b + 0.002, f"{b:.3f}", ha="center", va="bottom", fontsize=8, color=INK2)
        se = np.sqrt(0.05 * 0.95 / n)
        ax.fill_between([xi - 0.4, xi + 0.4], 0.05 - 2 * se, 0.05 + 2 * se, color="#efefef", zorder=0)
    ax.axhline(0.05, color=INK2, lw=1, ls=(0, (1, 2)))
    ax.legend(handles=[Line2D([], [], color=INK2, lw=1, ls=(0, (1, 2)), label="α = 0.05"),
                       Patch(color="#efefef", label="±2 SE around 0.05")], loc="upper left")
    ax.set_xticks(x, g.index)
    ax.set_xlim(-0.6, len(g) - 0.4)
    ax.set_ylim(0, 0.085)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("false-positive rate at α = 0.05")
    ax.text(0, 1.02, "False-positive rate by country size",
            transform=ax.transAxes, fontsize=10, weight="medium")
    title(fig, axes[0], "The test is calibrated",
          "Tables drawn from the null (Tokyo 2020 margins and entries) are flagged at the nominal rate")
    fig.subplots_adjust(wspace=0.3)
    save(fig, "09_calibration", top=0.82)


def fig_power():
    pw = pd.read_csv(RES / "validation_power.csv")
    g = pw.groupby("theta")
    th = np.array(g.size().index)
    n = g.size().to_numpy()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for key, col, lab in [("q_maxsurp", ORANGE, "max-surprisal (country)"),
                          ("q", BLUE, "deviance (country)"),
                          ("cell_q_hier", AQUA, "planted cell (hierarchical FDR)")]:
        r = g[key].apply(lambda q: (q < 0.05).mean()).to_numpy()
        se = np.sqrt(r * (1 - r) / n)
        ax.fill_between(th, np.clip(r - se, 0, 1), np.clip(r + se, 0, 1), color=col, alpha=0.12, lw=0)
        ax.plot(th, r, color=col, lw=2, marker="o", ms=7, mec=SURF, mew=1.8)
        ax.text(th[-1] * 1.12, r[-1], lab, va="center", fontsize=9, color=INK)
    ax.set_xscale("log", base=2)
    mean_obs = g["planted_obs"].mean().to_numpy()
    mean_null = g["null_mean"].mean().to_numpy()
    ax.set_xticks(th, [f"×{int(t)}\n{o:.1f} vs {m:.1f}" for t, o, m in zip(th, mean_obs, mean_null)])
    ax.minorticks_off()
    ax.set_xlim(0.85, th[-1] * 5.5)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("planted odds multiplier in one sport\n(second line: medals in that sport vs expected, averaged over tables)", labelpad=8)
    ax.set_ylabel("share detected")
    title(fig, ax, "How big an advantage can the test see?",
          "Share of tables where a planted advantage is detected; 24 tables per size, band = ±1 SE")
    save(fig, "10_power", top=0.84)


def fig_totals_scatter():
    tot = pd.read_csv(RES / "2020_summer_decomposition.csv", index_col=0)
    d = tot[(tot.obs > 0) & tot.has_covariates]
    fig, ax = plt.subplots(figsize=(8.2, 6.6))
    ax.plot([0.3, 200], [0.3, 200], color=AXIS, lw=1, zorder=1)
    ax.fill_between([0.3, 200], [0.3 / 1.6, 200 / 1.6], [0.3 * 1.6, 200 * 1.6], color="#f3f3f3", zorder=0)
    sig = d.q_unexplained < 0.05
    ax.scatter(d.E3[~sig], d.obs[~sig], s=10 + d.obs[~sig] * 2, color=BLUE, alpha=0.75,
               edgecolor=SURF, linewidth=1.2, zorder=3)
    ax.scatter(d.E3[sig], d.obs[sig], s=10 + d.obs[sig] * 2, color=ORANGE, edgecolor=SURF, linewidth=1.2, zorder=3)
    lab = d.assign(r=np.abs(np.log(d.obs / d.E3))).sort_values("obs", ascending=False).head(14).index
    lab = lab.union(d.assign(r=np.log(d.obs / d.E3)).sort_values("r").index[[0, 1, -1, -2]])
    lead = {"ROC": (-48, 14), "GBR": (-52, 0), "AUS": (-48, 4), "ITA": (-26, -26), "JPN": (24, -14),
            "GER": (24, 4), "FRA": (24, -12), "NZL": (-44, 10), "HUN": (22, -12), "NED": (-40, 10)}
    for n in lab:
        if n in lead:
            ax.annotate(n, (d.E3[n], d.obs[n]), xytext=lead[n], textcoords="offset points",
                        fontsize=8.5, color=INK, ha="right" if lead[n][0] < 0 else "left", va="center",
                        arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.8, shrinkA=1, shrinkB=4))
        else:
            ax.annotate(n, (d.E3[n], d.obs[n]), xytext=(6, 3), textcoords="offset points",
                        fontsize=8.5, color=INK)
    ax.set_xscale("log")
    ax.set_yscale("log")
    plain_log(ax)
    ax.set_xlim(0.3, 200)
    ax.set_ylim(0.7, 200)
    ax.set_xlabel("expected medals (E3: entries, events entered, population, GDP, host)")
    ax.set_ylabel("medals won")
    ax.text(0.03, 0.95, "above the line: more medals than structure predicts", transform=ax.transAxes,
            fontsize=8.5, color=INK2)
    ax.text(0.97, 0.05, "gray band: within ±60% of expected", transform=ax.transAxes, ha="right",
            fontsize=8.5, color=INK2)
    title(fig, ax, "Tokyo 2020 totals against the full structural model",
          "Each dot is a country; size = medals won")
    save(fig, "11_totals_vs_structure", top=0.89)


def fig_entries_vs_medals():
    c = pd.read_csv(RES / "2020_summer_L2_delegation_cells.csv")
    c = c[c.obs > 0]
    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    xs = np.geomspace(0.05, 40, 200)
    ax.plot(xs, xs, color=AXIS, lw=1)
    ax.text(30, 31.5, "won = expected", fontsize=8, color=INK2, ha="right")
    flag = c.q_within_selected < 0.05
    jitter = np.random.default_rng(0).uniform(-0.12, 0.12, len(c))
    ax.scatter(c.null_mean[~flag], c.obs[~flag] + jitter[~flag], s=14, color=BLUE, alpha=0.5,
               edgecolor="none")
    ax.scatter(c.null_mean[flag], c.obs[flag], s=60, color=ORANGE, edgecolor=SURF, linewidth=1.5, zorder=3)
    left = {("JPN", "Judo")}
    for _, r in c[flag].iterrows():
        k = (r.noc, r.sport)
        ax.annotate(f"{r.noc} {r.sport.lower()}", (r.null_mean, r.obs),
                    xytext=(-8, 0) if k in left else (8, 0), textcoords="offset points",
                    ha="right" if k in left else "left", va="center", fontsize=8.5, color=INK)
    big = c[~flag].sort_values("obs").iloc[-1]
    ax.annotate(f"{big.noc} {big.sport.lower()} (not flagged)", (big.null_mean, big.obs), xytext=(-8, 0),
                textcoords="offset points", ha="right", va="center", fontsize=8.5, color=INK2)
    ax.set_xscale("log")
    ax.set_xlim(0.05, 40)
    plain_log(ax, "x")
    ax.set_ylim(0, 33)
    ax.set_xlabel("medals expected from entries (L2 null mean, log scale)")
    ax.set_ylabel("medals won")
    title(fig, ax, "Every Tokyo country–sport pair that won a medal",
          "Orange: the five pairs that beat their entry-based expectation after FDR correction")
    save(fig, "12_tokyo_cells_expected_vs_observed", top=0.89)


def main():
    S = summaries()
    F = np.load(RES / "figure_data_2020.npz", allow_pickle=False)
    fig_collapse(S)
    fig_persistence()
    fig_cells_over_time()
    fig_decomposition()
    fig_cell_matrix()
    fig_convergence(F)
    fig_reachability(F)
    fig_null_ridges(F)
    fig_calibration()
    fig_power()
    fig_totals_scatter()
    fig_entries_vs_medals()


if __name__ == "__main__":
    sys.exit(main())
