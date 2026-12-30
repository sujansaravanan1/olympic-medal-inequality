"""Journal versions of the six paper figures (merged paper numbering).

Figure16  Tokyo 2020 surplus decomposition
Figure17  NOCs flagged under L1 and L2, per Games
Figure18  Persistence heatmap (L2, max-surprisal)
Figure19  Observed vs L2-expected medals for the six persistent pairs
FigureA1  Chains from observed-table starts vs max-flow starts (Tokyo 2020)
FigureA2  Calibration on null tables (Tokyo 2020 margins)

Rules: no in-figure titles (captions carry them); Helvetica-metric sans (Nimbus Sans, the URW
Helvetica clone, embedded as TrueType) at 6 pt or larger; panel labels (A), (B), ...; every
distinction carried by marker, line style or hatch as well as color. Each figure is written as a
vector PDF and a 600 dpi PNG to figures/journal/.

Font setup (once per machine): python scripts/fonts_nimbus_ttf.py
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
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "v2"
OUT = ROOT / "figures" / "journal"
YEARS = [1996, 2000, 2004, 2008, 2012, 2016, 2020, 2024]

# Use the TrueType conversion of Nimbus Sans so PDFs embed clean Type 42 fonts.
fm.fontManager.ttflist = [f for f in fm.fontManager.ttflist
                          if not ("Nimbus Sans" in f.name and f.fname.endswith((".otf", ".t1")))]
if not any(f.name == "Nimbus Sans" for f in fm.fontManager.ttflist):
    sys.exit("Nimbus Sans TrueType not found: run scripts/fonts_nimbus_ttf.py first")

INK, INK2, GRID, AXIS, SURF = "#191919", "#555555", "#e4e4e4", "#9a9a9a", "#ffffff"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
SEQ_CMAP = LinearSegmentedColormap.from_list(
    "seq", ["#f4f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
FULL, HALF = 7.08, 3.46          # inches: double and single column

plt.rcParams.update({
    "font.family": "Nimbus Sans", "font.size": 7, "text.color": INK,
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "axes.labelcolor": INK, "axes.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "xtick.color": INK, "ytick.color": INK,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "legend.frameon": False, "legend.fontsize": 6.5, "legend.handlelength": 2.6,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "pdf.fonttype": 42, "ps.fonttype": 42, "hatch.linewidth": 0.5, "lines.linewidth": 1.0,
    "axes.titlesize": 7,
})
MIN_PT = 6.0


def panel(ax, lab, extra=None, x=-0.02, y=1.04):
    ax.text(x, y, f"({lab})", transform=ax.transAxes, fontsize=8, weight="bold", ha="left", va="bottom")
    if extra:
        ax.annotate(extra, xy=(x, y), xycoords="axes fraction", xytext=(15, 0),
                    textcoords="offset points", fontsize=7, ha="left", va="bottom")


def plain_log(ax, axis="both"):
    f = FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}")
    for a in ([ax.xaxis, ax.yaxis] if axis == "both" else [ax.xaxis if axis == "x" else ax.yaxis]):
        a.set_major_formatter(f)
        a.set_minor_formatter(NullFormatter())


def check_fonts(fig, name):
    small = [t.get_text() for t in fig.findobj(matplotlib.text.Text)
             if t.get_text().strip() and t.get_visible() and t.get_fontsize() < MIN_PT - 1e-9]
    if small:
        raise ValueError(f"{name}: text below {MIN_PT} pt: {small[:5]}")
    if any(ax.get_title() for ax in fig.axes) or (fig._suptitle is not None):
        raise ValueError(f"{name}: has a title")


def save(fig, name):
    check_fonts(fig, name)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / f"{name}.png", dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("wrote", name)


def crosswalk():
    return pd.read_csv(ROOT / "data" / "v2" / "noc_crosswalk.csv")


# ----------------------------------------------------------------------------
def figure16():
    tot = pd.read_csv(RES / "2020_summer_decomposition.csv", index_col=0)
    d = tot.sort_values("obs", ascending=False).head(20)[::-1]
    layers = [("access", "Access (entry units)", BLUE, ""),
              ("portfolio", "Portfolio (events entered)", ORANGE, "/////"),
              ("economics", "Economics and returns to delegation size", AQUA, "....."),
              ("unexplained", "Unexplained", YELLOW, "xxxx")]
    fig, ax = plt.subplots(figsize=(HALF * 1.55, 4.3))
    y = np.arange(len(d))
    for sign in (1, -1):
        left = np.zeros(len(d))
        for key, lab, col, hatch in layers:
            v = d[key].to_numpy()
            v = np.where(np.sign(v) == sign, v, 0)
            ax.barh(y, v, left=left, height=0.66, color=col, hatch=hatch, edgecolor=INK,
                    linewidth=0.4, label=lab if sign == 1 else None)
            left += v
    surplus = (d["obs"] - d["E0"]).to_numpy()
    ax.scatter(surplus, y, s=14, marker="D", color=SURF, edgecolor=INK, linewidth=0.8, zorder=4,
               label="Observed surplus")
    pos_end = sum(np.clip(d[k].to_numpy(), 0, None) for k, *_ in layers)
    for yi, s, e, o in zip(y, surplus, pos_end, d["obs"]):
        ax.text(max(s, e) + 2, yi, f"{int(o)}", va="center", fontsize=6, color=INK2)
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_yticks(y, d.index)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Medals above (or below) an equal share (E0)")
    ax.set_xlim(ax.get_xlim()[0], ax.get_xlim()[1] + 8)
    ax.legend(loc="lower right", fontsize=6.5, handlelength=2.0, handleheight=1.1)
    ax.text(1.0, 1.0, "Number: medals won", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=6, color=INK2)
    save(fig, "Figure16")


def figure17():
    S = {y: json.loads((RES / f"{y}_summer_summary.json").read_text()) for y in YEARS}
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.45), sharey=True)
    for ax, (stat, lab), pl in zip(axes, [("deviance", "Deviance"), ("maxsurp", "Max-surprisal")], "AB"):
        l1 = [len(S[y]["layers"]["L1_access"][f"discoveries_{stat}_q<0.05"]) for y in YEARS]
        l2 = [len(S[y]["layers"]["L2_delegation"][f"discoveries_{stat}_q<0.05"]) for y in YEARS]
        x = np.arange(len(YEARS))
        for xi, a, b in zip(x, l1, l2):
            ax.plot([xi, xi], [b, a], color=AXIS, lw=0.8, zorder=1)
            ax.text(xi + 0.14, a, str(a), va="center", fontsize=6, color=INK2)
            ax.text(xi + 0.14, b, str(b), va="center", fontsize=6, color=INK2)
        ax.scatter(x, l1, s=20, marker="o", facecolor=SURF, edgecolor=ORANGE, linewidth=1.1, zorder=3)
        ax.scatter(x, l2, s=18, marker="s", color=BLUE, edgecolor=BLUE, linewidth=0.6, zorder=3)
        ax.set_xticks(x, [str(y) for y in YEARS])
        ax.set_xlim(-0.5, len(YEARS) - 0.3)
        ax.set_ylim(-1.5, 36)
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("Summer Games")
        panel(ax, pl, lab)
    axes[0].set_ylabel("NOCs flagged (BH q < 0.05)")
    h = [Line2D([], [], marker="o", ls="", mfc=SURF, mec=ORANGE, mew=1.1, ms=4.5,
                label="L1: sports entered held fixed"),
         Line2D([], [], marker="s", ls="", color=BLUE, ms=4.2, label="L2: entries per sport held fixed")]
    fig.legend(handles=h, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.subplots_adjust(bottom=0.24, wspace=0.08)
    save(fig, "Figure17")


def figure18():
    piv = pd.read_csv(RES / "persistence_countries.csv", index_col=0)
    cols = [str(y) for y in YEARS]
    piv = piv[piv["games_flagged"] >= 1].sort_values(["games_flagged"], ascending=False)
    q = piv[cols].to_numpy(float)
    val = np.where(np.isnan(q), np.nan, -np.log10(np.clip(q, 1e-4, 1)))
    fig, ax = plt.subplots(figsize=(HALF * 1.4, 0.2 * len(piv) + 0.75))
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cmap = SEQ_CMAP.copy()
    cmap.set_bad(SURF)
    im = ax.imshow(np.ma.masked_invalid(val), cmap=cmap, vmin=0, vmax=4, aspect="auto")
    for i in range(q.shape[0] + 1):
        ax.axhline(i - 0.5, color=SURF, lw=1.2)
    for j in range(q.shape[1] + 1):
        ax.axvline(j - 0.5, color=SURF, lw=1.2)
    for (i, j), v in np.ndenumerate(q):
        if np.isnan(v):
            ax.text(j, i, "n.t.", ha="center", va="center", fontsize=6, color=INK2)
        elif v < 0.05:
            ax.scatter(j, i, s=16, marker="o", color=INK, edgecolor=SURF, linewidth=0.8, zorder=3)
    ax.set_xticks(range(len(cols)), cols)
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "src"))
    from robustness_thresholds import partial_conjunction
    pc = partial_conjunction(us=range(2, 9))
    best = {}
    for u in range(2, 9):
        for nid, _, _ in pc[u]:
            best[nid] = u
    ax.set_yticks(range(len(piv)), [f"{n}  {int(k)}/{int(t)}" + (f"  PC u ≥ {best[n]}" if n in best else "")
                                    for n, k, t in zip(piv.index, piv["games_flagged"], piv["games_tested"])])
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    cb = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.03, ticks=[0, 1, 2, 3, 4], aspect=22)
    cb.ax.set_yticklabels(["1", "0.1", "0.01", "0.001", "≤0.0001"])
    cb.ax.tick_params(labelsize=6.5, length=2)
    cb.set_label("BH q-value (L2, max-surprisal)", fontsize=7)
    cb.outline.set_linewidth(0.5)
    h = [Line2D([], [], marker="o", ls="", color=INK, mec=SURF, mew=0.8, ms=4, label="Flagged, q < 0.05"),
         Line2D([], [], marker="", ls="", label="n.t. = not tested (< 3 medals)"),
         Line2D([], [], marker="", ls="", label="PC u ≥ k: partial conjunction, specialized in at least k Games (q < 0.05)")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.45, -0.01), ncol=1, handletextpad=0.3,
              handlelength=1.2)
    save(fig, "Figure18")


def figure19():
    pick = [("USA", "Swimming"), ("CHN", "Table Tennis"), ("CHN", "Diving"),
            ("KOR", "Archery"), ("AUS", "Swimming"), ("JPN", "Judo")]
    names = {"USA": "USA", "CHN": "China", "KOR": "Korea", "AUS": "Australia", "JPN": "Japan"}
    xw = crosswalk()
    cells = {y: pd.read_csv(RES / f"{y}_summer_L2_delegation_cells.csv") for y in YEARS}
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 3.9), sharex=True)
    for ax, (noc, sport), pl in zip(axes.ravel(), pick, "ABCDEF"):
        rows = []
        for y in YEARS:
            c = cells[y]
            codes = xw[(xw.year == y) & (xw.persist_id == noc)].noc.tolist() or [noc]
            r = c[(c.noc.isin(codes)) & (c.sport == sport)]
            if len(r):
                r = r.iloc[0]
                rows.append((y, r.obs, r.null_mean, r.null_sd,
                             bool(np.isfinite(r.q_within_selected) and r.q_within_selected < 0.05)))
        d = pd.DataFrame(rows, columns=["y", "obs", "mu", "sd", "flag"])
        lo, hi = (d.mu - 2 * d.sd).clip(lower=0), d.mu + 2 * d.sd
        ax.plot(d.y, d.mu, color=BLUE, lw=1.1, ls=(0, (5, 2)))
        ax.plot(d.y, hi, color=BLUE, lw=0.7, ls=(0, (1, 1.5)))
        ax.plot(d.y, lo, color=BLUE, lw=0.7, ls=(0, (1, 1.5)))
        ax.plot(d.y, d.obs, color=INK, lw=1.0)
        f = d.flag.to_numpy()
        ax.scatter(d.y[f], d.obs[f], s=16, marker="o", color=INK, zorder=3)
        ax.scatter(d.y[~f], d.obs[~f], s=16, marker="o", facecolor=SURF, edgecolor=INK, linewidth=0.8, zorder=3)
        ax.set_ylim(0, max(d.obs.max(), hi.max()) * 1.25)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.set_xticks(YEARS, ["1996", "2000", "2004", "2008", "2012", "2016", "2020", "2024"], rotation=45)
        ax.set_xlim(1994, 2026)
        panel(ax, pl, f"{names[noc]} {sport.lower()}", x=-0.04)
    for ax in axes[:, 0]:
        ax.set_ylabel("Medals")
    h = [Line2D([], [], color=INK, lw=1.0, marker="o", ms=4, label="Won, flagged (hierarchical q < 0.05)"),
         Line2D([], [], color=INK, lw=1.0, marker="o", mfc=SURF, ms=4, label="Won, not flagged"),
         Line2D([], [], color=BLUE, lw=1.1, ls=(0, (5, 2)), label="Expected under L2"),
         Line2D([], [], color=BLUE, lw=0.7, ls=(0, (1, 1.5)), label="L2 expectation ± 2 SD")]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.03))
    fig.subplots_adjust(hspace=0.42, wspace=0.2, bottom=0.17)
    save(fig, "Figure19")


def figureA1(F):
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.6))
    for ax, layer, pl in zip(axes, ["L1", "L2"], "AB"):
        tr = F[f"{layer}_burn"]
        step = int(F[f"{layer}_burn_step"])
        x = np.arange(tr.shape[1]) * step
        for c in range(tr.shape[0]):
            obs_start = c < 2
            col = BLUE if obs_start else ORANGE
            ls = "-" if obs_start else (0, (4, 1.6))
            ax.plot([1, x[1]], [tr[c, 0], tr[c, 1]], color=INK2, lw=0.6, ls=(0, (1, 1.5)))
            ax.plot(x[1:], tr[c, 1:], color=col, lw=0.9, ls=ls)
            ax.scatter([1], [tr[c, 0]], s=14, marker="o" if obs_start else "^",
                       color=col, edgecolor=INK, linewidth=0.4, zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_yticks([1000, 1500, 2000, 3000, 4000, 6000])
        plain_log(ax)
        ax.set_xticks([1, 10, 100, 1e3, 1e4, 1e5, 1e6], ["Start", "10", "100", "1K", "10K", "100K", "1M"])
        ax.set_xlabel("MCMC steps (log scale)")
        ax.set_ylim(950, tr.max() * 1.2)
        panel(ax, pl, "L1 null" if layer == "L1" else "L2 null")
    axes[0].set_ylabel("Total deviance across NOCs (log scale)")
    h = [Line2D([], [], color=BLUE, lw=0.9, marker="o", mec=INK, mew=0.4, ms=4,
                label="Started from the observed table or a scramble of it"),
         Line2D([], [], color=ORANGE, lw=0.9, ls=(0, (4, 1.6)), marker="^", mec=INK, mew=0.4, ms=4,
                label="Started from max-flow tables built without the moves"),
         Line2D([], [], color=INK2, lw=0.6, ls=(0, (1, 1.5)), label="First steps (not recorded)")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    fig.subplots_adjust(bottom=0.27, wspace=0.22)
    save(fig, "FigureA1")


def figureA2():
    cal = pd.read_csv(RES / "validation_calibration.csv")
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.75), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    for key, col, ls, lab in [("p", BLUE, "-", "Deviance"), ("p_maxsurp", ORANGE, (0, (4, 1.6)), "Max-surprisal")]:
        p = np.sort(cal[key].to_numpy())
        u = (np.arange(1, len(p) + 1) - 0.5) / len(p)
        ax.plot(u, p, color=col, lw=1.1, ls=ls, label=lab)
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.6, ls=(0, (1, 1.5)), label="Uniform (ideal)")
    ax.set_xlabel("Expected quantile (uniform)")
    ax.set_ylabel("Observed p-value quantile")
    ax.set_aspect("equal")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left")
    panel(ax, "A")
    ax = axes[1]
    cal["band"] = pd.cut(cal["medals"], [2, 5, 15, 1000], labels=["3 to 5", "6 to 15", "16 or more"])
    g = cal.groupby("band", observed=True).agg(dev=("p", lambda s: (s < 0.05).mean()),
                                               ms=("p_maxsurp", lambda s: (s < 0.05).mean()),
                                               n=("p", "size"))
    x = np.arange(len(g))
    ax.bar(x - 0.17, g.dev, width=0.3, color=BLUE, edgecolor=INK, linewidth=0.4, label="Deviance")
    ax.bar(x + 0.17, g.ms, width=0.3, color=SURF, edgecolor=ORANGE, hatch="/////", linewidth=0.8,
           label="Max-surprisal")
    for xi, a, b, n in zip(x, g.dev, g.ms, g.n):
        se = np.sqrt(0.05 * 0.95 / n)
        for yy in (0.05 - 2 * se, 0.05 + 2 * se):
            ax.plot([xi - 0.38, xi + 0.38], [yy, yy], color=INK2, lw=0.6, ls=(0, (3, 1.5)))
    ax.axhline(0.05, color=INK, lw=0.7)
    h = [Patch(facecolor=BLUE, edgecolor=INK, linewidth=0.4, label="Deviance"),
         Patch(facecolor=SURF, edgecolor=ORANGE, hatch="/////", linewidth=0.8, label="Max-surprisal"),
         Line2D([], [], color=INK, lw=0.7, label="α = 0.05"),
         Line2D([], [], color=INK2, lw=0.6, ls=(0, (3, 1.5)), label="± 2 SE around 0.05")]
    ax.legend(handles=h, loc="upper left", ncol=2, handleheight=1.1)
    ax.set_xticks(x, g.index)
    ax.set_xlim(-0.6, len(g) - 0.4)
    ax.set_ylim(0, 0.1)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("NOC medal total")
    ax.set_ylabel("False-positive rate at α = 0.05")
    panel(ax, "B")
    fig.subplots_adjust(wspace=0.3)
    save(fig, "FigureA2")


def main():
    F = np.load(RES / "figure_data_2020.npz", allow_pickle=False)
    figure16()
    figure17()
    figure18()
    figure19()
    figureA1(F)
    figureA2()


if __name__ == "__main__":
    sys.exit(main())
