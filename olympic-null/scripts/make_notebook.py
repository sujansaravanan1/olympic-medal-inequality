"""Builds notebooks/analysis.ipynb (the end-to-end, runs-top-to-bottom notebook).
Kept as a script so the notebook's source is diffable in git.
Run: python scripts/make_notebook.py --execute
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

md("""
# Structural advantage at the Olympics: layered nulls and fixed-margin MCMC

**Question.** How much of each NOC's medal haul is explained by structure (how many athletes it
sends, which events it enters, its population and wealth), and, holding its total fixed, is its
*mix* of sports extreme relative to what the margins alone imply?

Two analyses, because they answer different questions:

1. **Totals (no MCMC).** Expected medals under nested nulls E0 ⊂ E1 ⊂ E2 ⊂ E3, and an exact
   decomposition of each NOC's surplus into access, portfolio, economics and unexplained.
2. **Concentration (MCMC).** Sample NOC × sport tables with both margins fixed and structural zeros
   (no medals in sports you did not enter), then compare each NOC's deviance from the null mean.

Data: official medal tables and event-level entries for 1996 to 2024 (`data/v2/`, built from
Olympedia and the Paris 2024 official data, with IOC reallocations through mid-2026); World Bank
population and GDP (`data/raw/`).
""")
code("""
import sys, json
sys.path.insert(0, '../src')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
%matplotlib inline
from olynull.data import load_v2, build_edition_v2, medalling, load_covariates
from olynull.starts import independent_starts
from olynull.nulls import decompose
from olynull.sampler import FixedMarginSampler
from olynull.stats import concentration_test
from olynull import plots

YEAR, SEASON, SEED = 2020, 'Summer', 2026
v2 = load_v2(__import__('pathlib').Path('../data/v2'))
print('cleaning log:', {k: v for k, v in v2[3].items() if k != 'events_without_medals_dropped'})
full = build_edition_v2(YEAR, v2)          # every NOC with an entry (totals layer)
ed = medalling(full)                       # medal winners only (sampler)
cov = load_covariates(full.nocs, YEAR, SEASON, raw=__import__('pathlib').Path('../data/raw'))
print(f'{len(full.nocs)} NOCs entered, {len(ed.nocs)} won medals; {len(ed.sports)} sports, '
      f'{ed.medals.sum()} medals, {full.entries.sum()} entry units, '
      f'{1-ed.mask.mean():.0%} structural zeros among medal winners')
""")
md("""
## 1. Totals: the layered decomposition

| layer | conditions on | expected total |
|---|---|---|
| E0 | nothing (uniform over NOCs) | M / #NOCs |
| E1 | delegation size | M · units_i / units |
| E2 | + event portfolio | Σ_e M_e · units_ie / units_e |
| E3 | + population, GDP per capita, host | Poisson GLM, offset log E2 |

`obs − E0 = access + portfolio + economics + unexplained` holds exactly for every NOC.

Population and GDP **cannot** enter the MCMC layer: with a NOC's total fixed, any country-level
multiplier cancels from the conditional distribution. They live here.
""")
code("""
tot, glm = decompose(full, cov)
print(glm.summary().tables[1])
print('quasi-Poisson dispersion:', round(glm.scale, 2))
tot[['obs','E0','E1','E2','E3','access','portfolio','economics','unexplained','q_unexplained']].head(15).round(1)
""")
code("plots.decomposition_bars(tot);")
code("""
# Who gains most from *which events they enter* (portfolio layer), among NOCs with >= 5 medals
tot[tot.obs >= 5].sort_values('portfolio', ascending=False)[['obs','E1','E2','portfolio']].head(10).round(2)
""")
md("""
## 2. Concentration: fixed-margin MCMC

State space: non-negative integer tables with each NOC's total and each sport's medal count fixed,
and zeros wherever a NOC had no entries. Target: π(n) ∝ Π w_ij^n_ij / n_ij!, the conditional
distribution of a Poisson log-linear model given its sufficient statistics (the margins).

* **L1 access:** w = 1 on entered sports.
* **L2 delegation:** w = entry units, so a NOC with three sprinters is three times as likely per medal.

Moves: alternating k-cycles over occupied cells, with a Metropolis-Hastings accept step. Short
cycles (k = 2, 3, 4) are drawn directly. A long-cycle move builds a cycle of any length up to
min(rows, columns) by a random walk, because with structural zeros a complete set of moves can need
cycles of every length (Aoki and Takemura 2005). Its Hastings ratio reduces exactly to P / P′, the
ratio of occupied cells before and after; `tests/test_long_move.py` checks this by enumerating every
walk. The 2×2 swaps alone are *not* a Markov basis here (see `tests/test_sampler.py`).

Half the chains start from scrambles of the observed table; the other half start from tables built
by max-flow without using the moves. Agreement between the two groups is direct evidence that the
moves reach the whole space, not just the part connected to the observed table.

Two statistics per NOC, both against μ = the IPF fit of the null log-linear model:

* **Deviance** D_i = 2 Σ_j n_ij log(n_ij / μ_ij): omnibus, "is the whole mix unusual?"
* **Max-surprisal** Z_i = max_j −log P(Poisson(μ_ij) ≥ n_ij): targeted, "does one sport stand
  out?" More powerful against a single-sport advantage (see the power curve in section 3).

Cells are tested hierarchically: select NOCs at the country level, then BH within each selected NOC,
inflated by (#tested / #selected) (Benjamini and Bogomolov 2014).
""")
code("""
results = {}
for name, w in [('L1_access', None), ('L2_delegation', ed.entries)]:
    s = FixedMarginSampler(ed.medals, mask=ed.mask, weights=w)
    starts = (s.dispersed_starts(2, 3_000_000, seed=SEED)
              + independent_starts(ed.medals, ed.mask, 2, seed=SEED + 1))
    # 200M steps per chain: cell p-values near the q = 0.05 line need ~1e-5 resolution
    results[name] = concentration_test(s, ed.nocs, ed.sports, burn=2_000_000,
                                       steps=200_000_000, thin=5_000, seed=SEED, starts=starts)
    r = results[name]; c = r.countries.dropna(subset=['p'])
    print(f"{name}: accept {r.accept_rate:.3f}, max R-hat {c.rhat.max():.4f}, "
          f"min ESS {c.ess.min():.0f}")
    print('   deviance BH:     ', c.index[c.q < 0.05].tolist())
    print('   max-surprisal BH:', c.index[c.q_maxsurp < 0.05].tolist())
""")
md("### Diagnostics: burn-in, mixing, autocorrelation")
code("""
r = results['L2_delegation']
plots.burnin_traces(r.burn_traces, 2_000_000 // 2000);
print('R-hat of total deviance after discarding fraction f of the burn-in run:')
print([(f, round(v, 4)) for f, v in r.burnin])
""")
code("plots.main_traces(r.main_traces, ed.nocs, ['USA', 'CHN', 'JPN', 'GBR']);")
md("### Results")
code("""
comp = pd.DataFrame({
    'medals': results['L1_access'].countries.medals,
    'p_L1': results['L1_access'].countries.p, 'q_L1': results['L1_access'].countries.q,
    'p_L2': results['L2_delegation'].countries.p, 'q_L2': results['L2_delegation'].countries.q,
    'q_maxsurp_L1': results['L1_access'].countries.q_maxsurp,
    'q_maxsurp_L2': results['L2_delegation'].countries.q_maxsurp,
}).dropna().sort_values('q_maxsurp_L2')
comp.head(15).round(4)
""")
md("""
Reading the two layers together: a NOC flagged under L1 but not L2 has a sport mix that is
explained by *how many* entries it fielded in each sport. A NOC flagged under both concentrates
medals in particular sports beyond what even its delegation depth implies.
""")
code("""
c = r.countries.dropna(subset=['p'])
plots.null_vs_observed(r.main_traces, r.countries.D_obs, ed.nocs, c.sort_values('p').index[:5].tolist());
""")
code("""
# Which sports drive it: cells within selected NOCs, hierarchical FDR, under L2
r.cells.dropna(subset=['q_within_selected']).sort_values('p_hi')[
    ['noc','sport','obs','null_mean','null_sd','z','p_hi','q_within_selected']].head(20).round(4)
""")
md("""
## 3. Validation (see `scripts/validate.py`, results in `results/validation_*`)

The sampler is checked four ways before any finding is trusted:

1. **Exactness** against full enumeration on small tables, including one where 2×2 swaps are stuck
   and one (the band table) that only the long-cycle move can connect.
   The long move's Hastings ratio is also checked exactly, with no Monte Carlo noise.
2. **Agreement** with an exact non-MCMC sampler (shuffling medals) where one exists.
3. **Calibration:** p-values on null-generated tables are Uniform(0,1).
4. **Power:** a planted advantage of known size is recovered.
""")
code("""
import pathlib
p = pathlib.Path('../results/v2/validation_summary.json')
if p.exists():
    v = json.loads(p.read_text())
    print(json.dumps(v['calibration'], indent=2))
    display(pd.DataFrame(v['power']))
    cal = pd.read_csv('../results/v2/validation_calibration.csv'); plots.calibration(cal)
    pw = pd.read_csv('../results/v2/validation_power.csv'); plots.power_curve(pw)
else:
    print('Run python scripts/validate.py first')
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parents[1] / "notebooks" / "analysis.ipynb"
if "--execute" in __import__("sys").argv:
    from nbclient import NotebookClient
    NotebookClient(nb, timeout=3600, kernel_name="python3",
                   resources={"metadata": {"path": str(out.parent)}}).execute()
nbf.write(nb, out)
print("wrote", out)
