# Reproducing the paper

Everything below is in this repository. `make paper` runs it all in order (several hours on two
cores); each step can also be run on its own.

## Environment

| File | Purpose |
|---|---|
| `requirements.txt` | Python packages (numpy, pandas, scipy, numba, statsmodels, matplotlib, pytest, arviz) |
| `Makefile` | One target per stage; `make paper` runs everything the paper reports |

## Data (committed)

| File | Contents |
|---|---|
| `data/v2/olympic_medals_1996_2024.csv` | Medal table by event and NOC, Summer Games 1996 to 2024, with IOC reallocations through mid-2026 |
| `data/v2/entries.csv`, `data/v2/entries_by_event.csv` | Entry units by NOC, sport and event (corrected Dec 6 file) |
| `data/v2/noc_crosswalk.csv` | NOC codes to persistence ids (ROC to RUS, IOA 2000 to TLS, IOA 2016 to KUW, ...) |
| `data/raw/population.csv`, `data/raw/gdp.csv`, `data/raw/country-codes.csv` | World Bank population and GDP (via github.com/datasets), retrieved Dec 6, 2026; pinned because the upstream files change |

## Code

| File | Paper section |
|---|---|
| `src/olynull/data.py` | Loading, cleaning and checks (Section 3) |
| `src/olynull/sampler.py` | Fixed-margin MCMC: short cycles, long move, caps, binomial target (Section 4, Appendix A) |
| `src/olynull/starts.py` | Max-flow starting tables (Appendix A.1) |
| `src/olynull/stats.py` | Deviance and max-surprisal tests, BH, hierarchical cell test (Section 4) |
| `src/olynull/diagnostics.py` | Split R-hat and bulk ESS |
| `src/olynull/exact.py` | Exact enumeration for the tests |
| `src/olynull/nulls.py` | Totals decomposition E0 to E3 |
| `scripts/run_analysis.py` | L1 and L2 for one Games (main results) |
| `scripts/persistence.py`, `scripts/robustness_thresholds.py` | Persistence, thresholds, leave-one-out, partial conjunction (Fisher, Bonferroni, Brown) |
| `scripts/robustness_prev_entries.py` | L2prev (previous-Games entries) |
| `scripts/robustness_returns.py` | L2beta (increasing returns) |
| `scripts/robustness_events.py` | L2ev (event-level entry weights) |
| `scripts/robustness_capped_event.py` | L1cap, L2cap (cell caps) and EV (event-level without-replacement null) |
| `scripts/summarize_round3.py` | Tables for the capped and event-level nulls and the dependent partial conjunction |
| `scripts/precision.py` | Monte Carlo precision replicates (Tokyo) |
| `scripts/validate.py` | Calibration and power (Appendix A) |
| `scripts/reachability_check.py` | Observed-start vs max-flow-start agreement |
| `scripts/panel_models.py` | Panel NB models, offset-entries model, half panels, per-Games quasi-Poisson, country-FE hosting models, RCA |
| `scripts/mediation.py` | Mediation, 2,000 country-cluster bootstrap resamples, sensitivity (Table 4) |
| `scripts/figure_data.py`, `scripts/make_figures.py`, `scripts/make_journal_figures.py`, `scripts/fonts_nimbus_ttf.py` | Figures |
| `scripts/make_notebook.py`, `notebooks/analysis.ipynb` | Walk-through notebook |
| `tests/` | Exactness, long-move detailed balance, caps and binomial target, diagnostics (57 tests) |

## Results (generated; committed for reference)

`results/v2/*.csv`, `results/v2/*.json`, `results/v2/precision/`, `figures/journal/`, `figures/paper/`.

## Earlier inequality analysis (repository root)

These parts of the merged paper come from the earlier inequality paper, whose code sits at the
root of this repository (`olympic_inequality_analysis.py`, `olympic_inequality_analysis.ipynb`,
`data/`, `paper_numbers.json`), using the "120 Years of Olympic History" athlete file:

- Figure 1 (Lorenz curves and Gini series) and the Gini numbers in the introduction
- Table 1 (NB1 to NB5, 1996 to 2016, n = 1,167), Table 2 and Figure 4 (athlete-level odds, team size)
- Supplement S1 (body-type archetypes)

Appendix C (cross-validated prediction) and the shift-share instrument analysis were run in a
separate session; add their code here before calling the repository complete.
