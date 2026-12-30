# Structural Inequality in 120 Years of Olympic Competition

This repository contains the data, code, and figures for the paper:

> Saravanan, S. (2026). *Fixed-margin Markov chain Monte Carlo null models and entry-based decomposition of Olympic medal concentration, 1896–2024* [Unpublished manuscript]. North Creek High School, Bothell, WA.

The code is in three parts: the notebook at the root (medal inequality and body types), `athlete_and_medal_models.py` (Table 1, the all-events column of Table 2 and the team-size models), and `olympic-null/` (entries, null models and medal totals for 1996 to 2024). `ml_and_instrument/` holds the analyses of Appendix C. `individual_events.py` gives the individual-events column of Table 2.

## About the study

The modern Olympic Games are built on the idea that talent can come from anywhere, yet the same small group of nations wins a disproportionate share of the medals at every Games. That gap has persisted for more than a century, even as the Games have grown from 176 athletes in 1896 to more than 11,000 in 2016. This study asks why medals remain so concentrated even as the Games have expanded, and it approaches the question from several directions using 271,116 athlete-event records from 1896 to 2016.

The analysis has five parts:

1. **Athlete archetypes.** K-means clustering groups 85,383 male Summer Games athletes into five body-type archetypes based on height, weight, and age, and tracks whether those archetypes have grown more or less distinct since 1960.
2. **How the Games have changed.** The share of athletes in each sport, the number of athletes from each continent, and the ratio of women to men in each sport category are traced across the history of the Games.
3. **Medal inequality.** Lorenz curves and Gini coefficients measure how unevenly medals are spread across nations, for every Summer Games.
4. **The role of national wealth.** A regression of 2016 medal counts on national GDP is extended to a negative binomial panel model of six Summer Games (1996 to 2016) that also accounts for population, host status, post-Soviet history, and each nation's previous medal count.
5. **Efficiency.** Two measures, medal success rate and medals per billion dollars of GDP, show which nations turn their athletes and resources into medals most effectively, and how the gap between the most and least efficient nations has changed by decade.

### Main findings

- The five athlete archetypes overlap substantially (mean silhouette coefficient 0.28), but their average heights and weights have drifted slightly further apart since 1960.
- Among medal-winning nations, the Gini coefficient of the 2016 medal distribution was 0.692, and it has stayed between 0.65 and 0.73 at every Summer Games since 1960.
- National GDP alone explains about 75% of the cross-national variation in 2016 medal counts.
- At the same level of GDP, host nations win about 2.5 times as many medals as they otherwise would, and nations of the former Soviet Union, Warsaw Pact, and Yugoslavia win about 4.9 times as many. A nation's previous medal count is the strongest single predictor of its next one.
- Small economies such as Jamaica and Cuba convert national income into medals at far higher rates than the largest economies.
- Participation has broadened across continents, and gender balance has moved toward parity in most sports, while medal concentration has not declined.

## Repository contents

| Path | Description |
|---|---|
| `olympic_inequality_analysis.ipynb` | The complete analysis, saved with all outputs so it can be read without running anything. |
| `olympic_inequality_analysis.py` | The same analysis as a plain Python script, in jupytext percent format. |
| `paper_numbers.json` | Numbers written automatically by the notebook, for an earlier version of the paper. |
| `figures/` | Figures 1 to 14 of an earlier version of the paper (`sarav1.png` to `sarav14.png`, 600 dpi) and the plot used to choose the number of clusters (`supp_cluster_selection.png`). |
| `data/` | The raw input data, described below. |
| `requirements.txt` | The Python packages required to run the analysis. |
| `athlete_and_medal_models.py` | Table 1 and the all-events column of Table 2, with official medal counts: `python athlete_and_medal_models.py` (needs `noc_codes.py`). It replaces the models in Section 7 of the notebook. |
| `individual_events.py` | The individual-events column of Table 2. |
| `dependence_and_small_counts.py` | Persistence under other correlations between Games, and the small-number test of unexplained medals. |
| `figure3.py` | Figure 3 of the paper. |
| `ml_and_instrument/` | Appendix C: machine learning comparison and the attempted instrument. Run with `OLYMPIC_DATA=../data`. |
| `olympic-null/` | The specialization and medal-totals analysis of the merged paper (Summer Games 1996 to 2024): fixed-margin MCMC null models, robustness checks, panel and mediation models, and the submission figures. It has its own README, `REPRODUCE.md` and `make paper` target. |

## Reproducing the results

The analysis was developed and tested with Python 3.13. To reproduce it, clone this repository and run the following from its root folder:

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute olympic_inequality_analysis.ipynb --output olympic_inequality_analysis.ipynb
```

Alternatively, open the notebook in Jupyter and choose **Run All**. A full run takes about a minute on a typical computer.

The notebook reads its input from `data/` and writes the figures to `figures/` and the reported numbers to `paper_numbers.json`. To use data stored somewhere else, set the `OLYMPIC_DATA` environment variable to that folder before running.

The results are fully deterministic. K-means clustering and the silhouette sample both use a fixed random seed, so every run reproduces the same clusters and the same numbers. A fresh copy of this repository regenerates `paper_numbers.json` exactly.

## Data

All input data is publicly available. Copies are included in `data/`, unmodified, so that the analysis can be reproduced without locating the original files. All cleaning, filtering, and merging is done inside the notebook.

| File | Source | Contents |
|---|---|---|
| `athlete_events.csv` | Kaggle (2018), [120 years of Olympic history: athletes and results](https://www.kaggle.com/datasets/heesoo37/120-years-of-olympic-history-athletes-and-results) | One row per athlete per event from Athens 1896 to Rio 2016, including sex, age, height, weight, National Olympic Committee (NOC), sport, event, and medal. |
| `noc_regions.csv` | Same dataset | The country or region associated with each NOC code. |
| `gdp.csv` | World Bank, [World Development Indicators](https://data.worldbank.org), via [github.com/datasets/gdp](https://github.com/datasets/gdp) | Gross domestic product by country and year, in current US dollars. |
| `population.csv` | World Bank, [World Development Indicators](https://data.worldbank.org), via [github.com/datasets/population](https://github.com/datasets/population) | Total population by country and year. |

Credit for these datasets belongs to their original creators. World Bank data is distributed under the Creative Commons Attribution 4.0 license.

## Figures and fonts

Following the journal figure guidelines the paper was prepared for, figure text is set in Arial and subfigure labels in Times New Roman. When those fonts are not installed, the notebook uses metric-compatible substitutes (Liberation Sans and Liberation Serif) or, failing those, the DejaVu fonts bundled with matplotlib. A substitution changes only the typeface, never the data or the results.

## Citation

If you use this code or build on this analysis, please cite the paper:

> Saravanan, S. (2026). *Fixed-margin Markov chain Monte Carlo null models and entry-based decomposition of Olympic medal concentration, 1896–2024* [Unpublished manuscript]. North Creek High School, Bothell, WA.

## Contact

Questions, corrections, and suggestions are welcome. Please open an issue on this repository.
