# Written before any estimate was run
Unit: country i, Games t in 1996..2016, first differences from t-1. Games fixed effects, SE clustered by country.
Cells j = sport x sex. s_ij = share of i's entry units in cell j at t-1.
Shocks (leave-country-out, midpoint growth): gU_j total entry units, gE_j medal events.
PRIMARY instrument  Z_quota = sum_j s_ij (gU_j - gE_j): change in field size per event.
Controls: Z_events = sum_j s_ij gE_j, Z_evmed = same with lagged medal shares (0 if no medals), log lagged entries.
Endogenous: d log entries. Outcomes: d log(1+medals) (primary), d medals per 100 awarded, Poisson reduced form.
Tests: first-stage F (cluster), Anderson-Rubin interval, permutation of shocks across cells within Games,
placebo (Z on previous-period medal change), alternatives (sport cells, fixed 1992 shares, dropping hosts, top-10 weights).
Decision rule: causal wording only if F > 10 (cluster), AR interval excludes 0, and placebo is null.
