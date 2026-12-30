# olympic-null

Layered null models and fixed-margin MCMC for structural advantage in Olympic medal tables.

**Question.** How much of each NOC's medal haul is structure (delegation size, which events it
enters, population, wealth), and holding its total fixed, is its *mix* of sports extreme relative to
what the margins alone imply?

Target venue: CMSAC (abstract mid-August 2027); fallback Sloan (December).

## Quick start

```bash
pip install -r requirements.txt
make data        # World Bank population/GDP (the medal and entry files ship in data/v2/)
make test        # exactness tests for the sampler (~20 s)
make validate    # calibration, power, proposal sensitivity (~12 min on 2 cores)
make analysis    # Tokyo 2020 end to end (~5 min)
make all-games   # all 8 Summer Games + persistence summary (~1 hour on 2 cores)
make figures     # the 12 paper figures in figures/paper/ (PNG + PDF, ~2 min)
make notebook    # builds and executes notebooks/analysis.ipynb
```

## Design

### Two questions, two layers of nulls

The original plan put population and GDP into the MCMC null. That cannot work: the MCMC conditions on
each NOC's medal total, and any country-level factor multiplies the whole row by a constant, which
cancels from the conditional distribution. So the project splits cleanly:

**Totals (no MCMC needed).** Nested expected totals, each conditioning on one more factor:

| layer | conditions on | expected total |
|---|---|---|
| E0 | nothing | M / #NOCs |
| E1 | delegation size | M · units_i / units |
| E2 | + event portfolio | Σ_e M_e · units_ie / units_e |
| E3 | + log population, log GDP per capita, host | quasi-Poisson GLM, offset log E2 |

`obs − E0 = (E1−E0) access + (E2−E1) portfolio + (E3−E2) economics + (obs−E3) unexplained`,
exactly, for every NOC (asserted in code).

**Concentration (where MCMC is required).** NOC × sport tables with both margins fixed and
*structural zeros* (a NOC cannot medal in a sport it did not enter). Target

π(n) ∝ Π_ij w_ij^n_ij / n_ij!

which is the conditional distribution, given its sufficient statistics, of the Poisson log-linear
model log μ_ij = a_i + b_j + log w_ij. Two layers:

* **L1 access:** w = 1 on entered sports.
* **L2 delegation:** w = entry units in that sport.

### Why MCMC (the judge question)

With no structural zeros and w = 1, you do *not* need MCMC: shuffling medals samples the null
exactly (`olynull.exact.exact_hypergeometric`), and we use that as a check. Structural zeros and
entry weights break direct sampling: the cells are coupled through both margins and the zero
pattern, and there is no shuffle that respects all three. That is the honest answer.

### Moves

Two kinds of move, mixed at random each step (each satisfies detailed balance on its own):

* **Short cycles**, k ∈ {2,3,4}: choose k occupied cells with distinct rows and columns, subtract 1
  from each, add 1 at (r_t, c_{t+1}). Hastings term k·(log P − log P′), where P is the number of
  occupied cells.
* **Long cycles** (probability 0.25), any length up to min(rows, columns): built by a random walk
  that alternates between an occupied cell and an allowed cell in the same row, then an occupied
  cell in the same column, until it returns to the starting column. With structural zeros a
  complete set of moves can need cycles of every length (Aoki and Takemura 2005), so short cycles
  alone are not guaranteed to connect the space.

  The proposal probability of a cycle is (1/P) · Π_rows 1/(deg_r − 1) · Π_cols 1/b_c · Σ_cols b_c,
  where b_c is the number of rows the walk could choose in column c. The row term depends only on
  the zero pattern, and b_c is unchanged by the move (the column gains its plus cell, and the old
  minus cell becomes the reverse move's excluded cell). So everything cancels and the Hastings
  ratio is **P / P′**. `tests/test_long_move.py` checks this exactly, with no Monte Carlo noise, by
  enumerating every walk on small tables. A mutation test confirmed that dropping the P term makes
  14 tests fail.

**The 2×2 swaps alone are not a Markov basis once there are structural zeros**:
`tests/test_sampler.py` has a 3×3 table where a swap-only chain never moves, and a 6×6 "band" table
where *only* a 6-cycle can move (k = 2, 3, 4 are all stuck; the long move reaches every state with
the right probabilities).

### Starting tables and the reachability check

Chains started from scrambles of the observed table all live, by construction, in the part of the
space the moves can reach from the observed table, so their agreement cannot show the moves reach
everything. `olynull/starts.py` builds starting tables **without the moves**: cells are filled in
random order, each set to an endpoint of its feasible range, found exactly with max-flow. These land
near vertices of the polytope; on Tokyo they differ from the observed table in about 90% of medals.
Every analysis run uses half its chains from each kind of start.

### Statistics

* **Deviance** D_i = 2 Σ_j n_ij log(n_ij / μ_ij): omnibus, "is the whole mix unusual?"
* **Max-surprisal** Z_i = max_j −log P(Poisson(μ_ij) ≥ n_ij): targeted, "does one sport stand out?"

μ is the IPF fit of the null log-linear model (deterministic). Cell-level upper-tail p-values say
*which* sports drive a result: Benjamini-Hochberg across NOCs, then BH within each selected NOC
inflated by (#tested / #selected) (Benjamini and Bogomolov 2014).

### Monte Carlo resolution

The smallest attainable p-value is 1 / (draws + 1). With hierarchical FDR, a cell needs p around
10⁻⁴ to reach q = 0.05, so the analysis uses 4 chains × 200M steps (160,000 retained draws, floor
6×10⁻⁶). At 20M steps, JPN judo and CHN diving swung across the q = 0.05 line between runs; at 200M
they settle.

## Validation

| check | where | what it shows |
|---|---|---|
| Exactness vs enumeration | `tests/test_sampler.py` | stationary distribution matches brute force (TV < 0.03): 5 tables × 2 targets × 3 move mixes (short only, long only, mixed) |
| Long-move Hastings ratio | `tests/test_long_move.py` | kernel's log ratio equals the exact one from enumerating every walk |
| Swap-only and short-only reducibility | `tests/test_sampler.py` | why k ≥ 3 cycles and the long move are needed |
| Move-independent starts | `tests/test_sampler.py`, `scripts/reachability_check.py` | max-flow starts are valid and far from the observed table; chains from them agree with chains from the observed table |
| Exact-sampler agreement | `tests/test_sampler.py` | MCMC cell means/variances match medal shuffling |
| R-hat / ESS | `tests/test_diagnostics.py` | own implementation matches ArviZ |
| Calibration | `scripts/validate.py` | p-values Uniform on null-generated tables; FPR ≈ α |
| Power | `scripts/validate.py` | recovery of a planted odds multiplier θ |
| Proposal sensitivity | `scripts/validate.py` | p-values unchanged across move mixes, with and without the long move |

### Validation results (`results/v2/validation_summary.json`)

All on Tokyo 2020 margins, zeros and entry weights, with the corrected data and the long move.

* **Calibration** (120 null-generated tables, 7,800 NOC tests): false-positive rate 0.052 (deviance)
  and 0.046 (max-surprisal) at α = 0.05; 0.0096 at α = 0.01. It sits at α in every medal-count band
  (3 to 5 medals: 0.052; 6 to 15: 0.049; 16+: 0.056). P(any BH discovery) is 0.067 (deviance) and
  0.042 (max-surprisal). p-values are uniform for NOCs with 16+ medals (KS p = 0.77); below that
  they are slightly lumpy because the statistic is discrete.
* **Power** (planted odds multiplier θ in one random sport of a 10 to 40 medal NOC, 24 reps each):

  | θ | planted medals vs null mean | deviance, BH | max-surprisal, BH | planted cell, hierarchical |
  |---|---|---|---|---|
  | 4 | 3.1 vs 1.0 | 0.04 | 0.08 | 0.08 |
  | 8 | 4.1 vs 1.0 | 0.04 | 0.17 | 0.04 |
  | 16 | 5.5 vs 0.7 | 0.17 | 0.50 | 0.17 |
  | 32 | 8.5 vs 1.0 | 0.63 | 0.83 | 0.38 |

  Minimum detectable effect: about +5 medals over expectation in one sport. Max-surprisal roughly
  triples power over deviance at θ = 16. With 24 reps per row, each rate has a standard error of
  about 0.1. **Decision: max-surprisal under L2 is the primary statistic**, fixed before running any
  other Games.
* **Proposal sensitivity:** four move mixes (short only; k = 2,3 + long; default; 75% long):
  Spearman ρ ≥ 0.998 between p-value vectors, max |Δp| = 0.022, identical BH discoveries.
* **Reachability** (`results/v2/reachability_2020_*.json`): 4 chains from scrambles of the observed
  table vs 4 from max-flow starts. With short moves only: max |Δp| 0.012 (L2), R-hat ≤ 1.002 across
  all 8 chains, identical discoveries. With the long move: max |Δp| 0.013, R-hat ≤ 1.001, identical
  discoveries. So the original sampler was already mixing over the whole space for Tokyo; the long
  move now guarantees it in principle.

### Tokyo 2020 (`results/v2/2020_summer_*`)

* 206 NOCs entered, 93 won medals; 49 sports; 1,080 medals (official, after reallocations).
  Among medal winners, 63% of NOC × sport cells are structural zeros. Max R-hat 1.0001, min ESS
  65,000 per NOC.
* **Layering is the finding.** Conditioning only on which sports a NOC entered (L1), 26 NOCs have
  extreme sport mixes. Adding entry counts (L2) leaves 5: AUS, CHN, JPN, SUI, USA (deviance), or 4
  without SUI (max-surprisal). This matches the earlier pipeline exactly, despite the corrected medal
  counts and entries.
* Cells that survive L2 with hierarchical FDR: USA swimming (30 vs 11.8 expected, q = 0.004), AUS
  swimming (20 vs 6.5, q = 0.007), CHN diving (12 vs 3.7, q = 0.020), JPN judo (12 vs 3.3,
  q = 0.048) and CHN table tennis (7 vs 1.4, q = 0.048). The last two are borderline. SUI mountain
  bike (4 vs 0.5) does not survive (q = 0.092).
* Totals GLM: beyond access and portfolio, log population (0.16) and log GDP per capita (0.19) both
  matter; the host effect is not significant once delegation size is in (hosts get it via entries).

### All eight Summer Games, 1996 to 2024 (`results/v2/persistence_*`)

Each Games run separately (4 chains × 200M steps, half from max-flow starts). Max R-hat ≤ 1.0001
and min ESS ≥ 65,000 per NOC in every Games and layer.

| Games | medal-winning NOCs | L1 deviance | L1 max-surprisal | L2 deviance | L2 max-surprisal (primary) |
|---|---|---|---|---|---|
| 1996 | 79 | 31 | 19 | 7 | 7 |
| 2000 | 80 | 23 | 15 | 5 | 6 |
| 2004 | 74 | 25 | 16 | 4 | 1 |
| 2008 | 87 | 21 | 19 | 5 | 4 |
| 2012 | 86 | 33 | 17 | 5 | 1 |
| 2016 | 86 | 27 | 20 | 2 | 1 |
| 2020 | 93 | 26 | 15 | 5 | 4 |
| 2024 | 92 | 20 | 16 | 2 | 0 |

* **The L1 to L2 collapse replicates in every Games.** 20 to 33 NOCs look specialized when only
  the sports entered are held fixed; 0 to 7 remain once entry counts are held fixed too.
* **Persistence (primary test, NOCs mapped with the crosswalk):** USA is flagged in 7 of 8 Games,
  CHN in 4, AUS and JPN in 3, KOR in 2. Every other NOC is flagged at most once.
* **Persistent cells** (surviving hierarchical FDR under L2): USA swimming in 7 of 8 Games
  (26 to 33 medals each time), CHN table tennis in 4, AUS swimming, CHN diving and JPN judo in 3.
* **Paris 2024 has no discoveries under the primary test**, and USA swimming (28 medals) is not
  flagged. This is not a data artifact: USA's swimming entries were the same as in Tokyo (63 units),
  but the rest of the field entered about 14% fewer (1,051 vs 1,220 units), so USA's expected count
  rose from 11.8 to 15.0. Worth checking the Paris swimming entry totals against the official start
  lists before the paper relies on it.
* Persistence counts are not themselves a test; the formal across-Games test is the partial
  conjunction analysis under Robustness below.

### Robustness (`results/v2/robustness_thresholds.json`, `results/v2/*_L2prev_*`, `results/v2/*_L2beta_*`, `results/v2/*_L2ev_*`, `results/v2/precision/`)

**Wording.** L2 conditions on *entries* (an individual entry or a team counts once), not athlete
head counts, and it conditions through the weights of the null distribution, not as a fixed margin.
Totals results are associations: population and GDP per capita remain associated with medals after
adjusting for entries and events; hosting shows no association beyond what entries capture. Neither
is a causal claim.

**1. Entries from the previous Games (L2prev, 2000 to 2024).** Entry counts are partly earned, so
conditioning on this Games' entries could absorb the advantage being measured. L2prev weights each
cell by the NOC's entries in that sport at the *previous* Games (fixed before this Games' results;
codes matched with the crosswalk). Structural zeros still come from this Games. Cells entered now
but not last time get weight 1; they hold 1 to 8% of medals per Games (most in 2000 and 2020, when
new sports were added).

| Games | L1 max-surprisal | L2 max-surprisal | L2prev max-surprisal | L2 deviance | L2prev deviance |
|---|---|---|---|---|---|
| 2000 | 15 | 6 | 12 | 5 | 7 |
| 2004 | 16 | 1 | 4 | 4 | 5 |
| 2008 | 19 | 4 | 4 | 5 | 6 |
| 2012 | 17 | 1 | 1 | 5 | 4 |
| 2016 | 20 | 1 | 6 | 2 | 6 |
| 2020 | 15 | 4 | 3 | 5 | 6 |
| 2024 | 16 | 0 | 2 | 2 | 3 |

* The L1 to L2 drop survives with lagged entries: L2prev flags somewhat more NOCs than L2 (as
  expected if current entries absorb a little merit), but still far fewer than L1. The 2000 jump
  (12) coincides with the largest share of medals in newly entered cells and should be read with that
  caveat.
* The same specialists come out. USA swimming is flagged in **all 7** Games under L2prev, including
  Paris 2024 (28 medals vs 13.6 expected), which the main L2 run did not flag. AUS swimming and CHN
  table tennis 4 of 7, CHN diving and KOR archery 3 of 7, JPN judo 2 of 7.

**2. Threshold sweep (L2, primary test).** At q = 0.01: USA 7/8, CHN and AUS 3/8; cells USA
swimming 5/8, AUS swimming 3/8. At q = 0.10: USA 7/8, CHN 6/8, JPN and KOR 4/8, AUS 3/8; cells USA
swimming 7/8, CHN table tennis and CHN diving 5/8, JPN judo 4/8, AUS swimming and KOR archery 3/8.
The same names lead at every threshold; only the counts move.

**3. Leave one Games out (L2, q = 0.05).** Dropping any single Games changes each specialist's count
by at most one (USA 6/7 to 7/7; CHN 3/7 to 4/7; JPN, AUS 2/7 to 3/7). No result depends on one Games.

**4. Formal across-Games test: partial conjunction** (Benjamini and Heller 2008). For each NOC or
NOC × sport, H0(u) = "specialized in fewer than u of the Games"; p = Fisher combination of the
n − u + 1 largest per-Games p-values; BH across NOCs (or cells) for each u. This replaces counting
flags, which was not itself a test. At q < 0.05:

* Family: NOCs keyed through the persistence crosswalk (ROC→RUS etc.), and only NOCs tested at
  the country level in that Games (≥ 3 medals); 1,039 pairs are tested at u = 5 (1,032 with raw
  codes). The earlier version also included cells of NOCs with 1 or 2 medals (1,256 pairs); the
  switch changes nothing at u = 4 or 5 and adds ITA fencing at u = 3 (q = 0.049).
* NOCs specialized in **at least 5 Games**: USA, CHN, KOR, JPN (at least 3: also AUS). Extending u
  to 8: USA and CHN pass at u = 7 (q = 0.001, 0.014); none at u = 8.
* NOC × sport pairs specialized in **at least 5 Games**: USA swimming, CHN table tennis, CHN
  diving, KOR archery, AUS swimming, JPN judo. At least 4 adds HUN canoe sprint.
* KOR archery shows up here but rarely in the per-Games flags: it sits well above expectation every
  time (4 to 7 medals vs about 1), just not always past the per-Games threshold. The combined test
  picks up that consistency.

**5. Increasing returns to entries (L2beta, `scripts/robustness_returns.py`).** L2 assumes each
entry is worth the same within a sport. Fitting w = entries^β by maximum likelihood (Poisson
log-linear model with country and sport effects) gives β well above 1 in every Games:

| Games | 1996 | 2000 | 2004 | 2008 | 2012 | 2016 | 2020 | 2024 |
|---|---|---|---|---|---|---|---|---|
| β (SE about 0.1) | 2.09 | 1.81 | 1.78 | 1.92 | 1.92 | 1.88 | 1.76 | 1.74 |

(LR test against β = 1: 94 to 137 on 1 df.) Countries that enter more in a sport win more per
entry, which is what you expect if entries are partly earned. L2beta builds that in, so it is a
stricter null: it explains part of the concentration as returns to scale. Results at q < 0.05:

* Per Games, USA is flagged by max-surprisal in 6 of 8 Games and USA swimming in 6 of 8 (every
  Games except 1996 and 2024). Fewer NOCs are flagged than under L2 overall.
* Partial conjunction, NOCs in at least 5 Games: USA, CHN (at least 3 adds KOR; at least 2 adds
  JPN, AUS, GER).
* Pairs in at least 5 Games: **USA swimming, CHN table tennis, CHN diving, KOR archery**. JPN judo
  holds at least 4, AUS swimming at least 3, GER dressage at least 3. HUN canoe sprint, KEN
  athletics and the other L2 two-Games pairs drop out.
* The core four persistent specialisms survive even when bigger delegations are allowed to be
  disproportionately effective.

**6. Event-level entry weights (L2ev, `scripts/robustness_events.py`).** L2 pools a country's
entries across a sport. L2ev weights each cell by its fair share event by event,
w_ij = Σ_e M_e u_ie / U_e (medals in event e × the country's share of its entries), so small
fields and medal-rich events count properly. Results at q < 0.05:

* Per Games: CHN diving is no longer a cell discovery in any Games (L2: 2000, 2008, 2020), and CHN
  table tennis drops out only in Tokyo 2020 (still flagged 1996, 2000, 2008). JPN judo drops out in
  2000 but holds in 2020. USA and AUS swimming are unchanged.
* Partial conjunction, pairs in at least 5 Games: the same six as L2 (USA swimming, CHN table
  tennis, CHN diving, KOR archery, AUS swimming, JPN judo). NOCs in at least 5: USA, CHN, JPN.
* So event weighting weakens single-Games claims about CHN table tennis and diving, but not the
  across-Games persistence claims.

**7. Monte Carlo precision of the Tokyo borderline cells (`scripts/precision.py`).** Four (L2) and
three (L2ev) independent replicate runs of 4 chains × 400M steps each, plus pooled counts
(1.28M and 0.96M draws). Hierarchical cell q-values:

| Cell | L2 by replicate | L2 pooled | L2ev by replicate | L2ev pooled |
|---|---|---|---|---|
| JPN judo | 0.016 to 0.030 | 0.023 | 0.032 to 0.056 | 0.043 |
| CHN table tennis | 0.044 to 0.055 | 0.049 | 0.123 to 0.131 | 0.126 |
| CHN diving | 0.022 to 0.034 | 0.029 | 0.104 to 0.106 | 0.104 |

JPN judo is a discovery under L2 with room to spare (the main run's 0.048 was a high draw) and
borderline under L2ev. CHN table tennis sits on the 0.05 line under L2 whatever the run length, so
it should be reported as borderline; under L2ev it is not significant in Tokyo.

## Data notes and known limitations

* **Data (`data/v2/`).** Official medal tables and event-level entries for the 8 Summer Games 1996 to
  2024. 1996 to 2020 come from Olympedia; 2024 from the Paris official data; IOC doping
  reallocations are applied through mid-2026. Per-NOC medal counts match the official tables for
  every Games. `noc_crosswalk.csv` maps codes across Games (ROC→RUS, YUG/SCG→SRB, IOA→TLS/KUW;
  AIN 2024, EOR and IOA 2012 excluded from persistence).
* **Cleaning applied by `load_v2` (logged on every load):**
  * one duplicated 2024 AIN entry row dropped;
  * six wheelchair exhibition races (1996 to 2004) dropped, since they awarded no medals;
  * team entries come from the corrected entries file (Dec 6), which counts a NOC's teams by
    distinct finishing positions, so a relay or crew counts once even when its line-up changed
    between rounds. Genuine multi-team entries are kept (doubles, beach volleyball, mixed shooting
    teams, canoe slalom C-2 1996 to 2012, several 2020/2024 K-2 events, the 2024 race walk mixed
    relay), and 356 round-level duplicate team codes in the Paris list are removed. No blanket cap
    is applied; `load_v2` logs any multi-team rows in one-team disciplines (only the five 2024 race
    walk relay rows, which are genuine).
  * Every medal sits on an entry, and no cell has more medals than entries (checked on load).
* The earlier version of this repo capped every team at 1 per NOC per event. Country × sport tables
  for 1996 to 2020 are identical under both; Paris 2024 differs by 7 entry units (race walk relay +5,
  canoe sprint −11, one duplicate row). The 2024 rerun gives the same discoveries under L1, L2 and
  L2prev, and the persistence and partial conjunction results do not change.
* Population/GDP are World Bank values for the latest year at or before the Games. TPE and PRK
  have no World Bank data, and neither do AIN, EOR or IOA, so the economics layer leaves their
  expected totals at E2.
* Delegation size is partly earned: strong NOCs qualify more entries. E1 and L2 therefore absorb some
  merit as well as access. Say this in the paper rather than letting a reviewer say it. The
  previous-Games-entries check and the increasing-returns check (Robustness, items 1 and 5) show
  the main conclusions survive it.
* The original Tokyo-only pipeline (`build_edition`, `results/` and `figures/` top level) is kept
  for comparison; everything current is under `results/v2/` and `figures/v2/`.

## Layout

```
src/olynull/   data.py nulls.py sampler.py starts.py stats.py diagnostics.py exact.py plots.py
scripts/       run_analysis.py validate.py reachability_check.py persistence.py robustness_prev_entries.py
               robustness_thresholds.py figure_data.py make_figures.py make_notebook.py
figures/paper/ the 12 paper figures (PNG and PDF)
tests/         exactness, long-move Hastings, starts and diagnostics tests
data/v2/       medals, entries, entries_by_event, noc_crosswalk (1996 to 2024)
notebooks/     analysis.ipynb (executed)
results/       CSV and JSON outputs
figures/       PNGs
```
