PY ?= python3
RAW = data/raw

.PHONY: all paper data test validate analysis all-games robustness strict-nulls precision totals figures journal-figures notebook clean

all: data test validate analysis notebook

# everything the paper reports, in order (several hours on 2 cores)
paper: test validate all-games robustness strict-nulls precision totals journal-figures

# population.csv, gdp.csv and country-codes.csv are committed (pinned); results.csv is only for
# the legacy Keith Galli pipeline (build_edition) and is not used by the paper
data: $(RAW)/population.csv $(RAW)/gdp.csv $(RAW)/country-codes.csv

$(RAW)/results.csv:
	mkdir -p $(RAW) && curl -sSL -o $@ https://raw.githubusercontent.com/KeithGalli/Olympics-Dataset/master/clean-data/results.csv
$(RAW)/population.csv:
	curl -sSL -o $@ https://raw.githubusercontent.com/datasets/population/main/data/population.csv
$(RAW)/gdp.csv:
	curl -sSL -o $@ https://raw.githubusercontent.com/datasets/gdp/main/data/gdp.csv
$(RAW)/country-codes.csv:
	curl -sSL -o $@ https://raw.githubusercontent.com/datasets/country-codes/main/data/country-codes.csv

test:
	PYTHONPATH=src $(PY) -m pytest -q tests

validate:
	$(PY) scripts/validate.py --reps 120 --power-reps 24 --thetas 1,2,4,8,16,32

analysis:
	$(PY) scripts/run_analysis.py --year 2020 --season Summer

all-games:
	for y in 1996 2000 2004 2008 2012 2016 2020 2024; do $(PY) scripts/run_analysis.py --year $$y || exit 1; done
	$(PY) scripts/persistence.py

robustness:
	for y in 2000 2004 2008 2012 2016 2020 2024; do $(PY) scripts/robustness_prev_entries.py --year $$y || exit 1; done
	for y in 1996 2000 2004 2008 2012 2016 2020 2024; do $(PY) scripts/robustness_returns.py --year $$y || exit 1; done
	for y in 1996 2000 2004 2008 2012 2016 2020 2024; do $(PY) scripts/robustness_events.py --year $$y || exit 1; done
	$(PY) scripts/robustness_thresholds.py

strict-nulls:
	for y in 1996 2000 2004 2008 2012 2016 2020 2024; do for L in L1cap L2cap EV; do $(PY) scripts/robustness_capped_event.py --year $$y --layer $$L || exit 1; done; done
	$(PY) scripts/summarize_round3.py

totals:
	$(PY) scripts/panel_models.py
	$(PY) scripts/mediation.py --B 2000

precision:
	for r in 0 1 2 3; do $(PY) scripts/precision.py run --layer L2 --rep $$r || exit 1; done
	for r in 0 1 2; do $(PY) scripts/precision.py run --layer L2ev --rep $$r || exit 1; done
	$(PY) scripts/precision.py pool --layer L2 --cells "JPN:Judo,CHN:Table Tennis,CHN:Diving"
	$(PY) scripts/precision.py pool --layer L2ev --cells "JPN:Judo,CHN:Table Tennis,CHN:Diving"

figures:
	$(PY) scripts/figure_data.py
	$(PY) scripts/make_figures.py

journal-figures:
	$(PY) scripts/fonts_nimbus_ttf.py && fc-cache -f
	$(PY) scripts/make_journal_figures.py

notebook:
	$(PY) scripts/make_notebook.py --execute

clean:
	rm -rf results/* figures/*
