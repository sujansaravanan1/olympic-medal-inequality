# Appendix C code
Run from this folder, inside the repo next to data/ (athlete_events.csv, gdp.csv, population.csv), or set OLYMPIC_DATA.
- iv.py: attempted shift-share instrument (Appendix C.2). DESIGN.md is the plan written before estimation.
- ml.py: time-split model comparison (Table C.1, Figure C.1A)
- ml_heldout.py: whole countries held out (Figure C.1B)
- fig.py: draws Figure C.1 from the two result files
Needs numpy, pandas, scipy, statsmodels, scikit-learn, matplotlib.
- entry_trend.py: entry and medal concentration, 1960-2016 (Section 4.1)
- ml_entries_only.py: entries alone against entries plus economics (Appendix C.1)
