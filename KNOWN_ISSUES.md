# Known issues and exclusions

## 1. What this package does not reproduce

All results based on the S&P 500 realized-volatility series, because that series is built by the
Federal Reserve Board from licensed LSEG Tick History data and cannot be shared:

* Sections 5.1–5.2 of the manuscript and Table A6;
* the first six rows of Table 1 Panel A (S&P 500 realized volatility, HAR weekly and monthly
  terms, three downside-return terms);
* the S&P 500 line of Figure 1, the S&P 500 row of Table C2, and the matched-sample S&P 500 row
  of Online Appendix Tables I1–I18;
* the machine-learning diagnostic figures of Appendices D and E, which come from the S&P 500 runs.

Online Appendix Tables J1–J2 can be reproduced only with TAQ data, which require a WRDS
subscription (Section 3).

## 2. Changes to the author's scripts

The scripts are the author's research code. Only the following changes were made for this
package; each changed line carries a tag:

* `[REPL-PATH]`: input and output folders now come from `scripts/replication_paths.py`
  (Section 3 of the README). The original path follows `was:`.
* `[REPL-SETTING]`: the ten model scripts and `stock_batch_settings.py` are set for the paper's
  rv5 run (target `rv5`, both windows, all 40 stocks). The original setting follows `was:`.
* `compute_referee_summary_stats_rv_harx_tables.py`: an `INCLUDE_SP500` switch (environment
  variable `TABLE1_INCLUDE_SP500`, `auto`/`yes`/`no`). With the author's full S&P 500 file the
  output is byte-identical to the original script. Without it, the six S&P 500 rows of Table 1
  and the S&P 500 row of Table C2 are skipped, and the other Panel A rows use the `table1_sample`
  dates. The change is in `patches/table1_sp500_switch.patch`.

## 3. Behaviour to be aware of

* **The public `data-2025-11-26.csv` replaces the author's S&P 500 file.** The model scripts read
  only `Date` and `vix` from it; forecasts made with it were byte-identical to those made with
  the full file (HAR, AAPL, both windows, all horizons). The Table 1 Panel A predictor rows are
  computed on the 7,304 dates where all Panel A variables, including the S&P 500 ones, are
  non-missing; `table1_sample` marks those dates. Without that restriction the rows move in the
  2nd–3rd decimal.
* **Figure 1 needs `FIG1_INCLUDE_SP500=no`** with the public file; the default `auto` finds the
  file and tries to draw the S&P 500 line.
* **ML scripts skip finished tickers.** `MLP.py`, `LSTM.py`, `LSTM_ATTN.py` and `GRU.py` set
  `SKIP_COMPLETED_STOCKS = True`: a ticker with an existing master summary in the output folder
  is skipped. Delete or move old output before a clean rerun.
* **ML results can differ in the last digits.** The ML models are seeded (seeds 1, 2, 3; Online
  Appendix K.6), but results can still depend on library versions, thread counts and CPU vs GPU.
  The paper's runs used a CPU only.
* **`run_replication.bat`** was written for this package and has not been tested end to end on
  Windows. The step-by-step commands in Section 6 of the README are the reference.
* **Online Appendix J needs licensed TAQ data.** The TAQ-based RV files are not shipped (WRDS
  licence), and neither is the code that built them. A WRDS subscriber can build them as described
  in `data/README.md`; files built independently may differ slightly from the author's, so Tables
  J1–J2 may not match to the last digit.

## 4. Scripts not needed for these targets

`scripts/not_used/` holds the author's scripts that are not needed for the targets of this package
(earlier versions, diagnostics, and S&P 500-only analyses). README Section 5.3 says why each one
is not needed.
