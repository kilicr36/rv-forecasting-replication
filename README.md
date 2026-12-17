# Replication package: 40-stock results (rv5 and realized kernel)

**Paper:** Rehim Kılıç, *Linear and Nonlinear Econometric Models versus Machine-Learning Models:
Evidence from Realized-Volatility Forecasting*, accepted for publication at the *International Journal of Forecasting*.
**Author and contact:** Rehim Kılıç, Federal Reserve Board, Washington, DC, USA — rehim.kilic@frb.gov


**Package assembled:** 2026-12-17.
**Licence:** see Section 9.

This package reproduces every **individual-equity** result of the paper (manuscript and Online
Appendix) for the 40 VOLARE stocks, for both realized measures: 5-minute realized variance
(`rv5`, the main target) and the realized kernel (`rk`, robustness). The S\&P 500 results are
**not** reproducible from this package, because the S\&P 500 realized-volatility series is
constructed by the Federal Reserve Board from licensed LSEG Tick History data and cannot be
redistributed. The computational workflow follows Online Appendix K. The README follows the IJF
reproducibility guide (Rostami-Tabar, 2026).

The code was written by the author, with help from AI coding assistants; all code was
reviewed and run by the author.

## Before you start

* **Fast path (minutes).** Unzip the forecast archives (Section 4.2) into `results/forecasts/`.
Then Steps 1, 3 and 5 rebuild every table and figure from the shipped data and forecasts in
minutes on a laptop, and the one-command run skips the model steps.
* **Full rerun (weeks of CPU).** Re-estimating all models takes days per machine-learning model
(Section 6, *Hardware and run time*). The authors' runs used a CPU only, no GPU.
* **GPU.** `MLP.py`, `LSTM.py`, `LSTM\_ATTN.py` and `GRU.py` use a CUDA GPU automatically if PyTorch
finds one. GPU results can differ from the CPU results in the last digits. To match the paper,
hide the GPU (`set CUDA\_VISIBLE\_DEVICES=` on Windows, `export CUDA\_VISIBLE\_DEVICES=` on
Linux/macOS) or install the CPU build of PyTorch.
* **Manual switch for the realized-kernel run.** Before Step 4, two settings lines per model
script must be edited by hand (Step 2 table). Set them back afterwards.
* **TAQ data are not included.** Online Appendix Tables J1–J2 need TAQ-based RV files that
require a WRDS subscription (data/README.md). Everything else runs without them.
* **pandas must be below 3.0.** Use the pinned `requirements.txt`.
* **Paths.** Set `VOL\_RR\_REPLICATION\_ROOT` to the folder you unzipped to (Section 3).
* **Memory and parallelism.** The author's machine had 64 GB of RAM. The scripts use several
worker processes; `MAX\_WORKERS` and `PERIOD\_PARALLEL` change speed only, not results.

## 0\. What you can reproduce

|Paper target|What is reproduced|Script(s)|Realized measure|
|-|-|-|-|
|Manuscript **Table 1**|All rows except the first six of Panel A (S\&P 500 realized volatility, HAR weekly, HAR monthly, three downside returns). That is, the 13 predictor rows of Panel A and all of Panel B|`compute\_referee\_summary\_stats\_rv\_harx\_tables.py`|rv5|
|Manuscript **Figure 1**|ACFs of the 40 stocks (grey), their average, min and max, without the S\&P 500 line|`stocks\_rv\_plots\_revised\_shaded\_acf\_all40.py`|rv5|
|Manuscript **Section 5.3**|Every number in the text|`stocks\_40\_cross\_sectional.py`|rv5|
|Manuscript **Table 10**|Compact cross-sectional summary|`stocks\_40\_cross\_sectional.py` → `build\_stock40\_paper\_tables\_all.py`|rv5|
|Manuscript **Table 11**|Loss ratios, rolling window, MSFE|same|rv5|
|Manuscript **Table A3** (Appendix A.3)|Compact summary, realized kernel|same, on the rk results|rk|
|Manuscript **Table A4** (Appendix A.3)|Loss ratios, realized kernel|same, on the rk results|rk|
|Manuscript **Table C2**|All 40 stock rows (the S\&P 500 row is excluded)|`compute\_referee\_summary\_stats\_rv\_harx\_tables.py`|rv5|
|Online Appendix **Tables H1–H36**|Cross-sectional ranks, wins, MCS, loss ratios, DM, MSHAR/ARFIMA|`stocks\_40\_cross\_sectional.py`|rv5|
|Online Appendix **Tables I1–I18**|Ticker-by-ticker MSFE, MAE, QLIKE, all 40 stock rows (the matched-sample S\&P 500 row is excluded)|`stocks\_40\_cross\_sectional.py`|rv5|
|*Needs licensed data:* Online Appendix **Tables J1–J2**|VOLARE vs TAQ comparison. Needs TAQ-based RV files, which are **not** shipped (WRDS licence); a WRDS subscriber can build them (data/README.md)|`volare\_taq\_rv\_comparison.py`|rv5|

Not reproducible here: everything based on the S\&P 500 (Sections 5.1–5.2 and the S\&P rows
of the tables above), and the ML diagnostic figures of Appendices D and E (they come from
the S\&P 500 runs).

\---

## 1\. Folder layout

Unzip the package to any folder. The scripts call it the **replication root**; the default is
`P:\\qra\\Rehim\\Vol\_RR\\replication`. Anywhere else, set one environment variable (Section 3).

```
<root>/
├── README.md                  this file
├── KNOWN\_ISSUES.md            what is excluded, and why
├── requirements.txt           pinned Python packages
├── run\_replication.bat        one-command run for Windows (Section 6.0)
├── run\_replication.sh         one-command run for Linux/macOS (Section 6.0)
├── patches/                   the one change made to an author script (Table 1 S\&P switch)
├── scripts/                   all Python code; run every script from this folder
│   └── not\_used/              scripts not needed for these targets (Section 5.3)
├── data/
│   ├── README.md              sources, access, terms and SHA-256 checksums of every file
│   ├── SHA256SUMS.txt
│   ├── common/                public VIX date file + 8 public macro/financial predictor files
│   └── stocks/
│       ├── Volare\_Data/       realized\_variance\_stocks.csv (40 stocks, rv5 and rk) + VOLARE README.txt
│       └── TAQ\_Data/          empty: put your own <TICKER>\_RV.csv files here (Appendix J only)
└── results/                   created by the scripts
    ├── descriptive/           Table 1, Table C2
    ├── figures/Figure1/       Figure 1
    ├── appendix\_J/            Tables J1, J2
    └── forecasts/
        ├── Results-X/         model forecasts, rv5 target  → Sec 5.3, Tables 10, 11, H, I
        └── Results-X-rk/      model forecasts, rk target   → Tables A3, A4
```

All input data ship with the package except the TAQ-based files, which need a WRDS licence (Section 4). The model forecasts are intermediary data and
ship as separate archives (Section 4.2).

## 2\. Software

* Python 3.11–3.13. Install the pinned packages into a fresh virtual environment:

```bat
  cd <root>
  python -m venv .venv
  .venv\\Scripts\\activate                 (Linux/macOS: source .venv/bin/activate)
  python -m pip install -r requirements.txt
  python -m pip freeze > results\\environment\_pip\_freeze.txt
  ```

* **pandas must be below 3.0** (the scripts use `pd.to\_numeric(..., errors="ignore")`, which
pandas 3 removed). `requirements.txt` pins pandas 2.2.3, numpy 2.1.3 and torch 2.6.0.
* PyTorch is needed only for MLP, LSTM, LSTM-A and GRU-A. The CPU build is enough.
* **Environment used for the replication runs:** Windows 11 Enterprise, Python 3.13, the
packages exactly as pinned in `requirements.txt`, CPU only. The replication check was also
run on Linux with the same pins.

## 3\. Paths

All input and output folders are defined in `scripts/replication\_paths.py`. Nothing else needs
to be edited for paths. To use another location, set the root before starting Python:

```bat
set VOL\_RR\_REPLICATION\_ROOT=D:\\my\_copy\\replication          (Windows)
export VOL\_RR\_REPLICATION\_ROOT=/home/me/replication        (Linux/macOS)
```

A second variable, `VOL\_RR\_FORECAST\_DIR`, sends the model forecasts and the cross-sectional
tables to a different folder. It is used only for the realized-kernel run (Step 4), so that
run does not overwrite the rv5 forecasts.

## 4\. Data

### 4.1 Input data and data availability

Every input file ships in `data/`, except the TAQ-based RV files (licensed; see below). [data/README.md](data/README.md) gives, for each file, its
provider, URL, series identifier, download date, any conversion step, terms of use and the
SHA-256 checksum (`data/SHA256SUMS.txt`). In short:

|File|Content|Provider and availability|Needed for|
|-|-|-|-|
|`data/stocks/Volare\_Data/realized\_variance\_stocks.csv`|VOLARE daily data, 40 stocks, 2015-01-02 to 2026-03-31: `rv5`, `rk`, semivariances, close, volume, trades|VOLARE database (Cipollini et al., 2026), public, free for research with citation|everything|
|`data/common/data-2025-11-26.csv`|**Public version**: `Date`, `vix` (CBOE VIX close) and `table1\_sample` (0/1). It replaces the author's S\&P 500 file, whose realized-volatility columns cannot be shared|VIX: CBOE via FRED (`VIXCLS`)|model scripts (VIX predictor and the common date index), Table 1|
|`data/common/news\_sentiment\_data\_frsf\_Dec2025.csv`|Daily News Sentiment Index|Federal Reserve Bank of San Francisco, public|model scripts, Table 1|
|`data/common/ADS\_Index\_Dec2025.csv`|Aruoba–Diebold–Scotti business conditions index|Federal Reserve Bank of Philadelphia, public|model scripts, Table 1|
|`data/common/F-F\_Research\_Data\_5\_Factors\_Dec2025.csv`|Fama–French 5 factors, daily|Kenneth French Data Library, public|model scripts, Table 1|
|`data/common/T3M.csv`, `T10Y3M\_Dec2025.csv`|3-month Treasury yield; 10-year minus 3-month spread|FRED, public|model scripts, Table 1|
|`data/common/US\_CISS\_Data.csv`|U.S. New CISS (systemic stress)|ECB Data Portal, public|model scripts, Table 1|
|`data/common/EPU\_Index.csv`|Daily U.S. Economic Policy Uncertainty|Baker, Bloom and Davis via FRED (`USEPUINDXD`), public|model scripts, Table 1|
|`data/common/GPR.csv`|AI geopolitical-risk index (`GPR\_AI`)|Iacoviello and Tong (2026), public|model scripts, Table 1|
|`data/stocks/TAQ\_Data/<TICKER>\_RV.csv`|Daily RV built from NYSE TAQ, 10 stocks|**Not included.** NYSE TAQ via WRDS (subscription required); the author's files cannot be redistributed. WRDS subscribers can build them (data/README.md, Section 1)|Online Appendix J only|

About the public `data-2025-11-26.csv`:

* The model scripts read only `Date` and `vix` from it. With this file, HAR forecasts for AAPL
(both windows, h = 1, 5, 22) were **byte-identical** to those made with the author's full
S\&P 500 file, and the merged model input data were identical for every ticker tested.
* Its last date, 2025-11-25, sets the end of every forecasting sample.
* `table1\_sample = 1` marks the 7,304 dates of the paper's Table 1 Panel A sample (the dates on
which all Panel A variables, including the S\&P 500 ones, are non-missing). It carries no S\&P
500 values; it only lets the predictor rows of Table 1 use the same dates as the paper.

About the sample dates: the VOLARE file runs to 2026-03-31, but Table 1 Panel B and Table C2 use
the stock data through 2025-12-31 (the script's `END\_YEAR = 2025`, N = 2,766 per ticker), and the
forecasting samples end on 2025-11-25.

### 4.2 Intermediary data: the model forecasts

All forecast-based results (Section 5.3, Tables 10, 11, A3, A4, H1–H36, I1–I18) are built from
the daily forecast files of the ten models. Re-estimating them takes weeks of CPU, so the
author's forecasts ship as two archives next to this package:

|Archive|Unzip to|Made by|Used by|
|-|-|-|-|
|`forecasts\_rv5\_Results-X.zip`|`results/forecasts/Results-X/`|Step 2 (ten model scripts, rv5 target, both windows)|Step 3|
|`forecasts\_rk\_Results-X-rk.zip`|`results/forecasts/Results-X-rk/`|Step 4 (ten model scripts, rk target, rolling window)|Step 5|

Each archive holds, per model, ticker, window and horizon, the folder
`<MODEL>/<TICKER>/<window>/yearly/h<h>/` with the daily forecasts (`\*\_daily.csv`), the period and
overall losses, the tuning and Elastic Net selection files, `run\_config.json`, and
`input\_data/merge\_provenance.json`. With the archives in place, `python check\_forecasts.py rv5`
and `python check\_forecasts.py rk` should report every cell complete, the one-command run skips
Steps 2 and 4, and Steps 3 and 5 rebuild the tables in minutes. To verify the forecasts
themselves, rerun any model for a few tickers into another folder (`VOL\_RR\_FORECAST\_DIR`) and
compare the daily files.

Other intermediary files are made and read within one step and are not shipped: the merged model
input data (written by each model script to `input\_data/`), and the cross-sectional long files
written by `stocks\_40\_cross\_sectional.py` (Section 7).

## 5\. Scripts

### 5.1 Scripts you run

|Script|Paper label|Produces|Output folder (under `results/`)|
|-|-|-|-|
|`compute\_referee\_summary\_stats\_rv\_harx\_tables.py`|—|Table 1, Table C2|`descriptive/DescriptiveStats\_Referee/`|
|`stocks\_rv\_plots\_revised\_shaded\_acf\_all40.py`|—|Figure 1|`figures/Figure1/`|
|`HAR.py`|HAR|forecasts|`forecasts/Results-X/HAR/<TICKER>/…`|
|`THAR.py`|THAR|forecasts|`…/THAR/<TICKER>/…`|
|`STHAR.py`|STHAR|forecasts|`…/STHAR/<TICKER>/…`|
|`MSHAR.py`|MSHAR|forecasts|`…/MSHAR/<TICKER>/…`|
|`ARFIMA.py`|ARFIMA|forecasts|`…/ARFIMA/<TICKER>/…` (rolling window in a `rolling5y` folder)|
|`XGBOOST.py`|XGB|forecasts|`…/XGBOOST/<TICKER>/…`|
|`MLP.py`|MLP (called `DNN` in the code and folders)|forecasts|`…/DNN/<TICKER>/…`|
|`LSTM.py`|LSTM|forecasts|`…/LSTM/<TICKER>/…`|
|`LSTM\_ATTN.py`|LSTM-A|forecasts|`…/LSTM\_ATTN/<TICKER>/…`|
|`GRU.py`|GRU-A (folder `GRU\_ATTN`)|forecasts|`…/GRU\_ATTN/<TICKER>/…`|
|`stocks\_40\_cross\_sectional.py`|—|aligns the daily forecasts of the 10 models; ranks, wins, loss ratios, MCS, DM; Sec 5.3, H1–H36, I1–I18|`forecasts/Results-X/\_stock40\_cross\_sectional\_tables/`|
|`check\_forecasts.py`|—|checks whether the forecasts of one measure are complete, and whether the model scripts are set for it (used by the run scripts; changes nothing)|`\_forecast\_check\_<measure>.csv` in the forecast folder|
|`build\_stock40\_paper\_tables\_all.py`|—|Tables 10, 11 (from `Results-X`), A3, A4 (from `Results-X-rk`), plus MAE/QLIKE companions|same folder as its input|
|`volare\_taq\_rv\_comparison.py`|—|Tables J1, J2 (needs your own TAQ files)|`appendix\_J/VOLARE\_TAQ\_comparison/`|

Helper modules (imported, never run directly): `replication\_paths.py` (folders),
`stock\_batch\_settings.py` (data source and ticker list), `stocks\_volare\_support.py` (loads the
VOLARE file and merges the common predictors).

### 5.2 Fixes already in these scripts

These changes were made during the replication check and are part of the scripts as shipped.
They are needed for the published numbers:

* `MSHAR.py`: when the Markov-switching fit converges to a degenerate optimum (non-finite
log-likelihood or NaN forecasts), it retries from 20 random starting values (seed 12345) and,
if that also fails, falls back to the linear HAR-X forecast.
* `stocks\_40\_cross\_sectional.py`: also searches window-length folders such as `rolling5y`, so the
rolling ARFIMA forecasts are found.
* `stocks\_rv\_plots\_revised\_shaded\_acf\_all40.py`: switch `INCLUDE\_SP500` (environment variable
`FIG1\_INCLUDE\_SP500`) to draw Figure 1 without the S\&P 500 line.
* `compute\_referee\_summary\_stats\_rv\_harx\_tables.py`: switch `INCLUDE\_SP500` (environment
variable `TABLE1\_INCLUDE\_SP500`). Without S\&P 500 data it skips the six S\&P rows of Table 1 and
the S\&P row of Table C2, and computes the other Panel A rows on the `table1\_sample` dates.
* HAR, MSHAR and XGB screen 18 Elastic Net candidates (the 16 common predictors plus the stock's
Δlog volume and Δlog trades), as in the published tables.

### 5.3 Scripts in `scripts/not\_used/`

These scripts are kept for completeness but are not needed for the targets of this package.

|Script|Why not needed|
|-|-|
|`build\_stock40\_paper\_tables.py`|earlier version of `build\_stock40\_paper\_tables\_all.py` (no MAE/QLIKE companion tables). Same Tables 10, 11, A3, A4|
|`stocks\_40\_cross\_sectional\_postprocess.py`|older version of `stocks\_40\_cross\_sectional.py`. It does not recognize the ticker-prefixed output names and stops with `KeyError: 'window'`|
|`check\_aligned\_gaps.py`|diagnostic used to find the MSHAR gaps that the MSHAR fix removed|
|`stocks\_40\_variance\_scale\_qlike\_robustness.py`|variance-scale QLIKE for the stocks; Table A6 in the paper is S\&P 500 only|
|`compute\_referee\_summary\_stats\_rv\_harx.py`, `compute\_daily\_rv\_summary\_stats\_standalone.py`, `compute\_model\_sample\_summary\_stats\_standalone.py`|other summary statistics, not in the paper; they also need the full S\&P 500 file|
|`vol\_acf\_analysis.py`|S\&P 500 ACF analysis; imports modules that are not in the package|
|`models\_diagnoistics\_report.py`, `models\_x\_diagnoistics\_report.py`, `models\_x\_diagnoistics\_report\_model.py`, `build\_feature\_importance\_figures.py`|ML diagnostic figures of Appendices D and E (S\&P 500 runs)|

## 6\. Run order

Steps 1, 3 and 5 take minutes; Steps 2 and 4 (the model runs) take days of CPU in total.

### 6.0 One command: `run\_replication.bat` / `run\_replication.sh`

From the replication root (Windows: `run\_replication.bat`; Linux/macOS: `./run\_replication.sh`):

|Command|What it does|
|-|-|
|`run\_replication.bat`|all five steps. A model step (2 or 4) is **skipped** when its forecasts are already complete; the table and figure steps (1, 3, 5) are always rebuilt from the forecasts on disk|
|`run\_replication.bat 3`|one step only (1, 2, 3, 4 or 5)|
|`run\_replication.bat all force` / `run\_replication.bat 2 force`|rerun the model step(s) even if forecasts exist. The old forecast folder is renamed to `Results-X\_backup\_<date\_time>` (or `Results-X-rk\_backup\_…`), not deleted|

Before each model step and each table step, `scripts/check\_forecasts.py` checks the forecasts
of that measure. It finds files exactly as `stocks\_40\_cross\_sectional.py` does. A cell
(model × ticker × window × horizon) counts as complete when its daily forecast file exists,
covers 2020 to at least November 2025, and `input\_data/merge\_provenance.json` shows the run used
the right measure (rv5 or rk). rv5 needs 10 models × 40 tickers × 2 windows × 3 horizons = 2,400
cells in `Results-X`; rk needs 1,200 (rolling only) in `Results-X-rk`. Then:

* **All cells complete:** the model step is skipped and the existing forecasts are used.
* **No forecasts at all:** the model step runs, but only after checking that all ten model
scripts are set for that measure (target and `WINDOW\_TYPES`). If they are not, for example
the rk step while the scripts are still set for rv5, the run stops and lists the lines to
edit. The run never edits a script.
* **Partial forecasts:** the run stops. It lists the incomplete models and tickers, writes
`\_forecast\_check\_<measure>.csv` with every cell, and prints the commands to rerun only those
tickers. To rerun everything instead, use `force`.
* A table step never runs on incomplete forecasts.

A typical first run: `run\_replication.bat` runs Steps 1–3 and stops at Step 4, asking for the
rk settings. Set them (Step 4 below) and run `run\_replication.bat` again. Steps 2 and 3 are then
skipped or rebuilt from the existing rv5 forecasts, and Steps 4 and 5 run. Finally, set the
scripts back to rv5.

The run looks for forecasts only in `<root>/results/forecasts/Results-X` and `Results-X-rk`.
Forecasts made elsewhere (for example in an older `...\\Stocks\\Results-X`) must be copied there
first, or the model step will start from scratch.

Appendix J runs only if `data/stocks/TAQ\_Data/` holds TAQ files; otherwise it is skipped. If its
script fails, the run reports the exit code and continues. Any
other failure ends the run with `STOPPED in Step N (exit code X)`. If the one-command run does
not behave as expected on your system, the step-by-step commands below are the reference.

The check can also be run on its own, from `scripts/`: `python check\_forecasts.py rv5`,
`python check\_forecasts.py rk`, or `python check\_forecasts.py rk --settings`.

The steps below give the same commands one by one. Run every command from `scripts/`.

### Step 1 — Table 1, Table C2, Figure 1 (minutes)

```bat
cd <root>\\scripts
python compute\_referee\_summary\_stats\_rv\_harx\_tables.py
set FIG1\_INCLUDE\_SP500=no
python stocks\_rv\_plots\_revised\_shaded\_acf\_all40.py
```

(Linux/macOS: `FIG1\_INCLUDE\_SP500=no python stocks\_rv\_plots\_revised\_shaded\_acf\_all40.py`.)
`FIG1\_INCLUDE\_SP500=no` is required: the public `data-2025-11-26.csv` exists but has no S\&P
realized volatility, so the default `auto` would try to draw the S\&P line and stop.
The Table 1 script detects the missing S\&P columns by itself (`auto`).

Tables J1, J2 (only if you have built the TAQ files): `python volare\_taq\_rv\_comparison.py`.

### Step 2 — model forecasts, rv5 target

Each model script has a settings block inside `\_run\_one\_stock()` (Appendix K.1). **Check it
before every run.** For the rv5 run the settings must be:

|Setting|rv5 run (Step 2)|rk run (Step 4)|
|-|-|-|
|target column (`TAQ\_TARGET\_RV\_COL` or `TAQ\_RV\_COL`)|`"rv5"`|`"rk"`|
|`WINDOW\_TYPES`|`("expanding", "rolling")`|`("rolling",)`|
|`HORIZONS`|`(1, 5, 22)`|`(1, 5, 22)`|
|`stock\_batch\_settings.py`: `STOCK\_SOURCE`, `SELECTED\_TICKERS`|`"VOLARE"`, `None` (all 40)|same|
|ML `SEEDS`|`\[1, 2, 3]`|same|
|`VOL\_RR\_FORECAST\_DIR`|not set|`<root>/results/forecasts/Results-X-rk`|

Line numbers of these settings and the settings **as shipped**:

|Script|target column: line, as shipped|`WINDOW\_TYPES`: line, as shipped|`HORIZONS` line|`SEEDS` line|
|-|-|-|-|-|
|`HAR.py`|1344, `rv5`|1389, both|1390|–|
|`THAR.py`|4172, `rv5`|4224, both|4226|–|
|`STHAR.py`|5085, `rv5`|5135, both|5137|–|
|`MSHAR.py`|1857, `rv5`|1896, both|1897|–|
|`ARFIMA.py`|1871, `rv5`|1881, both|1880|–|
|`XGBOOST.py`|1507, `rv5`|1556, both|1555|1630|
|`MLP.py`|1666, `rv5`|1681, both|1680|1748|
|`LSTM.py`|1696, `rv5`|1712, both|1711|1780|
|`LSTM\_ATTN.py`|1838, `rv5`|1854, both|1853|1928|
|`GRU.py`|1837, `rv5`|1852, both|1851|1928|

As shipped, all ten scripts are set for the rv5 run (Step 2). For the rk run (Step 4), change
the two lines per script shown above; each carries the tag `\[REPL-SETTING]`.

Then run the ten models (any order; each loops over the 40 tickers):

```bat
python HAR.py
python THAR.py
python STHAR.py
python MSHAR.py
python ARFIMA.py
python XGBOOST.py
python MLP.py
python LSTM.py
python LSTM\_ATTN.py
python GRU.py
```

Useful controls (no file edits needed):

* `set HAR\_STOCK\_SYMBOLS=AAPL,KO` runs one model for some tickers only. The variables are
`HAR\_`, `THAR\_`, `STHAR\_`, `MSHAR\_`, `ARFIMA\_`, `XGBOOST\_`, `DNN\_`, `LSTM\_`, `LSTM\_ATTN\_` and
`GRU\_STOCK\_SYMBOLS`.
* `set <MODEL>\_SKIP\_COMPLETED=1` (HAR, THAR, STHAR, MSHAR, ARFIMA, XGBOOST) resumes a batch
without redoing finished tickers. In `MLP.py`, `LSTM.py`, `LSTM\_ATTN.py` and `GRU.py` this is
the line `SKIP\_COMPLETED\_STOCKS = True` (lines 1770, 1803, 1951, 1951): a ticker with an existing
master summary in the output folder is skipped, so delete old output before a clean rerun.
* `PERIOD\_PARALLEL` and `MAX\_WORKERS` only change speed, not results.

Each design cell `<MODEL>/<TICKER>/<window>/yearly/h<h>/` gets `<TICKER>\_…\_daily.csv` (one row
per forecast), `\_period.csv`, `\_overall.csv`, tuning and Elastic Net selection files, and
`run\_config.json`. `<MODEL>/\_batch\_logs/` has the batch status and any failures; check that the
failures file is empty.

### Step 3 — Section 5.3, Tables 10, 11, H, I (minutes)

```bat
python stocks\_40\_cross\_sectional.py
python build\_stock40\_paper\_tables\_all.py <root>\\results\\forecasts\\Results-X
```

`stocks\_40\_cross\_sectional.py` must use `WINDOWS = \["expanding", "rolling"]` and
`HORIZONS = \["h1", "h5", "h22"]` (lines 93–95, as shipped). Check
`stock40\_file\_availability\_report.csv` and `stock40\_common\_support\_by\_ticker.csv` first: every
ticker × model × window × horizon should be found, and the common evaluation sample should start
in 2020 and end on 2025-11-25 for every ticker.

### Step 4 — model forecasts, realized-kernel target

Set the ten model scripts to the rk column of the settings table (target `"rk"`, rolling window
only), then:

```bat
set VOL\_RR\_FORECAST\_DIR=<root>\\results\\forecasts\\Results-X-rk
python HAR.py
rem ... the other nine model scripts, as in Step 2 ...
```

### Step 5 — Tables A3, A4 (minutes)

With `VOL\_RR\_FORECAST\_DIR` still set:

```bat
python stocks\_40\_cross\_sectional.py
python build\_stock40\_paper\_tables\_all.py <root>\\results\\forecasts\\Results-X-rk
set VOL\_RR\_FORECAST\_DIR=
```

The expanding-window tables of this run are empty (rolling only) and the builder skips them.

### Hardware and run time

The author's runs used: Windows 11 Enterprise, Intel Core i7-12700K (12 cores, 20 threads),
64 GB RAM, **CPU only (no GPU)**, Python 3.13.

|Step|What|Run time|
|-|-|-|
|1|Table 1, Table C2, Figure 1 (and Tables J1–J2)|minutes|
|2|HAR, MSHAR, ARFIMA, all 40 stocks, both windows, h = 1, 5, 22|about 10 min, 25 min and 1 h (17 s, 37 s and 1.6 min per stock on 4 cores)|
|2|THAR, STHAR, same design|about 6 h and 11 h (8.6 and 17 min per stock on 4 cores)|
|2|XGB, MLP, LSTM, LSTM-A, GRU-A, same design|about 3–10 days **per model** on the author's machine, depending on sample length|
|3|Section 5.3, Tables 10, 11, H, I|minutes|
|4|the ten models, rk target, rolling window only|about half of Step 2|
|5|Tables A3, A4|minutes|

The econometric times were measured on a 4-core Linux machine during the replication check;
the machine-learning times are the author's. With the shipped forecasts (Section 4.2), Steps 1,
3 and 5 together take minutes.

## 7\. Where each target ends up

**rv5** — `results/forecasts/Results-X/\_stock40\_cross\_sectional\_tables/`
(`<window>` = `expanding` | `rolling`, `<metric>` = `msfe` | `mae` | `qlike`):

|Paper target|File|
|-|-|
|Table 10|`paper\_table10\_stock40\_compact.tex` (Panels A–C from `table\_cs6\_\*`, Panels D–E from the `BEST\_ML` rows of `table\_cs5\_\*`)|
|Table 11|`paper\_table11\_cs4\_ratios\_rolling\_msfe.tex` (= `table\_cs4\_loss\_ratios\_rolling\_msfe.tex` with DNN relabelled MLP)|
|H1–H6 / H7–H12 / H13–H18|expanding, MSFE / MAE / QLIKE: `table\_cs1\_average\_ranks\_\*`, `table\_cs2\_win\_counts\_\*`, `table\_cs3\_mcs\_inclusion\_shares\_\*`, `table\_cs4\_loss\_ratios\_\*`, `table\_cs5\_dm\_ml\_vs\_best\_econ\_\*`, `table\_cs6\_mshar\_arfima\_horizon\_summary\_\*`|
|H19–H36|the same six tables for the rolling window|
|I1–I9 (expanding), I10–I18 (rolling)|`appendix\_stock40\_overall\_<metric>\_<window>.tex` (one file per window and loss, holding h = 1, 5 and 22; the Online Appendix shows one table per horizon)|
|Section 5.3 text|the tables above, plus `stock40\_cross\_sectional\_summary\_long.csv`, `stock40\_overall\_ranks\_long.csv`, `stock40\_mcs\_membership\_long.csv`, `stock40\_dm\_benchmark\_tests\_long.csv` (e.g. the AMZN rolling MAE h = 1 case where XGB beats MSHAR)|
|everything|`master\_stock40\_cross\_sectional\_tables.tex`, `master\_stock40\_appendix\_tables.tex`|

**rk** — `results/forecasts/Results-X-rk/\_stock40\_cross\_sectional\_tables/`:
Table A3 = `paper\_tableA3\_stock40\_compact\_rk.tex`, Table A4 =
`paper\_tableA4\_cs4\_ratios\_rolling\_msfe\_rk.tex`; the MAE and QLIKE versions quoted in Appendix
A.3 are `paper\_tableA4\_cs4\_ratios\_rolling\_mae\_rk.tex` and `...\_qlike\_rk.tex`.

**Descriptive** — `results/descriptive/DescriptiveStats\_Referee/`:
Table 1 = `latex/table\_1\_main\_summary\_stats\_rv\_harx\_stocks.tex` (Panel A label still reads
"S\&P 500 long sample"; the rows are the 1996–2025 predictor sample);
Table C2 = `latex/table\_2\_appendix\_ticker\_rv\_summary\_stats.tex`; CSV versions in `csv/`.

**Figure 1** — `results/figures/Figure1/all40\_stocks\_rv\_acf\_lags\_60.png` and `.pdf`; the numbers
behind it are in `rv\_acf\_stock\_cross\_section\_summary\_lags\_60.csv`.

## 8\. What to expect

* **Exact matches.** Table 1 (all 16 non-S\&P rows), Table C2 (40 stock rows) and the Figure 1 stock
ACFs were rerun from this package and matched the paper exactly. Tables J1–J2 matched exactly
when run with the author's TAQ files, which are not distributed.
* **Forecast-based tables.** The econometric models are deterministic. The ML models seed
Python, NumPy and PyTorch/XGBoost (seeds 1, 2, 3, Appendix K.6), but the last digits can still
depend on library versions, thread counts and hardware. Expect small differences in ML-based
cells and in ranks that hinge on them; the conclusions should not change.
* **Sample dates.** Table 1 Panel B and Table C2 use the stock data through 2025-12-31
(N = 2,766 per ticker). The forecasting samples end on 2025-11-25, the last date of
`data-2025-11-26.csv`. The first forecast year is 2020; the rolling window is 5 years; models
are re-estimated yearly.
* **ML grids.** The ML scripts use their in-script hyperparameter grids (narrower than Table B1 for stocks given the longer compute time faced).

See [KNOWN\_ISSUES.md](KNOWN_ISSUES.md) for what is excluded and why.

## 9\. Licence and citation

* **Code:** licence to be added by the author (`LICENSE`).
* **Data:** the third-party files in `data/` remain under their providers' terms (see
[data/README.md](data/README.md)); cite the providers when you use them. Cite VOLARE as
Cipollini, F., Cruciani, G., Gallo, G. M., Insana, A., Otranto, E., Spagnolo, F. (2026),
VOLatility Archive for Realized Estimates (VOLARE), arXiv:2602.19732,
https://doi.org/10.48550/arXiv.2602.19732.
* **This package:** please cite the paper above.

