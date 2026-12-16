#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
compute_referee_summary_stats_rv_harx_tables.py

Standalone referee-facing summary-statistics script for the RR_Vol revision.

This version produces exactly two LaTeX tables for the paper:

(1) Main-text table:
    Summary statistics columns for
      - S&P 500 realized volatility, HAR variables, and HAR-X predictors
        over the long sample; and
      - cross-sectional stock summaries for realized volatility and the two
        stock-specific predictors used in the stock models.

(2) Appendix table:
    Ticker-level realized-volatility summary statistics for each of the
    40 stocks plus the matched-sample S&P 500.

The summary-statistics columns are:
    Mean, Median, Std. deviation, Minimum, Maximum, Skewness, Excess kurtosis.

Realized volatility is measured as in the forecasting scripts:
    rv_pct = 100 * sqrt(rv)

This is intentionally not annualized.

The script does NOT import the GRU/HAR-X model script.  It directly replicates
its relevant data construction: S&P/index realized-measure mapping, stock RV5
mapping, HAR variables, HAR-X predictors, auxiliary data merges, and stock
activity predictors.

Run in Spyder:
    Open this file and press Run.  Command-line arguments are optional.

Default output folder:
    P:\qra\Rehim\Vol_RR\DescriptiveStats_Referee\latex

Required LaTeX packages:
    \usepackage{booktabs,graphicx}
"""
from __future__ import annotations

import replication_paths as repl_paths  # [REPL-PATH] added
import argparse
import os
import re
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

SCRIPT_VERSION = "2026-07-24-main-appendix-summary-stats-tables"

# =============================================================================
# USER SETTINGS
# =============================================================================
BASE_DIR = str(repl_paths.REPLICATION_ROOT)  # [REPL-PATH] was: BASE_DIR = r"P:\qra\Rehim\Vol_RR"
DATA_DIR = str(repl_paths.DATA_DIR)  # [REPL-PATH] was: DATA_DIR = ""  # blank -> BASE_DIR/Data
OUT_DIR = str(repl_paths.DESCRIPTIVE_DIR / "DescriptiveStats_Referee")  # [REPL-PATH] was: OUT_DIR = r"P:\qra\Rehim\Vol_RR\DescriptiveStats_Referee"

MAIN_CSV = "data-2025-11-26.csv"
NEWS_CSV = "news_sentiment_data_frsf_Dec2025.csv"
ADS_CSV = "ADS_Index_Dec2025.csv"
FF_CSV = "F-F_Research_Data_5_Factors_Dec2025.csv"
T3M_CSV = "T3M.csv"
CISS_CSV = "US_CISS_Data.csv"
T10Y3M_CSV = "T10Y3M_Dec2025.csv"
EPU_CSV = "EPU_Index.csv"
GPR_CSV = "GPR.csv"

STOCK_DATA_CSV = str(repl_paths.VOLARE_CSV)  # [REPL-PATH] was: STOCK_DATA_CSV = r"P:\qra\Rehim\Vol_RR\Stocks\Volare_Data\realized_variance_stocks.csv"

# Same realized-measure mappings used in the GRU/HAR-X scripts.
INDEX_TARGET_RV_COL = "scaled_rv"
STOCK_TARGET_RV_COL = "rv5"

LONG_START_YEAR = 1996
LONG_END_YEAR = 2025
SHORT_START_YEAR = 2015
SHORT_END_YEAR = 2025

# For the S&P 500 HAR-X table, use the common nonmissing sample after all listed
# variables are constructed. This approximates the predictor-complete sample used
# in HAR-X/ML model construction. Set to False to summarize each variable on its
# own available sample.
SP500_USE_COMMON_NONMISSING_SAMPLE = True

# S&P 500 switch (replication change, approved by Remi): "auto" | "yes" | "no".
# The environment variable TABLE1_INCLUDE_SP500 overrides it.
#   auto: include the S&P 500 rows only if MAIN_CSV has an S&P realized-variance column.
#   no:   skip the six S&P 500 rows of Table 1 (realized volatility, HAR weekly/monthly,
#         downside returns) and the S&P 500 row of Table C2. The predictor rows of
#         Panel A are still computed on the MAIN_CSV dates. If MAIN_CSV has the 0/1
#         column SP500_SAMPLE_FLAG_COL, only dates flagged 1 are used, which is the
#         paper's common non-missing sample, so those rows match the paper exactly.
INCLUDE_SP500 = os.environ.get("TABLE1_INCLUDE_SP500", "auto").strip().lower()
SP500_SAMPLE_FLAG_COL = "table1_sample"
SP500_ONLY_VARIABLES = {"rv_pct", "har_1", "har_5", "har_22", "r_neg_avg_1", "r_neg_avg_5", "r_neg_avg_22"}

ZIP_OUTPUT = True

STOCK_SYMBOLS = [
    "AAPL", "ADBE", "AMD", "AMGN", "AMZN", "AXP", "BA", "CAT", "CRM", "CSCO",
    "CVX", "DIS", "GE", "GOOGL", "GS", "HD", "HON", "IBM", "JNJ", "JPM",
    "KO", "MCD", "META", "MMM", "MRK", "MSFT", "NFLX", "NKE", "NVDA", "ORCL",
    "PG", "PM", "SHW", "TRV", "TSLA", "UNH", "V", "VZ", "WMT", "XOM",
]

# =============================================================================
# Formatting utilities
# =============================================================================
def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def latex_escape(x: Any) -> str:
    text = str(x)
    repl = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
        "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(repl.get(ch, ch) for ch in text)


def fmt_float(x: Any, digits: int = 3) -> str:
    try:
        v = float(x)
    except Exception:
        return ""
    if not np.isfinite(v):
        return ""
    return f"{v:.{digits}f}"


def fmt_int(x: Any) -> str:
    try:
        if pd.isna(x):
            return ""
        return f"{int(round(float(x))):,}"
    except Exception:
        return ""


def safe_log(x: pd.Series, eps: float = 1e-12) -> pd.Series:
    return np.log(pd.to_numeric(x, errors="coerce").clip(lower=eps))


def clean_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()


def stat_dict(s: pd.Series) -> Dict[str, Any]:
    """Time-series summary stats. Kurtosis is Fisher excess kurtosis."""
    x = clean_numeric(s)
    if len(x) == 0:
        return {
            "N": 0,
            "Mean": np.nan,
            "Median": np.nan,
            "Std": np.nan,
            "Min": np.nan,
            "Max": np.nan,
            "Skewness": np.nan,
            "Excess_Kurtosis": np.nan,
        }
    return {
        "N": int(len(x)),
        "Mean": float(x.mean()),
        "Median": float(x.median()),
        "Std": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
        "Min": float(x.min()),
        "Max": float(x.max()),
        "Skewness": float(x.skew()) if len(x) > 2 else np.nan,
        "Excess_Kurtosis": float(x.kurt()) if len(x) > 3 else np.nan,
    }


# =============================================================================
# Date and file utilities
# =============================================================================
def parse_mixed_date_series(s: pd.Series) -> pd.Series:
    s_str = s.astype(str).str.strip()
    s_str = s_str.replace({"": np.nan, "nan": np.nan, "NaN": np.nan, "None": np.nan})
    dt = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    mask_8 = s_str.str.fullmatch(r"\d{8}", na=False)
    if mask_8.any():
        dt.loc[mask_8] = pd.to_datetime(s_str.loc[mask_8], format="%Y%m%d", errors="coerce")
    mask_rest = ~mask_8
    if mask_rest.any():
        dt.loc[mask_rest] = pd.to_datetime(s_str.loc[mask_rest], errors="coerce")
    try:
        if getattr(dt.dt, "tz", None) is not None:
            dt = dt.dt.tz_localize(None)
    except Exception:
        pass
    return dt.dt.normalize()


def find_date_column(df: pd.DataFrame) -> str:
    for c in ["Date", "date", "DATE", "datetime", "Datetime", "timestamp", "Timestamp", "time", "Time"]:
        if c in df.columns:
            return c
    first = str(df.columns[0])
    parsed = parse_mixed_date_series(df[first])
    if parsed.notna().mean() > 0.80:
        return first
    raise ValueError("Could not identify a date column.")


def read_table_with_date_index(path: Path, date_col: Optional[str] = None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    if date_col is None:
        date_col = find_date_column(df)
    dt = parse_mixed_date_series(df[date_col])
    if dt.isna().sum() == len(df):
        raise ValueError(f"No parseable dates found in {path} column {date_col}.")
    df = df.loc[dt.notna()].copy()
    dt = dt.loc[dt.notna()]
    df[date_col] = dt
    df = df.set_index(date_col).sort_index()
    if df.index.has_duplicates:
        df = df.groupby(level=0).last().sort_index()
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="ignore")
    return df


def normalize_columns(columns: Sequence[Any]) -> Dict[str, str]:
    return {str(c).strip().lower(): str(c) for c in columns}


def find_col(df: pd.DataFrame, candidates: Sequence[str], *, required: bool = False, context: str = "") -> Optional[str]:
    lookup = normalize_columns(df.columns)
    for cand in candidates:
        if not cand:
            continue
        key = str(cand).strip().lower()
        if key in lookup:
            return lookup[key]
    loose = {re.sub(r"[^a-z0-9]", "", str(c).lower()): str(c) for c in df.columns}
    for cand in candidates:
        if not cand:
            continue
        key = re.sub(r"[^a-z0-9]", "", str(cand).lower())
        if key in loose:
            return loose[key]
    if required:
        raise ValueError(f"Could not find required column in {context}: any of {list(candidates)}")
    return None


def resolve_path(root: Path, name: str) -> Path:
    p = Path(str(name))
    return p if p.is_absolute() else root / p


def restrict_years_df(df: pd.DataFrame, start_year: int, end_year: int) -> pd.DataFrame:
    return df.loc[f"{int(start_year)}-01-01": f"{int(end_year)}-12-31"].copy()


def rv_to_pct(rv: pd.Series) -> pd.Series:
    rv_num = pd.to_numeric(rv, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return 100.0 * np.sqrt(rv_num.clip(lower=0.0))


def path_config(args: argparse.Namespace) -> Dict[str, Path]:
    base = Path(args.base_dir or BASE_DIR)
    data_dir = Path(args.data_dir) if args.data_dir else base / "Data"
    out_dir = Path(args.out_dir or OUT_DIR)
    return {
        "base_dir": base,
        "data_dir": data_dir,
        "out_dir": out_dir,
        "main_csv": resolve_path(data_dir, args.main_csv or MAIN_CSV),
        "news_csv": resolve_path(data_dir, args.news_csv or NEWS_CSV),
        "ads_csv": resolve_path(data_dir, args.ads_csv or ADS_CSV),
        "ff_csv": resolve_path(data_dir, args.ff_csv or FF_CSV),
        "t3m_csv": resolve_path(data_dir, args.t3m_csv or T3M_CSV),
        "ciss_csv": resolve_path(data_dir, args.ciss_csv or CISS_CSV),
        "t10y3m_csv": resolve_path(data_dir, args.t10y3m_csv or T10Y3M_CSV),
        "epu_csv": resolve_path(data_dir, args.epu_csv or EPU_CSV),
        "gpr_csv": resolve_path(data_dir, args.gpr_csv or GPR_CSV),
        "stock_data_csv": Path(args.stock_data_csv or STOCK_DATA_CSV),
    }


# =============================================================================
# S&P/index construction
# =============================================================================
def load_aux_file(path: Path, expected_cols: Sequence[str]) -> Optional[pd.DataFrame]:
    if not path.exists():
        print(f"WARNING: auxiliary file not found and will be skipped: {path}")
        return None
    aux = read_table_with_date_index(path)
    keep: List[str] = []
    for col in expected_cols:
        found = find_col(aux, [col], required=False, context=str(path))
        if found is not None:
            keep.append(found)
    if not keep:
        print(f"WARNING: auxiliary file has none of expected columns and will be skipped: {path}")
        return None
    out = aux[keep].copy()
    rename = {}
    for c in out.columns:
        for target in expected_cols:
            if re.sub(r"[^a-z0-9]", "", str(c).lower()) == re.sub(r"[^a-z0-9]", "", str(target).lower()):
                rename[c] = target
                break
    out = out.rename(columns=rename)
    for c in out.columns:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def load_sp500_merged(paths: Dict[str, Path], args: argparse.Namespace, include_sp500: bool = True) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    main = read_table_with_date_index(paths["main_csv"])
    target_col = find_col(
        main,
        [args.index_target_rv_col, INDEX_TARGET_RV_COL, "scaled_rv", "rv", "RV", "rv5"],
        required=include_sp500,
        context="S&P/index realized variance",
    )
    out = main.copy()
    if not include_sp500:
        target_col = None
        out = out.drop(columns=[c for c in ["rv", "RV", "rv5", "scaled_rv", "close", "log_return"] if c in out.columns])
    elif target_col != "rv":
        if "rv" in out.columns and "rv_original" not in out.columns:
            out["rv_original"] = out["rv"]
        out["rv"] = out[target_col]

    aux_specs = [
        (paths["news_csv"], ["NewsSInd"]),
        (paths["ads_csv"], ["ADS"]),
        (paths["ff_csv"], ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]),
        (paths["t3m_csv"], ["T3M"]),
        (paths["ciss_csv"], ["CISS"]),
        (paths["t10y3m_csv"], ["T10Y3M"]),
        (paths["epu_csv"], ["EPU"]),
        (paths["gpr_csv"], ["GPR_AI"]),
    ]
    for path, cols in aux_specs:
        aux = load_aux_file(path, cols)
        if aux is not None:
            out = out.join(aux, how="left")

    # Forward-fill auxiliary predictors exactly as in the model data construction.
    aux_cols = [
        "NewsSInd", "ADS", "Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF",
        "T3M", "CISS", "T10Y3M", "EPU", "GPR_AI",
    ]
    present = [c for c in aux_cols if c in out.columns]
    if present:
        out[present] = out[present].ffill()

    meta = {"index_target_rv_column": target_col}
    return out.sort_index(), meta


def add_sp500_engineered_predictors(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().sort_index()
    if "rv" in out.columns:
        out["rv_pct"] = rv_to_pct(out["rv"])

        # HAR variables at forecast origin t.
        out["har_1"] = out["rv_pct"].rolling(window=1, min_periods=1).mean()
        out["har_5"] = out["rv_pct"].rolling(window=5, min_periods=5).mean()
        out["har_22"] = out["rv_pct"].rolling(window=22, min_periods=22).mean()

    if "log_return" not in out.columns:
        close_col = find_col(out, ["close", "Close", "PX_LAST", "price", "Price"], required=False)
        if close_col is not None:
            out["log_return"] = np.log(pd.to_numeric(out[close_col], errors="coerce")).diff()
    if "log_return" in out.columns:
        r = pd.to_numeric(out["log_return"], errors="coerce")
        for h in (1, 5, 22):
            avg = r.shift(1) if h == 1 else r.shift(1).rolling(window=h, min_periods=h).mean()
            out[f"r_avg_{h}"] = avg
            out[f"r_neg_avg_{h}"] = np.minimum(0.0, avg)

    if "vix" in out.columns:
        out["log_vix"] = safe_log(out["vix"])
    if "T3M" in out.columns:
        out["d_T3M"] = pd.to_numeric(out["T3M"], errors="coerce").diff(1)
    if "EPU" in out.columns:
        out["log_EPU"] = safe_log(out["EPU"])
    if "GPR_AI" in out.columns:
        out["log_GPR_AI"] = safe_log(out["GPR_AI"])
    return out


SP500_VARIABLES = [
    ("rv_pct", "Realized volatility"),
    ("har_1", "HAR daily"),
    ("har_5", "HAR weekly"),
    ("har_22", "HAR monthly"),
    ("log_vix", "Log VIX"),
    ("NewsSInd", "News sentiment"),
    ("ADS", "ADS index"),
    ("Mkt-RF", "Mkt--RF"),
    ("SMB", "SMB"),
    ("HML", "HML"),
    ("RMW", "RMW"),
    ("CMA", "CMA"),
    ("d_T3M", "$\\Delta$ T3M"),
    ("CISS", "CISS"),
    ("T10Y3M", "T10Y3M"),
    ("log_EPU", "Log EPU"),
    ("log_GPR_AI", "Log GPR"),
    ("r_neg_avg_1", "Downside return, 1-day"),
    ("r_neg_avg_5", "Downside return, 5-day"),
    ("r_neg_avg_22", "Downside return, 22-day"),
]


# =============================================================================
# Stock data construction
# =============================================================================
def load_stock_file(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Stock data file not found: {path}")
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)


def detect_ticker_column(df: pd.DataFrame) -> Optional[str]:
    return find_col(df, ["symbol", "ticker", "asset", "permno", "ric", "stock", "stk", "Name", "name"])


def stock_column_candidates(kind: str) -> List[str]:
    if kind == "volume":
        return [
            "volume", "Volume", "VOL", "vol", "share_volume", "shares", "total_volume",
            "nshares", "num_shares", "numshares", "turnover_volume", "turnover", "dollar_volume",
            "dollarvolume", "dollar_vol",
        ]
    if kind == "trades":
        return [
            "ntrades", "NTrades", "num_trades", "numTrades", "number_of_trades", "numbertrades",
            "trades", "Trades", "n_trade", "n_trades", "nb_trades", "numoftrades", "trade_count",
            "tradecount", "count_trades",
        ]
    raise ValueError(kind)


def dlog_series(x: pd.Series) -> pd.Series:
    xnum = pd.to_numeric(x, errors="coerce")
    return safe_log(xnum).diff(1)


def extract_stock_series(stock_all: pd.DataFrame, symbol: str, args: argparse.Namespace) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    stock = stock_all.copy()
    date_col = find_date_column(stock)
    stock[date_col] = parse_mixed_date_series(stock[date_col])
    stock = stock.loc[stock[date_col].notna()].copy()
    ticker_col = detect_ticker_column(stock)
    symbol_upper = str(symbol).strip().upper()
    detection: Dict[str, Any] = {"Ticker": symbol_upper, "ticker_column": ticker_col or ""}

    if ticker_col is not None:
        sub = stock.loc[stock[ticker_col].astype(str).str.strip().str.upper() == symbol_upper].copy()
        if sub.empty:
            raise ValueError(f"Ticker {symbol_upper} not found in stock data column {ticker_col}.")
    else:
        # Wide fallback for columns such as AAPL_rv5, AAPL_volume, etc.
        sub = stock.copy()
        sym = symbol_upper.lower()
        rename: Dict[str, str] = {}
        for c in sub.columns:
            lc = str(c).lower()
            if str(c) == date_col or sym not in lc:
                continue
            clean = re.sub(r"[^a-z0-9]+", "_", lc.replace(sym, "")).strip("_")
            if "rv5" in clean or clean in {"rv", "realized_variance"}:
                rename[c] = "rv5"
            elif any(k in clean for k in ["volume", "vol", "turnover"]):
                rename[c] = "volume"
            elif any(k in clean for k in ["trade", "ntrades", "numtrades"]):
                rename[c] = "ntrades"
        if rename:
            sub = sub[[date_col] + list(rename.keys())].rename(columns=rename)

    sub = sub.set_index(date_col).sort_index()
    if sub.index.has_duplicates:
        sub = sub.groupby(level=0).last().sort_index()

    rv_col = find_col(
        sub,
        [args.stock_target_rv_col, STOCK_TARGET_RV_COL, "rv5", "RV5", "rv_5", "realized_variance_5", "rv", "RV", "realized_variance"],
        required=True,
        context=f"stock realized variance for {symbol_upper}",
    )
    vol_col = find_col(sub, stock_column_candidates("volume"), required=False, context=f"stock volume for {symbol_upper}")
    trd_col = find_col(sub, stock_column_candidates("trades"), required=False, context=f"stock trades for {symbol_upper}")

    out = pd.DataFrame(index=sub.index)
    out["rv_pct"] = rv_to_pct(sub[rv_col])
    out["dlog_volume"] = dlog_series(sub[vol_col]) if vol_col is not None else np.nan
    out["dlog_trades"] = dlog_series(sub[trd_col]) if trd_col is not None else np.nan

    detection.update({
        "rv_column": rv_col,
        "volume_column": vol_col or "",
        "trades_column": trd_col or "",
        "start_raw": str(out["rv_pct"].dropna().index.min().date()) if out["rv_pct"].notna().any() else "",
        "end_raw": str(out["rv_pct"].dropna().index.max().date()) if out["rv_pct"].notna().any() else "",
        "n_raw_valid_rv": int(out["rv_pct"].notna().sum()),
        "n_raw_valid_dlog_volume": int(out["dlog_volume"].notna().sum()),
        "n_raw_valid_dlog_trades": int(out["dlog_trades"].notna().sum()),
    })
    return out, detection


# =============================================================================
# Summary construction
# =============================================================================
def summarize_sp500_long_table(spx: pd.DataFrame, variables: Sequence[Tuple[str, str]], args: argparse.Namespace) -> pd.DataFrame:
    d = restrict_years_df(spx, args.long_start_year, args.long_end_year)
    present = [(v, lab) for v, lab in variables if v in d.columns]
    if "rv_pct" not in d.columns and SP500_SAMPLE_FLAG_COL in d.columns:
        # No S&P 500 data: use the dates of the paper's common sample, flagged in MAIN_CSV.
        d = d.loc[pd.to_numeric(d[SP500_SAMPLE_FLAG_COL], errors="coerce").eq(1)].copy()
    if bool(args.sp500_common_sample) and present:
        d = d.dropna(subset=[v for v, _ in present], how="any").copy()
    rows: List[Dict[str, Any]] = []
    for var, label in present:
        x = clean_numeric(d[var])
        row = {
            "Panel": "S&P 500 long sample",
            "Variable": var,
            "Label": label,
            "Start": str(x.index.min().date()) if len(x) else "",
            "End": str(x.index.max().date()) if len(x) else "",
        }
        row.update(stat_dict(x))
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_stock_variable(asset: str, df: pd.DataFrame, var: str, label: str, args: argparse.Namespace) -> Dict[str, Any]:
    d = restrict_years_df(df, args.short_start_year, args.short_end_year)
    x = clean_numeric(d[var]) if var in d.columns else clean_numeric(pd.Series(dtype=float))
    row = {
        "Asset": asset,
        "Variable": var,
        "Label": label,
        "Start": str(x.index.min().date()) if len(x) else "",
        "End": str(x.index.max().date()) if len(x) else "",
    }
    row.update(stat_dict(x))
    return row


def stock_cross_section_average_rows(stock_by_variable: pd.DataFrame) -> pd.DataFrame:
    """
    Main-text stock rows: cross-sectional averages of ticker-level time-series
    statistics.  Example: the Mean column for stock RV is the average, across
    the 40 stocks, of each ticker's time-series mean RV.
    """
    if stock_by_variable.empty:
        return pd.DataFrame()
    stats = ["Mean", "Median", "Std", "Min", "Max", "Skewness", "Excess_Kurtosis"]
    label_map = {
        "rv_pct": "Stocks: realized volatility",
        "dlog_volume": r"Stocks: $\Delta\log$(volume)",
        "dlog_trades": r"Stocks: $\Delta\log$(trades)",
    }
    panel_map = {
        "rv_pct": "40-stock cross-section",
        "dlog_volume": "40-stock stock-specific predictors",
        "dlog_trades": "40-stock stock-specific predictors",
    }
    rows: List[Dict[str, Any]] = []
    for var, g in stock_by_variable.groupby("Variable", sort=False):
        row: Dict[str, Any] = {
            "Panel": panel_map.get(str(var), "40-stock cross-section"),
            "Variable": str(var),
            "Label": label_map.get(str(var), str(var)),
            "N_assets": int(g["Asset"].nunique()),
            "Aggregation": "Cross-sectional average of ticker-level time-series statistics",
        }
        for stat in stats:
            vals = pd.to_numeric(g[stat], errors="coerce").dropna()
            row[stat] = float(vals.mean()) if len(vals) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def build_main_text_table_rows(sp500_long_stats: pd.DataFrame, stock_cross_rows: pd.DataFrame) -> pd.DataFrame:
    cols = ["Panel", "Variable", "Label", "Mean", "Median", "Std", "Min", "Max", "Skewness", "Excess_Kurtosis"]
    a = sp500_long_stats.copy()
    b = stock_cross_rows.copy()
    for df in [a, b]:
        for c in cols:
            if c not in df.columns:
                df[c] = np.nan
    return pd.concat([a[cols], b[cols]], ignore_index=True)


def build_appendix_rv_rows(stock_by_variable: pd.DataFrame, spx_short_rv_row: Dict[str, Any]) -> pd.DataFrame:
    d = stock_by_variable.loc[stock_by_variable["Variable"].eq("rv_pct")].copy()
    if spx_short_rv_row is None:
        return d.sort_values("Asset").reset_index(drop=True)
    spx = pd.DataFrame([spx_short_rv_row])
    out = pd.concat([d, spx], ignore_index=True)
    out["_sort"] = out["Asset"].apply(lambda x: "ZZZZ" if str(x).upper() in {"S&P 500", "SP500", "SPX"} else str(x))
    out = out.sort_values("_sort").drop(columns=["_sort"])
    return out


# =============================================================================
# LaTeX writers
# =============================================================================
def write_main_text_summary_table(df: pd.DataFrame, path: Path, args: argparse.Namespace) -> None:
    d = df.copy()
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Summary statistics for realized volatility and predictors}",
        r"\label{tab:summary_stats_rv_harx_stocks}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"Panel & Variable & Mean & Median & Std. dev. & Min. & Max. & Skew. & Ex. kurt. \\",
        r"\midrule",
    ]
    last_panel = None
    for _, r in d.iterrows():
        panel = str(r.get("Panel", ""))
        if last_panel is not None and panel != last_panel:
            lines.append(r"\addlinespace")
        display_panel = panel if panel != last_panel else ""
        lines.append(
            f"{latex_escape(display_panel)} & {latex_escape(r['Label'])} & "
            f"{fmt_float(r['Mean'])} & {fmt_float(r['Median'])} & {fmt_float(r['Std'])} & "
            f"{fmt_float(r['Min'])} & {fmt_float(r['Max'])} & {fmt_float(r['Skewness'])} & {fmt_float(r['Excess_Kurtosis'])} \\")
        last_panel = panel
    sample_note = "common nonmissing predictor sample" if args.sp500_common_sample else "variable-specific available samples"
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\begin{minipage}{0.98\textwidth}",
        r"\footnotesize",
        rf"\textit{{Notes:}} Realized volatility is $rv\_pct_t=100\sqrt{{RV_t}}$, not annualized. "
        rf"The S\&P 500 rows use the {int(args.long_start_year)}--{int(args.long_end_year)} long sample and the {sample_note}. "
        rf"The HAR variables are computed at forecast origin $t$ using realized volatility through $t$. "
        rf"The stock rows report cross-sectional averages across the 40 individual stocks of ticker-level time-series statistics over {int(args.short_start_year)}--{int(args.short_end_year)}. "
        r"Kurtosis is reported as excess kurtosis.",
        r"\end{minipage}",
        r"\end{table}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_appendix_ticker_rv_table(df: pd.DataFrame, path: Path, args: argparse.Namespace) -> None:
    d = df.copy()
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Matched-sample realized-volatility summary statistics by asset}",
        r"\label{tab:appendix_ticker_rv_summary_stats}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Asset & Mean & Median & Std. dev. & Min. & Max. & Skew. & Ex. kurt. \\",
        r"\midrule",
    ]
    for _, r in d.iterrows():
        lines.append(
            f"{latex_escape(r['Asset'])} & {fmt_float(r['Mean'])} & {fmt_float(r['Median'])} & "
            f"{fmt_float(r['Std'])} & {fmt_float(r['Min'])} & {fmt_float(r['Max'])} & "
            f"{fmt_float(r['Skewness'])} & {fmt_float(r['Excess_Kurtosis'])} \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\begin{minipage}{0.98\textwidth}",
        r"\footnotesize",
        rf"\textit{{Notes:}} The table reports realized-volatility summary statistics for the matched {int(args.short_start_year)}--{int(args.short_end_year)} sample. "
        r"Realized volatility is $rv\_pct_t=100\sqrt{RV_t}$. "
        r"For the individual stocks, $RV_t$ is the RV5 measure used in the forecasting scripts; the S\&P 500 row uses the matched-sample index realized-volatility measure. "
        r"Kurtosis is reported as excess kurtosis. The S\&P 500 row is reported last.",
        r"\end{minipage}",
        r"\end{table}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_coverage_table(coverage: pd.DataFrame, path: Path) -> None:
    d = coverage.copy()
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Sample coverage for summary-statistics tables}",
        r"\label{tab:summary_stats_sample_coverage}",
        r"\begin{tabular}{lllrr}",
        r"\toprule",
        r"Table & Sample & Asset/Variable & Start--End & $N$ \\",
        r"\midrule",
    ]
    for _, r in d.iterrows():
        se = f"{r.get('Start','')}--{r.get('End','')}"
        lines.append(f"{latex_escape(r['Table'])} & {latex_escape(r['Sample'])} & {latex_escape(r['Name'])} & {latex_escape(se)} & {fmt_int(r['N'])} \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_master_tex(tex_dir: Path) -> None:
    lines = [
        r"% Master file for RR_Vol summary-statistics tables.",
        r"% Required packages: \usepackage{booktabs,graphicx}",
        r"\input{table_1_main_summary_stats_rv_harx_stocks.tex}",
        r"\input{table_2_appendix_ticker_rv_summary_stats.tex}",
        r"% Optional audit table:",
        r"% \input{table_a_summary_stats_sample_coverage.tex}",
    ]
    (tex_dir / "master_referee_summary_statistics_tables.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# CLI and main
# =============================================================================
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="RR_Vol referee summary-statistics tables.")
    ap.add_argument("--base-dir", default=os.environ.get("RR_VOL_BASE_DIR", BASE_DIR))
    ap.add_argument("--data-dir", default=os.environ.get("RR_VOL_DATA_DIR", DATA_DIR))
    ap.add_argument("--out-dir", default=os.environ.get("RR_VOL_SUMMARY_OUTDIR", OUT_DIR))
    ap.add_argument("--main-csv", default=os.environ.get("RR_VOL_MAIN_CSV", MAIN_CSV))
    ap.add_argument("--news-csv", default=NEWS_CSV)
    ap.add_argument("--ads-csv", default=ADS_CSV)
    ap.add_argument("--ff-csv", default=FF_CSV)
    ap.add_argument("--t3m-csv", default=T3M_CSV)
    ap.add_argument("--ciss-csv", default=CISS_CSV)
    ap.add_argument("--t10y3m-csv", default=T10Y3M_CSV)
    ap.add_argument("--epu-csv", default=EPU_CSV)
    ap.add_argument("--gpr-csv", default=GPR_CSV)
    ap.add_argument("--stock-data-csv", default=os.environ.get("RR_VOL_STOCK_DATA_CSV", STOCK_DATA_CSV))
    ap.add_argument("--index-target-rv-col", default=INDEX_TARGET_RV_COL)
    ap.add_argument("--stock-target-rv-col", default=STOCK_TARGET_RV_COL)
    ap.add_argument("--stock-symbols", default=",".join(STOCK_SYMBOLS))
    ap.add_argument("--long-start-year", type=int, default=LONG_START_YEAR)
    ap.add_argument("--long-end-year", type=int, default=LONG_END_YEAR)
    ap.add_argument("--short-start-year", type=int, default=SHORT_START_YEAR)
    ap.add_argument("--short-end-year", type=int, default=SHORT_END_YEAR)
    ap.add_argument("--sp500-common-sample", action="store_true", default=SP500_USE_COMMON_NONMISSING_SAMPLE)
    ap.add_argument("--sp500-variable-specific-samples", dest="sp500_common_sample", action="store_false")
    ap.add_argument("--zip-output", action="store_true", default=ZIP_OUTPUT)
    ap.add_argument("--no-zip-output", dest="zip_output", action="store_false")
    args, unknown = ap.parse_known_args()
    if unknown:
        print(f"Ignoring unrecognized Spyder/command-line arguments: {unknown}")
    return args


def main() -> None:
    print(f"Running {Path(__file__).name} | version {SCRIPT_VERSION}")
    args = parse_args()
    paths = path_config(args)
    out_dir = ensure_dir(paths["out_dir"])
    csv_dir = ensure_dir(out_dir / "csv")
    tex_dir = ensure_dir(out_dir / "latex")

    print("Output directory:", out_dir)
    print("S&P/index file:", paths["main_csv"])
    print("Stock file:", paths["stock_data_csv"])
    print("Realized volatility formula: rv_pct = 100 * sqrt(rv)")

    # ------------------------------------------------------------------
    # S&P 500 long-sample rows for main table
    # ------------------------------------------------------------------
    if INCLUDE_SP500 not in {"auto", "yes", "no"}:
        raise ValueError(f"INCLUDE_SP500 must be 'auto', 'yes' or 'no', not {INCLUDE_SP500!r}")
    if INCLUDE_SP500 == "auto":
        main_cols = read_table_with_date_index(paths["main_csv"]).columns
        rv_candidates = [args.index_target_rv_col, INDEX_TARGET_RV_COL, "scaled_rv", "rv", "RV", "rv5"]
        include_sp500 = any(c in main_cols for c in rv_candidates if c)
    else:
        include_sp500 = INCLUDE_SP500 == "yes"
    print(f"S&P 500 rows included: {include_sp500} (INCLUDE_SP500={INCLUDE_SP500!r})")

    spx_raw, spx_meta = load_sp500_merged(paths, args, include_sp500=include_sp500)
    spx = add_sp500_engineered_predictors(spx_raw)
    sp500_variables = SP500_VARIABLES if include_sp500 else [
        (v, lab) for v, lab in SP500_VARIABLES if v not in SP500_ONLY_VARIABLES]
    spx_present = [(v, lab) for v, lab in sp500_variables if v in spx.columns]
    spx_missing = [v for v, _ in sp500_variables if v not in spx.columns]
    if spx_missing:
        print("WARNING: missing S&P/HAR-X variables skipped:", spx_missing)

    sp500_long_stats = summarize_sp500_long_table(spx, spx_present, args)

    # Matched S&P 500 RV row for Appendix table (skipped without S&P 500 data).
    spx_short_rv_row = summarize_stock_variable(
        "S&P 500", spx[["rv_pct"]].copy(), "rv_pct", "Realized volatility", args
    ) if include_sp500 else None

    # ------------------------------------------------------------------
    # Stock rows
    # ------------------------------------------------------------------
    stock_all = load_stock_file(paths["stock_data_csv"])
    stock_symbols = [s.strip().upper() for s in str(args.stock_symbols).split(",") if s.strip()]
    stock_var_rows: List[Dict[str, Any]] = []
    detection_rows: List[Dict[str, Any]] = []
    failure_rows: List[Dict[str, Any]] = []

    variables_stock = [
        ("rv_pct", "Realized volatility"),
        ("dlog_volume", r"$\Delta\log$(volume)"),
        ("dlog_trades", r"$\Delta\log$(trades)"),
    ]
    print("Processing stock tickers...")
    for sym in stock_symbols:
        try:
            stock_df, det = extract_stock_series(stock_all, sym, args)
            detection_rows.append(det)
            for var, label in variables_stock:
                stock_var_rows.append(summarize_stock_variable(sym, stock_df, var, label, args))
            rv_n = [r for r in stock_var_rows if r["Asset"] == sym and r["Variable"] == "rv_pct"][-1]["N"]
            print(f"  {sym}: N_RV={rv_n}")
        except Exception as exc:
            failure_rows.append({"Ticker": sym, "Error": f"{type(exc).__name__}: {exc}"})
            print(f"  FAIL {sym}: {type(exc).__name__}: {exc}")

    stock_by_variable = pd.DataFrame(stock_var_rows)
    stock_cross_rows = stock_cross_section_average_rows(stock_by_variable)
    main_table = build_main_text_table_rows(sp500_long_stats, stock_cross_rows)
    appendix_rv = build_appendix_rv_rows(stock_by_variable, spx_short_rv_row)

    # Coverage/audit rows retained in CSV and optional LaTeX file.
    coverage_rows: List[Dict[str, Any]] = []
    for _, r in sp500_long_stats.iterrows():
        coverage_rows.append({
            "Table": "Main",
            "Sample": "S&P 500 long",
            "Name": r.get("Label", ""),
            "Start": r.get("Start", ""),
            "End": r.get("End", ""),
            "N": r.get("N", np.nan),
        })
    for _, r in appendix_rv.iterrows():
        coverage_rows.append({
            "Table": "Appendix RV",
            "Sample": "Matched sample",
            "Name": r.get("Asset", ""),
            "Start": r.get("Start", ""),
            "End": r.get("End", ""),
            "N": r.get("N", np.nan),
        })
    coverage = pd.DataFrame(coverage_rows)

    # ------------------------------------------------------------------
    # Write CSV audit outputs
    # ------------------------------------------------------------------
    pd.DataFrame([spx_meta]).to_csv(csv_dir / "sp500_realized_measure_mapping.csv", index=False)
    pd.DataFrame({"Variable": [v for v, _ in spx_present], "Label": [lab for _, lab in spx_present]}).to_csv(csv_dir / "sp500_harx_predictor_manifest.csv", index=False)
    main_table.to_csv(csv_dir / "table_1_main_summary_stats_rv_harx_stocks.csv", index=False)
    sp500_long_stats.to_csv(csv_dir / "sp500_long_underlying_variable_stats.csv", index=False)
    stock_by_variable.to_csv(csv_dir / "stock40_underlying_variable_stats_by_ticker.csv", index=False)
    stock_cross_rows.to_csv(csv_dir / "stock40_cross_section_rows_used_in_main_table.csv", index=False)
    appendix_rv.to_csv(csv_dir / "table_2_appendix_ticker_rv_summary_stats.csv", index=False)
    coverage.to_csv(csv_dir / "summary_stats_coverage_audit.csv", index=False)
    pd.DataFrame(detection_rows).to_csv(csv_dir / "detected_stock_columns.csv", index=False)
    if failure_rows:
        pd.DataFrame(failure_rows).to_csv(csv_dir / "failures.csv", index=False)

    # ------------------------------------------------------------------
    # Write LaTeX tables
    # ------------------------------------------------------------------
    write_main_text_summary_table(main_table, tex_dir / "table_1_main_summary_stats_rv_harx_stocks.tex", args)
    write_appendix_ticker_rv_table(appendix_rv, tex_dir / "table_2_appendix_ticker_rv_summary_stats.tex", args)
    write_coverage_table(coverage, tex_dir / "table_a_summary_stats_sample_coverage.tex")
    write_master_tex(tex_dir)

    if args.zip_output:
        zip_path = out_dir / "referee_summary_statistics_main_appendix_tables.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in list(csv_dir.glob("*.csv")) + list(tex_dir.glob("*.tex")):
                zf.write(p, arcname=str(p.relative_to(out_dir)))
        print("Wrote ZIP:", zip_path)

    print("Done.")
    print("Main table:", tex_dir / "table_1_main_summary_stats_rv_harx_stocks.tex")
    print("Appendix table:", tex_dir / "table_2_appendix_ticker_rv_summary_stats.tex")
    if failure_rows:
        print("Some tickers failed. See:", csv_dir / "failures.csv")


if __name__ == "__main__":
    main()
