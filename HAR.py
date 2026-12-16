#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
HAR_X_parallel.py

HAR-X / HAR-EN backtesting script with:
  - richer data ingestion from the Vol_RR Data folder
  - flexible predictor engineering from raw columns or transformation specs
  - standard HAR or semivariance-HAR base blocks
  - Elastic Net screening / estimation with forced-in HAR regressors
  - yearly or quarterly re-estimation and evaluation
  - expanding or rolling-by-years windows
  - daily, period-level, overall, and selection/tuning outputs
  - clean output paths under: P:\qra\Rehim\Vol_RR\Results-X\HAR\...

Important implementation note on the Elastic Net protocol
---------------------------------------------------------
The three HAR base regressors are treated as forced-in (unpenalized). To implement
this with sklearn's ElasticNetCV, the script uses a residualization approach:

  1) OLS y on forced regressors (plus intercept)
  2) OLS residualization of each extra predictor on forced regressors
  3) Elastic Net on the residualized extras
  4) Forecast = forced OLS component + Elastic Net component on residualized extras

This yields a practical HAR-EN implementation consistent with the protocol where
core HAR terms are always retained and extra predictors are selected by EN.
"""

from __future__ import annotations

import stock_batch_settings as stock_batch
import json
import math
import os
import traceback
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import ElasticNetCV, ElasticNet
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ============================================================
# 0) Utilities
# ============================================================

def model_symbol_dir(results_root: Union[str, Path], model: str, stock_symbol: str = "") -> Path:
    """Return ResultsRoot/model[/ticker] without relying on an external support module."""
    out = Path(results_root) / str(model)
    if str(stock_symbol).strip():
        out = out / str(stock_symbol).upper().strip()
    return out


def prefixed_name(name: str, stock_symbol: str = "") -> str:
    """Prefix saved model files with the ticker for easier auditing."""
    symbol = str(stock_symbol).upper().strip()
    return f"{symbol}_{name}" if symbol else str(name)

def limit_all_threads(n: int = 1) -> None:
    n = int(n)
    os.environ.setdefault("OMP_NUM_THREADS", str(n))
    os.environ.setdefault("MKL_NUM_THREADS", str(n))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(n))
    os.environ.setdefault("NUMEXPR_NUM_THREADS", str(n))


def ensure_datetime_index(df: pd.DataFrame) -> None:
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame index must be a pandas DatetimeIndex.")


def safe_log(x: pd.Series, eps: float = 1e-12) -> pd.Series:
    return np.log(pd.Series(x, index=x.index).astype(float).clip(lower=eps))


def save_dataframe_snapshot(df: pd.DataFrame, csv_path: Path, *, save_missingness: bool = True) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    if isinstance(out.index, pd.DatetimeIndex):
        out = out.copy()
        out.index.name = out.index.name or "Date"
    out.to_csv(csv_path, index=True)
    if save_missingness:
        miss = pd.DataFrame({
            "column": out.columns,
            "missing_count": [int(out[c].isna().sum()) for c in out.columns],
            "missing_pct": [float(out[c].isna().mean()) for c in out.columns],
            "dtype": [str(out[c].dtype) for c in out.columns],
        }).sort_values(["missing_count", "column"], ascending=[False, True])
        miss.to_csv(csv_path.with_name(csv_path.stem + "_missingness.csv"), index=False)


# ============================================================
# 1) Path resolution / data loading
# ============================================================

def resolve_data_paths(
    *,
    base_dir: str,
    code_dir: str = "",
    data_dir: str = "",
    results_root: str = "",
    main_csv: str = "data-2025-11-26.csv",
    news_csv: str = "news_sentiment_data_frsf_Dec2025.csv",
    ads_csv: str = "ADS_Index_Dec2025.csv",
    ff_csv: str = "F-F_Research_Data_5_Factors_Dec2025.csv",
    t3m_csv: str = "T3M.csv",
    ciss_csv: str = "US_CISS_Data.csv",
    t10y3m_csv: str = "T10Y3M_Dec2025.csv",
    epu_csv: str = "EPU_Index.csv",
    gpr_csv: str = "GPR.csv",
) -> Dict[str, str]:
    base_dir_p = Path(base_dir)
    code_dir_p = Path(code_dir) if str(code_dir).strip() else (base_dir_p / "Code")
    data_dir_p = Path(data_dir) if str(data_dir).strip() else (base_dir_p / "Data")
    results_root_p = Path(results_root) if str(results_root).strip() else (base_dir_p / "Results-X")

    def _resolve(dirp: Path, fname: str) -> str:
        p = Path(str(fname).strip())
        return str(p if p.is_absolute() else dirp / p)

    return {
        "base_dir": str(base_dir_p),
        "code_dir": str(code_dir_p),
        "data_dir": str(data_dir_p),
        "results_root": str(results_root_p),
        "main_csv": _resolve(data_dir_p, main_csv),
        "news_csv": _resolve(data_dir_p, news_csv),
        "ads_csv": _resolve(data_dir_p, ads_csv),
        "ff_csv": _resolve(data_dir_p, ff_csv),
        "t3m_csv": _resolve(data_dir_p, t3m_csv),
        "ciss_csv": _resolve(data_dir_p, ciss_csv),
        "t10y3m_csv": _resolve(data_dir_p, t10y3m_csv),
        "epu_csv": _resolve(data_dir_p, epu_csv),
        "gpr_csv": _resolve(data_dir_p, gpr_csv),
    }


MAIN_REQUIRED_COLS = [
    "rv", "close", "log_return", "scaled_rv", "vix",
    "expsmooth_scaled_rv", "expsmooth_scaled_rvol", "rvD", "rvU", "scaled_rvD", "scaled_rvU",
]

OPTIONAL_MAIN_COLS = ["vxmt", "vxv", "vix1d"]


def _parse_mixed_date_series(s: pd.Series) -> pd.Series:
    """
    Robust date parser that handles:
      - standard YYYY-MM-DD / MM/DD/YYYY strings
      - integer-like YYYYMMDD values such as 19960102
      - mixed object/string columns with whitespace
    """
    s_str = s.astype(str).str.strip()
    s_str = s_str.replace({"": np.nan, "nan": np.nan, "NaN": np.nan, "None": np.nan})

    dt = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")

    mask_8 = s_str.str.fullmatch(r"\d{8}", na=False)
    if mask_8.any():
        dt.loc[mask_8] = pd.to_datetime(s_str.loc[mask_8], format="%Y%m%d", errors="coerce")

    mask_rest = ~mask_8
    if mask_rest.any():
        dt.loc[mask_rest] = pd.to_datetime(s_str.loc[mask_rest], errors="coerce")

    return dt


def _read_csv_with_date_index(path: str, date_col: str = "Date") -> pd.DataFrame:
    df = pd.read_csv(path)
    if date_col not in df.columns:
        raise ValueError(f"{path} does not contain date column '{date_col}'.")

    dt = _parse_mixed_date_series(df[date_col])
    if getattr(dt.dt, "tz", None) is not None:
        dt = dt.dt.tz_localize(None)
    dt = dt.dt.normalize()

    bad = int(dt.isna().sum())
    if bad == len(df):
        sample_vals = df[date_col].head(5).tolist()
        raise ValueError(
            f"{path} has no parseable dates in column '{date_col}'. "
            f"Sample raw values: {sample_vals}"
        )
    if bad > 0:
        df = df.loc[~dt.isna()].copy()
        dt = dt.loc[~dt.isna()]

    df[date_col] = dt
    df = df.set_index(date_col).sort_index()
    if df.index.has_duplicates:
        df = df.groupby(level=0).last().sort_index()
    return df


def load_and_merge_raw_data(
    *,
    main_csv: str,
    news_csv: str,
    ads_csv: str,
    ff_csv: str,
    t3m_csv: str,
    ciss_csv: str,
    t10y3m_csv: str,
    epu_csv: str,
    gpr_csv: str,
    date_col: str = "Date",
    ffill_auxiliary: bool = True,
    bfill_auxiliary: bool = False,
) -> pd.DataFrame:
    main = _read_csv_with_date_index(main_csv, date_col=date_col)
    missing = [c for c in MAIN_REQUIRED_COLS if c not in main.columns]
    if missing:
        raise ValueError(f"Main data file is missing required columns: {missing}")

    missing_optional = [c for c in OPTIONAL_MAIN_COLS if c not in main.columns]
    if missing_optional:
        print(f"Main data file optional columns not found and will be skipped: {missing_optional}")

    aux_files = [
        (news_csv, ["NewsSInd"]),
        (ads_csv, ["ADS"]),
        (ff_csv, ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]),
        (t3m_csv, ["T3M"]),
        (ciss_csv, ["CISS"]),
        (t10y3m_csv, ["T10Y3M"]),
        (epu_csv, ["EPU"]),
        (gpr_csv, ["GPR_AI"]),
    ]

    out = main.copy()
    for path, expected_cols in aux_files:
        aux = _read_csv_with_date_index(path, date_col=date_col)
        missing_aux = [c for c in expected_cols if c not in aux.columns]
        if missing_aux:
            raise ValueError(f"{path} is missing required columns: {missing_aux}")
        aux = aux[expected_cols].copy()
        for c in expected_cols:
            aux[c] = pd.to_numeric(aux[c], errors="coerce")
        out = out.join(aux, how="left")

    out = out.sort_index()
    aux_cols = [
        "NewsSInd", "ADS", "Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF",
        "T3M", "CISS", "T10Y3M", "EPU", "GPR_AI",
    ]
    present = [c for c in aux_cols if c in out.columns]
    if ffill_auxiliary and present:
        out[present] = out[present].ffill()
    if bfill_auxiliary and present:
        out[present] = out[present].bfill()

    return out


def _first_present_column(df: pd.DataFrame, candidates: Sequence[str], label: str) -> str:
    """Find a column case-insensitively, while allowing an explicit preferred name."""
    lookup = {str(c).strip().lower(): str(c) for c in df.columns}
    for candidate in candidates:
        key = str(candidate).strip().lower()
        if key and key in lookup:
            return lookup[key]
    raise ValueError(
        f"Could not identify {label}. Tried {list(candidates)}. "
        f"Available columns are: {list(df.columns)}"
    )


def load_taq_rv5(
    *,
    taq_data_dir: Union[str, Path],
    stock_symbol: str,
    rv_col: str = "rv5",
) -> pd.DataFrame:
    """Load one ticker's TAQ RV file and return a unique Date-indexed rv series."""
    symbol = str(stock_symbol).strip().upper()
    path = stock_batch.taq_files(taq_data_dir)[symbol]
    raw = pd.read_csv(path)
    if raw.empty:
        raise ValueError(f"TAQ file is empty: {path}")
    date_col = _first_present_column(
        raw,
        ["Date", "date", "Unnamed: 0", str(raw.columns[0])],
        "TAQ date column",
    )
    rv_actual = _first_present_column(raw, [rv_col, "rv5"], "TAQ five-minute RV column")
    dates = _parse_mixed_date_series(raw[date_col])
    values = pd.to_numeric(raw[rv_actual], errors="coerce")
    out = pd.DataFrame({"rv": values.to_numpy()}, index=pd.DatetimeIndex(dates, name="Date"))
    out = out.loc[~out.index.isna()].sort_index()
    out = out.loc[np.isfinite(out["rv"]) & (out["rv"] >= 0.0)]
    if out.index.has_duplicates:
        out = out.groupby(level=0).last().sort_index()
    if out.empty:
        raise ValueError(f"No valid nonnegative {rv_actual} observations found in {path}")
    out.attrs["source_file"] = str(path)
    out.attrs["source_column"] = str(rv_actual)
    return out


def load_volare_activity(
    *,
    stock_csv: Union[str, Path],
    stock_symbol: str,
    date_col: str = "Date",
    symbol_col: str = "symbol",
    volume_col: str = "",
    trades_col: str = "",
) -> pd.DataFrame:
    """Load volume and trade counts for one ticker from the VOLARE panel."""
    raw = pd.read_csv(stock_csv)
    actual_date = _first_present_column(raw, [date_col, "Date", "date"], "VOLARE date column")
    actual_symbol = _first_present_column(raw, [symbol_col, "symbol", "ticker", "Symbol"], "VOLARE ticker column")
    actual_volume = _first_present_column(
        raw,
        [volume_col, "volume", "Volume", "total_volume", "totalvolume", "totalvol", "vol"],
        "VOLARE volume column",
    )
    actual_trades = _first_present_column(
        raw,
        [trades_col, "ntrades", "numtrades", "num_trades", "n_trades", "number_of_trades", "trades", "nobs", "N"],
        "VOLARE number-of-trades column",
    )

    symbol = str(stock_symbol).upper().strip()
    keep = raw[actual_symbol].astype(str).str.upper().str.strip().eq(symbol)
    sub = raw.loc[keep, [actual_date, actual_volume, actual_trades]].copy()
    if sub.empty:
        raise ValueError(f"Ticker {symbol} was not found in VOLARE file {stock_csv}")
    sub[actual_date] = _parse_mixed_date_series(sub[actual_date])
    sub["stock_volume"] = pd.to_numeric(sub[actual_volume], errors="coerce")
    sub["stock_ntrades"] = pd.to_numeric(sub[actual_trades], errors="coerce")
    sub = sub.set_index(actual_date)[["stock_volume", "stock_ntrades"]]
    sub.index.name = "Date"
    sub = sub.loc[~sub.index.isna()].sort_index()
    if sub.index.has_duplicates:
        sub = sub.groupby(level=0).last().sort_index()
    sub.attrs["volume_source_column"] = str(actual_volume)
    sub.attrs["trades_source_column"] = str(actual_trades)
    return sub


def load_taq_stock_merged_data(
    *,
    taq_data_dir: Union[str, Path],
    stock_csv: Union[str, Path],
    stock_symbol: str,
    taq_rv_col: str,
    volare_volume_col: str,
    volare_trades_col: str,
    main_csv: str,
    news_csv: str,
    ads_csv: str,
    ff_csv: str,
    t3m_csv: str,
    ciss_csv: str,
    t10y3m_csv: str,
    epu_csv: str,
    gpr_csv: str,
    date_col: str = "Date",
    ffill_auxiliary: bool = True,
    bfill_auxiliary: bool = False,
) -> pd.DataFrame:
    """Merge TAQ rv5 target, common predictor files, and ticker-level VOLARE activity."""
    predictors = load_and_merge_raw_data(
        main_csv=main_csv, news_csv=news_csv, ads_csv=ads_csv, ff_csv=ff_csv,
        t3m_csv=t3m_csv, ciss_csv=ciss_csv, t10y3m_csv=t10y3m_csv,
        epu_csv=epu_csv, gpr_csv=gpr_csv, date_col=date_col,
        ffill_auxiliary=ffill_auxiliary, bfill_auxiliary=bfill_auxiliary,
    )
    taq = load_taq_rv5(
        taq_data_dir=taq_data_dir, stock_symbol=stock_symbol, rv_col=taq_rv_col,
    )
    activity = load_volare_activity(
        stock_csv=stock_csv, stock_symbol=stock_symbol, date_col=date_col,
        volume_col=volare_volume_col, trades_col=volare_trades_col,
    )

    # TAQ defines the target sample. Predictor dates and VOLARE activity are aligned to it.
    predictor_only = predictors.drop(columns=["rv"], errors="ignore")
    out = taq.join(predictor_only, how="left").join(activity, how="left").sort_index()

    # Standard HAR does not use semivariances, but these placeholders retain compatibility
    # with the script's common engineering function. Do not interpret them as TAQ semivariances.
    out["rvD"] = out["rv"]
    out["rvU"] = out["rv"]
    out.attrs.update({
        "stock_symbol": str(stock_symbol).upper().strip(),
        "taq_source_file": taq.attrs.get("source_file", ""),
        "taq_rv_column": taq.attrs.get("source_column", taq_rv_col),
        "volare_volume_column": activity.attrs.get("volume_source_column", ""),
        "volare_trades_column": activity.attrs.get("trades_source_column", ""),
    })
    return out


def extend_stock_feature_specs(
    specs: Sequence[Any], *, volume_mode: str = "dlog", trades_mode: str = "dlog"
) -> List[Any]:
    """Append ticker activity transforms to the common HAR-X predictor list."""
    out = list(specs)
    modes = {"raw", "log", "dlog", "none"}
    for mode, source, name in [
        (str(volume_mode).lower(), "stock_volume", "stock_volume"),
        (str(trades_mode).lower(), "stock_ntrades", "stock_ntrades"),
    ]:
        if mode not in modes:
            raise ValueError(f"Unsupported activity feature mode '{mode}'. Use raw, log, dlog, or none.")
        if mode == "raw":
            out.append(source)
        elif mode == "log":
            out.append({"source": source, "transform": "log", "name": f"log_{name}"})
        elif mode == "dlog":
            out.append(f"dlog_{name}")
    return out


def save_merge_diagnostics(df: pd.DataFrame, out_dir: Union[str, Path]) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for col in df.columns:
        s = df[col]
        nonmissing = int(s.notna().sum())
        summary_rows.append({
            "column": col,
            "dtype": str(s.dtype),
            "nonmissing": nonmissing,
            "missing": int(s.isna().sum()),
            "pct_missing": float(s.isna().mean() * 100.0),
            "first_nonmissing_date": str(s.dropna().index.min().date()) if nonmissing else "",
            "last_nonmissing_date": str(s.dropna().index.max().date()) if nonmissing else "",
        })
    pd.DataFrame(summary_rows).to_csv(out_dir / "merged_data_column_coverage.csv", index=False)

    date_summary = pd.DataFrame([{
        "n_rows": int(len(df)),
        "start_date": str(df.index.min().date()) if len(df) else "",
        "end_date": str(df.index.max().date()) if len(df) else "",
        "n_duplicate_dates": int(df.index.duplicated().sum()),
    }])
    date_summary.to_csv(out_dir / "merged_data_date_summary.csv", index=False)


# ============================================================
# 2) Engineering core variables and flexible predictor transforms
# ============================================================

def add_engineered_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().sort_index()
    ensure_datetime_index(df)

    df["rv_level"] = 100.0 * np.sqrt(df["rv"].astype(float).clip(lower=0.0))
    df["rvD_level"] = 100.0 * np.sqrt(df["rvD"].astype(float).clip(lower=0.0))
    df["rvU_level"] = 100.0 * np.sqrt(df["rvU"].astype(float).clip(lower=0.0))

    # Aggregated log returns and negative aggregated log returns
    r = df["log_return"].astype(float)
    for h in (1, 5, 22):
        avg_col = f"r_avg_{h}"
        neg_col = f"r_neg_avg_{h}"
        if h == 1:
            avg = r.shift(1)
        else:
            avg = r.shift(1).rolling(window=h, min_periods=h).mean()
        df[avg_col] = avg
        df[neg_col] = np.minimum(0.0, avg)

    # Some convenient transformed base columns often used in candidate sets
    for col in ["vix", "vxmt", "vxv", "vix1d", "EPU", "T3M", "T10Y3M", "CISS", "GPR_AI"]:
        if col in df.columns:
            df[f"log_{col}"] = safe_log(df[col])
            df[f"diff_{col}"] = df[col].astype(float).diff(1)
            df[f"pctchg_{col}"] = df[col].astype(float).pct_change(1, fill_method=None)

    for col in ["stock_volume", "stock_ntrades"]:
        if col in df.columns:
            logged = safe_log(df[col])
            df[f"log_{col}"] = logged
            df[f"dlog_{col}"] = logged.diff(1)

    return df


def _feature_name_from_spec(spec: Dict[str, Any]) -> str:
    if "name" in spec and str(spec["name"]).strip():
        return str(spec["name"])
    source = str(spec["source"])
    transform = str(spec.get("transform", "raw"))
    lag = spec.get("lag", 0)
    diff_lag = spec.get("diff_lag", 1)
    pct_lag = spec.get("pct_lag", 1)
    ma = spec.get("ma_window")
    parts = [source, transform]
    if lag:
        parts.append(f"lag{int(lag)}")
    if transform == "diff":
        parts.append(f"d{int(diff_lag)}")
    if transform == "pct_change":
        parts.append(f"pc{int(pct_lag)}")
    if ma is not None:
        parts.append(f"ma{int(ma)}")
    return "_".join(parts)


def filter_extra_feature_specs_for_har_variant(feature_specs: Optional[Sequence[Any]], har_variant: str) -> List[Any]:
    """
    Enforce paper protocol on extra predictors.

    - Under semivariance HAR/THAR, do not allow past aggregate negative return
      candidates because downside variation is already captured in the base block.
    - Keep the one-source-per-entry discipline intact by filtering on the source name.
    """
    if not feature_specs:
        return []
    filtered: List[Any] = []
    for item in feature_specs:
        source = str(item if isinstance(item, str) else item.get("source", "")).strip()
        if har_variant == "semivariance" and source in {"r_neg_avg_1", "r_neg_avg_5", "r_neg_avg_22"}:
            continue
        filtered.append(item)
    return filtered


def create_feature_from_spec(df: pd.DataFrame, spec: Dict[str, Any]) -> pd.Series:
    if "source" not in spec:
        raise ValueError(f"Feature spec must include 'source': {spec}")
    source = str(spec["source"])
    if source not in df.columns:
        raise ValueError(f"Feature source '{source}' not found in dataframe columns.")

    x = df[source].astype(float)
    transform = str(spec.get("transform", "raw"))

    if transform in ("raw", "none"):
        out = x
    elif transform == "log":
        out = safe_log(x)
    elif transform == "diff":
        out = x.diff(int(spec.get("diff_lag", 1)))
    elif transform == "pct_change":
        out = x.pct_change(int(spec.get("pct_lag", 1)), fill_method=None)
    elif transform == "neg_part":
        out = np.minimum(0.0, x)
    elif transform == "pos_part":
        out = np.maximum(0.0, x)
    else:
        raise ValueError(f"Unsupported transform '{transform}' in spec {spec}")

    if spec.get("ma_window") is not None:
        w = int(spec["ma_window"])
        out = out.rolling(window=w, min_periods=w).mean()

    lag = int(spec.get("lag", 0))
    if lag > 0:
        out = out.shift(lag)

    out = pd.Series(out, index=df.index, name=_feature_name_from_spec(spec))
    return out


def build_candidate_extra_features(
    df: pd.DataFrame,
    feature_specs: Optional[Sequence[Any]] = None,
) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    if not feature_specs:
        return out

    for item in feature_specs:
        if isinstance(item, str):
            if item not in df.columns:
                raise ValueError(f"Requested raw feature '{item}' not found.")
            out[item] = df[item].astype(float)
        elif isinstance(item, dict):
            s = create_feature_from_spec(df, item)
            out[s.name] = s.astype(float)
        else:
            raise ValueError(f"Unsupported feature spec type: {type(item)}")
    return out


# ============================================================
# 3) Dataset preparation by horizon
# ============================================================

def prepare_harx_datasets(
    df: pd.DataFrame,
    *,
    horizons: Iterable[int] = (1, 5, 22),
    target_transform: str = "none",
    har_variant: str = "standard",
    extra_feature_specs: Optional[Sequence[Any]] = None,
    dropna: bool = True,
) -> Dict[int, pd.DataFrame]:
    """
    target_transform:
      - 'none': y_t = 100*sqrt(rv_t)
      - 'log' : y_t = log(100*sqrt(rv_t))

    har_variant:
      - 'standard': HAR(1,5,22) on total RV level or transformed target scale
      - 'semivariance': daily regressor replaced with RVU and RVD daily semivariances,
                        while 5- and 22-day moving averages remain those of total RV.

    Implementation choice for the base HAR block:
      For standard HAR, the lag blocks are built from the same transformed total RV
      series as the target convention.
      For semivariance HAR, the daily semivariance regressors are based on the level
      semivariance series 100*sqrt(rvU) and 100*sqrt(rvD), while the 5/22-day blocks
      remain the total transformed RV rolling means.
    """
    if not {"rv_level", "rvD_level", "rvU_level", "r_neg_avg_1", "r_neg_avg_5", "r_neg_avg_22"}.issubset(df.columns):
        df = add_engineered_columns(df)
    else:
        df = df.copy().sort_index()
    ensure_datetime_index(df)

    if target_transform == "none":
        target_base = df["rv_level"].astype(float)
        semivar_pos = df["rvU_level"].astype(float)
        semivar_neg = df["rvD_level"].astype(float)
    elif target_transform == "log":
        target_base = safe_log(df["rv_level"])
        semivar_pos = safe_log(df["rvU_level"])
        semivar_neg = safe_log(df["rvD_level"])
    else:
        raise ValueError("target_transform must be one of {'none','log'}.")

    base = pd.DataFrame(index=df.index)
    if har_variant == "standard":
        base["har_1"] = target_base.rolling(window=1, min_periods=1).mean()
        base["har_5"] = target_base.rolling(window=5, min_periods=5).mean()
        base["har_22"] = target_base.rolling(window=22, min_periods=22).mean()
        forced_cols = ["har_1", "har_5", "har_22"]
    elif har_variant == "semivariance":
        base["har_pos_1"] = semivar_pos
        base["har_neg_1"] = semivar_neg
        base["har_5"] = target_base.rolling(window=5, min_periods=5).mean()
        base["har_22"] = target_base.rolling(window=22, min_periods=22).mean()
        forced_cols = ["har_pos_1", "har_neg_1", "har_5", "har_22"]
    else:
        raise ValueError("har_variant must be one of {'standard','semivariance'}.")

    feature_specs_resolved = filter_extra_feature_specs_for_har_variant(extra_feature_specs, har_variant)
    extra = build_candidate_extra_features(df, feature_specs=feature_specs_resolved)

    out: Dict[int, pd.DataFrame] = {}
    for h in horizons:
        h = int(h)
        y = target_base.shift(-h).rename("y")
        data_h = pd.concat([y, base, extra], axis=1)
        if dropna:
            data_h = data_h.dropna()
        data_h = data_h.sort_index()
        data_h.attrs["forced_cols"] = forced_cols
        data_h.attrs["extra_cols"] = list(extra.columns)
        data_h.attrs["target_transform"] = target_transform
        data_h.attrs["har_variant"] = har_variant
        data_h.attrs["n_rows"] = int(len(data_h))
        if len(data_h):
            data_h.attrs["start_date"] = str(data_h.index.min().date())
            data_h.attrs["end_date"] = str(data_h.index.max().date())
        out[h] = data_h
    return out


# ============================================================
# 4) Elastic Net with forced-in HAR regressors
# ============================================================

@dataclass
class ElasticNetFitBundle:
    forced_cols: List[str]
    extra_cols: List[str]
    selected_extra_cols: List[str]
    nonzero_extra_cols_full: List[str]
    alpha_: float
    l1_ratio_: float
    n_splits: int
    gap: int
    scaler_mean_: List[float]
    scaler_scale_: List[float]
    fold_selection_counts: Dict[str, int]
    forced_beta: Dict[str, float]
    forced_intercept: float
    x_resid_aux_params: Dict[str, Dict[str, float]]
    en_coef_: Dict[str, float]
    en_intercept_: float
    stability_threshold: int


def _fit_ols(y: pd.Series, X: pd.DataFrame):
    Xc = sm.add_constant(X.astype(float), has_constant="add")
    return sm.OLS(y.astype(float), Xc, missing="drop").fit()


def _residualize_extras(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    forced_cols: Sequence[str],
    extra_cols: Sequence[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Dict[str, float]]]:
    Xf_train = train[list(forced_cols)].astype(float)
    Xf_test = test[list(forced_cols)].astype(float)

    resid_train = pd.DataFrame(index=train.index)
    resid_test = pd.DataFrame(index=test.index)
    aux_params: Dict[str, Dict[str, float]] = {}

    for col in extra_cols:
        aux = _fit_ols(train[col].astype(float), Xf_train)
        pred_train = aux.predict(sm.add_constant(Xf_train, has_constant="add"))
        pred_test = aux.predict(sm.add_constant(Xf_test, has_constant="add"))
        resid_train[col] = train[col].astype(float) - pred_train
        resid_test[col] = test[col].astype(float) - pred_test
        aux_params[col] = {k: float(v) for k, v in aux.params.to_dict().items()}

    return resid_train, resid_test, aux_params


def fit_harx_en(
    train: pd.DataFrame,
    *,
    forced_cols: Sequence[str],
    y_col: str = "y",
    l1_ratio_grid: Sequence[float] = (0.10, 0.30, 0.50, 0.70, 0.90, 0.95, 1.00),
    cv_splits: int = 5,
    gap: int = 0,
    stability_min_folds: int = 3,
    random_state: int = 123,
    max_iter: int = 20000,
) -> ElasticNetFitBundle:
    train = train.copy().sort_index()
    ensure_datetime_index(train)

    all_cols = list(train.columns)
    extra_cols = [c for c in all_cols if c not in set([y_col] + list(forced_cols))]

    forced_model = _fit_ols(train[y_col], train[list(forced_cols)])
    yhat_forced = forced_model.predict(sm.add_constant(train[list(forced_cols)].astype(float), has_constant="add"))
    y_resid = train[y_col].astype(float) - yhat_forced

    if len(extra_cols) == 0:
        return ElasticNetFitBundle(
            forced_cols=list(forced_cols),
            extra_cols=[],
            selected_extra_cols=[],
            nonzero_extra_cols_full=[],
            alpha_=0.0,
            l1_ratio_=0.0,
            n_splits=cv_splits,
            gap=gap,
            scaler_mean_=[],
            scaler_scale_=[],
            fold_selection_counts={},
            forced_beta={k: float(v) for k, v in forced_model.params.drop("const", errors="ignore").to_dict().items()},
            forced_intercept=float(forced_model.params.get("const", 0.0)),
            x_resid_aux_params={},
            en_coef_={},
            en_intercept_=0.0,
            stability_threshold=stability_min_folds,
        )

    Xr_train, _, aux_params = _residualize_extras(
        train=train,
        test=train,
        forced_cols=forced_cols,
        extra_cols=extra_cols,
    )

    n_obs = len(train)
    if n_obs <= cv_splits + gap + 5:
        raise ValueError(
            f"Training sample too short for Elastic Net CV: n_obs={n_obs}, cv_splits={cv_splits}, gap={gap}."
        )

    tscv = TimeSeriesSplit(n_splits=cv_splits, gap=gap)
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("enet", ElasticNetCV(
            l1_ratio=list(l1_ratio_grid),
            cv=tscv,
            fit_intercept=True,
            random_state=random_state,
            max_iter=max_iter,
            n_jobs=1,
        )),
    ])
    pipe.fit(Xr_train.values, y_resid.values)
    scaler = pipe.named_steps["scaler"]
    enetcv = pipe.named_steps["enet"]

    alpha_star = float(enetcv.alpha_)
    l1_star = float(enetcv.l1_ratio_)
    coef_full = pd.Series(enetcv.coef_, index=extra_cols)
    nonzero_full = coef_full[coef_full != 0.0].index.tolist()

    # Stability counts using the chosen (alpha, l1_ratio)
    counts = {c: 0 for c in extra_cols}
    for tr_idx, _ in tscv.split(train):
        fold_train = train.iloc[tr_idx].copy()
        fold_forced = _fit_ols(fold_train[y_col], fold_train[list(forced_cols)])
        fold_yhat_forced = fold_forced.predict(sm.add_constant(fold_train[list(forced_cols)].astype(float), has_constant="add"))
        fold_y_resid = fold_train[y_col].astype(float) - fold_yhat_forced
        fold_Xr, _, _ = _residualize_extras(
            train=fold_train,
            test=fold_train,
            forced_cols=forced_cols,
            extra_cols=extra_cols,
        )
        fold_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("enet", ElasticNet(
                alpha=alpha_star,
                l1_ratio=l1_star,
                fit_intercept=True,
                random_state=random_state,
                max_iter=max_iter,
            )),
        ])
        fold_pipe.fit(fold_Xr.values, fold_y_resid.values)
        fold_coef = pd.Series(fold_pipe.named_steps["enet"].coef_, index=extra_cols)
        for c in fold_coef[fold_coef != 0.0].index.tolist():
            counts[c] += 1

    selected = [c for c in extra_cols if (coef_full.get(c, 0.0) != 0.0 and counts.get(c, 0) >= stability_min_folds)]

    return ElasticNetFitBundle(
        forced_cols=list(forced_cols),
        extra_cols=list(extra_cols),
        selected_extra_cols=selected,
        nonzero_extra_cols_full=list(nonzero_full),
        alpha_=alpha_star,
        l1_ratio_=l1_star,
        n_splits=cv_splits,
        gap=gap,
        scaler_mean_=[float(x) for x in scaler.mean_.tolist()],
        scaler_scale_=[float(x) for x in scaler.scale_.tolist()],
        fold_selection_counts={k: int(v) for k, v in counts.items()},
        forced_beta={k: float(v) for k, v in forced_model.params.drop("const", errors="ignore").to_dict().items()},
        forced_intercept=float(forced_model.params.get("const", 0.0)),
        x_resid_aux_params=aux_params,
        en_coef_={k: float(v) for k, v in coef_full.to_dict().items()},
        en_intercept_=float(enetcv.intercept_),
        stability_threshold=int(stability_min_folds),
    )


def predict_harx_en(bundle: ElasticNetFitBundle, train: pd.DataFrame, test: pd.DataFrame) -> pd.Series:
    forced_cols = list(bundle.forced_cols)
    extra_cols = list(bundle.extra_cols)

    # Forced OLS component
    forced_model = _fit_ols(train["y"], train[forced_cols])
    forced_pred = forced_model.predict(sm.add_constant(test[forced_cols].astype(float), has_constant="add"))

    if len(extra_cols) == 0 or len(bundle.selected_extra_cols) == 0:
        return pd.Series(forced_pred, index=test.index, name="y_hat")

    Xr_train, Xr_test, _ = _residualize_extras(
        train=train,
        test=test,
        forced_cols=forced_cols,
        extra_cols=extra_cols,
    )

    selected = list(bundle.selected_extra_cols)
    scaler = StandardScaler()
    Xs_train = scaler.fit_transform(Xr_train[selected].values)
    Xs_test = scaler.transform(Xr_test[selected].values)

    en = ElasticNet(
        alpha=float(bundle.alpha_),
        l1_ratio=float(bundle.l1_ratio_),
        fit_intercept=True,
        random_state=123,
        max_iter=20000,
    )
    yhat_forced_train = forced_model.predict(sm.add_constant(train[forced_cols].astype(float), has_constant="add"))
    y_resid_train = train["y"].astype(float) - yhat_forced_train
    en.fit(Xs_train, y_resid_train.values)
    en_part = en.predict(Xs_test)

    out = pd.Series(forced_pred + en_part, index=test.index, name="y_hat")
    return out


# ============================================================
# 5) Losses / summaries
# ============================================================

def qlike_loss(y_true_pos: pd.Series, y_hat_pos: pd.Series, eps: float = 1e-12) -> pd.Series:
    y = y_true_pos.abs().clip(lower=eps)
    f = y_hat_pos.abs().clip(lower=eps)
    return np.log(f) + (y / f)


def add_daily_losses(results: pd.DataFrame, *, qlike_scale: str = "level", eps: float = 1e-12) -> pd.DataFrame:
    out = results.copy()
    y_true = out["y_true"].astype(float)
    y_hat = out["y_hat"].astype(float)

    if qlike_scale == "level":
        y_eval_true = y_true
        y_eval_hat = y_hat
        y_true_pos = y_true
        y_hat_pos = y_hat
    elif qlike_scale == "exp":
        y_eval_true = np.exp(y_true)
        y_eval_hat = np.exp(y_hat)
        y_true_pos = y_eval_true
        y_hat_pos = y_eval_hat
    else:
        raise ValueError("qlike_scale must be one of {'level','exp'}.")

    out["y_true_eval"] = y_eval_true
    out["y_hat_eval"] = y_eval_hat
    out["error_eval"] = y_eval_true - y_eval_hat
    out["se"] = (y_eval_true - y_eval_hat) ** 2
    out["ae"] = (y_eval_true - y_eval_hat).abs()
    out["qlike"] = qlike_loss(pd.Series(y_true_pos, index=out.index), pd.Series(y_hat_pos, index=out.index), eps=eps)
    return out


def summarize_results(results_with_losses: pd.DataFrame, period_col: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    period = (
        results_with_losses
        .groupby(period_col)
        .agg(
            MSFE=("se", "mean"),
            MAE=("ae", "mean"),
            QLIKE=("qlike", "mean"),
            N=("se", "count"),
        )
        .reset_index()
        .sort_values(period_col)
    )
    overall = pd.DataFrame({
        "MSFE": [results_with_losses["se"].mean()],
        "MAE": [results_with_losses["ae"].mean()],
        "QLIKE": [results_with_losses["qlike"].mean()],
        "N": [results_with_losses["se"].count()],
    })
    return period, overall


# ============================================================
# 6) Re-estimation schedules and OOS engine
# ============================================================

def _period_end(ts: pd.Timestamp, freq: str) -> pd.Timestamp:
    if freq == "yearly":
        return pd.Timestamp(year=ts.year, month=12, day=31)
    if freq == "quarterly":
        q = ((ts.month - 1) // 3) + 1
        return pd.Period(f"{ts.year}Q{q}", freq="Q").end_time.normalize()
    raise ValueError("retrain_freq must be one of {'yearly','quarterly'}.")


def _next_period_start(ts: pd.Timestamp, freq: str) -> pd.Timestamp:
    if freq == "yearly":
        return pd.Timestamp(year=ts.year + 1, month=1, day=1)
    if freq == "quarterly":
        q = pd.Period(ts, freq="Q")
        return (q + 1).start_time.normalize()
    raise ValueError("retrain_freq must be one of {'yearly','quarterly'}.")


def _period_label_from_index(idx: pd.DatetimeIndex, freq: str) -> pd.Series:
    if freq == "yearly":
        return pd.Series(idx.year.astype(int), index=idx)
    if freq == "quarterly":
        return pd.Series(idx.to_period("Q").astype(str), index=idx)
    raise ValueError("freq must be one of {'yearly','quarterly'}.")


def run_harx_backtest(
    data_h: pd.DataFrame,
    *,
    window_type: str = "expanding",
    retrain_freq: str = "yearly",
    initial_train_start_year: int = 1996,
    initial_train_end_year: int = 2005,
    oos_start: Optional[str] = None,
    oos_end: Optional[str] = None,
    rolling_window_years: int = 10,
    min_obs_train: int = 200,
    cv_splits: int = 5,
    horizon: int = 1,
    qlike_scale: str = "level",
    l1_ratio_grid: Sequence[float] = (0.10, 0.30, 0.50, 0.70, 0.90, 0.95, 1.00),
    stability_min_folds: int = 3,
) -> Dict[str, Any]:
    df = data_h.copy().sort_index()
    ensure_datetime_index(df)
    if len(df) == 0 or df.index.isna().all():
        raise ValueError(
            "Prepared HAR-X dataset is empty after feature construction / dropna. "
            "Check date alignment across merged files and transformed predictors."
        )
    forced_cols = list(df.attrs.get("forced_cols", []))
    if not forced_cols:
        forced_cols = [c for c in df.columns if c.startswith("har")][:3]

    if oos_start is None:
        oos_start_ts = pd.Timestamp(year=initial_train_end_year + 1, month=1, day=1)
    else:
        oos_start_ts = pd.Timestamp(oos_start)
    if oos_end is None:
        max_idx = df.index.max()
        if pd.isna(max_idx):
            raise ValueError(
                "Prepared HAR-X dataset has no valid maximum date. "
                "Check date parsing and merge alignment."
            )
        oos_end_ts = pd.Timestamp(max_idx).normalize()
    else:
        oos_end_ts = pd.Timestamp(oos_end)

    rows = []
    tuning_rows = []
    fold_count_rows = []
    selected_rows = []

    train_end = pd.Timestamp(year=initial_train_end_year, month=12, day=31)
    first_test_start = _next_period_start(train_end, retrain_freq)
    if first_test_start != oos_start_ts:
        # Keep backward compatibility with the classic yearly setup while also allowing custom oos_start
        current_test_start = max(first_test_start, oos_start_ts)
    else:
        current_test_start = first_test_start

    while current_test_start <= oos_end_ts:
        test_end = _period_end(current_test_start, retrain_freq)
        test = df.loc[current_test_start:test_end].copy()
        if len(test) == 0:
            current_test_start = _next_period_start(test_end, retrain_freq)
            continue

        if window_type == "expanding":
            train_start = pd.Timestamp(year=initial_train_start_year, month=1, day=1)
        elif window_type == "rolling":
            train_start = pd.Timestamp(year=current_test_start.year - rolling_window_years, month=1, day=1)
        else:
            raise ValueError("window_type must be one of {'expanding','rolling'}.")
        train_end = current_test_start - pd.Timedelta(days=1)
        train = df.loc[train_start:train_end].copy()
        if len(train) < min_obs_train:
            current_test_start = _next_period_start(test_end, retrain_freq)
            continue

        bundle = fit_harx_en(
            train=train,
            forced_cols=forced_cols,
            y_col="y",
            l1_ratio_grid=l1_ratio_grid,
            cv_splits=cv_splits,
            gap=max(0, int(horizon) - 1),
            stability_min_folds=stability_min_folds,
        )
        y_hat = predict_harx_en(bundle=bundle, train=train, test=test)

        res = pd.DataFrame({"y_true": test["y"].astype(float), "y_hat": y_hat.astype(float)}, index=test.index)
        res["error"] = res["y_true"] - res["y_hat"]
        res["train_start"] = train_start
        res["train_end"] = train_end
        res["test_start"] = current_test_start
        res["test_end"] = test_end
        res["test_period"] = _period_label_from_index(res.index, retrain_freq).values
        res["n_train"] = len(train)
        res["n_test"] = len(test)
        rows.append(res)

        tuning_rows.append({
            "test_period": str(res["test_period"].iloc[0]),
            "train_start": str(train_start.date()),
            "train_end": str(train_end.date()),
            "alpha": float(bundle.alpha_),
            "l1_ratio": float(bundle.l1_ratio_),
            "gap": int(bundle.gap),
            "cv_splits": int(bundle.n_splits),
            "n_forced": len(bundle.forced_cols),
            "n_extra_candidates": len(bundle.extra_cols),
            "n_nonzero_full": len(bundle.nonzero_extra_cols_full),
            "n_selected": len(bundle.selected_extra_cols),
        })
        for feat, cnt in bundle.fold_selection_counts.items():
            fold_count_rows.append({
                "test_period": str(res["test_period"].iloc[0]),
                "feature": feat,
                "selection_count": int(cnt),
                "selected_full_refit": int(feat in bundle.nonzero_extra_cols_full),
                "selected_final": int(feat in bundle.selected_extra_cols),
            })
        for feat in bundle.selected_extra_cols:
            selected_rows.append({
                "test_period": str(res["test_period"].iloc[0]),
                "feature": feat,
            })

        current_test_start = _next_period_start(test_end, retrain_freq)

    if not rows:
        raise ValueError("No OOS results produced. Check date ranges and training sample size.")

    daily = pd.concat(rows).sort_index()
    daily = add_daily_losses(daily, qlike_scale=qlike_scale)
    period_metrics, overall_metrics = summarize_results(daily, period_col="test_period")

    return {
        "daily_results": daily,
        "period_metrics": period_metrics,
        "overall_metrics": overall_metrics,
        "tuning": pd.DataFrame(tuning_rows),
        "fold_counts": pd.DataFrame(fold_count_rows),
        "selected_predictors": pd.DataFrame(selected_rows),
    }


# ============================================================
# 7) Saving / experiment grid
# ============================================================

@dataclass(frozen=True)
class HARXExperimentSpec:
    window_types: Tuple[str, ...] = ("expanding", "rolling")
    retrain_freqs: Tuple[str, ...] = ("yearly",)
    horizons: Tuple[int, ...] = (1, 5, 22)
    results_root: str = str(stock_batch.RESULTS_DIR)  # [REPL-PATH] was: results_root: str = r"P:\qra\Rehim\Vol_RR\Results-X"
    initial_train_start_year: int = 1996
    initial_train_end_year: int = 2005
    rolling_window_years: int = 10
    min_obs_train: int = 200
    cv_splits: int = 5
    l1_ratio_grid: Tuple[float, ...] = (0.10, 0.30, 0.50, 0.70, 0.90, 0.95, 1.00)
    stability_min_folds: int = 3
    target_transform: str = "none"
    har_variant: str = "standard"
    tag: str = "harx_en"
    stock_symbol: str = ""


def save_harx_outputs(
    out: Dict[str, Any],
    *,
    results_root: str,
    window_type: str,
    retrain_freq: str,
    horizon: int,
    target_transform: str,
    har_variant: str,
    tag: str,
) -> Tuple[str, Dict[str, Any]]:
    model_root = model_symbol_dir(results_root, "HAR", out.get("stock_symbol", ""))
    save_dir = (
        model_root
        / str(window_type)
        / str(retrain_freq)
        / f"h{int(horizon)}"
    )
    save_dir.mkdir(parents=True, exist_ok=True)

    prefix = prefixed_name(f"HAR_{window_type}_{retrain_freq}_h{int(horizon)}_{har_variant}_{target_transform}_{tag}", out.get("stock_symbol", ""))
    out["daily_results"].to_csv(save_dir / f"{prefix}_daily.csv", index=True)
    out["period_metrics"].to_csv(save_dir / f"{prefix}_period.csv", index=False)
    out["overall_metrics"].to_csv(save_dir / f"{prefix}_overall.csv", index=False)
    out["tuning"].to_csv(save_dir / f"{prefix}_enet_tuning.csv", index=False)
    out["fold_counts"].to_csv(save_dir / f"{prefix}_enet_fold_counts.csv", index=False)
    out["selected_predictors"].to_csv(save_dir / f"{prefix}_selected_predictors.csv", index=False)

    meta = {
        "window_type": str(window_type),
        "retrain_freq": str(retrain_freq),
        "horizon": int(horizon),
        "target_transform": str(target_transform),
        "har_variant": str(har_variant),
        "tag": str(tag),
        "stock_symbol": str(out.get("stock_symbol", "")),
    }
    with open(save_dir / f"{prefix}_run_config.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    overall = out["overall_metrics"].iloc[0].to_dict()
    overall.update(meta)
    overall["save_dir"] = str(save_dir)
    return str(save_dir), overall


_WORKER_CFG: Optional[Dict[str, Any]] = None


def init_worker(cfg: Dict[str, Any]) -> None:
    global _WORKER_CFG
    _WORKER_CFG = cfg
    limit_all_threads(int(cfg.get("threads_per_proc", 1)))


def worker_run_harx_job(job: Dict[str, Any]) -> Dict[str, Any]:
    if _WORKER_CFG is None:
        raise RuntimeError("Worker not initialized.")
    cfg = _WORKER_CFG

    h = int(job["horizon"])
    window_type = str(job["window_type"])
    retrain_freq = str(job["retrain_freq"])
    data_h = cfg["data_dict"][h]

    out = run_harx_backtest(
        data_h=data_h,
        window_type=window_type,
        retrain_freq=retrain_freq,
        initial_train_start_year=int(cfg["initial_train_start_year"]),
        initial_train_end_year=int(cfg["initial_train_end_year"]),
        rolling_window_years=int(cfg["rolling_window_years"]),
        min_obs_train=int(cfg["min_obs_train"]),
        cv_splits=int(cfg["cv_splits"]),
        horizon=h,
        qlike_scale=str(cfg["qlike_scale"]),
        l1_ratio_grid=tuple(cfg["l1_ratio_grid"]),
        stability_min_folds=int(cfg["stability_min_folds"]),
    )
    out["stock_symbol"] = str(cfg.get("stock_symbol", ""))
    _, overall = save_harx_outputs(
        out,
        results_root=str(cfg["results_root"]),
        window_type=window_type,
        retrain_freq=retrain_freq,
        horizon=h,
        target_transform=str(cfg["target_transform"]),
        har_variant=str(cfg["har_variant"]),
        tag=str(cfg["tag"]),
    )
    return overall


def run_harx_experiment_grid_parallel(
    data_dict: Dict[int, pd.DataFrame],
    spec: HARXExperimentSpec,
    *,
    qlike_scale: str,
    max_workers: int = 6,
    threads_per_proc: int = 1,
) -> pd.DataFrame:
    jobs = [
        {"window_type": wt, "retrain_freq": rf, "horizon": h}
        for wt in spec.window_types
        for rf in spec.retrain_freqs
        for h in spec.horizons
    ]

    cfg = {
        "data_dict": data_dict,
        "results_root": str(spec.results_root),
        "initial_train_start_year": int(spec.initial_train_start_year),
        "initial_train_end_year": int(spec.initial_train_end_year),
        "rolling_window_years": int(spec.rolling_window_years),
        "min_obs_train": int(spec.min_obs_train),
        "cv_splits": int(spec.cv_splits),
        "l1_ratio_grid": tuple(spec.l1_ratio_grid),
        "stability_min_folds": int(spec.stability_min_folds),
        "target_transform": str(spec.target_transform),
        "har_variant": str(spec.har_variant),
        "tag": str(spec.tag),
        "stock_symbol": str(spec.stock_symbol),
        "qlike_scale": str(qlike_scale),
        "threads_per_proc": int(threads_per_proc),
    }

    rows: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    with ProcessPoolExecutor(
        max_workers=max(1, int(max_workers)),
        initializer=init_worker,
        initargs=(cfg,),
        mp_context=mp.get_context("spawn"),
    ) as ex:
        futs = {ex.submit(worker_run_harx_job, job): job for job in jobs}
        for fut in as_completed(futs):
            job = futs[fut]
            try:
                row = fut.result()
                rows.append(row)
                print(
                    f"DONE | wt={job['window_type']} freq={job['retrain_freq']} h={job['horizon']} "
                    f"| MSFE={row.get('MSFE'):.6g} QLIKE={row.get('QLIKE'):.6g}"
                )
            except Exception as e:
                failures.append({
                    "window_type": job["window_type"],
                    "retrain_freq": job["retrain_freq"],
                    "horizon": job["horizon"],
                    "error": f"{type(e).__name__}: {e}",
                })
                print(f"FAIL | wt={job['window_type']} freq={job['retrain_freq']} h={job['horizon']} | {type(e).__name__}: {e}")

    master = pd.DataFrame(rows)
    root = model_symbol_dir(spec.results_root, "HAR", spec.stock_symbol)
    root.mkdir(parents=True, exist_ok=True)
    if len(master):
        master = master.sort_values(["window_type", "retrain_freq", "horizon"]).reset_index(drop=True)
        master.to_csv(root / "HAR_master_summary.csv", index=False)
    if failures:
        pd.DataFrame(failures).to_csv(root / "HAR_failures.csv", index=False)
    if not len(master):
        raise RuntimeError("All HAR-X jobs failed. See HAR_failures.csv.")
    return master


# ============================================================
# 8) Example configuration block (edit here in Spyder)
# ============================================================

def _run_one_stock(stock_symbol: str) -> Dict[str, Any]:
    BASE_DIR = str(stock_batch.REPLICATION_ROOT)  # [REPL-PATH] was: BASE_DIR = r"P:\qra\Rehim\Vol_RR"
    CODE_DIR = ""
    DATA_DIR = str(stock_batch.DATA_DIR)  # [REPL-PATH] was: DATA_DIR = ""
    RESULTS_ROOT = ""   # blank -> BASE_DIR/Results-X

    USE_STOCK_DATA = True
    STOCK_RESULTS_ROOT = str(stock_batch.RESULTS_DIR)
    STOCK_DATA_CSV = str(stock_batch.VOLARE_CSV)
    TAQ_DATA_DIR = str(stock_batch.TAQ_DIR)
    STOCK_SYMBOL = str(stock_symbol).upper().strip()
    if not STOCK_SYMBOL:
        raise ValueError("stock_symbol must be nonempty.")
    print("=" * 90)
    print(f"HAR-X stock run | {STOCK_SYMBOL}")
    print("=" * 90)
    TAQ_TARGET_RV_COL = "rv5" #"rk" #"rv5"
    # Leave blank to auto-detect. If auto-detection fails, enter the exact VOLARE names.
    VOLARE_VOLUME_COL = ""
    VOLARE_TRADES_COL = ""
    STOCK_VOLUME_FEATURE_MODE = "dlog"
    STOCK_TRADES_FEATURE_MODE = "dlog"

    if USE_STOCK_DATA:
        RESULTS_ROOT = STOCK_RESULTS_ROOT

    DATE_COL = "Date"
    TARGET_TRANSFORM = "none"          # 'none' or 'log'
    HAR_VARIANT = "standard"           # TAQ files do not contain semivariances
    TAG = "taq_rv5_harx_en"
    if HAR_VARIANT != "standard":
        raise ValueError("These stock batch runs require HAR_VARIANT='standard'.")

    # Choose any raw columns directly, or specify transformations via dicts.
    # Examples:
    #   "vix"
    #   {"source": "vix", "transform": "log", "name": "log_vix"}
    #   {"source": "T3M", "transform": "diff", "diff_lag": 1, "name": "d_T3M"}
    #   {"source": "EPU", "transform": "log", "name": "log_EPU"}
    #   {"source": "CISS", "transform": "pct_change", "pct_lag": 1, "name": "pct_CISS"}
    EXTRA_FEATURE_SPECS: List[Any] = [
    {"source": "vix", "transform": "log", "name": "log_vix"},
    "NewsSInd",
    "ADS",
    "Mkt-RF",
    "SMB",
    "HML",
    "RMW",
    "CMA",
    {"source": "T3M", "transform": "diff", "diff_lag": 1, "name": "d_T3M"},
    "CISS",
    "T10Y3M",
    {"source": "EPU", "transform": "log", "name": "log_EPU"},
    {"source": "GPR_AI", "transform": "log", "name": "log_GPR_AI"},
    "r_neg_avg_1",
    "r_neg_avg_5",
    "r_neg_avg_22",
]

    # Classic yearly setup or quarterly re-estimation/testing
    RETRAIN_FREQS = ("yearly",)        # e.g. ("yearly", "quarterly")
    WINDOW_TYPES = ("expanding", "rolling")  # [for "rk" measure] set WINDOW_TYPES = ("rolling",)
    HORIZONS = (1, 5, 22)
    INITIAL_TRAIN_START_YEAR = 2015
    INITIAL_TRAIN_END_YEAR = 2019
    ROLLING_WINDOW_YEARS = 5
    if USE_STOCK_DATA:
        INITIAL_TRAIN_START_YEAR = 2015
        INITIAL_TRAIN_END_YEAR = 2019
        ROLLING_WINDOW_YEARS = 5

    # Elastic Net protocol
    CV_SPLITS = 5
    L1_RATIO_GRID = (0.10, 0.30, 0.50, 0.70, 0.90, 0.95, 1.00)
    STABILITY_MIN_FOLDS = 3

    MAX_WORKERS = 6
    THREADS_PER_PROC = 1

    SAVE_INPUT_SNAPSHOTS = True
    SNAPSHOT_SUBDIR = "input_data"
    AUX_FFILL = True
    AUX_BFILL = False

    # When TARGET_TRANSFORM == "log", evaluate MSFE/MAE/QLIKE on the original RV scale via exponentiation.
    # When TARGET_TRANSFORM == "log", evaluate MSFE/MAE/QLIKE on the original RV scale via exponentiation.
    qlike_scale = "level" if TARGET_TRANSFORM == "none" else "exp"

    paths = resolve_data_paths(
        base_dir=BASE_DIR,
        code_dir=CODE_DIR,
        data_dir=DATA_DIR,
        results_root=RESULTS_ROOT,
    )

    if USE_STOCK_DATA:
        raw = stock_batch.load_selected_stock(
            load_taq_stock_merged_data,
            taq_data_dir=TAQ_DATA_DIR,
            stock_csv=STOCK_DATA_CSV,
            stock_symbol=STOCK_SYMBOL,
            taq_rv_col=TAQ_TARGET_RV_COL,
            volare_volume_col=VOLARE_VOLUME_COL,
            volare_trades_col=VOLARE_TRADES_COL,
            main_csv=paths["main_csv"], news_csv=paths["news_csv"], ads_csv=paths["ads_csv"], ff_csv=paths["ff_csv"],
            t3m_csv=paths["t3m_csv"], ciss_csv=paths["ciss_csv"], t10y3m_csv=paths["t10y3m_csv"],
            epu_csv=paths["epu_csv"], gpr_csv=paths["gpr_csv"], date_col=DATE_COL,
            ffill_auxiliary=AUX_FFILL, bfill_auxiliary=AUX_BFILL,
        )
    else:
        raw = load_and_merge_raw_data(
            main_csv=paths["main_csv"],
            news_csv=paths["news_csv"],
            ads_csv=paths["ads_csv"],
            ff_csv=paths["ff_csv"],
            t3m_csv=paths["t3m_csv"],
            ciss_csv=paths["ciss_csv"],
            t10y3m_csv=paths["t10y3m_csv"],
            epu_csv=paths["epu_csv"],
            gpr_csv=paths["gpr_csv"],
            date_col=DATE_COL,
            ffill_auxiliary=AUX_FFILL,
            bfill_auxiliary=AUX_BFILL,
        )

    print(f"Merged raw data: n={len(raw)}, start={raw.index.min().date() if len(raw) else 'NA'}, end={raw.index.max().date() if len(raw) else 'NA'}")
    EXTRA_FEATURE_SPECS = extend_stock_feature_specs(
        EXTRA_FEATURE_SPECS,
        volume_mode=STOCK_VOLUME_FEATURE_MODE,
        trades_mode=STOCK_TRADES_FEATURE_MODE,
    )
    engineered = add_engineered_columns(raw)

    if SAVE_INPUT_SNAPSHOTS:
        snapshot_dir = model_symbol_dir(paths["results_root"], "HAR", STOCK_SYMBOL if USE_STOCK_DATA else "") / SNAPSHOT_SUBDIR
        save_dataframe_snapshot(raw, snapshot_dir / "merged_raw_data.csv")
        save_dataframe_snapshot(engineered, snapshot_dir / "merged_engineered_data.csv")
        save_merge_diagnostics(raw, snapshot_dir)
        with open(snapshot_dir / "merge_provenance.json", "w", encoding="utf-8") as f:
            json.dump({k: str(v) for k, v in raw.attrs.items()}, f, indent=2)
        print(f"Saved merged input snapshots to: {snapshot_dir}")
        print(f"Auxiliary fill settings: ffill={AUX_FFILL}, bfill={AUX_BFILL}")

    data_dict = prepare_harx_datasets(
        engineered,
        horizons=HORIZONS,
        target_transform=TARGET_TRANSFORM,
        har_variant=HAR_VARIANT,
        extra_feature_specs=EXTRA_FEATURE_SPECS,
        dropna=True,
    )

    print("Prepared HAR-X datasets:")
    for h, df_h in data_dict.items():
        start_s = df_h.attrs.get("start_date", "NA")
        end_s = df_h.attrs.get("end_date", "NA")
        print(f"  h={h}: n={len(df_h)}, start={start_s}, end={end_s}")

    spec = HARXExperimentSpec(
        window_types=WINDOW_TYPES,
        retrain_freqs=RETRAIN_FREQS,
        horizons=HORIZONS,
        results_root=paths["results_root"],
        initial_train_start_year=INITIAL_TRAIN_START_YEAR,
        initial_train_end_year=INITIAL_TRAIN_END_YEAR,
        rolling_window_years=ROLLING_WINDOW_YEARS,
        cv_splits=CV_SPLITS,
        l1_ratio_grid=L1_RATIO_GRID,
        stability_min_folds=STABILITY_MIN_FOLDS,
        target_transform=TARGET_TRANSFORM,
        har_variant=HAR_VARIANT,
        tag=TAG,
        stock_symbol=STOCK_SYMBOL if USE_STOCK_DATA else "",
    )

    master = run_harx_experiment_grid_parallel(
        data_dict=data_dict,
        spec=spec,
        qlike_scale=qlike_scale,
        max_workers=MAX_WORKERS,
        threads_per_proc=THREADS_PER_PROC,
    )

    print("\nMASTER SUMMARY")
    print(master)
    stock_out_dir = model_symbol_dir(paths["results_root"], "HAR", STOCK_SYMBOL if USE_STOCK_DATA else "")
    failures_path = stock_out_dir / "HAR_failures.csv"
    failures = pd.read_csv(failures_path) if failures_path.exists() else pd.DataFrame()
    return {
        "stock_symbol": STOCK_SYMBOL,
        "master": master,
        "failures": failures,
        "stock_out_dir": str(stock_out_dir),
        "master_summary_path": str(stock_out_dir / "HAR_master_summary.csv"),
        "failures_path": str(failures_path) if failures_path.exists() else "",
    }



# ============================================================
# 9) Batch driver over selected stock tickers
# ============================================================

VOLARE_40_TICKERS: List[str] = [
        "AAPL", "ADBE", "AMD", "AMGN", "AMZN", "AXP", "BA", "CAT", "CRM", "CSCO",
        "CVX", "DIS", "GE", "GOOGL", "GS", "HD", "HON", "IBM", "JNJ", "JPM",
        "KO", "MCD", "META", "MMM", "MRK", "MSFT", "NFLX", "NKE", "NVDA", "ORCL",
        "PG", "PM", "SHW", "TRV", "TSLA", "UNH", "V", "VZ", "WMT", "XOM",
    ]



def _normalize_stock_symbol_list(value: Any) -> List[str]:
    """Parse a list, tuple, or comma/semicolon/newline-separated string of stock tickers."""
    if value is None:
        return []
    if isinstance(value, str):
        raw = value.replace(";", ",").replace("\n", ",").split(",")
    else:
        raw = list(value)
    out: List[str] = []
    seen = set()
    for item in raw:
        sym = str(item).strip().upper()
        if not sym:
            continue
        if sym not in seen:
            seen.add(sym)
            out.append(sym)
    if not out:
        raise ValueError("No stock symbols supplied. Edit STOCK_SYMBOLS or set HAR_STOCK_SYMBOLS.")
    return out


def main() -> None:
    """Run HAR-X sequentially for a list of stocks.

    Environment overrides:
      - HAR_STOCK_SYMBOLS: comma-separated ticker list, e.g. AAPL,MSFT,NVDA
      - HAR_SKIP_COMPLETED=1: skip a stock if its master summary already exists
      - HAR_CONTINUE_ON_FAILURE=0: stop at the first stock-level failure
    """
    try:
        mp.freeze_support()
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    env_symbols = os.environ.get("HAR_STOCK_SYMBOLS", "").strip()
    STOCK_SYMBOLS = stock_batch.selected_tickers(env_symbols or None)

    CONTINUE_ON_STOCK_FAILURE = str(os.environ.get("HAR_CONTINUE_ON_FAILURE", "1")).strip().lower() not in {"0", "false", "no"}
    SKIP_COMPLETED_STOCKS = str(os.environ.get("HAR_SKIP_COMPLETED", "0")).strip().lower() in {"1", "true", "yes"}

    STOCK_RESULTS_ROOT = Path(str(stock_batch.RESULTS_DIR))
    BATCH_LOG_DIR = STOCK_RESULTS_ROOT / "HAR" / "_batch_logs"
    BATCH_LOG_DIR.mkdir(parents=True, exist_ok=True)
    BATCH_STATUS_CSV = BATCH_LOG_DIR / "HAR_X_stock_batch_status.csv"
    BATCH_MASTER_CSV = BATCH_LOG_DIR / "HAR_X_stock_batch_master_summary.csv"
    BATCH_FAILURES_CSV = BATCH_LOG_DIR / "HAR_X_stock_batch_failures.csv"

    batch_status_rows: List[Dict[str, Any]] = []
    batch_master_rows: List[Dict[str, Any]] = []
    batch_failure_rows: List[Dict[str, Any]] = []

    def _write_batch_logs() -> None:
        pd.DataFrame(batch_status_rows).to_csv(BATCH_STATUS_CSV, index=False)
        pd.DataFrame(batch_master_rows).to_csv(BATCH_MASTER_CSV, index=False)
        pd.DataFrame(batch_failure_rows).to_csv(BATCH_FAILURES_CSV, index=False)

    print("=" * 90)
    print("HAR-X stock batch run")
    print(f"Stocks to run ({len(STOCK_SYMBOLS)}): {', '.join(STOCK_SYMBOLS)}")
    print(f"Batch log dir: {BATCH_LOG_DIR}")
    print(f"Skip completed stocks: {SKIP_COMPLETED_STOCKS}")
    print("=" * 90)

    for i, stock_symbol in enumerate(STOCK_SYMBOLS, start=1):
        started_at = pd.Timestamp.now().isoformat()
        stock_root = STOCK_RESULTS_ROOT / "HAR" / stock_symbol
        stock_master_path = stock_root / "HAR_master_summary.csv"
        try:
            print(f"\n[BATCH] {i}/{len(STOCK_SYMBOLS)}: {stock_symbol}")
            if SKIP_COMPLETED_STOCKS and stock_master_path.exists():
                print(f"[SKIP] Existing master summary found: {stock_master_path}")
                existing = pd.read_csv(stock_master_path)
                if "stock_symbol" not in existing.columns:
                    existing.insert(0, "stock_symbol", stock_symbol)
                batch_master_rows.extend(existing.to_dict("records"))
                batch_status_rows.append({
                    "stock_symbol": stock_symbol,
                    "status": "skipped_existing_master",
                    "n_completed_jobs": int(len(existing)),
                    "n_failed_jobs": 0,
                    "error": "",
                    "master_summary_path": str(stock_master_path),
                    "failures_path": "",
                    "started_at": started_at,
                    "finished_at": pd.Timestamp.now().isoformat(),
                })
                _write_batch_logs()
                continue

            res = _run_one_stock(stock_symbol)
            master = res.get("master")
            failures = res.get("failures")
            n_completed = int(len(master)) if isinstance(master, pd.DataFrame) else 0
            n_failed = int(len(failures)) if isinstance(failures, pd.DataFrame) else 0
            status = "completed" if n_failed == 0 else "completed_with_job_failures"

            if isinstance(master, pd.DataFrame) and len(master) > 0:
                if "stock_symbol" not in master.columns:
                    master = master.copy()
                    master.insert(0, "stock_symbol", stock_symbol)
                batch_master_rows.extend(master.to_dict("records"))
            if isinstance(failures, pd.DataFrame) and len(failures) > 0:
                failures = failures.copy()
                if "stock_symbol" not in failures.columns:
                    failures.insert(0, "stock_symbol", stock_symbol)
                batch_failure_rows.extend(failures.to_dict("records"))

            batch_status_rows.append({
                "stock_symbol": stock_symbol,
                "status": status,
                "n_completed_jobs": n_completed,
                "n_failed_jobs": n_failed,
                "error": "",
                "master_summary_path": str(stock_master_path),
                "failures_path": str(stock_root / "HAR_failures.csv") if n_failed else "",
                "started_at": started_at,
                "finished_at": pd.Timestamp.now().isoformat(),
            })
            print(f"END STOCK {stock_symbol} | status={status} | completed_jobs={n_completed} | failed_jobs={n_failed}")

        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            tb = traceback.format_exc()
            print(f"[BATCH FAIL] stock={stock_symbol} | {err}")
            batch_status_rows.append({
                "stock_symbol": stock_symbol,
                "status": "stock_failed",
                "n_completed_jobs": 0,
                "n_failed_jobs": np.nan,
                "error": err,
                "traceback": tb,
                "master_summary_path": "",
                "failures_path": "",
                "started_at": started_at,
                "finished_at": pd.Timestamp.now().isoformat(),
            })
            batch_failure_rows.append({
                "stock_symbol": stock_symbol,
                "window_type": "",
                "retrain_freq": "",
                "horizon": "",
                "error": err,
                "traceback": tb,
            })
            if not CONTINUE_ON_STOCK_FAILURE:
                _write_batch_logs()
                raise
        finally:
            _write_batch_logs()

    _write_batch_logs()
    status_df = pd.DataFrame(batch_status_rows)
    n_ok = int(status_df["status"].astype(str).isin(["completed", "completed_with_job_failures", "skipped_existing_master"]).sum()) if len(status_df) else 0
    n_fail = int((status_df["status"].astype(str) == "stock_failed").sum()) if len(status_df) else 0

    print("\n" + "=" * 90)
    print("HAR-X stock batch finished")
    print(f"Successful/skipped stocks: {n_ok}; failed stocks: {n_fail}; total: {len(STOCK_SYMBOLS)}")
    print(f"Batch status: {BATCH_STATUS_CSV}")
    print(f"Batch master: {BATCH_MASTER_CSV}")
    print(f"Batch failures: {BATCH_FAILURES_CSV}")
    print("=" * 90)


if __name__ == "__main__":
    main()
