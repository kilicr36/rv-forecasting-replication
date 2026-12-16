#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
XGBOOST_X_parallel_stocks_batch.py

XGBoost RV forecasting script with additional predictors and two predictor-set modes:
  - screened: use HAR-X Elastic-Net screened predictors for the matching
              window / retraining period / horizon / target transform / HAR variant
  - full:     use the full candidate predictor set (excluding z_* helper variables)

Key features
------------
- Ticker-specific TAQ or VOLARE rv5 target with common predictors and matching VOLARE activity
- Self-contained loaders; no stocks_volare_support.py dependency
- Standard or semivariance base block
- Target choices: none (100*sqrt(rv)) or log (log(100*sqrt(rv)))
- Optional XGBoost hyperparameter tuning by time-series CV
- Optional tune-once mode (tune on first OOS training window, reuse thereafter)
- Optional multi-seed refit and averaging of forecasts
- Optional outer parallelism across (window_type, retrain_freq, horizon)
- Optional inner period parallelism across yearly/quarterly test periods within each job
- Optional feature importance via builtin, permutation, or SHAP
- Clean outputs under: Results-X\\XGBOOST\\<TICKER>\\...
- Sequential batch execution over a configurable list of stock tickers.
"""
from __future__ import annotations

import stock_batch_settings as stock_batch
import json
import os
import random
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
from sklearn.preprocessing import StandardScaler

# XGBoost is an optional third-party dependency that is not included with
# scikit-learn or standard Anaconda environments.  Import it defensively so
# that the script can give a clear, actionable message rather than failing at
# import time with: ModuleNotFoundError: No module named 'xgboost'.
try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
    XGBOOST_IMPORT_ERROR = None
except ModuleNotFoundError as _xgb_exc:
    XGBRegressor = None  # type: ignore[assignment]
    XGBOOST_AVAILABLE = False
    XGBOOST_IMPORT_ERROR = _xgb_exc

SCRIPT_VERSION = "2026-08-04-taq-rv5-volare-activity"

# ============================================================
# 0) Utilities
# ============================================================

def model_symbol_dir(results_root: Union[str, Path], model: str, stock_symbol: str = "") -> Path:
    out = Path(results_root) / str(model)
    return out / str(stock_symbol).upper().strip() if str(stock_symbol).strip() else out


def prefixed_name(name: str, stock_symbol: str = "") -> str:
    symbol = str(stock_symbol).upper().strip()
    return f"{symbol}_{name}" if symbol else str(name)

def limit_all_threads(n: int = 1) -> None:
    n = int(max(1, n))
    os.environ.setdefault("OMP_NUM_THREADS", str(n))
    os.environ.setdefault("MKL_NUM_THREADS", str(n))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(n))
    os.environ.setdefault("NUMEXPR_NUM_THREADS", str(n))


def ensure_datetime_index(df: pd.DataFrame) -> None:
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame index must be a pandas DatetimeIndex.")


def safe_log(x: pd.Series, eps: float = 1e-12) -> pd.Series:
    return np.log(pd.Series(x, index=x.index).astype(float).clip(lower=eps))


def compact_json(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, default=str)


def set_global_seed(seed: int) -> None:
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def save_dataframe_snapshot(df: pd.DataFrame, csv_path: Path, *, save_missingness: bool = True) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    if isinstance(out.index, pd.DatetimeIndex):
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


def require_xgboost() -> None:
    """Fail early with a clear message if XGBoost is not installed."""
    if XGBOOST_AVAILABLE:
        return
    raise RuntimeError(
        "The Python package 'xgboost' is required to run this script, but it is not "
        "installed in the active Python environment.\n\n"
        "Install it in the same environment used by Spyder or Python. For your rv_tf "
        "environment, open Anaconda Prompt and run one of the following:\n\n"
        "    conda activate rv_tf\n"
        "    conda install -c conda-forge xgboost\n\n"
        "or, if conda is not available:\n\n"
        "    conda activate rv_tf\n"
        "    python -m pip install xgboost\n\n"
        "After installation, restart the Spyder kernel and run this script again. "
        f"Original import error: {XGBOOST_IMPORT_ERROR}"
    )


# ============================================================
# 1) Data loading / merging
# ============================================================

MAIN_REQUIRED_COLS = [
    "rv", "close", "log_return", "scaled_rv", "vix",
    "expsmooth_scaled_rv", "expsmooth_scaled_rvol", "rvD", "rvU", "scaled_rvD", "scaled_rvU",
]
OPTIONAL_MAIN_COLS = ["vxmt", "vxv", "vix1d"]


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


def _parse_mixed_date_series(s: pd.Series) -> pd.Series:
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
        raise ValueError(f"{path} has no parseable dates in '{date_col}'.")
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
    optional_missing = [c for c in OPTIONAL_MAIN_COLS if c not in main.columns]
    if optional_missing:
        print(f"Main data file optional columns not found and will be skipped: {optional_missing}")
    keep = [c for c in MAIN_REQUIRED_COLS + OPTIONAL_MAIN_COLS if c in main.columns]
    out = main[keep].copy()

    merges: List[Tuple[str, str]] = [
        (news_csv, "NewsSInd"),
        (ads_csv, "ADS"),
        (t3m_csv, "T3M"),
        (ciss_csv, "CISS"),
        (t10y3m_csv, "T10Y3M"),
        (epu_csv, "EPU"),
        (gpr_csv, "GPR_AI"),
    ]
    for path, col in merges:
        df_aux = _read_csv_with_date_index(path, date_col=date_col)
        if col not in df_aux.columns:
            raise ValueError(f"{path} is missing expected column '{col}'.")
        out = out.join(df_aux[[col]].astype(float), how="left")

    ff = _read_csv_with_date_index(ff_csv, date_col=date_col)
    ff_cols = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]
    ff_missing = [c for c in ff_cols if c not in ff.columns]
    if ff_missing:
        raise ValueError(f"{ff_csv} is missing expected Fama-French columns: {ff_missing}")
    out = out.join(ff[ff_cols].astype(float), how="left")

    aux_cols = [
        "NewsSInd", "ADS", "Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF",
        "T3M", "CISS", "T10Y3M", "EPU", "GPR_AI",
    ]
    present = [c for c in aux_cols if c in out.columns]
    if ffill_auxiliary and present:
        out[present] = out[present].ffill()
    if bfill_auxiliary and present:
        out[present] = out[present].bfill()
    return out.sort_index()


def _first_present_column(df: pd.DataFrame, candidates: Sequence[str], label: str) -> str:
    lookup = {str(c).strip().lower(): str(c) for c in df.columns}
    for candidate in candidates:
        key = str(candidate).strip().lower()
        if key and key in lookup:
            return lookup[key]
    raise ValueError(f"Could not identify {label}. Tried {list(candidates)}. Available: {list(df.columns)}")


def load_taq_rv5(*, taq_data_dir: Union[str, Path], stock_symbol: str,
                 rv_col: str = "rv5") -> pd.DataFrame:
    symbol = str(stock_symbol).strip().upper()
    path = stock_batch.taq_files(taq_data_dir)[symbol]
    raw = pd.read_csv(path)
    date = _first_present_column(raw, ["Date", "date", "Unnamed: 0", str(raw.columns[0])], "TAQ date column")
    rv = _first_present_column(raw, [rv_col, "rv5"], "TAQ five-minute RV column")
    out = pd.DataFrame({"rv": pd.to_numeric(raw[rv], errors="coerce").to_numpy()},
                       index=pd.DatetimeIndex(_parse_mixed_date_series(raw[date]), name="Date"))
    out = out.loc[~out.index.isna()].sort_index()
    out = out.loc[np.isfinite(out["rv"]) & (out["rv"] >= 0.0)]
    if out.index.has_duplicates:
        out = out.groupby(level=0).last().sort_index()
    if out.empty:
        raise ValueError(f"No valid nonnegative {rv} observations found in {path}")
    out.attrs.update({"source_file": str(path), "source_column": str(rv)})
    return out


def load_volare_activity(*, stock_csv: Union[str, Path], stock_symbol: str,
                         date_col: str = "Date", symbol_col: str = "symbol",
                         volume_col: str = "", trades_col: str = "") -> pd.DataFrame:
    raw = pd.read_csv(stock_csv)
    date = _first_present_column(raw, [date_col, "Date", "date"], "VOLARE date column")
    ticker = _first_present_column(raw, [symbol_col, "symbol", "ticker", "Symbol"], "VOLARE ticker column")
    volume = _first_present_column(raw, [volume_col, "volume", "Volume", "total_volume",
        "totalvolume", "totalvol", "vol"], "VOLARE volume column")
    trades = _first_present_column(raw, [trades_col, "ntrades", "numtrades", "num_trades",
        "n_trades", "number_of_trades", "trades", "nobs", "N"], "VOLARE number-of-trades column")
    symbol = str(stock_symbol).upper().strip()
    sub = raw.loc[raw[ticker].astype(str).str.upper().str.strip().eq(symbol), [date, volume, trades]].copy()
    if sub.empty:
        raise ValueError(f"Ticker {symbol} was not found in VOLARE file {stock_csv}")
    sub[date] = _parse_mixed_date_series(sub[date])
    sub["stock_volume"] = pd.to_numeric(sub[volume], errors="coerce")
    sub["stock_ntrades"] = pd.to_numeric(sub[trades], errors="coerce")
    sub = sub.set_index(date)[["stock_volume", "stock_ntrades"]]
    sub.index.name = "Date"
    sub = sub.loc[~sub.index.isna()].sort_index()
    if sub.index.has_duplicates:
        sub = sub.groupby(level=0).last().sort_index()
    sub.attrs.update({"volume_source_column": str(volume), "trades_source_column": str(trades)})
    return sub


def load_taq_stock_merged_data(*, taq_data_dir: Union[str, Path], stock_csv: Union[str, Path],
        stock_symbol: str, taq_rv_col: str, volare_volume_col: str, volare_trades_col: str,
        main_csv: str, news_csv: str, ads_csv: str, ff_csv: str, t3m_csv: str,
        ciss_csv: str, t10y3m_csv: str, epu_csv: str, gpr_csv: str,
        date_col: str = "Date", ffill_auxiliary: bool = True,
        bfill_auxiliary: bool = False) -> pd.DataFrame:
    predictors = load_and_merge_raw_data(main_csv=main_csv, news_csv=news_csv, ads_csv=ads_csv,
        ff_csv=ff_csv, t3m_csv=t3m_csv, ciss_csv=ciss_csv, t10y3m_csv=t10y3m_csv,
        epu_csv=epu_csv, gpr_csv=gpr_csv, date_col=date_col,
        ffill_auxiliary=ffill_auxiliary, bfill_auxiliary=bfill_auxiliary)
    taq = load_taq_rv5(taq_data_dir=taq_data_dir, stock_symbol=stock_symbol, rv_col=taq_rv_col)
    activity = load_volare_activity(stock_csv=stock_csv, stock_symbol=stock_symbol,
        date_col=date_col, volume_col=volare_volume_col, trades_col=volare_trades_col)
    out = taq.join(predictors.drop(columns=["rv"], errors="ignore"), how="left").join(activity, how="left").sort_index()
    # Compatibility placeholders only; TAQ files do not contain semivariances.
    out["rvD"], out["rvU"] = out["rv"], out["rv"]
    out.attrs.update({"stock_symbol": str(stock_symbol).upper().strip(),
        "taq_source_file": taq.attrs.get("source_file", ""),
        "taq_rv_column": taq.attrs.get("source_column", taq_rv_col),
        "volare_volume_column": activity.attrs.get("volume_source_column", ""),
        "volare_trades_column": activity.attrs.get("trades_source_column", "")})
    return out


def extend_stock_feature_specs(specs: Sequence[Any], *, volume_mode: str = "dlog",
                               trades_mode: str = "dlog") -> List[Any]:
    out = list(specs)
    for mode, source in [(str(volume_mode).lower(), "stock_volume"),
                         (str(trades_mode).lower(), "stock_ntrades")]:
        if mode not in {"raw", "log", "dlog", "none"}:
            raise ValueError(f"Unsupported activity feature mode '{mode}'.")
        if mode == "raw":
            out.append(source)
        elif mode == "log":
            out.append({"source": source, "transform": "log", "name": f"log_{source}"})
        elif mode == "dlog":
            out.append(f"dlog_{source}")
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
    pd.DataFrame([{
        "n_rows": int(len(df)),
        "start_date": str(df.index.min().date()) if len(df) else "",
        "end_date": str(df.index.max().date()) if len(df) else "",
        "n_duplicate_dates": int(df.index.duplicated().sum()),
    }]).to_csv(out_dir / "merged_data_date_summary.csv", index=False)


# ============================================================
# 2) Engineering + feature specification
# ============================================================

def add_engineered_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().sort_index()
    ensure_datetime_index(df)
    df["rv_level"] = 100.0 * np.sqrt(df["rv"].astype(float).clip(lower=0.0))
    df["rvD_level"] = 100.0 * np.sqrt(df["rvD"].astype(float).clip(lower=0.0))
    df["rvU_level"] = 100.0 * np.sqrt(df["rvU"].astype(float).clip(lower=0.0))

    r = df["log_return"].astype(float)
    for h in (1, 5, 22):
        avg_col = f"r_avg_{h}"
        neg_col = f"r_neg_avg_{h}"
        avg = r.shift(1) if h == 1 else r.shift(1).rolling(window=h, min_periods=h).mean()
        df[avg_col] = avg
        df[neg_col] = np.minimum(0.0, avg)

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


def filter_extra_feature_specs_for_har_variant(feature_specs: Optional[Sequence[Any]], har_variant: str) -> List[Any]:
    if not feature_specs:
        return []
    filtered: List[Any] = []
    banned = {"r_neg_avg_1", "r_neg_avg_5", "r_neg_avg_22"} if har_variant == "semivariance" else set()
    for item in feature_specs:
        source = str(item if isinstance(item, str) else item.get("source", "")).strip()
        if source in banned:
            continue
        filtered.append(item)
    return filtered


def _feature_name_from_spec(spec: Dict[str, Any]) -> str:
    if "name" in spec and str(spec["name"]).strip():
        return str(spec["name"])
    source = str(spec["source"])
    transform = str(spec.get("transform", "raw"))
    lag = int(spec.get("lag", 0))
    diff_lag = int(spec.get("diff_lag", 1))
    pct_lag = int(spec.get("pct_lag", 1))
    ma = spec.get("ma_window")
    parts = [source, transform]
    if lag:
        parts.append(f"lag{lag}")
    if transform == "diff":
        parts.append(f"d{diff_lag}")
    if transform == "pct_change":
        parts.append(f"pc{pct_lag}")
    if ma is not None:
        parts.append(f"ma{int(ma)}")
    return "_".join(parts)


def create_feature_from_spec(df: pd.DataFrame, spec: Dict[str, Any]) -> pd.Series:
    if "source" not in spec:
        raise ValueError(f"Feature spec must include 'source': {spec}")
    source = str(spec["source"])
    if source not in df.columns:
        raise ValueError(f"Feature source '{source}' not found.")
    x = df[source].astype(float)
    transform = str(spec.get("transform", "raw"))
    if transform in {"raw", "none"}:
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


def build_candidate_extra_features(df: pd.DataFrame, feature_specs: Optional[Sequence[Any]]) -> pd.DataFrame:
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


def build_base_block(df: pd.DataFrame, *, target_transform: str, har_variant: str) -> Tuple[pd.DataFrame, List[str]]:
    if target_transform == "none":
        target_base = df["rv_level"].astype(float)
        semivar_pos = df["rvU_level"].astype(float)
        semivar_neg = df["rvD_level"].astype(float)
    elif target_transform == "log":
        target_base = safe_log(df["rv_level"])
        semivar_pos = safe_log(df["rvU_level"])
        semivar_neg = safe_log(df["rvD_level"])
    else:
        raise ValueError("target_transform must be one of {'none','log'}")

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
        raise ValueError("har_variant must be one of {'standard','semivariance'}")
    return base, forced_cols


def prepare_xgbx_datasets(
    df: pd.DataFrame,
    *,
    horizons: Iterable[int] = (1, 5, 22),
    target_transform: str = "none",
    har_variant: str = "standard",
    extra_feature_specs: Optional[Sequence[Any]] = None,
    dropna: bool = True,
) -> Dict[int, pd.DataFrame]:
    if not {"rv_level", "rvD_level", "rvU_level", "r_neg_avg_1", "r_neg_avg_5", "r_neg_avg_22"}.issubset(df.columns):
        df = add_engineered_columns(df)
    else:
        df = df.copy().sort_index()
    ensure_datetime_index(df)

    target_base = df["rv_level"].astype(float) if target_transform == "none" else safe_log(df["rv_level"])
    base, forced_cols = build_base_block(df, target_transform=target_transform, har_variant=har_variant)
    feature_specs_resolved = filter_extra_feature_specs_for_har_variant(extra_feature_specs, har_variant)
    extra = build_candidate_extra_features(df, feature_specs_resolved)
    extra = extra[[c for c in extra.columns if not str(c).startswith("z_")]].copy()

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
        out[h] = data_h
    return out


# ============================================================
# 3) HAR-X Elastic Net screening helpers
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
    fold_selection_counts: Dict[str, int]
    stability_threshold: int


def _fit_ols(y: pd.Series, X: pd.DataFrame):
    Xc = sm.add_constant(X.astype(float), has_constant="add")
    return sm.OLS(y.astype(float), Xc, missing="drop").fit()


def _residualize_extras(train: pd.DataFrame, test: pd.DataFrame, *, forced_cols: Sequence[str], extra_cols: Sequence[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    Xf_train = train[list(forced_cols)].astype(float)
    Xf_test = test[list(forced_cols)].astype(float)
    resid_train = pd.DataFrame(index=train.index)
    resid_test = pd.DataFrame(index=test.index)
    for col in extra_cols:
        aux = _fit_ols(train[col].astype(float), Xf_train)
        pred_train = aux.predict(sm.add_constant(Xf_train, has_constant="add"))
        pred_test = aux.predict(sm.add_constant(Xf_test, has_constant="add"))
        resid_train[col] = train[col].astype(float) - pred_train
        resid_test[col] = test[col].astype(float) - pred_test
    return resid_train, resid_test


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
    extra_cols = [c for c in train.columns if c not in set([y_col] + list(forced_cols))]
    forced_model = _fit_ols(train[y_col], train[list(forced_cols)])
    yhat_forced = forced_model.predict(sm.add_constant(train[list(forced_cols)].astype(float), has_constant="add"))
    y_resid = train[y_col].astype(float) - yhat_forced
    if len(extra_cols) == 0:
        return ElasticNetFitBundle(list(forced_cols), [], [], [], 0.0, 0.0, cv_splits, gap, {}, stability_min_folds)

    Xr_train, _ = _residualize_extras(train=train, test=train, forced_cols=forced_cols, extra_cols=extra_cols)
    tscv = TimeSeriesSplit(n_splits=cv_splits, gap=gap)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(Xr_train.values)
    en_cv = ElasticNetCV(
        l1_ratio=list(l1_ratio_grid),
        cv=tscv,
        fit_intercept=True,
        random_state=random_state,
        max_iter=max_iter,
        n_jobs=1,
    )
    en_cv.fit(Xs, y_resid.values)

    en_full = ElasticNet(alpha=float(en_cv.alpha_), l1_ratio=float(en_cv.l1_ratio_), fit_intercept=True,
                         random_state=random_state, max_iter=max_iter)
    en_full.fit(Xs, y_resid.values)
    nonzero_full = [extra_cols[i] for i, b in enumerate(np.abs(en_full.coef_) > 1e-12) if b]

    counts = {c: 0 for c in extra_cols}
    for tr_idx, va_idx in tscv.split(Xr_train):
        Xtr = Xr_train.iloc[tr_idx]
        ytr = y_resid.iloc[tr_idx]
        sc = StandardScaler()
        Xtr_s = sc.fit_transform(Xtr.values)
        en = ElasticNet(alpha=float(en_cv.alpha_), l1_ratio=float(en_cv.l1_ratio_), fit_intercept=True,
                        random_state=random_state, max_iter=max_iter)
        en.fit(Xtr_s, ytr.values)
        nz = np.abs(en.coef_) > 1e-12
        for i, flag in enumerate(nz):
            if flag:
                counts[extra_cols[i]] += 1

    selected = [c for c in extra_cols if (c in nonzero_full and counts.get(c, 0) >= int(stability_min_folds))]
    return ElasticNetFitBundle(
        forced_cols=list(forced_cols),
        extra_cols=list(extra_cols),
        selected_extra_cols=list(selected),
        nonzero_extra_cols_full=list(nonzero_full),
        alpha_=float(en_cv.alpha_),
        l1_ratio_=float(en_cv.l1_ratio_),
        n_splits=int(cv_splits),
        gap=int(gap),
        fold_selection_counts={k: int(v) for k, v in counts.items()},
        stability_threshold=int(stability_min_folds),
    )


# ============================================================
# 4) XGBoost model / tuning / importance
# ============================================================

@dataclass
class XGBoostConfig:
    n_estimators: int = 500
    max_depth: int = 3
    learning_rate: float = 0.05
    subsample: float = 1.0
    colsample_bytree: float = 1.0
    min_child_weight: float = 1.0
    gamma: float = 0.0
    reg_alpha: float = 0.0
    reg_lambda: float = 1.0
    objective: str = "reg:squarederror"
    tree_method: str = "hist"
    n_jobs: int = 1


def _make_xgb_model(cfg: XGBoostConfig, *, random_state: int) -> XGBRegressor:
    require_xgboost()
    return XGBRegressor(  # type: ignore[operator]
        n_estimators=int(cfg.n_estimators),
        max_depth=int(cfg.max_depth),
        learning_rate=float(cfg.learning_rate),
        subsample=float(cfg.subsample),
        colsample_bytree=float(cfg.colsample_bytree),
        min_child_weight=float(cfg.min_child_weight),
        gamma=float(cfg.gamma),
        reg_alpha=float(cfg.reg_alpha),
        reg_lambda=float(cfg.reg_lambda),
        objective=str(cfg.objective),
        tree_method=str(cfg.tree_method),
        n_jobs=int(cfg.n_jobs),
        random_state=int(random_state),
    )


def _to_positive_eval(arr: np.ndarray, target_transform: str, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(arr, dtype=float)
    if str(target_transform) == "log":
        x = np.exp(x)
    return np.clip(np.abs(x), eps, None)


def qlike_mean(y_true: np.ndarray, y_hat: np.ndarray, *, qlike_scale: str = "level", eps: float = 1e-12) -> float:
    yt = np.asarray(y_true, dtype=float)
    yh = np.asarray(y_hat, dtype=float)
    if str(qlike_scale) == "exp":
        yt = np.exp(yt)
        yh = np.exp(yh)
    yt = np.clip(np.abs(yt), eps, None)
    yh = np.clip(np.abs(yh), eps, None)
    return float(np.mean(np.log(yh) + yt / yh))


def _standardize_train_test(X_train: pd.DataFrame, X_test: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    scaler = StandardScaler(with_mean=True, with_std=True)
    Xtr = scaler.fit_transform(X_train.values)
    Xte = scaler.transform(X_test.values)
    meta = {"x_mean": scaler.mean_.tolist(), "x_scale": scaler.scale_.tolist()}
    return Xtr, Xte, meta


def time_series_cv_score_xgboost(
    X: np.ndarray,
    y: np.ndarray,
    *,
    cfg: XGBoostConfig,
    n_splits: int = 5,
    seed: int = 1,
    tune_objective: str = "mse",
    qlike_scale: str = "level",
    eps: float = 1e-12,
    min_train_size: int = 250,
) -> Dict[str, Any]:
    obj = str(tune_objective).lower()
    if obj not in {"mse", "mae", "qlike"}:
        raise ValueError("tune_objective must be one of {'mse','mae','qlike'}")
    tscv = TimeSeriesSplit(n_splits=int(n_splits))
    fold_scores: List[float] = []
    fold_details: List[Dict[str, Any]] = []
    for k, (tr_idx, va_idx) in enumerate(tscv.split(X)):
        if len(tr_idx) < int(min_train_size):
            continue
        Xtr, ytr = X[tr_idx], y[tr_idx]
        Xva, yva = X[va_idx], y[va_idx]
        if len(ytr) == 0 or len(yva) == 0:
            continue
        model = _make_xgb_model(cfg, random_state=int(seed))
        model.fit(Xtr, ytr, verbose=False)
        yhat = model.predict(Xva)
        if obj == "mse":
            score = float(np.mean((yva - yhat) ** 2))
        elif obj == "mae":
            score = float(np.mean(np.abs(yva - yhat)))
        else:
            score = float(qlike_mean(yva, yhat, qlike_scale=qlike_scale, eps=eps))
        fold_scores.append(score)
        fold_details.append({"fold": int(k), "n_train_raw": int(len(tr_idx)), "n_val_raw": int(len(va_idx)), "score": float(score)})
    return {
        "cv_score": float(np.mean(fold_scores)) if fold_scores else np.inf,
        "fold_scores": [float(s) for s in fold_scores],
        "fold_details": fold_details,
    }


def grid_search_xgboost(
    X: np.ndarray,
    y: np.ndarray,
    *,
    base_cfg: XGBoostConfig,
    grid: Dict[str, Sequence[Any]],
    cv_splits: int = 5,
    cv_seed: int = 1,
    tune_objective: str = "mse",
    qlike_scale: str = "level",
    eps: float = 1e-12,
    min_train_size: int = 250,
) -> Tuple[XGBoostConfig, pd.DataFrame]:
    keys = list(grid.keys())
    def _iter_grid(i: int, current: Dict[str, Any]):
        if i == len(keys):
            yield current
            return
        kk = keys[i]
        for vv in grid[kk]:
            cc = dict(current)
            cc[kk] = vv
            yield from _iter_grid(i + 1, cc)
    rows: List[Dict[str, Any]] = []
    best_score = np.inf
    best_cfg: Optional[XGBoostConfig] = None
    for combo in _iter_grid(0, {}):
        cfg = XGBoostConfig(**{**asdict(base_cfg), **combo})
        cv = time_series_cv_score_xgboost(
            X, y, cfg=cfg, n_splits=int(cv_splits), seed=int(cv_seed), tune_objective=str(tune_objective),
            qlike_scale=str(qlike_scale), eps=float(eps), min_train_size=int(min_train_size),
        )
        score = float(cv["cv_score"])
        row = {k: getattr(cfg, k) for k in asdict(cfg).keys()}
        row.update({
            "tune_objective": str(tune_objective).lower(),
            "cv_splits": int(cv_splits),
            "cv_seed": int(cv_seed),
            "cv_score": float(score),
            "fold_scores": compact_json(cv["fold_scores"]),
        })
        rows.append(row)
        if np.isfinite(score) and score < best_score:
            best_score = score
            best_cfg = cfg
    screen = pd.DataFrame(rows).sort_values(["cv_score"]).reset_index(drop=True)
    if best_cfg is None:
        raise RuntimeError("Grid search failed: no valid CV score produced.")
    return best_cfg, screen


def train_and_forecast_multi_seed_xgboost(
    X_train_std: np.ndarray,
    y_train: np.ndarray,
    X_test_std: np.ndarray,
    y_test: np.ndarray,
    *,
    cfg: XGBoostConfig,
    seeds: Sequence[int] = (1, 2, 3),
    qlike_scale: str = "level",
    eps: float = 1e-12,
    return_models: bool = False,
) -> Dict[str, Any]:
    seed_fits: List[Dict[str, Any]] = []
    preds: List[np.ndarray] = []
    builtin_importances: List[np.ndarray] = []
    models: List[XGBRegressor] = []
    for s in seeds:
        model = _make_xgb_model(cfg, random_state=int(s))
        model.fit(X_train_std, y_train, verbose=False)
        yhat_train = model.predict(X_train_std)
        yhat_test = model.predict(X_test_std)
        preds.append(yhat_test)
        train_mse = float(np.mean((y_train - yhat_train) ** 2))
        train_mae = float(np.mean(np.abs(y_train - yhat_train)))
        train_qlike = float(qlike_mean(y_train, yhat_train, qlike_scale=qlike_scale, eps=eps))
        fi = getattr(model, "feature_importances_", None)
        if fi is not None:
            builtin_importances.append(np.asarray(fi, dtype=float))
        seed_fits.append({
            "seed": int(s),
            "cfg": compact_json(asdict(cfg)),
            "train_mse": float(train_mse),
            "train_mae": float(train_mae),
            "train_qlike": float(train_qlike),
        })
        models.append(model)
    yhat_avg = np.mean(np.vstack(preds), axis=0)
    fi_mean = np.mean(np.vstack(builtin_importances), axis=0) if builtin_importances else None
    out = {
        "yhat_avg": yhat_avg,
        "y_true_aligned": np.asarray(y_test, dtype=float),
        "seed_fits": seed_fits,
        "avg_train_mse": float(np.mean([f["train_mse"] for f in seed_fits])),
        "avg_train_mae": float(np.mean([f["train_mae"] for f in seed_fits])),
        "avg_train_qlike": float(np.mean([f["train_qlike"] for f in seed_fits])),
        "feature_importance_mean": fi_mean,
    }
    if return_models:
        out["models"] = models
    return out


def _score_metric(y_true: np.ndarray, y_pred: np.ndarray, *, metric: str, target_transform: str, eps: float = 1e-12) -> float:
    metric = str(metric).lower()
    if metric == "mse":
        if str(target_transform) == "log":
            yt = np.exp(y_true)
            yp = np.exp(y_pred)
            return float(np.mean((yt - yp) ** 2))
        return float(np.mean((y_true - y_pred) ** 2))
    if metric == "mae":
        if str(target_transform) == "log":
            yt = np.exp(y_true)
            yp = np.exp(y_pred)
            return float(np.mean(np.abs(yt - yp)))
        return float(np.mean(np.abs(y_true - y_pred)))
    if metric == "qlike":
        return float(qlike_mean(y_true, y_pred, qlike_scale=("exp" if str(target_transform) == "log" else "level"), eps=eps))
    raise ValueError("metric must be one of {'mse','mae','qlike'}")


def compute_builtin_importance(models: Sequence[XGBRegressor], feature_names: Sequence[str], *, test_period: str) -> pd.DataFrame:
    vals = []
    for model in models:
        fi = getattr(model, "feature_importances_", None)
        if fi is not None:
            vals.append(np.asarray(fi, dtype=float))
    if not vals:
        return pd.DataFrame()
    arr = np.vstack(vals)
    return pd.DataFrame({
        "test_period": str(test_period),
        "feature": list(feature_names),
        "method": "builtin",
        "metric": "gain_proxy",
        "importance_mean": np.nanmean(arr, axis=0),
        "importance_std": np.nanstd(arr, axis=0, ddof=0),
        "n_repeats": int(arr.shape[0]),
        "n_test": np.nan,
    }).sort_values(["importance_mean", "feature"], ascending=[False, True]).reset_index(drop=True)


def compute_permutation_importance(models: Sequence[XGBRegressor], X_test: np.ndarray, y_true: np.ndarray, feature_names: Sequence[str], *,
                                   metric: str, target_transform: str, n_repeats: int = 3, random_state: int = 123,
                                   eps: float = 1e-12, test_period: str = "") -> pd.DataFrame:
    rng = np.random.default_rng(int(random_state))
    if len(models) == 0:
        return pd.DataFrame()
    base_pred = np.mean(np.column_stack([m.predict(X_test) for m in models]), axis=1)
    base_score = _score_metric(y_true, base_pred, metric=str(metric), target_transform=str(target_transform), eps=eps)
    rows = []
    for j, feat in enumerate(feature_names):
        vals = []
        for _ in range(int(n_repeats)):
            Xp = np.array(X_test, copy=True)
            idx = rng.permutation(Xp.shape[0])
            Xp[:, j] = Xp[idx, j]
            pred = np.mean(np.column_stack([m.predict(Xp) for m in models]), axis=1)
            score = _score_metric(y_true, pred, metric=str(metric), target_transform=str(target_transform), eps=eps)
            vals.append(float(score - base_score))
        rows.append({
            "test_period": str(test_period), "feature": feat, "method": "permutation",
            "metric": str(metric).lower(), "importance_mean": float(np.mean(vals)),
            "importance_std": float(np.std(vals, ddof=0)) if len(vals) > 1 else 0.0,
            "n_repeats": int(n_repeats), "n_test": int(len(X_test)),
        })
    return pd.DataFrame(rows).sort_values(["importance_mean", "feature"], ascending=[False, True]).reset_index(drop=True)


def compute_shap_importance(models: Sequence[XGBRegressor], X_train: np.ndarray, X_test: np.ndarray, feature_names: Sequence[str], *,
                            max_background: int = 256, max_test: int = 256, random_state: int = 123, test_period: str = "") -> pd.DataFrame:
    import shap
    rng = np.random.default_rng(int(random_state))
    Xbg = np.asarray(X_train, dtype=float)
    Xte = np.asarray(X_test, dtype=float)
    if len(Xbg) > int(max_background):
        Xbg = Xbg[rng.choice(len(Xbg), size=int(max_background), replace=False)]
    if len(Xte) > int(max_test):
        Xte = Xte[rng.choice(len(Xte), size=int(max_test), replace=False)]
    vals = []
    for model in models:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(Xte)
        sv = np.asarray(sv, dtype=float)
        if sv.ndim == 3:
            sv = sv[0]
        vals.append(np.mean(np.abs(sv), axis=0))
    imp = np.mean(np.vstack(vals), axis=0) if vals else np.full(len(feature_names), np.nan)
    out = pd.DataFrame({
        "test_period": str(test_period), "feature": list(feature_names), "method": "shap",
        "metric": "abs_shap", "importance_mean": imp.astype(float), "importance_std": np.nan,
        "n_repeats": len(vals), "n_test": int(len(Xte))
    })
    return out.sort_values(["importance_mean", "feature"], ascending=[False, True]).reset_index(drop=True)


# ============================================================
# 5) Backtest helpers
# ============================================================

def period_label(ts: pd.Timestamp, retrain_freq: str) -> str:
    if retrain_freq == "yearly":
        return f"{int(ts.year)}"
    q = int(((ts.month - 1) // 3) + 1)
    return f"{int(ts.year)}Q{q}"


def list_test_period_starts(df: pd.DataFrame, *, retrain_freq: str, oos_start_year: int, oos_end_year: Optional[int]) -> List[pd.Timestamp]:
    ensure_datetime_index(df)
    end_year = int(oos_end_year) if oos_end_year is not None else int(df.index.max().year)
    df_sub = df.loc[f"{int(oos_start_year)}-01-01": f"{end_year}-12-31"]
    if retrain_freq == "yearly":
        starts = sorted(pd.to_datetime(df_sub.index.to_period("Y").astype(str) + "-01-01").unique())
        return [pd.Timestamp(x) for x in starts]
    if retrain_freq == "quarterly":
        periods = sorted(df_sub.index.to_period("Q").unique())
        return [p.start_time.normalize() for p in periods]
    raise ValueError("retrain_freq must be one of {'yearly','quarterly'}")


def test_period_bounds(start: pd.Timestamp, retrain_freq: str) -> Tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Timestamp(start).normalize()
    if retrain_freq == "yearly":
        end = (start + pd.offsets.YearEnd(0)).normalize()
    elif retrain_freq == "quarterly":
        end = (start + pd.offsets.QuarterEnd(0)).normalize()
    else:
        raise ValueError("retrain_freq must be one of {'yearly','quarterly'}")
    return start, end


def resolve_window_type_and_years(window_type: str, rolling_window_years: int) -> Tuple[str, Optional[int], str]:
    wt = str(window_type).lower()
    if wt == "expanding":
        return "expanding", None, "expanding"
    if wt == "rolling":
        yrs = int(rolling_window_years)
        return "rolling", yrs, f"rolling{yrs}y"
    if wt.startswith("rolling") and wt.endswith("y"):
        yrs = int(wt.replace("rolling", "").replace("y", ""))
        return "rolling", yrs, wt
    raise ValueError("window_type must be one of {'expanding','rolling','rolling10y',...}")


def make_train_test_slices(df_h: pd.DataFrame, *, test_start: pd.Timestamp, retrain_freq: str, window_type: str,
                           rolling_window_years: int, initial_train_start_year: int) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    test_start, test_end = test_period_bounds(test_start, retrain_freq)
    wt_resolved, wt_years, wt_label = resolve_window_type_and_years(window_type, rolling_window_years)
    train_end = test_start - pd.Timedelta(days=1)
    if wt_resolved == "expanding":
        train_start = pd.Timestamp(f"{int(initial_train_start_year)}-01-01")
    else:
        train_start = pd.Timestamp(f"{int(train_end.year - int(wt_years) + 1)}-01-01")
    train = df_h.loc[train_start:train_end].copy()
    test = df_h.loc[test_start:test_end].copy()
    meta = {
        "train_start": train_start, "train_end": train_end,
        "test_start": test_start, "test_end": test_end,
        "test_period": period_label(test_start, retrain_freq),
        "window_type": wt_label,
        "train_start_year": int(train_start.year),
        "train_end_year": int(train_end.year),
        "test_year": int(test_start.year),
    }
    return train, test, meta


def add_eval_losses(df: pd.DataFrame, *, target_transform: str, eps: float = 1e-12) -> pd.DataFrame:
    out = df.copy()
    if target_transform == "log":
        out["y_true_eval"] = np.exp(out["y_true"].astype(float))
        out["y_hat_eval"] = np.exp(out["y_hat"].astype(float))
    else:
        out["y_true_eval"] = out["y_true"].astype(float)
        out["y_hat_eval"] = out["y_hat"].astype(float)
    out["error_eval"] = out["y_true_eval"] - out["y_hat_eval"]
    out["se"] = out["error_eval"] ** 2
    out["ae"] = out["error_eval"].abs()
    yt = out["y_true_eval"].astype(float).abs().clip(lower=eps)
    yh = out["y_hat_eval"].astype(float).abs().clip(lower=eps)
    out["qlike"] = np.log(yh) + yt / yh
    return out


def summarize_periods(daily: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    period = (daily.groupby("test_period", as_index=False)
              .agg(MSFE=("se", "mean"), MAE=("ae", "mean"), QLIKE=("qlike", "mean"),
                   n_train=("n_train", "first"), n_test=("n_test", "first"), n_train_screen=("n_train_screen", "first"),
                   n_selected_predictors=("n_selected_predictors", "first"),
                   window_type=("window_type", "first"), retrain_freq=("retrain_freq", "first"), horizon=("horizon", "first"),
                   predictor_mode=("predictor_set_mode", "first"), target_transform=("target_transform", "first"),
                   har_variant=("har_variant", "first"),
                   best_cfg=("best_cfg", "first"), avg_train_mse=("avg_train_mse", "first"),
                   avg_train_mae=("avg_train_mae", "first"), avg_train_qlike=("avg_train_qlike", "first"),
                   message=("message", "first")))
    overall = pd.DataFrame([{
        "MSFE": float(daily["se"].mean()),
        "MAE": float(daily["ae"].mean()),
        "QLIKE": float(daily["qlike"].mean()),
        "N": int(len(daily)),
    }])
    return period, overall


# ============================================================
# 6) Core job runner
# ============================================================

_XGB_PERIOD_CTX: Dict[str, Any] = {}


def init_period_worker(ctx: Dict[str, Any]) -> None:
    global _XGB_PERIOD_CTX
    _XGB_PERIOD_CTX = ctx
    limit_all_threads(int(ctx.get("cfg", {}).get("xgb_threads_per_proc", 1)))


def _run_single_period_core(data_h: pd.DataFrame, forced_cols: Sequence[str], all_extra_cols: Sequence[str],
                            job: Dict[str, Any], cfg: Dict[str, Any], ts: pd.Timestamp,
                            *, pre_tuned_cfg: Optional[XGBoostConfig] = None) -> Optional[Dict[str, Any]]:
    h = int(job["horizon"])
    train_full, test_full, meta = make_train_test_slices(
        data_h, test_start=ts, retrain_freq=str(job["retrain_freq"]), window_type=str(job["window_type"]),
        rolling_window_years=int(cfg["rolling_window_years"]), initial_train_start_year=int(cfg["initial_train_start_year"]),
    )
    if len(test_full) == 0 or len(train_full) < int(cfg["min_obs_train"]):
        return None

    train_screen = train_full[["y", *forced_cols, *all_extra_cols]].dropna().copy()
    if len(train_screen) < int(cfg["min_obs_train"]):
        return None

    enet_rows: List[Dict[str, Any]] = []
    fold_rows: List[Dict[str, Any]] = []
    sel_rows: List[Dict[str, Any]] = []
    xgb_cv_rows: List[Dict[str, Any]] = []
    diag_rows: List[Dict[str, Any]] = []
    feature_importance_rows: List[Dict[str, Any]] = []

    if str(cfg["predictor_set_mode"]).lower() == "screened":
        bundle = fit_harx_en(
            train_screen,
            forced_cols=list(forced_cols),
            y_col="y",
            l1_ratio_grid=cfg["l1_ratio_grid"],
            cv_splits=int(cfg["enet_cv_splits"]),
            gap=int(h - 1),
            stability_min_folds=int(cfg["stability_min_folds"]),
        )
        x_cols = list(dict.fromkeys([*forced_cols, *bundle.selected_extra_cols]))
        enet_rows.append({
            "test_period": meta["test_period"],
            "train_start": str(meta["train_start"].date()),
            "train_end": str(meta["train_end"].date()),
            "alpha": float(bundle.alpha_),
            "l1_ratio": float(bundle.l1_ratio_),
            "gap": int(bundle.gap),
            "cv_splits": int(bundle.n_splits),
            "n_forced": int(len(bundle.forced_cols)),
            "n_extra_candidates": int(len(bundle.extra_cols)),
            "n_nonzero_full": int(len(bundle.nonzero_extra_cols_full)),
            "n_selected": int(len(bundle.selected_extra_cols)),
        })
        for feat in bundle.extra_cols:
            fold_rows.append({
                "test_period": meta["test_period"], "feature": feat,
                "selection_count": int(bundle.fold_selection_counts.get(feat, 0)),
                "selected_full_refit": int(feat in bundle.nonzero_extra_cols_full),
                "selected_final": int(feat in bundle.selected_extra_cols),
            })
        for feat in x_cols:
            if feat not in forced_cols:
                sel_rows.append({"test_period": meta["test_period"], "feature": feat})
    else:
        x_cols = list(dict.fromkeys([*forced_cols, *all_extra_cols]))
        for feat in x_cols:
            if feat not in forced_cols:
                sel_rows.append({"test_period": meta["test_period"], "feature": feat})

    train_est = train_full[["y", *x_cols]].dropna().copy()
    test_est = test_full[["y", *x_cols]].dropna().copy()
    if len(test_est) == 0 or len(train_est) < int(cfg["min_obs_train"]):
        return None

    X_train_df = train_est[x_cols].astype(float)
    X_test_df = test_est[x_cols].astype(float)
    y_train = train_est["y"].astype(float).values
    y_test = test_est["y"].astype(float).values
    Xtr, Xte, _ = _standardize_train_test(X_train_df, X_test_df)

    best_cfg = XGBoostConfig(**asdict(cfg["base_cfg"]))
    cv_screen = None
    tuned_here = False
    if bool(cfg["tune"]):
        if pre_tuned_cfg is not None:
            best_cfg = XGBoostConfig(**asdict(pre_tuned_cfg))
        else:
            best_cfg, cv_screen = grid_search_xgboost(
                Xtr, y_train, base_cfg=cfg["base_cfg"], grid=cfg["grid"], cv_splits=int(cfg["cv_splits"]),
                cv_seed=int(cfg["cv_seed"]), tune_objective=str(cfg["tune_objective"]),
                qlike_scale=("exp" if str(cfg["target_transform"]) == "log" else "level"),
                eps=float(cfg["eps"]), min_train_size=int(cfg["min_obs_train"]),
            )
            tuned_here = True
            if cv_screen is not None and len(cv_screen) > 0:
                tmp = cv_screen.copy()
                tmp["test_period"] = meta["test_period"]
                xgb_cv_rows.extend(tmp.to_dict("records"))

    need_feature_importance = bool(str(cfg.get("feature_importance_method", "none")).lower() != "none") or bool(cfg.get("save_builtin_importance", True))
    fit = train_and_forecast_multi_seed_xgboost(
        Xtr, y_train, Xte, y_test, cfg=best_cfg, seeds=cfg["seeds"],
        qlike_scale=("exp" if str(cfg["target_transform"]) == "log" else "level"),
        eps=float(cfg["eps"]), return_models=need_feature_importance,
    )
    yhat = fit["yhat_avg"]

    for sf in fit.get("seed_fits", []):
        diag_rows.append({
            "window_type": str(meta["window_type"]),
            "retrain_freq": str(job["retrain_freq"]),
            "horizon": int(h),
            "test_period": str(meta["test_period"]),
            "test_year": int(meta["test_year"]),
            "train_start_year": int(meta["train_start_year"]),
            "train_end_year": int(meta["train_end_year"]),
            "seed": int(sf.get("seed", -1)),
            "avg_train_mse": float(sf.get("train_mse", np.nan)),
            "avg_train_mae": float(sf.get("train_mae", np.nan)),
            "avg_train_qlike": float(sf.get("train_qlike", np.nan)),
            "best_cfg": sf.get("cfg", compact_json(asdict(best_cfg))),
            "predictor_set_mode": str(cfg["predictor_set_mode"]),
            "target_transform": str(cfg["target_transform"]),
            "har_variant": str(cfg["har_variant"]),
        })

    models = fit.get("models", [])
    try:
        if bool(cfg.get("save_builtin_importance", True)):
            fi_builtin = compute_builtin_importance(models, x_cols, test_period=str(meta["test_period"]))
            if len(fi_builtin) > 0:
                fi_builtin["window_type"] = str(meta["window_type"])
                fi_builtin["retrain_freq"] = str(job["retrain_freq"])
                fi_builtin["horizon"] = int(h)
                fi_builtin["predictor_set_mode"] = str(cfg["predictor_set_mode"])
                fi_builtin["target_transform"] = str(cfg["target_transform"])
                fi_builtin["har_variant"] = str(cfg["har_variant"])
                feature_importance_rows.extend(fi_builtin.to_dict("records"))
        fi_method = str(cfg.get("feature_importance_method", "none")).lower()
        if fi_method == "permutation":
            fi_df = compute_permutation_importance(
                models, Xte, y_test, x_cols, metric=str(cfg.get("feature_importance_metric", "qlike")),
                target_transform=str(cfg["target_transform"]), n_repeats=int(cfg.get("feature_importance_repeats", 3)),
                random_state=int(cfg.get("feature_importance_seed", 123)), eps=float(cfg.get("eps", 1e-12)),
                test_period=str(meta["test_period"]),
            )
        elif fi_method == "shap":
            fi_df = compute_shap_importance(
                models, Xtr, Xte, x_cols, max_background=int(cfg.get("shap_max_background", 256)),
                max_test=int(cfg.get("shap_max_test", 256)), random_state=int(cfg.get("feature_importance_seed", 123)),
                test_period=str(meta["test_period"]),
            )
        else:
            fi_df = pd.DataFrame()
        if len(fi_df) > 0:
            fi_df["window_type"] = str(meta["window_type"])
            fi_df["retrain_freq"] = str(job["retrain_freq"])
            fi_df["horizon"] = int(h)
            fi_df["predictor_set_mode"] = str(cfg["predictor_set_mode"])
            fi_df["target_transform"] = str(cfg["target_transform"])
            fi_df["har_variant"] = str(cfg["har_variant"])
            feature_importance_rows.extend(fi_df.to_dict("records"))
    except Exception as fi_exc:
        feature_importance_rows.append({
            "test_period": str(meta["test_period"]), "window_type": str(meta["window_type"]),
            "retrain_freq": str(job["retrain_freq"]), "horizon": int(h),
            "predictor_set_mode": str(cfg["predictor_set_mode"]), "target_transform": str(cfg["target_transform"]),
            "har_variant": str(cfg["har_variant"]), "feature": "__ERROR__", "method": str(cfg.get("feature_importance_method", "none")),
            "metric": str(cfg.get("feature_importance_metric", "")), "importance_mean": np.nan, "importance_std": np.nan,
            "n_repeats": 0, "n_test": int(len(test_est)), "message": f"{type(fi_exc).__name__}: {fi_exc}"
        })

    daily = pd.DataFrame(index=test_est.index)
    daily["y_true"] = y_test
    daily["y_hat"] = yhat
    daily["error"] = daily["y_true"] - daily["y_hat"]
    daily["train_start_year"] = int(meta["train_start_year"])
    daily["train_end_year"] = int(meta["train_end_year"])
    daily["test_year"] = int(meta["test_year"])
    daily["test_period"] = str(meta["test_period"])
    daily["window_type"] = str(meta["window_type"])
    daily["retrain_freq"] = str(job["retrain_freq"])
    daily["horizon"] = int(h)
    daily["predictor_set_mode"] = str(cfg["predictor_set_mode"])
    daily["target_transform"] = str(cfg["target_transform"])
    daily["har_variant"] = str(cfg["har_variant"])
    daily["n_train_screen"] = int(len(train_screen))
    daily["n_train"] = int(len(train_est))
    daily["n_test"] = int(len(test_est))
    daily["n_selected_predictors"] = int(len([c for c in x_cols if c not in forced_cols]))
    daily["best_cfg"] = compact_json(asdict(best_cfg))
    daily["avg_train_mse"] = float(fit.get("avg_train_mse", np.nan))
    daily["avg_train_mae"] = float(fit.get("avg_train_mae", np.nan))
    daily["avg_train_qlike"] = float(fit.get("avg_train_qlike", np.nan))
    daily["message"] = ""
    daily = add_eval_losses(daily, target_transform=str(cfg["target_transform"]), eps=float(cfg["eps"]))

    return {
        "daily": daily,
        "enet_rows": enet_rows,
        "fold_rows": fold_rows,
        "sel_rows": sel_rows,
        "xgb_cv_rows": xgb_cv_rows,
        "diag_rows": diag_rows,
        "fi_rows": feature_importance_rows,
        "best_cfg_obj": best_cfg if tuned_here else None,
        "tuned_here": bool(tuned_here),
        "test_period": str(meta["test_period"]),
        "test_year": int(meta["test_year"]),
        "mse_period": float(daily["se"].mean()),
        "mae_period": float(daily["ae"].mean()),
        "qlike_period": float(daily["qlike"].mean()),
    }


def worker_run_single_period(ts: pd.Timestamp) -> Optional[Dict[str, Any]]:
    ctx = _XGB_PERIOD_CTX
    return _run_single_period_core(ctx["data_h"], ctx["forced_cols"], ctx["all_extra_cols"],
                                   ctx["job"], ctx["cfg"], pd.Timestamp(ts),
                                   pre_tuned_cfg=ctx.get("pre_tuned_cfg"))


def run_single_job(job: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    limit_all_threads(int(cfg.get("xgb_threads_per_proc", 1)))
    if bool(cfg.get("use_stock_data", False)):
        raw = stock_batch.load_selected_stock(
            load_taq_stock_merged_data,
            taq_data_dir=cfg["taq_data_dir"],
            stock_csv=cfg["stock_data_csv"],
            stock_symbol=cfg["stock_symbol"],
            taq_rv_col=cfg["taq_target_rv_col"],
            volare_volume_col=cfg.get("volare_volume_col", ""),
            volare_trades_col=cfg.get("volare_trades_col", ""),
            main_csv=cfg["main_csv"], news_csv=cfg["news_csv"], ads_csv=cfg["ads_csv"], ff_csv=cfg["ff_csv"],
            t3m_csv=cfg["t3m_csv"], ciss_csv=cfg["ciss_csv"], t10y3m_csv=cfg["t10y3m_csv"],
            epu_csv=cfg["epu_csv"], gpr_csv=cfg["gpr_csv"],
            ffill_auxiliary=bool(cfg["aux_ffill"]), bfill_auxiliary=bool(cfg["aux_bfill"]),
        )
    else:
        raw = load_and_merge_raw_data(
            main_csv=cfg["main_csv"], news_csv=cfg["news_csv"], ads_csv=cfg["ads_csv"], ff_csv=cfg["ff_csv"],
            t3m_csv=cfg["t3m_csv"], ciss_csv=cfg["ciss_csv"], t10y3m_csv=cfg["t10y3m_csv"],
            epu_csv=cfg["epu_csv"], gpr_csv=cfg["gpr_csv"], ffill_auxiliary=bool(cfg["aux_ffill"]), bfill_auxiliary=bool(cfg["aux_bfill"]),
        )
    eng = add_engineered_columns(raw)
    data_dict = prepare_xgbx_datasets(
        eng, horizons=[int(job["horizon"])], target_transform=str(cfg["target_transform"]),
        har_variant=str(cfg["har_variant"]), extra_feature_specs=cfg["extra_feature_specs"], dropna=True,
    )
    h = int(job["horizon"])
    data_h = data_dict[h]
    forced_cols = list(data_h.attrs.get("forced_cols", []))
    all_extra_cols = list(data_h.attrs.get("extra_cols", []))
    if len(data_h) == 0:
        raise ValueError(f"Prepared XGBOOST-X dataset is empty for h={h}.")

    test_starts = list_test_period_starts(data_h, retrain_freq=str(job["retrain_freq"]),
                                          oos_start_year=int(cfg["oos_start_year"]), oos_end_year=cfg["oos_end_year"])
    daily_rows: List[pd.DataFrame] = []
    enet_rows: List[Dict[str, Any]] = []
    fold_rows: List[Dict[str, Any]] = []
    sel_rows: List[Dict[str, Any]] = []
    xgb_cv_rows: List[Dict[str, Any]] = []
    diag_rows: List[Dict[str, Any]] = []
    feature_importance_rows: List[Dict[str, Any]] = []

    period_parallel = bool(cfg.get("period_parallel", False)) and int(cfg.get("period_max_workers", 1)) > 1
    pre_tuned_cfg: Optional[XGBoostConfig] = None

    def _collect_period_result(res: Optional[Dict[str, Any]]) -> bool:
        nonlocal pre_tuned_cfg
        if res is None:
            return False
        daily_rows.append(res["daily"])
        enet_rows.extend(res.get("enet_rows", []))
        fold_rows.extend(res.get("fold_rows", []))
        sel_rows.extend(res.get("sel_rows", []))
        xgb_cv_rows.extend(res.get("xgb_cv_rows", []))
        diag_rows.extend(res.get("diag_rows", []))
        feature_importance_rows.extend(res.get("fi_rows", []))
        if bool(cfg.get("tune_once", False)) and pre_tuned_cfg is None and res.get("best_cfg_obj") is not None:
            pre_tuned_cfg = res.get("best_cfg_obj")
        return True

    if period_parallel and len(test_starts) > 0:
        remaining_starts = list(test_starts)
        if bool(cfg.get("tune", False)) and bool(cfg.get("tune_once", False)):
            while remaining_starts and pre_tuned_cfg is None:
                ts0 = remaining_starts.pop(0)
                res0 = _run_single_period_core(data_h, forced_cols, all_extra_cols, job, cfg, pd.Timestamp(ts0), pre_tuned_cfg=None)
                used = _collect_period_result(res0)
                if used and res0 is not None:
                    done = len(daily_rows)
                    total = len(test_starts)
                    print(f"PERIOD DONE {res0.get('test_period')} | mse={res0.get('mse_period'):.6g} qlike={res0.get('qlike_period'):.6g} | progress {done}/{total}")
        if remaining_starts:
            mp_ctx = mp.get_context("spawn")
            inner_ctx = {
                "data_h": data_h,
                "forced_cols": list(forced_cols),
                "all_extra_cols": list(all_extra_cols),
                "job": dict(job),
                "cfg": dict(cfg),
                "pre_tuned_cfg": pre_tuned_cfg,
            }
            with ProcessPoolExecutor(max_workers=max(1, int(cfg.get("period_max_workers", 1))), mp_context=mp_ctx,
                                     initializer=init_period_worker, initargs=(inner_ctx,)) as ex:
                futs = {ex.submit(worker_run_single_period, ts): ts for ts in remaining_starts}
                total = len(test_starts)
                for fut in as_completed(futs):
                    res = fut.result()
                    used = _collect_period_result(res)
                    if used and res is not None:
                        done = len(daily_rows)
                        print(f"PERIOD DONE {res.get('test_period')} | mse={res.get('mse_period'):.6g} qlike={res.get('qlike_period'):.6g} | progress {done}/{total}")
    else:
        total = len(test_starts)
        for ts in test_starts:
            res = _run_single_period_core(data_h, forced_cols, all_extra_cols, job, cfg, pd.Timestamp(ts), pre_tuned_cfg=pre_tuned_cfg)
            used = _collect_period_result(res)
            if used and res is not None:
                done = len(daily_rows)
                print(f"PERIOD DONE {res.get('test_period')} | mse={res.get('mse_period'):.6g} qlike={res.get('qlike_period'):.6g} | progress {done}/{total}")

    if len(daily_rows) == 0:
        raise ValueError(f"No XGBOOST-X OOS results produced for wt={job['window_type']} freq={job['retrain_freq']} h={h}.")

    daily_all = pd.concat(daily_rows).sort_index()
    period_df, overall_df = summarize_periods(daily_all)
    diag_df = pd.DataFrame(diag_rows)
    feature_importance_df = pd.DataFrame(feature_importance_rows)
    feature_importance_summary_df = pd.DataFrame()
    if len(feature_importance_df) > 0 and "feature" in feature_importance_df.columns and "importance_mean" in feature_importance_df.columns:
        mask = feature_importance_df["feature"].astype(str) != "__ERROR__"
        if mask.any():
            feature_importance_summary_df = (feature_importance_df.loc[mask]
                                             .groupby(["feature", "method"], as_index=False)
                                             .agg(importance_mean=("importance_mean", "mean"),
                                                  importance_median=("importance_mean", "median"),
                                                  importance_std=("importance_mean", "std"),
                                                  n_periods=("test_period", "nunique"))
                                             .sort_values(["importance_mean", "feature"], ascending=[False, True]))

    model_root = model_symbol_dir(cfg["results_root"], "XGBOOST", cfg.get("stock_symbol", ""))
    save_dir = model_root / str(job["window_type"]) / str(job["retrain_freq"]) / f"h{h}"
    save_dir.mkdir(parents=True, exist_ok=True)
    target_tag = "_log" if str(cfg["target_transform"]) == "log" else ""
    prefix = prefixed_name(f"XGBOOST_X_{job['window_type']}_{job['retrain_freq']}_h{h}_{cfg['har_variant']}_{cfg['predictor_set_mode']}{target_tag}", cfg.get("stock_symbol", ""))

    daily_save = daily_all.reset_index().rename(columns={daily_all.index.name or "index": "Date"})
    daily_cols = ["Date", "y_true", "y_hat", "error", "train_start_year", "train_end_year", "test_year", "se", "ae", "qlike",
                  "y_true_eval", "y_hat_eval", "error_eval", "test_period", "window_type", "retrain_freq", "horizon",
                  "predictor_set_mode", "target_transform", "har_variant", "n_train_screen", "n_train", "n_test", "n_selected_predictors", "best_cfg",
                  "avg_train_mse", "avg_train_mae", "avg_train_qlike"]
    daily_save[[c for c in daily_cols if c in daily_save.columns]].to_csv(save_dir / f"{prefix}_daily.csv", index=False)
    period_df.to_csv(save_dir / f"{prefix}_period.csv", index=False)
    overall_df.to_csv(save_dir / f"{prefix}_overall.csv", index=False)
    pd.DataFrame(enet_rows).to_csv(save_dir / f"{prefix}_enet_tuning.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(save_dir / f"{prefix}_enet_fold_counts.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(save_dir / f"{prefix}_selected_predictors.csv", index=False)
    pd.DataFrame(xgb_cv_rows).to_csv(save_dir / f"{prefix}_xgb_cv_screen.csv", index=False)
    diag_df.to_csv(save_dir / f"{prefix}_seed_diagnostics.csv", index=False)
    feature_importance_df.to_csv(save_dir / f"{prefix}_feature_importance.csv", index=False)
    feature_importance_summary_df.to_csv(save_dir / f"{prefix}_feature_importance_summary.csv", index=False)

    overall_row = overall_df.iloc[0].to_dict()
    overall_row.update({
        "window_type": str(job["window_type"]),
        "retrain_freq": str(job["retrain_freq"]),
        "horizon": int(h),
        "har_variant": str(cfg["har_variant"]),
        "predictor_set_mode": str(cfg["predictor_set_mode"]),
        "target_transform": str(cfg["target_transform"]),
        "save_dir": str(save_dir),
        "feature_importance_method": str(cfg.get("feature_importance_method", "none")),
    })
    return overall_row


# ============================================================
# 7) Main
# ============================================================

def _run_one_stock(stock_symbol: str) -> Dict[str, Any]:

    BASE_DIR = str(stock_batch.REPLICATION_ROOT)  # [REPL-PATH] was: BASE_DIR = r"P:\qra\Rehim\Vol_RR"
#    BASE_DIR = "/rbops/qra/Rehim/Vol_RR"
    CODE_DIR = r""
    DATA_DIR = str(stock_batch.DATA_DIR)  # [REPL-PATH] was: DATA_DIR = r""
    RESULTS_ROOT = r""  # set below for TAQ stock runs

    USE_STOCK_DATA = True
    STOCK_RESULTS_ROOT = str(stock_batch.RESULTS_DIR)
    STOCK_DATA_CSV = str(stock_batch.VOLARE_CSV)
    TAQ_DATA_DIR = str(stock_batch.TAQ_DIR)
#    STOCK_RESULTS_ROOT = "/rbops/qra/Rehim/Vol_RR/Stocks/Results-X-TAQ"
#    STOCK_DATA_CSV = "/rbops/qra/Rehim/Vol_RR/Stocks/Volare_Data/realized_variance_stocks.csv"
#    TAQ_DATA_DIR = "/rbops/qra/Rehim/Vol_RR/Stocks/TAQ_Data"

    STOCK_SYMBOL = str(stock_symbol).upper().strip()
    TAQ_TARGET_RV_COL = "rv5"  # [REPL-SETTING] rv5 paper run (rk run: see README Step 4); was: TAQ_TARGET_RV_COL = "rk" #"rv5"
    VOLARE_VOLUME_COL = ""
    VOLARE_TRADES_COL = ""
    STOCK_VOLUME_FEATURE_MODE = "dlog"
    STOCK_TRADES_FEATURE_MODE = "dlog"

    if USE_STOCK_DATA:
        RESULTS_ROOT = STOCK_RESULTS_ROOT

    paths = resolve_data_paths(base_dir=BASE_DIR, code_dir=CODE_DIR, data_dir=DATA_DIR, results_root=RESULTS_ROOT)

    if USE_STOCK_DATA:
        raw = stock_batch.load_selected_stock(
            load_taq_stock_merged_data,
            taq_data_dir=TAQ_DATA_DIR,
            stock_csv=STOCK_DATA_CSV,
            stock_symbol=STOCK_SYMBOL,
            taq_rv_col=TAQ_TARGET_RV_COL,
            volare_volume_col=VOLARE_VOLUME_COL,
            volare_trades_col=VOLARE_TRADES_COL,
            main_csv=paths["main_csv"],
            news_csv=paths["news_csv"],
            ads_csv=paths["ads_csv"],
            ff_csv=paths["ff_csv"],
            t3m_csv=paths["t3m_csv"],
            ciss_csv=paths["ciss_csv"],
            t10y3m_csv=paths["t10y3m_csv"],
            epu_csv=paths["epu_csv"],
            gpr_csv=paths["gpr_csv"],
            ffill_auxiliary=True,
            bfill_auxiliary=False,
        )
    else:
        raw = load_and_merge_raw_data(
            main_csv=paths["main_csv"], news_csv=paths["news_csv"], ads_csv=paths["ads_csv"], ff_csv=paths["ff_csv"],
            t3m_csv=paths["t3m_csv"], ciss_csv=paths["ciss_csv"], t10y3m_csv=paths["t10y3m_csv"],
            epu_csv=paths["epu_csv"], gpr_csv=paths["gpr_csv"], ffill_auxiliary=True, bfill_auxiliary=False,
        )
    input_dir = model_symbol_dir(paths["results_root"], "XGBOOST", STOCK_SYMBOL if USE_STOCK_DATA else "") / "input_data"
    save_dataframe_snapshot(raw, input_dir / "merged_raw_data.csv")
    save_merge_diagnostics(raw, input_dir)
    with open(input_dir / "merge_provenance.json", "w", encoding="utf-8") as f:
        json.dump(dict(raw.attrs), f, indent=2, default=str)
    eng = add_engineered_columns(raw)
    save_dataframe_snapshot(eng, input_dir / "merged_engineered_data.csv")
    print(f"Saved merged input snapshots to: {input_dir}")
    print(f"Merged raw data: n={len(raw)}, start={raw.index.min()}, end={raw.index.max()}")

    HORIZONS = [1, 5, 22]  # [REPL-SETTING] paper setting; was: HORIZONS = [1,]
    WINDOW_TYPES = ["expanding", "rolling"]  # [REPL-SETTING] rv5 paper run (rk run: see README Step 4); WINDOW_TYPES = [ "rolling",]  
    RETRAIN_FREQS = ["yearly"]
    HAR_VARIANT = "standard"  # or "semivariance"
    TARGET_TRANSFORM = "none"  # or "log"
    PREDICTOR_SET_MODE = "screened"  # or "full"
    if USE_STOCK_DATA and HAR_VARIANT != "standard":
        raise ValueError("These stock batch runs require HAR_VARIANT='standard'.")
    FEATURE_IMPORTANCE_METHOD = "none"  # one of {"none","permutation","shap"}; builtin XGBoost importance is still saved
    FEATURE_IMPORTANCE_METRIC = "mse"  # one of {"mse","mae","qlike"}
    FEATURE_IMPORTANCE_REPEATS = 3
    FEATURE_IMPORTANCE_SEED = 123
    SHAP_MAX_BACKGROUND = 256
    SHAP_MAX_TEST = 256
    SAVE_BUILTIN_IMPORTANCE = True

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
    if USE_STOCK_DATA:
        EXTRA_FEATURE_SPECS = extend_stock_feature_specs(
            EXTRA_FEATURE_SPECS,
            volume_mode=STOCK_VOLUME_FEATURE_MODE,
            trades_mode=STOCK_TRADES_FEATURE_MODE,
        )

    L1_RATIO_GRID = [0.10, 0.30, 0.50, 0.70, 0.90, 0.95, 1.00]
    ENET_CV_SPLITS = 5
    STABILITY_MIN_FOLDS = 3

    BASE_CFG = XGBoostConfig(
        n_estimators=500,
        max_depth=3,
        learning_rate=0.05,
        subsample=1.0,
        colsample_bytree=1.0,
        min_child_weight=1.0,
        gamma=0.0,
        reg_alpha=0.0,
        reg_lambda=1.0,
        objective="reg:squarederror",
        tree_method="hist",
        n_jobs=1,
    )
    TUNE = True
    TUNE_ONCE = True #False
    TUNE_OBJECTIVE = "mse"  # or mae / qlike
    CV_SPLITS = 5
    CV_SEED = 1
    GRID = {
        "n_estimators": [50, 100, 300, 500],
        "max_depth": [2, 3, 4],
        "learning_rate": [0.03, 0.05, 0.1],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "min_child_weight": [1.0, 5.0],
        "gamma": [0.0],
        "reg_alpha": [0.0],
        "reg_lambda": [1.0, 5.0],
    }
    SEEDS = [1, 2, 3]

    INITIAL_TRAIN_START_YEAR = 2015
    OOS_START_YEAR = 2020
    OOS_END_YEAR = None
    ROLLING_WINDOW_YEARS = 5
    MIN_OBS_TRAIN = 250
    if USE_STOCK_DATA:
        INITIAL_TRAIN_START_YEAR = 2015
        OOS_START_YEAR = 2020
        ROLLING_WINDOW_YEARS = 5

    PARALLEL = True
    PERIOD_PARALLEL = False
    PERIOD_MAX_WORKERS = 10
    MAX_WORKERS = min(len(HORIZONS) * len(WINDOW_TYPES) * len(RETRAIN_FREQS), max(1, (os.cpu_count() or 2) - 1))
    XGB_THREADS_PER_PROC = 1
    EPS = 1e-12

    data_preview = prepare_xgbx_datasets(eng, horizons=HORIZONS, target_transform=TARGET_TRANSFORM,
                                         har_variant=HAR_VARIANT, extra_feature_specs=EXTRA_FEATURE_SPECS, dropna=True)
    print("Prepared XGBOOST-X datasets:")
    for h in HORIZONS:
        dfh = data_preview[h]
        start = str(dfh.index.min().date()) if len(dfh) else "NA"
        end = str(dfh.index.max().date()) if len(dfh) else "NA"
        print(f"  h={h}: n={len(dfh)}, start={start}, end={end}")

    cfg = {
        **paths,
        "aux_ffill": True,
        "aux_bfill": False,
        "results_root": paths["results_root"],
        "stock_symbol": STOCK_SYMBOL if USE_STOCK_DATA else "",
        "use_stock_data": bool(USE_STOCK_DATA),
        "stock_data_csv": STOCK_DATA_CSV if USE_STOCK_DATA else "",
        "target_source": stock_batch.STOCK_SOURCE if USE_STOCK_DATA else "",
        "taq_data_dir": TAQ_DATA_DIR if USE_STOCK_DATA and stock_batch.STOCK_SOURCE == "TAQ" else "",
        "taq_target_rv_col": TAQ_TARGET_RV_COL if USE_STOCK_DATA else "",
        "volare_volume_col": VOLARE_VOLUME_COL if USE_STOCK_DATA else "",
        "volare_trades_col": VOLARE_TRADES_COL if USE_STOCK_DATA else "",
        "extra_feature_specs": EXTRA_FEATURE_SPECS,
        "har_variant": HAR_VARIANT,
        "target_transform": TARGET_TRANSFORM,
        "predictor_set_mode": PREDICTOR_SET_MODE,
        "l1_ratio_grid": L1_RATIO_GRID,
        "enet_cv_splits": ENET_CV_SPLITS,
        "stability_min_folds": STABILITY_MIN_FOLDS,
        "base_cfg": BASE_CFG,
        "tune": TUNE,
        "tune_once": TUNE_ONCE,
        "tune_objective": TUNE_OBJECTIVE,
        "cv_splits": CV_SPLITS,
        "cv_seed": CV_SEED,
        "grid": GRID,
        "seeds": SEEDS,
        "initial_train_start_year": INITIAL_TRAIN_START_YEAR,
        "oos_start_year": OOS_START_YEAR,
        "oos_end_year": OOS_END_YEAR,
        "rolling_window_years": ROLLING_WINDOW_YEARS,
        "min_obs_train": MIN_OBS_TRAIN,
        "eps": EPS,
        "xgb_threads_per_proc": XGB_THREADS_PER_PROC,
        "period_parallel": PERIOD_PARALLEL,
        "period_max_workers": PERIOD_MAX_WORKERS,
        "feature_importance_method": FEATURE_IMPORTANCE_METHOD,
        "feature_importance_metric": FEATURE_IMPORTANCE_METRIC,
        "feature_importance_repeats": FEATURE_IMPORTANCE_REPEATS,
        "feature_importance_seed": FEATURE_IMPORTANCE_SEED,
        "shap_max_background": SHAP_MAX_BACKGROUND,
        "shap_max_test": SHAP_MAX_TEST,
        "save_builtin_importance": SAVE_BUILTIN_IMPORTANCE,
    }

    jobs = [{"window_type": wt, "retrain_freq": rf, "horizon": h}
            for wt in WINDOW_TYPES for rf in RETRAIN_FREQS for h in HORIZONS]

    overall_rows: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    use_outer_pool = bool(PARALLEL) and not (bool(PERIOD_PARALLEL) and int(PERIOD_MAX_WORKERS) > 1)
    if use_outer_pool:
        mp_ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=max(1, int(MAX_WORKERS)), mp_context=mp_ctx) as ex:
            futs = {ex.submit(run_single_job, job, cfg): job for job in jobs}
            for fut in as_completed(futs):
                job = futs[fut]
                try:
                    row = fut.result()
                    overall_rows.append(row)
                    print(f"DONE | wt={job['window_type']} freq={job['retrain_freq']} h={job['horizon']} | "
                          f"MSFE={row.get('MSFE'):.6g} MAE={row.get('MAE'):.6g} QLIKE={row.get('QLIKE'):.6g}")
                except Exception as e:
                    msg = f"{type(e).__name__}: {e}"
                    failures.append({"window_type": job["window_type"], "retrain_freq": job["retrain_freq"], "horizon": job["horizon"], "error": msg})
                    print(f"FAIL | wt={job['window_type']} freq={job['retrain_freq']} h={job['horizon']} | {msg}")
    else:
        for job in jobs:
            try:
                row = run_single_job(job, cfg)
                overall_rows.append(row)
                print(f"DONE | wt={job['window_type']} freq={job['retrain_freq']} h={job['horizon']} | "
                      f"MSFE={row.get('MSFE'):.6g} MAE={row.get('MAE'):.6g} QLIKE={row.get('QLIKE'):.6g}")
            except Exception as e:
                msg = f"{type(e).__name__}: {e}"
                failures.append({"window_type": job["window_type"], "retrain_freq": job["retrain_freq"], "horizon": job["horizon"], "error": msg})
                print(f"FAIL | wt={job['window_type']} freq={job['retrain_freq']} h={job['horizon']} | {msg}")

    master = pd.DataFrame(overall_rows)
    stock_out_dir = model_symbol_dir(paths["results_root"], "XGBOOST", STOCK_SYMBOL if USE_STOCK_DATA else "")
    stock_out_dir.mkdir(parents=True, exist_ok=True)

    if len(master) > 0:
        if "stock_symbol" not in master.columns:
            master.insert(0, "stock_symbol", STOCK_SYMBOL)
        master = master.sort_values(["stock_symbol", "window_type", "retrain_freq", "horizon"]).reset_index(drop=True)
        master.to_csv(stock_out_dir / "XGBOOST_X_master_summary.csv", index=False)

    failures_df = pd.DataFrame(failures)
    if len(failures_df) > 0:
        if "stock_symbol" not in failures_df.columns:
            failures_df.insert(0, "stock_symbol", STOCK_SYMBOL)
        failures_df.to_csv(stock_out_dir / "XGBOOST_X_failures.csv", index=False)

    if len(master) == 0:
        raise RuntimeError(f"All XGBOOST_X jobs failed for stock {STOCK_SYMBOL}. See {stock_out_dir / 'XGBOOST_X_failures.csv'}.")

    return {
        "stock_symbol": STOCK_SYMBOL,
        "master": master,
        "failures": failures_df,
        "stock_out_dir": str(stock_out_dir),
    }


def _normalize_stock_symbol_list(value: Any) -> List[str]:
    """Parse a list, tuple, or comma/space/semicolon-separated string of stock tickers."""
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
        raise ValueError("No stock symbols supplied. Edit STOCK_SYMBOLS or set XGBOOST_STOCK_SYMBOLS / XGB_STOCK_SYMBOLS.")
    return out


def main() -> None:
    """Run XGBOOST-X sequentially for a list of stocks.

    Edit SELECTED_TICKERS in stock_batch_settings.py for a permanent list, or use either environment
    variable below for a one-off subset without changing the script:

        PowerShell:
            $env:XGBOOST_STOCK_SYMBOLS = "AAPL,MSFT,NVDA"
            python XGBOOST_X_parallel_stocks_batch.py

        cmd.exe:
            set XGBOOST_STOCK_SYMBOLS=AAPL,MSFT,NVDA
            python XGBOOST_X_parallel_stocks_batch.py

    The script runs stocks sequentially. Within each stock, it preserves the
    original script's job-level parallelism across horizons/windows and/or
    yearly test periods.
    """
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    print(f"Running {Path(__file__).name} | version {SCRIPT_VERSION}")

    # Check this dependency before loading/merging data or launching parallel jobs.
    # This avoids the vague top-level error: ModuleNotFoundError: No module named 'xgboost'.
    require_xgboost()

    # Environment override for quick subsets. XGBOOST_STOCK_SYMBOLS takes precedence.
    env_symbols = os.environ.get("XGBOOST_STOCK_SYMBOLS", "").strip()
    if not env_symbols:
        env_symbols = os.environ.get("XGB_STOCK_SYMBOLS", "").strip()
    STOCK_SYMBOLS = stock_batch.selected_tickers(env_symbols or None)

    # Continue to the next ticker if one stock fails. Set to false to stop at first stock-level failure.
    CONTINUE_ON_STOCK_FAILURE = str(os.environ.get("XGBOOST_CONTINUE_ON_FAILURE", "1")).strip().lower() not in {"0", "false", "no"}

    # Optional resume mode: skip a stock if its master summary already exists.
    SKIP_COMPLETED_STOCKS = str(os.environ.get("XGBOOST_SKIP_COMPLETED", "0")).strip().lower() in {"1", "true", "yes"}

    STOCK_RESULTS_ROOT = Path(str(stock_batch.RESULTS_DIR))
    BATCH_LOG_DIR = STOCK_RESULTS_ROOT / "XGBOOST" / "_batch_logs"
    BATCH_LOG_DIR.mkdir(parents=True, exist_ok=True)
    BATCH_STATUS_CSV = BATCH_LOG_DIR / "XGBOOST_X_stock_batch_status.csv"
    BATCH_MASTER_CSV = BATCH_LOG_DIR / "XGBOOST_X_stock_batch_master_summary.csv"
    BATCH_FAILURES_CSV = BATCH_LOG_DIR / "XGBOOST_X_stock_batch_failures.csv"

    batch_status_rows: List[Dict[str, Any]] = []
    batch_master_rows: List[Dict[str, Any]] = []
    batch_failure_rows: List[Dict[str, Any]] = []

    def _write_batch_logs() -> None:
        pd.DataFrame(batch_status_rows).to_csv(BATCH_STATUS_CSV, index=False)
        pd.DataFrame(batch_master_rows).to_csv(BATCH_MASTER_CSV, index=False)
        pd.DataFrame(batch_failure_rows).to_csv(BATCH_FAILURES_CSV, index=False)

    print("=" * 90)
    print("XGBOOST-X stock batch run")
    print(f"Stocks to run ({len(STOCK_SYMBOLS)}): {', '.join(STOCK_SYMBOLS)}")
    print(f"Batch log dir: {BATCH_LOG_DIR}")
    print(f"Skip completed stocks: {SKIP_COMPLETED_STOCKS}")
    print("=" * 90)

    for i, stock_symbol in enumerate(STOCK_SYMBOLS, start=1):
        started_at = pd.Timestamp.now().isoformat()
        stock_master_path = STOCK_RESULTS_ROOT / "XGBOOST" / stock_symbol / "XGBOOST_X_master_summary.csv"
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
                batch_master_rows.extend(master.to_dict("records"))
            if isinstance(failures, pd.DataFrame) and len(failures) > 0:
                batch_failure_rows.extend(failures.to_dict("records"))

            batch_status_rows.append({
                "stock_symbol": stock_symbol,
                "status": status,
                "n_completed_jobs": n_completed,
                "n_failed_jobs": n_failed,
                "error": "",
                "master_summary_path": str(stock_master_path),
                "failures_path": str(STOCK_RESULTS_ROOT / "XGBOOST" / stock_symbol / "XGBOOST_X_failures.csv") if n_failed else "",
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
    print("XGBOOST-X stock batch finished")
    print(f"Successful/skipped stocks: {n_ok}; failed stocks: {n_fail}; total: {len(STOCK_SYMBOLS)}")
    print(f"Batch status: {BATCH_STATUS_CSV}")
    print(f"Batch master: {BATCH_MASTER_CSV}")
    print(f"Batch failures: {BATCH_FAILURES_CSV}")
    print("=" * 90)


if __name__ == "__main__":
    main()
