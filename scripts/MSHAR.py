#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MSHAR_X_parallel.py

MSHAR-X backtesting script aligned with the HAR-X / THAR-X / STHAR-X protocol:
  - merged data architecture with auxiliary macro / factor files
  - flexible extra-feature engineering with one-form-per-source discipline
  - standard HAR or semivariance HAR base block
  - HAR-EN screening on the exact HAR-X screening sample
  - MSHAR estimation with common vs switching regressor blocks
  - optional linearity / constancy test with linear fallback
  - yearly or quarterly re-estimation/testing
  - expanding or rolling-by-years windows
  - simplified output names under Results-X\MSHAR\...
"""
from __future__ import annotations

import stock_batch_settings as stock_batch
import json
import os
import re
import traceback
from dataclasses import dataclass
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

from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression


def model_symbol_dir(results_root: Union[str, Path], model: str, stock_symbol: str = "") -> Path:
    root = Path(results_root) / str(model)
    symbol = str(stock_symbol).upper().strip()
    return root / symbol if symbol else root


def prefixed_name(name: str, stock_symbol: str = "") -> str:
    symbol = str(stock_symbol).upper().strip()
    return f"{symbol}_{name}" if symbol else str(name)

import warnings
from statsmodels.tools.sm_exceptions import ValueWarning
warnings.filterwarnings("ignore", category=ValueWarning)
# ============================================================
# 0) Utilities
# ============================================================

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


def _derive_random_state(base_seed: Optional[int], *parts: Any) -> Optional[int]:
    if base_seed is None:
        return None
    seed = int(base_seed) & 0xFFFFFFFF
    for part in parts:
        seed = (seed * 1000003 + hash(str(part))) & 0xFFFFFFFF
    return int(seed)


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
        return str(p if p.is_absolute() else (dirp / p))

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
        raise ValueError(f"{path} has no parseable dates in column '{date_col}'.")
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
    aux_cols = ["NewsSInd", "ADS", "Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF", "T3M", "CISS", "T10Y3M", "EPU", "GPR_AI"]
    present = [c for c in aux_cols if c in out.columns]
    if ffill_auxiliary and present:
        out[present] = out[present].ffill()
    if bfill_auxiliary and present:
        out[present] = out[present].bfill()
    return out


def _first_present_column(df: pd.DataFrame, candidates: Sequence[str], label: str) -> str:
    lookup = {str(c).strip().lower(): str(c) for c in df.columns}
    for candidate in candidates:
        key = str(candidate).strip().lower()
        if key and key in lookup:
            return lookup[key]
    raise ValueError(f"Could not identify {label}. Tried {list(candidates)}. Available columns: {list(df.columns)}")


def load_taq_rv5(*, taq_data_dir: Union[str, Path], stock_symbol: str, rv_col: str = "rv5") -> pd.DataFrame:
    symbol = str(stock_symbol).strip().upper()
    path = stock_batch.taq_files(taq_data_dir)[symbol]
    raw = pd.read_csv(path)
    if raw.empty:
        raise ValueError(f"TAQ file is empty: {path}")
    date_actual = _first_present_column(raw, ["Date", "date", "Unnamed: 0", str(raw.columns[0])], "TAQ date column")
    rv_actual = _first_present_column(raw, [rv_col, "rv5"], "TAQ five-minute RV column")
    dates = _parse_mixed_date_series(raw[date_actual])
    values = pd.to_numeric(raw[rv_actual], errors="coerce")
    out = pd.DataFrame({"rv": values.to_numpy()}, index=pd.DatetimeIndex(dates, name="Date"))
    out = out.loc[~out.index.isna()].sort_index()
    out = out.loc[np.isfinite(out["rv"]) & (out["rv"] >= 0.0)]
    if out.index.has_duplicates:
        out = out.groupby(level=0).last().sort_index()
    if out.empty:
        raise ValueError(f"No valid nonnegative {rv_actual} observations found in {path}")
    out.attrs.update({"source_file": str(path), "source_column": str(rv_actual)})
    return out


def load_volare_activity(*, stock_csv: Union[str, Path], stock_symbol: str, date_col: str = "Date",
                         symbol_col: str = "symbol", volume_col: str = "", trades_col: str = "") -> pd.DataFrame:
    raw = pd.read_csv(stock_csv)
    actual_date = _first_present_column(raw, [date_col, "Date", "date"], "VOLARE date column")
    actual_symbol = _first_present_column(raw, [symbol_col, "symbol", "ticker", "Symbol"], "VOLARE ticker column")
    actual_volume = _first_present_column(raw, [volume_col, "volume", "Volume", "total_volume", "totalvolume", "totalvol", "vol"], "VOLARE volume column")
    actual_trades = _first_present_column(raw, [trades_col, "ntrades", "numtrades", "num_trades", "n_trades", "number_of_trades", "trades", "nobs", "N"], "VOLARE number-of-trades column")
    symbol = str(stock_symbol).upper().strip()
    sub = raw.loc[raw[actual_symbol].astype(str).str.upper().str.strip().eq(symbol), [actual_date, actual_volume, actual_trades]].copy()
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
    sub.attrs.update({"volume_source_column": str(actual_volume), "trades_source_column": str(actual_trades)})
    return sub


def load_taq_stock_merged_data(*, taq_data_dir: Union[str, Path], stock_csv: Union[str, Path],
                               stock_symbol: str, taq_rv_col: str, volare_volume_col: str,
                               volare_trades_col: str, main_csv: str, news_csv: str, ads_csv: str,
                               ff_csv: str, t3m_csv: str, ciss_csv: str, t10y3m_csv: str,
                               epu_csv: str, gpr_csv: str, date_col: str = "Date",
                               ffill_auxiliary: bool = True, bfill_auxiliary: bool = False) -> pd.DataFrame:
    predictors = load_and_merge_raw_data(
        main_csv=main_csv, news_csv=news_csv, ads_csv=ads_csv, ff_csv=ff_csv, t3m_csv=t3m_csv,
        ciss_csv=ciss_csv, t10y3m_csv=t10y3m_csv, epu_csv=epu_csv, gpr_csv=gpr_csv,
        date_col=date_col, ffill_auxiliary=ffill_auxiliary, bfill_auxiliary=bfill_auxiliary,
    )
    taq = load_taq_rv5(taq_data_dir=taq_data_dir, stock_symbol=stock_symbol, rv_col=taq_rv_col)
    activity = load_volare_activity(stock_csv=stock_csv, stock_symbol=stock_symbol, date_col=date_col,
                                    volume_col=volare_volume_col, trades_col=volare_trades_col)
    out = taq.join(predictors.drop(columns=["rv"], errors="ignore"), how="left").join(activity, how="left").sort_index()
    # Compatibility placeholders only; TAQ does not supply realized semivariances.
    out["rvD"], out["rvU"] = out["rv"], out["rv"]
    out.attrs.update({"stock_symbol": str(stock_symbol).upper().strip(),
                      "taq_source_file": taq.attrs.get("source_file", ""),
                      "taq_rv_column": taq.attrs.get("source_column", taq_rv_col),
                      "volare_volume_column": activity.attrs.get("volume_source_column", ""),
                      "volare_trades_column": activity.attrs.get("trades_source_column", "")})
    return out


def extend_stock_feature_specs(specs: Sequence[Any], *, volume_mode: str = "dlog", trades_mode: str = "dlog") -> List[Any]:
    out = list(specs)
    for mode, source in [(str(volume_mode).lower(), "stock_volume"), (str(trades_mode).lower(), "stock_ntrades")]:
        if mode not in {"raw", "log", "dlog", "none"}:
            raise ValueError(f"Unsupported activity feature mode '{mode}'.")
        if mode == "raw": out.append(source)
        elif mode == "log": out.append({"source": source, "transform": "log", "name": f"log_{source}"})
        elif mode == "dlog": out.append(f"dlog_{source}")
    return out


def save_merge_diagnostics(df: pd.DataFrame, out_dir: Union[str, Path]) -> None:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for col in df.columns:
        s, n = df[col], int(df[col].notna().sum())
        rows.append({"column": col, "dtype": str(s.dtype), "nonmissing": n, "missing": int(s.isna().sum()),
                     "pct_missing": float(s.isna().mean() * 100.0),
                     "first_nonmissing_date": str(s.dropna().index.min().date()) if n else "",
                     "last_nonmissing_date": str(s.dropna().index.max().date()) if n else ""})
    pd.DataFrame(rows).to_csv(out_dir / "merged_data_column_coverage.csv", index=False)
    pd.DataFrame([{"n_rows": int(len(df)), "start_date": str(df.index.min().date()) if len(df) else "",
                   "end_date": str(df.index.max().date()) if len(df) else "",
                   "n_duplicate_dates": int(df.index.duplicated().sum())}]).to_csv(out_dir / "merged_data_date_summary.csv", index=False)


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
    }])
    date_summary.to_csv(out_dir / "merged_data_date_summary.csv", index=False)


# ============================================================
# 2) Engineered columns / candidate features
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


def validate_unique_feature_sources(feature_specs: Optional[Sequence[Any]]) -> None:
    if not feature_specs:
        return
    seen: Dict[str, Any] = {}
    dupes: List[str] = []
    for item in feature_specs:
        if isinstance(item, str):
            src = str(item)
        elif isinstance(item, dict):
            src = str(item.get("source", "")).strip()
            if not src:
                raise ValueError(f"Feature spec missing source: {item}")
        else:
            raise ValueError(f"Unsupported feature spec type: {type(item)}")
        if src in seen:
            dupes.append(src)
        seen[src] = item
    if dupes:
        raise ValueError(
            "Each source variable may appear only once in EXTRA_FEATURE_SPECS. "
            f"Duplicate sources found: {sorted(set(dupes))}"
        )


def filter_extra_feature_specs_for_har_variant(feature_specs: Optional[Sequence[Any]], har_variant: str) -> List[Any]:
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
    return pd.Series(out, index=df.index, name=_feature_name_from_spec(spec))


def build_candidate_extra_features(df: pd.DataFrame, feature_specs: Optional[Sequence[Any]] = None) -> pd.DataFrame:
    validate_unique_feature_sources(feature_specs)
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


def _default_base_switching(har_variant: str) -> Tuple[List[str], List[str]]:
    if har_variant == "standard":
        return ["har_5", "har_22"], ["har_1"]
    if har_variant == "semivariance":
        return ["har_5", "har_22"], ["har_pos_1", "har_neg_1"]
    raise ValueError("har_variant must be one of {'standard','semivariance'}.")


def prepare_msharx_datasets(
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

    specs_resolved = filter_extra_feature_specs_for_har_variant(extra_feature_specs, har_variant)
    extra = build_candidate_extra_features(df, feature_specs=specs_resolved)

    out: Dict[int, pd.DataFrame] = {}
    for h in horizons:
        h = int(h)
        y = target_base.shift(-h).rename("y")
        data_h = pd.concat([y, base, extra], axis=1)
        if dropna:
            data_h = data_h.dropna()
        data_h = data_h.sort_index()
        data_h.attrs["forced_cols"] = list(forced_cols)
        data_h.attrs["screen_extra_cols"] = list(extra.columns)
        data_h.attrs["target_transform"] = str(target_transform)
        data_h.attrs["har_variant"] = str(har_variant)
        data_h.attrs["n_rows"] = int(len(data_h))
        if len(data_h):
            data_h.attrs["start_date"] = str(data_h.index.min().date())
            data_h.attrs["end_date"] = str(data_h.index.max().date())
        out[h] = data_h
    return out


# ============================================================
# 3) Forced HAR Elastic Net screening
# ============================================================

@dataclass(frozen=True)
class ElasticNetScreenBundle:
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


def _residualize_extras(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    forced_cols: Sequence[str],
    extra_cols: Sequence[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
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


def fit_forced_en_screen(
    train: pd.DataFrame,
    *,
    forced_cols: Sequence[str],
    candidate_extra_cols: Sequence[str],
    y_col: str = "y",
    l1_ratio_grid: Sequence[float] = (0.10, 0.30, 0.50, 0.70, 0.90, 0.95, 1.00),
    cv_splits: int = 5,
    gap: int = 0,
    stability_min_folds: int = 3,
    random_state: int = 123,
    max_iter: int = 20000,
) -> ElasticNetScreenBundle:
    train = train.copy().sort_index()
    ensure_datetime_index(train)
    extra_cols = [c for c in candidate_extra_cols if c in train.columns]
    if len(extra_cols) == 0:
        return ElasticNetScreenBundle(
            forced_cols=list(forced_cols), extra_cols=[],
            selected_extra_cols=[], nonzero_extra_cols_full=[],
            alpha_=0.0, l1_ratio_=0.0, n_splits=cv_splits, gap=gap,
            fold_selection_counts={}, stability_threshold=stability_min_folds,
        )

    forced_model = _fit_ols(train[y_col], train[list(forced_cols)])
    yhat_forced = forced_model.predict(sm.add_constant(train[list(forced_cols)].astype(float), has_constant="add"))
    y_resid = train[y_col].astype(float) - yhat_forced
    Xr_train, _ = _residualize_extras(train=train, test=train, forced_cols=forced_cols, extra_cols=extra_cols)

    n_obs = len(train)
    if n_obs <= cv_splits + gap + 5:
        raise ValueError(f"Training sample too short for Elastic Net CV: n_obs={n_obs}, cv_splits={cv_splits}, gap={gap}.")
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
    enetcv = pipe.named_steps["enet"]
    alpha_star = float(enetcv.alpha_)
    l1_star = float(enetcv.l1_ratio_)
    coef_full = pd.Series(enetcv.coef_, index=extra_cols)
    nonzero_full = coef_full[coef_full != 0.0].index.tolist()

    counts = {c: 0 for c in extra_cols}
    for tr_idx, _ in tscv.split(train):
        fold_train = train.iloc[tr_idx].copy()
        fold_forced = _fit_ols(fold_train[y_col], fold_train[list(forced_cols)])
        fold_yhat_forced = fold_forced.predict(sm.add_constant(fold_train[list(forced_cols)].astype(float), has_constant="add"))
        fold_y_resid = fold_train[y_col].astype(float) - fold_yhat_forced
        fold_Xr, _ = _residualize_extras(train=fold_train, test=fold_train, forced_cols=forced_cols, extra_cols=extra_cols)
        fold_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("enet", ElasticNet(
                alpha=alpha_star, l1_ratio=l1_star,
                fit_intercept=True, random_state=random_state, max_iter=max_iter,
            )),
        ])
        fold_pipe.fit(fold_Xr.values, fold_y_resid.values)
        fold_coef = pd.Series(fold_pipe.named_steps["enet"].coef_, index=extra_cols)
        for c in fold_coef[fold_coef != 0.0].index.tolist():
            counts[c] += 1

    selected = [c for c in extra_cols if coef_full.get(c, 0.0) != 0.0 and counts.get(c, 0) >= stability_min_folds]
    return ElasticNetScreenBundle(
        forced_cols=list(forced_cols), extra_cols=list(extra_cols),
        selected_extra_cols=list(selected), nonzero_extra_cols_full=list(nonzero_full),
        alpha_=alpha_star, l1_ratio_=l1_star, n_splits=cv_splits, gap=gap,
        fold_selection_counts={k: int(v) for k, v in counts.items()},
        stability_threshold=int(stability_min_folds),
    )


# ============================================================
# 4) Losses / summaries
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
    period = (results_with_losses.groupby(period_col)
              .agg(MSFE=("se", "mean"), MAE=("ae", "mean"), QLIKE=("qlike", "mean"), N=("se", "count"))
              .reset_index().sort_values(period_col))
    overall = pd.DataFrame({
        "MSFE": [results_with_losses["se"].mean()],
        "MAE": [results_with_losses["ae"].mean()],
        "QLIKE": [results_with_losses["qlike"].mean()],
        "N": [results_with_losses["se"].count()],
    })
    return period, overall


# ============================================================
# 5) MSHAR estimation / forecasting
# ============================================================

def _build_switching_exog_flags(x_cols: List[str], x_common: List[str], x_switch: List[str]) -> List[bool]:
    x_common = list(x_common)
    x_switch = list(x_switch)
    flags = []
    for c in x_cols:
        if c in x_common and c in x_switch:
            raise ValueError(f"Predictor '{c}' cannot be both common and switching.")
        flags.append(c in x_switch)
    return flags


def fit_mshar(
    train: pd.DataFrame,
    y_col: str,
    x_cols: List[str],
    k_regimes: int = 2,
    trend: str = "c",
    switching_variance: bool = False,
    switching_trend: bool | Sequence[bool] = True,
    switching_exog: bool | Sequence[bool] = True,
    maxiter: int = 200,
    disp: bool = False,
):
    y = train[y_col].astype(float)
    X = train[x_cols].astype(float)
    mod = MarkovRegression(
        endog=y, exog=X, k_regimes=int(k_regimes), trend=trend,
        switching_variance=bool(switching_variance),
        switching_trend=switching_trend, switching_exog=switching_exog,
    )
    res = mod.fit(maxiter=int(maxiter), disp=disp)
    # replication fix (approved by Remi 2026-12-07): a degenerate optimum returns NaN llf without raising.
    # Retry from random starting values (seeded for reproducibility); raise if it still fails,
    # so the existing linear-HAR fallback in the caller takes over.
    if not np.isfinite(getattr(res, "llf", np.nan)):
        np.random.seed(12345)
        res = mod.fit(maxiter=int(maxiter), disp=disp, search_reps=20)
        if not np.isfinite(getattr(res, "llf", np.nan)):
            raise RuntimeError("MSHAR fit returned a non-finite log-likelihood")
    return res


def forecast_mshar_test_period(
    train: pd.DataFrame,
    test: pd.DataFrame,
    y_col: str,
    x_cols: List[str],
    res_train,
    k_regimes: int = 2,
    trend: str = "c",
    switching_trend: bool | Sequence[bool] = True,
    switching_exog: bool | Sequence[bool] = True,
    switching_variance: bool = False,
) -> Tuple[pd.Series, pd.DataFrame]:
    full = pd.concat([train, test], axis=0).copy()
    y_full = full[y_col].astype(float)
    X_full = full[x_cols].astype(float)
    mod_full = MarkovRegression(
        endog=y_full, exog=X_full, k_regimes=int(k_regimes), trend=trend,
        switching_variance=bool(switching_variance),
        switching_trend=switching_trend, switching_exog=switching_exog,
    )
    filt = mod_full.filter(res_train.params)
    try:
        yhat_full = filt.predict()
    except Exception:
        yhat_full = mod_full.predict(res_train.params)
    if not isinstance(yhat_full, (pd.Series, pd.DataFrame)):
        yhat_full = pd.Series(np.asarray(yhat_full).ravel(), index=full.index, name="y_hat")
    if isinstance(yhat_full, pd.DataFrame):
        yhat_full = yhat_full.iloc[:, 0]
    yhat_full = yhat_full.reindex(full.index)
    idx_test = test.index
    y_hat = pd.Series(yhat_full.loc[idx_test].values, index=idx_test, name="y_hat")

    diag = pd.DataFrame(index=idx_test)
    p_filt = getattr(filt, "filtered_marginal_probabilities", None)
    if p_filt is not None:
        p_filt = p_filt.reindex(full.index)
        p_test = p_filt.loc[idx_test]
        for s in range(int(k_regimes)):
            if s in p_test.columns:
                diag[f"p_filt_s{s}"] = p_test[s].values
            elif str(s) in p_test.columns:
                diag[f"p_filt_s{s}"] = p_test[str(s)].values
            else:
                diag[f"p_filt_s{s}"] = p_test.iloc[:, s].values
    return y_hat, diag


def extract_mshar_params_table(
    res,
    *,
    test_period: str,
    window_type: str,
    retrain_freq: str,
    horizon: int,
    x_cols: List[str],
    switching_exog_flags: Sequence[bool],
    trend: str,
    switching_trend: bool | Sequence[bool],
    k_regimes: int,
    model_used: str,
) -> pd.DataFrame:
    names = list(res.model.param_names)
    params = pd.Series(np.asarray(res.params, float), index=names)
    bse = pd.Series(np.asarray(res.bse, float), index=names)
    tvalues = pd.Series(np.asarray(res.tvalues, float), index=names)
    pvalues = pd.Series(np.asarray(res.pvalues, float), index=names)
    try:
        ci = res.conf_int()
        if isinstance(ci, pd.DataFrame):
            ci.index = names
            ci.columns = ["ci_lower", "ci_upper"]
        else:
            ci = pd.DataFrame(ci, index=names, columns=["ci_lower", "ci_upper"])
    except Exception:
        ci = pd.DataFrame(index=names, data={"ci_lower": np.nan, "ci_upper": np.nan})

    rows = []
    for nm in names:
        regime_index = None
        coefficient_group = "other"
        base_name = nm
        if "[" in nm and nm.endswith("]"):
            m = nm.rsplit("[", 1)
            base_name = m[0]
            try:
                regime_index = int(m[1][:-1])
            except Exception:
                regime_index = None
        if trend != "n" and (base_name.startswith("intercept") or base_name.startswith("const") or base_name == "intercept" or base_name == "const"):
            coefficient_group = "intercept"
        elif base_name in x_cols or base_name.startswith("exog.") or base_name.startswith("beta."):
            clean = base_name.replace("exog.", "").replace("beta.", "")
            if clean in x_cols:
                j = x_cols.index(clean)
                coefficient_group = "switching_exog" if bool(switching_exog_flags[j]) else "common_exog"
                base_name = clean
        elif "sigma2" in base_name or "variance" in base_name:
            coefficient_group = "variance"
        elif "p[" in base_name or "transition" in base_name or "regime_transition" in base_name:
            coefficient_group = "transition_prob"
        rows.append({
            "test_period": str(test_period),
            "window_type": str(window_type),
            "retrain_freq": str(retrain_freq),
            "horizon": int(horizon),
            "param_name": nm,
            "base_name": base_name,
            "regime_index": regime_index,
            "group": coefficient_group,
            "coef": float(params[nm]),
            "std_err": float(bse.get(nm, np.nan)),
            "t_value": float(tvalues.get(nm, np.nan)),
            "p_value": float(pvalues.get(nm, np.nan)),
            "ci_lower": float(ci.loc[nm, "ci_lower"]) if nm in ci.index else np.nan,
            "ci_upper": float(ci.loc[nm, "ci_upper"]) if nm in ci.index else np.nan,
            "llf": float(getattr(res, "llf", np.nan)),
            "aic": float(getattr(res, "aic", np.nan)),
            "bic": float(getattr(res, "bic", np.nan)),
            "k_regimes": int(k_regimes),
            "model_used": str(model_used),
        })
    return pd.DataFrame(rows)


# ============================================================
# 5A) Linear null + score/bootstrap constancy test
# ============================================================

def _truthy_any(flag: bool | Sequence[bool]) -> bool:
    if isinstance(flag, bool):
        return bool(flag)
    try:
        return any(bool(x) for x in flag)
    except Exception:
        return bool(flag)


def _build_linear_design(df: pd.DataFrame, x_cols: Sequence[str], trend: str = "c") -> pd.DataFrame:
    X = df[list(x_cols)].astype(float).copy() if len(list(x_cols)) > 0 else pd.DataFrame(index=df.index)
    if str(trend).lower() != "n":
        X = sm.add_constant(X, has_constant="add")
        if "const" not in X.columns:
            cols = list(X.columns)
            if len(cols) > 0:
                cols[0] = "const"
                X.columns = cols
    return X


def fit_linear_har_null(train: pd.DataFrame, y_col: str, x_cols: Sequence[str], trend: str = "c"):
    needed = [y_col] + list(x_cols)
    df0 = train.dropna(subset=list(dict.fromkeys(needed))).copy()
    if len(df0) == 0:
        raise ValueError("No usable observations after dropping missing values for linear HAR null.")
    y = df0[y_col].astype(float)
    X = _build_linear_design(df0, x_cols=x_cols, trend=trend)
    return sm.OLS(y, X).fit()


def forecast_linear_har_test_period(test: pd.DataFrame, x_cols: Sequence[str], res_linear, trend: str = "c") -> pd.Series:
    df0 = test.dropna(subset=list(x_cols)).copy()
    if len(df0) == 0:
        return pd.Series(dtype=float, name="y_hat")
    X = _build_linear_design(df0, x_cols=x_cols, trend=trend)
    y_hat = res_linear.predict(X)
    return pd.Series(np.asarray(y_hat, float).ravel(), index=df0.index, name="y_hat")


def extract_linear_params_table(
    res,
    *,
    test_period: str,
    window_type: str,
    retrain_freq: str,
    horizon: int,
    x_cols: List[str],
    x_switch: List[str],
    trend: str,
    model_used: str,
) -> pd.DataFrame:
    params = pd.Series(res.params)
    bse = pd.Series(res.bse)
    tvalues = pd.Series(res.tvalues)
    pvalues = pd.Series(res.pvalues)
    try:
        ci = res.conf_int()
        if isinstance(ci, pd.DataFrame):
            ci.columns = ["ci_lower", "ci_upper"]
        else:
            ci = pd.DataFrame(ci, index=params.index, columns=["ci_lower", "ci_upper"])
    except Exception:
        ci = pd.DataFrame(index=params.index, data={"ci_lower": np.nan, "ci_upper": np.nan})

    rows = []
    x_switch = list(x_switch)
    for nm in params.index:
        base_name = str(nm)
        if base_name == "const":
            coefficient_group = "intercept"
        elif base_name in x_switch:
            coefficient_group = "switching_exog"
        else:
            coefficient_group = "common_exog"
        rows.append({
            "test_period": str(test_period),
            "window_type": str(window_type),
            "retrain_freq": str(retrain_freq),
            "horizon": int(horizon),
            "param_name": str(nm),
            "base_name": base_name,
            "regime_index": np.nan,
            "group": coefficient_group,
            "coef": float(params[nm]),
            "std_err": float(bse.get(nm, np.nan)),
            "t_value": float(tvalues.get(nm, np.nan)),
            "p_value": float(pvalues.get(nm, np.nan)),
            "ci_lower": float(ci.loc[nm, "ci_lower"]) if nm in ci.index else np.nan,
            "ci_upper": float(ci.loc[nm, "ci_upper"]) if nm in ci.index else np.nan,
            "llf": float(getattr(res, "llf", np.nan)),
            "aic": float(getattr(res, "aic", np.nan)),
            "bic": float(getattr(res, "bic", np.nan)),
            "k_regimes": 1,
            "model_used": str(model_used),
        })
    return pd.DataFrame(rows)


def _score_matrix_for_markov_switching_test(linear_res, *, x_switch: Sequence[str], trend: str, switching_trend: bool | Sequence[bool], switching_variance: bool) -> Tuple[np.ndarray, List[str], float]:
    resid = np.asarray(linear_res.resid, float).reshape(-1)
    sigma2 = float(np.mean(resid ** 2))
    sigma2 = max(sigma2, 1e-12)
    sigma = float(np.sqrt(sigma2))
    model_exog = np.asarray(linear_res.model.exog, float)
    exog_names = list(getattr(linear_res.model, "exog_names", []))

    labels: List[str] = []
    cols: List[np.ndarray] = []
    if str(trend).lower() != "n" and _truthy_any(switching_trend):
        if "const" in exog_names:
            j = exog_names.index("const")
            cols.append(model_exog[:, j].astype(float))
            labels.append("const")
        else:
            cols.append(np.ones(len(resid), dtype=float))
            labels.append("const")
    for c in list(x_switch):
        if c not in exog_names:
            continue
        j = exog_names.index(c)
        cols.append(model_exog[:, j].astype(float))
        labels.append(str(c))
    if bool(switching_variance):
        v = ((resid ** 2) / sigma2 - 1.0) / np.sqrt(2.0)
        cols.append(v)
        labels.append("variance")
    if len(cols) == 0:
        raise ValueError("No switching dimensions were specified for the Markov-switching linearity test.")
    G = np.column_stack(cols).astype(float)
    G = (resid.reshape(-1, 1) * G) / sigma
    G = G - np.nanmean(G, axis=0, keepdims=True)
    G[~np.isfinite(G)] = 0.0
    return G, labels, sigma2


def _markov_score_statistics_from_G(G: np.ndarray, rho_grid: np.ndarray, max_lag: int) -> Dict[str, Any]:
    T, k = G.shape
    if T <= 2:
        raise ValueError("Too few observations for Markov-switching score test.")
    L = int(max(1, min(int(max_lag), T - 1)))
    A_list: List[np.ndarray] = []
    for ell in range(1, L + 1):
        A = (G[ell:].T @ G[:-ell]) / float(T)
        A_list.append(np.asarray(A, float))
    ts_vals: List[float] = []
    for rho in np.asarray(rho_grid, float):
        M = np.zeros((k, k), dtype=float)
        for ell, A in enumerate(A_list, start=1):
            M += (float(rho) ** ell) * A
        ts_vals.append(float(T * np.sum(M * M)))
    ts_arr = np.asarray(ts_vals, float)
    supTS = float(np.nanmax(ts_arr)) if len(ts_arr) else float("nan")
    if len(ts_arr) == 0:
        expTS = float("nan")
    else:
        m = float(np.nanmax(0.5 * ts_arr))
        expTS = float(m + np.log(np.nanmean(np.exp(0.5 * ts_arr - m))))
    return {"supTS": supTS, "expTS": expTS, "grid_stats": ts_arr, "effective_max_lag": L}


def markov_switching_constancy_test(
    train: pd.DataFrame,
    *,
    y_col: str,
    x_common: Sequence[str],
    x_switch: Sequence[str],
    trend: str = "c",
    switching_trend: bool | Sequence[bool] = True,
    switching_variance: bool = False,
    bootstrap: int = 199,
    bootstrap_type: str = "wild",
    wild_dist: str = "rademacher",
    rho_grid: Optional[Sequence[float]] = None,
    max_lag: int = 5,
    alpha: float = 0.05,
    decision_stat: str = "exp",
    random_state: Optional[int] = 123,
    verbose: bool = False,
) -> Dict[str, Any]:
    x_cols = list(x_common) + list(x_switch)
    res0 = fit_linear_har_null(train=train, y_col=y_col, x_cols=x_cols, trend=trend)
    G, switch_labels, sigma2 = _score_matrix_for_markov_switching_test(
        res0, x_switch=x_switch, trend=trend,
        switching_trend=switching_trend, switching_variance=switching_variance,
    )
    if rho_grid is None:
        rho_grid = np.round(np.arange(-0.7, 0.7001, 0.05), 2)
    rho_grid_arr = np.asarray(list(rho_grid), float)
    obs = _markov_score_statistics_from_G(G, rho_grid=rho_grid_arr, max_lag=max_lag)

    rng = np.random.default_rng(random_state)
    fitted = np.asarray(res0.fittedvalues, float).reshape(-1)
    resid = np.asarray(res0.resid, float).reshape(-1)
    resid = resid - resid.mean()
    resid_sd = float(np.std(resid, ddof=max(1, int(getattr(res0, "df_model", 0)) + 1)))
    X = pd.DataFrame(np.asarray(res0.model.exog, float), index=res0.model.data.row_labels, columns=res0.model.exog_names)
    y_index = res0.model.data.row_labels

    b_sup = np.empty(int(bootstrap), dtype=float)
    b_exp = np.empty(int(bootstrap), dtype=float)
    for b in range(int(bootstrap)):
        bt = str(bootstrap_type).lower()
        if bt == "wild":
            wd = str(wild_dist).lower()
            mult = rng.standard_normal(len(resid)) if wd == "normal" else rng.choice(np.array([-1.0, 1.0]), size=len(resid))
            e_star = resid * mult
        elif bt == "parametric":
            e_star = rng.normal(loc=0.0, scale=max(resid_sd, 1e-8), size=len(resid))
        else:
            e_star = np.asarray(rng.choice(resid, size=len(resid), replace=True), float)
        y_star = fitted + e_star
        try:
            res_star = sm.OLS(pd.Series(y_star, index=y_index), X).fit()
            G_star, _, _ = _score_matrix_for_markov_switching_test(
                res_star, x_switch=x_switch, trend=trend,
                switching_trend=switching_trend, switching_variance=switching_variance,
            )
            stat_star = _markov_score_statistics_from_G(G_star, rho_grid=rho_grid_arr, max_lag=max_lag)
            b_sup[b] = float(stat_star["supTS"])
            b_exp[b] = float(stat_star["expTS"])
        except Exception:
            b_sup[b] = np.nan
            b_exp[b] = np.nan
        if verbose and ((b + 1) % 50 == 0 or (b + 1) == int(bootstrap)):
            print(f"  linearity bootstrap {b + 1}/{int(bootstrap)}")

    good_sup = b_sup[np.isfinite(b_sup)]
    good_exp = b_exp[np.isfinite(b_exp)]
    if len(good_sup) == 0 or len(good_exp) == 0:
        raise ValueError("All bootstrap replications failed in the Markov-switching constancy test.")

    p_sup = float((1.0 + np.sum(good_sup >= obs["supTS"])) / (len(good_sup) + 1.0))
    p_exp = float((1.0 + np.sum(good_exp >= obs["expTS"])) / (len(good_exp) + 1.0))
    crit_sup = float(np.quantile(good_sup, 1.0 - float(alpha)))
    crit_exp = float(np.quantile(good_exp, 1.0 - float(alpha)))

    dec = str(decision_stat).lower()
    if dec not in {"exp", "sup"}:
        raise ValueError("decision_stat must be one of {'exp','sup'}")
    decision_p = p_exp if dec == "exp" else p_sup
    decision_stat_value = float(obs["expTS"] if dec == "exp" else obs["supTS"])
    reject = bool(decision_p < float(alpha))
    return {
        "name": "markov_score_bootstrap_constancy_test",
        "method": "CHP-inspired null-only score/bootstrap test",
        "null_fit": res0,
        "switch_labels": list(switch_labels),
        "sigma2_null": float(sigma2),
        "supTS_obs": float(obs["supTS"]),
        "expTS_obs": float(obs["expTS"]),
        "grid_stats_obs": obs["grid_stats"],
        "rho_grid": rho_grid_arr,
        "effective_max_lag": int(obs["effective_max_lag"]),
        "bootstrap_supTS": good_sup,
        "bootstrap_expTS": good_exp,
        "p_value_supTS": p_sup,
        "p_value_expTS": p_exp,
        "crit_supTS": crit_sup,
        "crit_expTS": crit_exp,
        "alpha": float(alpha),
        "bootstrap": int(bootstrap),
        "bootstrap_type": str(bootstrap_type),
        "wild_dist": str(wild_dist),
        "decision_stat": dec,
        "decision_p_value": float(decision_p),
        "decision_stat_value": decision_stat_value,
        "reject_alpha": reject,
    }


# ============================================================
# 6) Schedules / MSHAR-X backtest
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


def _resolve_window_type_and_years(window_type: str, rolling_window_years: int) -> Tuple[str, Optional[int], str]:
    wt = str(window_type).lower()
    if wt == "expanding":
        return "expanding", None, "expanding"
    if wt == "rolling":
        yrs = int(rolling_window_years)
        return "rolling", yrs, f"rolling{yrs}y"
    m = re.fullmatch(r"rolling(?P<yrs>\d+)y", wt)
    if m:
        yrs = int(m.group("yrs"))
        return "rolling", yrs, wt
    raise ValueError("window_type must be one of {'expanding','rolling'} or a label like 'rolling10y'.")


def _output_window_folder(window_type: str) -> str:
    """Canonical output folder used for stock-batch results.

    The estimation code may internally label a five-year rolling window as
    ``rolling5y`` and a ten-year rolling window as ``rolling10y``.  For
    consistency with the HAR stock script and the downstream table code, all
    rolling-window outputs are saved under the ticker-specific ``rolling``
    folder, while the actual rolling-window length is preserved in the run
    configuration and in the estimator metadata.
    """
    wt = str(window_type).strip().lower()
    if wt.startswith("rolling"):
        return "rolling"
    if wt == "expanding":
        return "expanding"
    return wt


def run_msharx_backtest(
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
    base_x_common: Optional[Sequence[str]] = None,
    base_x_switch: Optional[Sequence[str]] = None,
    k_regimes: int = 2,
    trend: str = "c",
    switching_variance: bool = False,
    switching_trend: bool | Sequence[bool] = True,
    maxiter: int = 200,
    disp: bool = False,
    keep_probs_in_daily: bool = True,
    enable_linearity_test: bool = True,
    linearity_alpha: float = 0.05,
    linearity_bootstrap: int = 199,
    linearity_bootstrap_type: str = "wild",
    linearity_wild_dist: str = "rademacher",
    linearity_rho_grid: Optional[Sequence[float]] = None,
    linearity_max_lag: int = 5,
    linearity_decision_stat: str = "sup",
    linearity_force_linear_if_not_reject: bool = True,
    linearity_fallback_to_linear_on_mshar_failure: bool = True,
    linearity_random_state: Optional[int] = 123,
    verbose_linearity: bool = False,
) -> Dict[str, Any]:
    df = data_h.copy().sort_index()
    ensure_datetime_index(df)
    if len(df) == 0 or df.index.isna().all():
        raise ValueError("Prepared MSHAR-X dataset is empty after feature construction / dropna.")

    forced_cols = list(df.attrs.get("forced_cols", []))
    if not forced_cols:
        raise ValueError("Prepared MSHAR-X dataset is missing forced_cols metadata.")
    if base_x_common is None and base_x_switch is None:
        base_x_common, base_x_switch = _default_base_switching(str(df.attrs.get("har_variant", "standard")))
    base_x_common = list(base_x_common or [])
    base_x_switch = list(base_x_switch or [])
    screen_extra_cols = list(df.attrs.get("screen_extra_cols", []))

    window_kind, rolling_years, window_label = _resolve_window_type_and_years(window_type, rolling_window_years)
    if oos_start is None:
        oos_start_ts = pd.Timestamp(year=initial_train_end_year + 1, month=1, day=1)
    else:
        oos_start_ts = pd.Timestamp(oos_start)
    if oos_end is None:
        max_idx = df.index.max()
        if pd.isna(max_idx):
            raise ValueError("Prepared MSHAR-X dataset has no valid maximum date.")
        oos_end_ts = pd.Timestamp(max_idx).normalize()
    else:
        oos_end_ts = pd.Timestamp(oos_end)

    rows, tuning_rows, fold_count_rows, selected_rows, param_rows = [], [], [], [], []
    current_test_start = _next_period_start(pd.Timestamp(year=initial_train_end_year, month=12, day=31), retrain_freq)
    current_test_start = max(current_test_start, oos_start_ts)

    while current_test_start <= oos_end_ts:
        test_end = _period_end(current_test_start, retrain_freq)
        test = df.loc[current_test_start:test_end].copy()
        if len(test) == 0:
            current_test_start = _next_period_start(test_end, retrain_freq)
            continue

        if window_kind == "expanding":
            train_start = pd.Timestamp(year=initial_train_start_year, month=1, day=1)
        else:
            train_start = pd.Timestamp(year=current_test_start.year - int(rolling_years), month=1, day=1)
        train_end = current_test_start - pd.Timedelta(days=1)
        train = df.loc[train_start:train_end].copy()
        if len(train) < min_obs_train:
            current_test_start = _next_period_start(test_end, retrain_freq)
            continue

        screen_cols = ["y", *forced_cols, *screen_extra_cols]
        train_screen = train.loc[:, [c for c in screen_cols if c in train.columns]].dropna().copy()
        if len(train_screen) < min_obs_train:
            current_test_start = _next_period_start(test_end, retrain_freq)
            continue

        bundle = fit_forced_en_screen(
            train=train_screen,
            forced_cols=forced_cols,
            candidate_extra_cols=screen_extra_cols,
            y_col="y",
            l1_ratio_grid=l1_ratio_grid,
            cv_splits=cv_splits,
            gap=max(0, int(horizon) - 1),
            stability_min_folds=stability_min_folds,
            random_state=_derive_random_state(123, window_label, retrain_freq, horizon, str(current_test_start.date())),
        )

        x_common = list(base_x_common) + list(bundle.selected_extra_cols)
        x_switch = list(base_x_switch)
        x_cols = list(x_common) + list(x_switch)

        train_model_cols = ["y", *x_cols]
        test_model_cols = ["y", *x_cols]
        train_model = train.loc[:, [c for c in train_model_cols if c in train.columns]].dropna().copy()
        test_model = test.loc[:, [c for c in test_model_cols if c in test.columns]].dropna().copy()
        if len(train_model) < min_obs_train or len(test_model) == 0:
            current_test_start = _next_period_start(test_end, retrain_freq)
            continue

        switching_exog_flags = _build_switching_exog_flags(x_cols, x_common, x_switch)
        switching_exog = switching_exog_flags if any(switching_exog_flags) and not all(switching_exog_flags) else bool(any(switching_exog_flags))

        linearity = {
            "name": "disabled", "method": "none", "supTS_obs": np.nan, "expTS_obs": np.nan,
            "p_value_supTS": np.nan, "p_value_expTS": np.nan, "decision_stat": str(linearity_decision_stat),
            "decision_p_value": np.nan, "decision_stat_value": np.nan, "reject_alpha": True,
            "alpha": float(linearity_alpha), "bootstrap": int(linearity_bootstrap),
            "bootstrap_type": str(linearity_bootstrap_type), "wild_dist": str(linearity_wild_dist),
            "rho_grid": np.asarray([]), "effective_max_lag": int(linearity_max_lag),
            "switch_labels": [], "null_fit": None,
        }
        if enable_linearity_test:
            linearity = markov_switching_constancy_test(
                train=train_model, y_col="y", x_common=x_common, x_switch=x_switch,
                trend=trend, switching_trend=switching_trend, switching_variance=switching_variance,
                bootstrap=linearity_bootstrap, bootstrap_type=linearity_bootstrap_type,
                wild_dist=linearity_wild_dist, rho_grid=linearity_rho_grid, max_lag=linearity_max_lag,
                alpha=linearity_alpha, decision_stat=linearity_decision_stat,
                random_state=_derive_random_state(linearity_random_state, window_label, retrain_freq, horizon, str(current_test_start.date())),
                verbose=verbose_linearity,
            )

        use_linear = bool(enable_linearity_test and linearity_force_linear_if_not_reject and (not bool(linearity["reject_alpha"])))
        model_used = "linear" if use_linear else "mshar"

        test_period_label = str(_period_label_from_index(test_model.index, retrain_freq).iloc[0])

        if use_linear:
            res_linear = linearity["null_fit"]
            y_hat = forecast_linear_har_test_period(test=test_model, x_cols=x_cols, res_linear=res_linear, trend=trend)
            params_df = extract_linear_params_table(
                res_linear, test_period=test_period_label, window_type=window_label, retrain_freq=retrain_freq,
                horizon=horizon, x_cols=x_cols, x_switch=x_switch, trend=trend, model_used=model_used
            )
            daily = pd.DataFrame(index=test_model.index)
            daily["y_true"] = test_model["y"].astype(float)
            daily["y_hat"] = y_hat.reindex(test_model.index)
            llf_val = float(getattr(res_linear, "llf", np.nan))
            aic_val = float(getattr(res_linear, "aic", np.nan))
            bic_val = float(getattr(res_linear, "bic", np.nan))
            k_regimes_actual = 1
        else:
            try:
                res_train = fit_mshar(
                    train=train_model, y_col="y", x_cols=x_cols, k_regimes=k_regimes,
                    trend=trend, switching_variance=switching_variance,
                    switching_trend=switching_trend, switching_exog=switching_exog,
                    maxiter=maxiter, disp=disp,
                )
                y_hat, diag = forecast_mshar_test_period(
                    train=train_model, test=test_model, y_col="y", x_cols=x_cols,
                    res_train=res_train, k_regimes=k_regimes, trend=trend,
                    switching_trend=switching_trend, switching_exog=switching_exog,
                    switching_variance=switching_variance,
                )
                if y_hat.isna().any():  # replication fix (approved by Remi 2026-12-07)
                    raise RuntimeError("MSHAR forecasts contain NaN")
                daily = pd.DataFrame({"y_true": test_model["y"].astype(float), "y_hat": y_hat.astype(float)}, index=test_model.index)
                if keep_probs_in_daily and len(diag) > 0:
                    daily = daily.join(diag)
                params_df = extract_mshar_params_table(
                    res_train, test_period=test_period_label, window_type=window_label, retrain_freq=retrain_freq,
                    horizon=horizon, x_cols=x_cols, switching_exog_flags=switching_exog_flags,
                    trend=trend, switching_trend=switching_trend, k_regimes=k_regimes, model_used=model_used,
                )
                llf_val = float(getattr(res_train, "llf", np.nan))
                aic_val = float(getattr(res_train, "aic", np.nan))
                bic_val = float(getattr(res_train, "bic", np.nan))
                k_regimes_actual = int(k_regimes)
            except Exception as e:
                if not linearity_fallback_to_linear_on_mshar_failure:
                    raise
                res_linear = linearity.get("null_fit", None)
                if res_linear is None:
                    res_linear = fit_linear_har_null(train=train_model, y_col="y", x_cols=x_cols, trend=trend)
                model_used = "linear_fallback"
                y_hat = forecast_linear_har_test_period(test=test_model, x_cols=x_cols, res_linear=res_linear, trend=trend)
                daily = pd.DataFrame(index=test_model.index)
                daily["y_true"] = test_model["y"].astype(float)
                daily["y_hat"] = y_hat.reindex(test_model.index)
                daily["mshar_fit_error"] = str(e)
                params_df = extract_linear_params_table(
                    res_linear, test_period=test_period_label, window_type=window_label, retrain_freq=retrain_freq,
                    horizon=horizon, x_cols=x_cols, x_switch=x_switch, trend=trend, model_used=model_used
                )
                llf_val = float(getattr(res_linear, "llf", np.nan))
                aic_val = float(getattr(res_linear, "aic", np.nan))
                bic_val = float(getattr(res_linear, "bic", np.nan))
                k_regimes_actual = 1

        daily["error"] = daily["y_true"] - daily["y_hat"]
        daily["train_start"] = train_start
        daily["train_end"] = train_end
        daily["test_start"] = current_test_start
        daily["test_end"] = test_end
        daily["test_period"] = _period_label_from_index(daily.index, retrain_freq).values
        daily["window_type"] = window_label
        daily["retrain_freq"] = retrain_freq
        daily["horizon"] = int(horizon)
        daily["n_train_screen"] = int(len(train_screen))
        daily["n_train_full_window"] = int(len(train))
        daily["n_train"] = int(len(train_model))
        daily["n_test"] = int(len(test_model))
        daily["requested_k_regimes"] = int(k_regimes)
        daily["k_regimes"] = int(k_regimes_actual)
        daily["trend"] = str(trend)
        daily["switching_variance"] = bool(switching_variance)
        daily["switching_trend"] = json.dumps(switching_trend) if not isinstance(switching_trend, bool) else bool(switching_trend)
        daily["switching_exog"] = json.dumps(switching_exog) if not isinstance(switching_exog, bool) else bool(switching_exog)
        daily["x_common"] = "|".join(x_common)
        daily["x_switch"] = "|".join(x_switch)
        daily["model_used"] = model_used
        daily["llf"] = llf_val
        daily["aic"] = aic_val
        daily["bic"] = bic_val
        daily["linearity_test_enabled"] = bool(enable_linearity_test)
        daily["linearity_test"] = linearity.get("name", "")
        daily["linearity_method"] = linearity.get("method", "")
        daily["linearity_alpha"] = float(linearity.get("alpha", np.nan))
        daily["linearity_bootstrap"] = int(linearity.get("bootstrap", 0))
        daily["linearity_bootstrap_type"] = str(linearity.get("bootstrap_type", ""))
        daily["linearity_decision_stat"] = str(linearity.get("decision_stat", ""))
        daily["linearity_decision_p_value"] = float(linearity.get("decision_p_value", np.nan))
        daily["linearity_p_value_supTS"] = float(linearity.get("p_value_supTS", np.nan))
        daily["linearity_p_value_expTS"] = float(linearity.get("p_value_expTS", np.nan))
        daily["linearity_supTS"] = float(linearity.get("supTS_obs", np.nan))
        daily["linearity_expTS"] = float(linearity.get("expTS_obs", np.nan))
        daily["linearity_reject_alpha"] = bool(linearity.get("reject_alpha", True))
        daily["linearity_force_linear_if_not_reject"] = bool(linearity_force_linear_if_not_reject)
        daily["linearity_used_linear_model"] = bool(model_used != "mshar")
        daily["linearity_max_lag"] = int(linearity.get("effective_max_lag", linearity_max_lag))
        daily["linearity_switch_labels"] = "|".join(map(str, linearity.get("switch_labels", [])))
        daily["linearity_rho_grid"] = "|".join(map(lambda z: f"{float(z):.6g}", np.asarray(linearity.get("rho_grid", np.asarray([])), float).tolist()))
        rows.append(daily)

        params_df["selected_extra_cols"] = "|".join(bundle.selected_extra_cols)
        param_rows.append(params_df)

        tuning_rows.append({
            "test_period": test_period_label,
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
                "test_period": test_period_label,
                "feature": feat,
                "selection_count": int(cnt),
                "selected_full_refit": int(feat in bundle.nonzero_extra_cols_full),
                "selected_final": int(feat in bundle.selected_extra_cols),
            })
        for feat in bundle.selected_extra_cols:
            selected_rows.append({"test_period": test_period_label, "feature": feat})

        current_test_start = _next_period_start(test_end, retrain_freq)

    if not rows:
        raise ValueError("No MSHAR-X OOS results were produced.")

    daily = pd.concat(rows).sort_index()
    daily = add_daily_losses(daily, qlike_scale=qlike_scale)
    period_metrics, overall_metrics = summarize_results(daily, period_col="test_period")
    params = pd.concat(param_rows, ignore_index=True) if param_rows else pd.DataFrame()

    return {
        "daily_results": daily,
        "period_metrics": period_metrics,
        "overall_metrics": overall_metrics,
        "params": params,
        "tuning": pd.DataFrame(tuning_rows),
        "fold_counts": pd.DataFrame(fold_count_rows),
        "selected_predictors": pd.DataFrame(selected_rows),
    }


# ============================================================
# 7) Saving / experiment grid
# ============================================================

@dataclass(frozen=True)
class MSHARXExperimentSpec:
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
    k_regimes: int = 2
    trend: str = "c"
    switching_variance: bool = False
    switching_trend: Union[bool, Tuple[bool, ...]] = True
    maxiter: int = 200
    disp: bool = False
    keep_probs_in_daily: bool = True
    enable_linearity_test: bool = True
    linearity_alpha: float = 0.05
    linearity_bootstrap: int = 199
    linearity_bootstrap_type: str = "wild"
    linearity_wild_dist: str = "rademacher"
    linearity_rho_grid: Optional[Tuple[float, ...]] = None
    linearity_max_lag: int = 5
    linearity_decision_stat: str = "sup"
    linearity_force_linear_if_not_reject: bool = True
    linearity_fallback_to_linear_on_mshar_failure: bool = True
    linearity_random_state: Optional[int] = 123
    stock_symbol: str = ""
    tag: str = "msharx"


def _prefix(window_type: str, retrain_freq: str, horizon: int, har_variant: str, target_transform: str, stock_symbol: str = "") -> str:
    base = f"MSHAR_X_{window_type}_{retrain_freq}_h{int(horizon)}_{har_variant}"
    if str(target_transform).lower() == "log":
        base += "_log"
    return prefixed_name(base, stock_symbol)


def save_msharx_outputs(
    out: Dict[str, Any],
    *,
    results_root: str,
    window_type: str,
    retrain_freq: str,
    horizon: int,
    target_transform: str,
    har_variant: str,
) -> Tuple[str, Dict[str, Any]]:
    stock_symbol = str(out.get("stock_symbol", "")).upper().strip()
    if not stock_symbol:
        # Defensive fallback for non-worker calls or older batch wrappers.
        for key in ("daily_results", "period_metrics", "overall_metrics"):
            obj = out.get(key)
            if hasattr(obj, "columns") and "stock_symbol" in obj.columns and len(obj):
                stock_symbol = str(obj["stock_symbol"].iloc[0]).upper().strip()
                break
    window_folder = _output_window_folder(window_type)
    model_root = model_symbol_dir(results_root, "MSHAR", stock_symbol)
    save_dir = model_root / window_folder / str(retrain_freq) / f"h{int(horizon)}"
    save_dir.mkdir(parents=True, exist_ok=True)

    prefix = _prefix(window_folder, retrain_freq, horizon, har_variant, target_transform, stock_symbol)
    out["daily_results"].to_csv(save_dir / f"{prefix}_daily.csv", index=True)
    out["period_metrics"].to_csv(save_dir / f"{prefix}_period.csv", index=False)
    out["overall_metrics"].to_csv(save_dir / f"{prefix}_overall.csv", index=False)
    out["params"].to_csv(save_dir / f"{prefix}_params.csv", index=False)
    out["tuning"].to_csv(save_dir / f"{prefix}_enet_tuning.csv", index=False)
    out["fold_counts"].to_csv(save_dir / f"{prefix}_enet_fold_counts.csv", index=False)
    out["selected_predictors"].to_csv(save_dir / f"{prefix}_selected_predictors.csv", index=False)

    meta = {
        "window_type": str(window_folder),
        "requested_window_type": str(window_type),
        "retrain_freq": str(retrain_freq),
        "horizon": int(horizon),
        "target_transform": str(target_transform),
        "har_variant": str(har_variant),
        "stock_symbol": stock_symbol,
    }
    with open(save_dir / f"{prefix}_run_config.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    overall = out["overall_metrics"].iloc[0].to_dict()
    overall.update(meta)
    overall["save_dir"] = str(save_dir)
    return str(save_dir), overall


_WORKER_CFG: Optional[Dict[str, Any]] = None


def init_msharx_worker(cfg: Dict[str, Any]) -> None:
    global _WORKER_CFG
    _WORKER_CFG = cfg
    limit_all_threads(int(cfg.get("threads_per_proc", 1)))


def worker_run_msharx_job(job: Dict[str, Any]) -> Dict[str, Any]:
    if _WORKER_CFG is None:
        raise RuntimeError("Worker not initialized.")
    cfg = _WORKER_CFG
    h = int(job["horizon"])
    window_type = str(job["window_type"])
    retrain_freq = str(job["retrain_freq"])
    data_h = cfg["data_dict"][h]

    out = run_msharx_backtest(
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
        base_x_common=cfg["base_x_common"],
        base_x_switch=cfg["base_x_switch"],
        k_regimes=int(cfg["k_regimes"]),
        trend=str(cfg["trend"]),
        switching_variance=bool(cfg["switching_variance"]),
        switching_trend=cfg["switching_trend"],
        maxiter=int(cfg["maxiter"]),
        disp=bool(cfg["disp"]),
        keep_probs_in_daily=bool(cfg["keep_probs_in_daily"]),
        enable_linearity_test=bool(cfg["enable_linearity_test"]),
        linearity_alpha=float(cfg["linearity_alpha"]),
        linearity_bootstrap=int(cfg["linearity_bootstrap"]),
        linearity_bootstrap_type=str(cfg["linearity_bootstrap_type"]),
        linearity_wild_dist=str(cfg["linearity_wild_dist"]),
        linearity_rho_grid=cfg["linearity_rho_grid"],
        linearity_max_lag=int(cfg["linearity_max_lag"]),
        linearity_decision_stat=str(cfg["linearity_decision_stat"]),
        linearity_force_linear_if_not_reject=bool(cfg["linearity_force_linear_if_not_reject"]),
        linearity_fallback_to_linear_on_mshar_failure=bool(cfg["linearity_fallback_to_linear_on_mshar_failure"]),
        linearity_random_state=cfg["linearity_random_state"],
        verbose_linearity=bool(cfg["verbose_linearity"]),
    )

    # CRITICAL for stock-batch runs:
    # run_msharx_backtest() returns only model outputs; it does not know which
    # ticker is being processed.  Without forcing stock_symbol into `out` here,
    # save_msharx_outputs() receives an empty stock symbol and writes to
    #   <RESULTS_ROOT>/MSHAR/<window>/...
    # instead of
    #   <RESULTS_ROOT>/MSHAR/<TICKER>/<window>/...
    stock_symbol = str(cfg.get("stock_symbol", "")).upper().strip()
    out["stock_symbol"] = stock_symbol
    for key in ("daily_results", "period_metrics", "overall_metrics",
                "params", "tuning", "fold_counts", "selected_predictors"):
        if key in out and hasattr(out[key], "__setitem__"):
            try:
                out[key]["stock_symbol"] = stock_symbol
            except Exception:
                pass

    _, overall = save_msharx_outputs(
        out,
        results_root=str(cfg["results_root"]),
        window_type=window_type,
        retrain_freq=retrain_freq,
        horizon=h,
        target_transform=str(cfg["target_transform"]),
        har_variant=str(cfg["har_variant"]),
    )
    return overall


def run_msharx_experiment_grid_parallel(
    data_dict: Dict[int, pd.DataFrame],
    spec: MSHARXExperimentSpec,
    *,
    qlike_scale: str,
    base_x_common: Optional[Sequence[str]],
    base_x_switch: Optional[Sequence[str]],
    max_workers: int = 6,
    threads_per_proc: int = 1,
    verbose_linearity: bool = False,
) -> pd.DataFrame:
    jobs = [
        {"window_type": wt, "retrain_freq": rf, "horizon": h}
        for wt in spec.window_types for rf in spec.retrain_freqs for h in spec.horizons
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
        "k_regimes": int(spec.k_regimes),
        "trend": str(spec.trend),
        "switching_variance": bool(spec.switching_variance),
        "switching_trend": spec.switching_trend,
        "maxiter": int(spec.maxiter),
        "disp": bool(spec.disp),
        "keep_probs_in_daily": bool(spec.keep_probs_in_daily),
        "enable_linearity_test": bool(spec.enable_linearity_test),
        "linearity_alpha": float(spec.linearity_alpha),
        "linearity_bootstrap": int(spec.linearity_bootstrap),
        "linearity_bootstrap_type": str(spec.linearity_bootstrap_type),
        "linearity_wild_dist": str(spec.linearity_wild_dist),
        "linearity_rho_grid": spec.linearity_rho_grid,
        "linearity_max_lag": int(spec.linearity_max_lag),
        "linearity_decision_stat": str(spec.linearity_decision_stat),
        "linearity_force_linear_if_not_reject": bool(spec.linearity_force_linear_if_not_reject),
        "linearity_fallback_to_linear_on_mshar_failure": bool(spec.linearity_fallback_to_linear_on_mshar_failure),
        "linearity_random_state": spec.linearity_random_state,
        "qlike_scale": str(qlike_scale),
        "threads_per_proc": int(threads_per_proc),
        "base_x_common": list(base_x_common) if base_x_common is not None else None,
        "base_x_switch": list(base_x_switch) if base_x_switch is not None else None,
        "verbose_linearity": bool(verbose_linearity),
        "stock_symbol": str(spec.stock_symbol),
    }

    rows: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(
        max_workers=max(1, int(max_workers)),
        initializer=init_msharx_worker,
        initargs=(cfg,),
        mp_context=mp.get_context("spawn"),
    ) as ex:
        futs = {ex.submit(worker_run_msharx_job, job): job for job in jobs}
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
                    "traceback": traceback.format_exc(),
                })
                print(f"FAIL | wt={job['window_type']} freq={job['retrain_freq']} h={job['horizon']} | {type(e).__name__}: {e}")

    root = model_symbol_dir(spec.results_root, "MSHAR", spec.stock_symbol)
    root.mkdir(parents=True, exist_ok=True)
    master = pd.DataFrame(rows)
    if len(master):
        master = master.sort_values(["window_type", "retrain_freq", "horizon"]).reset_index(drop=True)
        master.to_csv(root / "MSHAR_master_summary.csv", index=False)
    if failures:
        pd.DataFrame(failures).to_csv(root / "MSHAR_failures.csv", index=False)
    if not len(master):
        raise RuntimeError("All MSHAR-X jobs failed. See MSHAR_failures.csv.")
    return master


# ============================================================
# 8) Main configuration block
# ============================================================

def _run_one_stock(stock_symbol: str) -> Dict[str, Any]:
    BASE_DIR = str(stock_batch.REPLICATION_ROOT)  # [REPL-PATH] was: BASE_DIR = r"P:\qra\Rehim\Vol_RR"
    CODE_DIR = ""
    DATA_DIR = str(stock_batch.DATA_DIR)  # [REPL-PATH] was: DATA_DIR = ""
    RESULTS_ROOT = ""

    USE_STOCK_DATA = True
    STOCK_RESULTS_ROOT = os.environ.get("MSHAR_STOCK_RESULTS_ROOT", str(stock_batch.RESULTS_DIR))
    TAQ_DATA_DIR = str(stock_batch.TAQ_DIR)
    STOCK_DATA_CSV = str(stock_batch.VOLARE_CSV)
    STOCK_SYMBOL = str(stock_symbol).upper().strip()
    if not STOCK_SYMBOL:
        raise ValueError("stock_symbol must be nonempty.")
    print("=" * 90)
    print(f"MSHAR-X stock run | {STOCK_SYMBOL}")
    print("=" * 90)
    TAQ_RV_COL = "rv5"
    VOLARE_VOLUME_COL = ""  # blank = automatic detection
    VOLARE_TRADES_COL = ""  # blank = automatic detection
    STOCK_VOLUME_FEATURE_MODE = "dlog"
    STOCK_TRADES_FEATURE_MODE = "dlog"

    if USE_STOCK_DATA:
        RESULTS_ROOT = STOCK_RESULTS_ROOT

    DATE_COL = "Date"
    TARGET_TRANSFORM = "none"          # {'none','log'}
    HAR_VARIANT = "standard"           # {'standard','semivariance'}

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

    RETRAIN_FREQS = ("yearly",)
    WINDOW_TYPES = ("expanding", "rolling")  # [REPL-SETTING] paper setting; for rk: WINDOW_TYPES = ("rolling",)
    HORIZONS = (1, 5, 22)  
    INITIAL_TRAIN_START_YEAR = 2015
    
    INITIAL_TRAIN_END_YEAR = 2019
    ROLLING_WINDOW_YEARS = 5
    if USE_STOCK_DATA:
        INITIAL_TRAIN_START_YEAR = 2015
        INITIAL_TRAIN_END_YEAR = 2019
        ROLLING_WINDOW_YEARS = 5

    CV_SPLITS = 5
    L1_RATIO_GRID = (0.10, 0.30, 0.50, 0.70, 0.90, 0.95, 1.00)
    STABILITY_MIN_FOLDS = 3

    K_REGIMES = 2
    TREND = "c"
    SWITCHING_TREND: bool | Sequence[bool] = True
    SWITCHING_VARIANCE = False
    MAXITER = 400
    DISP = False
    KEEP_PROBS_IN_DAILY = True

    ENABLE_LINEARITY_TEST = False
    LINEARITY_ALPHA = 0.10
    LINEARITY_BOOTSTRAP = 499
    LINEARITY_BOOTSTRAP_TYPE = "wild"
    LINEARITY_WILD_DIST = "rademacher"
    LINEARITY_RHO_GRID = tuple(np.round(np.arange(-0.7, 0.7001, 0.05), 2))
    LINEARITY_MAX_LAG = 5
    LINEARITY_DECISION_STAT = "sup"
    LINEARITY_FORCE_LINEAR_IF_NOT_REJECT = False
    LINEARITY_FALLBACK_TO_LINEAR_ON_MSHAR_FAILURE = True
    LINEARITY_RANDOM_STATE = 123
    VERBOSE_LINEARITY = False

    BASE_X_COMMON = None   # None -> defaults by HAR_VARIANT
    BASE_X_SWITCH = None   # None -> defaults by HAR_VARIANT

    MAX_WORKERS = 6
    THREADS_PER_PROC = 1

    SAVE_INPUT_SNAPSHOTS = True
    SNAPSHOT_SUBDIR = "input_data"
    AUX_FFILL = True
    AUX_BFILL = False

    qlike_scale = "level" if TARGET_TRANSFORM == "none" else "exp"

    paths = resolve_data_paths(base_dir=BASE_DIR, code_dir=CODE_DIR, data_dir=DATA_DIR, results_root=RESULTS_ROOT)
    if USE_STOCK_DATA:
        raw = stock_batch.load_selected_stock(
            load_taq_stock_merged_data,
            taq_data_dir=TAQ_DATA_DIR, stock_csv=STOCK_DATA_CSV, stock_symbol=STOCK_SYMBOL,
            taq_rv_col=TAQ_RV_COL, volare_volume_col=VOLARE_VOLUME_COL,
            volare_trades_col=VOLARE_TRADES_COL,
            main_csv=paths["main_csv"], news_csv=paths["news_csv"], ads_csv=paths["ads_csv"], ff_csv=paths["ff_csv"],
            t3m_csv=paths["t3m_csv"], ciss_csv=paths["ciss_csv"], t10y3m_csv=paths["t10y3m_csv"],
            epu_csv=paths["epu_csv"], gpr_csv=paths["gpr_csv"],
            date_col=DATE_COL, ffill_auxiliary=AUX_FFILL, bfill_auxiliary=AUX_BFILL,
        )
    else:
        raw = load_and_merge_raw_data(
            main_csv=paths["main_csv"], news_csv=paths["news_csv"], ads_csv=paths["ads_csv"], ff_csv=paths["ff_csv"],
            t3m_csv=paths["t3m_csv"], ciss_csv=paths["ciss_csv"], t10y3m_csv=paths["t10y3m_csv"],
            epu_csv=paths["epu_csv"], gpr_csv=paths["gpr_csv"],
            date_col=DATE_COL, ffill_auxiliary=AUX_FFILL, bfill_auxiliary=AUX_BFILL,
        )

    print(f"Merged raw data: n={len(raw)}, start={raw.index.min().date() if len(raw) else 'NA'}, end={raw.index.max().date() if len(raw) else 'NA'}")
    engineered = add_engineered_columns(raw)

    if SAVE_INPUT_SNAPSHOTS:
        snapshot_dir = model_symbol_dir(paths["results_root"], "MSHAR", STOCK_SYMBOL if USE_STOCK_DATA else "") / SNAPSHOT_SUBDIR
        save_dataframe_snapshot(raw, snapshot_dir / "merged_raw_data.csv")
        save_dataframe_snapshot(engineered, snapshot_dir / "merged_engineered_data.csv")
        save_merge_diagnostics(raw, snapshot_dir)
        with open(snapshot_dir / "merge_provenance.json", "w", encoding="utf-8") as fh:
            json.dump({
                "stock_symbol": STOCK_SYMBOL,
                "target_source": stock_batch.STOCK_SOURCE,
                "target_transform": "100*sqrt(rv5) in add_engineered_columns",
                "taq_source_file": raw.attrs.get("taq_source_file", ""),
                "taq_rv_column": raw.attrs.get("taq_rv_column", ""),
                "volare_source_file": STOCK_DATA_CSV,
                "volare_volume_column": raw.attrs.get("volare_volume_column", ""),
                "volare_trades_column": raw.attrs.get("volare_trades_column", ""),
                "predictor_data_dir": paths["data_dir"],
            }, fh, indent=2)
        print(f"Saved merged input snapshots to: {snapshot_dir}")
        print(f"Auxiliary fill settings: ffill={AUX_FFILL}, bfill={AUX_BFILL}")

    data_dict = prepare_msharx_datasets(
        engineered,
        horizons=HORIZONS,
        target_transform=TARGET_TRANSFORM,
        har_variant=HAR_VARIANT,
        extra_feature_specs=EXTRA_FEATURE_SPECS,
        dropna=True,
    )

    print("Prepared MSHAR-X datasets:")
    for h, df_h in data_dict.items():
        start_s = df_h.attrs.get("start_date", "NA")
        end_s = df_h.attrs.get("end_date", "NA")
        print(f"  h={h}: n={len(df_h)}, start={start_s}, end={end_s}")

    spec = MSHARXExperimentSpec(
        window_types=WINDOW_TYPES,
        retrain_freqs=RETRAIN_FREQS,
        horizons=HORIZONS,
        results_root=paths["results_root"],
        stock_symbol=STOCK_SYMBOL if USE_STOCK_DATA else "",
        initial_train_start_year=INITIAL_TRAIN_START_YEAR,
        initial_train_end_year=INITIAL_TRAIN_END_YEAR,
        rolling_window_years=ROLLING_WINDOW_YEARS,
        cv_splits=CV_SPLITS,
        l1_ratio_grid=L1_RATIO_GRID,
        stability_min_folds=STABILITY_MIN_FOLDS,
        target_transform=TARGET_TRANSFORM,
        har_variant=HAR_VARIANT,
        k_regimes=K_REGIMES,
        trend=TREND,
        switching_variance=SWITCHING_VARIANCE,
        switching_trend=SWITCHING_TREND if isinstance(SWITCHING_TREND, tuple) else SWITCHING_TREND,
        maxiter=MAXITER,
        disp=DISP,
        keep_probs_in_daily=KEEP_PROBS_IN_DAILY,
        enable_linearity_test=ENABLE_LINEARITY_TEST,
        linearity_alpha=LINEARITY_ALPHA,
        linearity_bootstrap=LINEARITY_BOOTSTRAP,
        linearity_bootstrap_type=LINEARITY_BOOTSTRAP_TYPE,
        linearity_wild_dist=LINEARITY_WILD_DIST,
        linearity_rho_grid=LINEARITY_RHO_GRID,
        linearity_max_lag=LINEARITY_MAX_LAG,
        linearity_decision_stat=LINEARITY_DECISION_STAT,
        linearity_force_linear_if_not_reject=LINEARITY_FORCE_LINEAR_IF_NOT_REJECT,
        linearity_fallback_to_linear_on_mshar_failure=LINEARITY_FALLBACK_TO_LINEAR_ON_MSHAR_FAILURE,
        linearity_random_state=LINEARITY_RANDOM_STATE,
    )

    master = run_msharx_experiment_grid_parallel(
        data_dict=data_dict,
        spec=spec,
        qlike_scale=qlike_scale,
        base_x_common=BASE_X_COMMON,
        base_x_switch=BASE_X_SWITCH,
        max_workers=MAX_WORKERS,
        threads_per_proc=THREADS_PER_PROC,
        verbose_linearity=VERBOSE_LINEARITY,
    )
    print("\nMASTER SUMMARY")
    print(master)
    stock_out_dir = model_symbol_dir(paths["results_root"], "MSHAR", STOCK_SYMBOL if USE_STOCK_DATA else "")
    failures_path = stock_out_dir / "MSHAR_failures.csv"
    failures = pd.read_csv(failures_path) if failures_path.exists() else pd.DataFrame()
    return {
        "stock_symbol": STOCK_SYMBOL,
        "master": master,
        "failures": failures,
        "stock_out_dir": str(stock_out_dir),
        "master_summary_path": str(stock_out_dir / "MSHAR_master_summary.csv"),
        "failures_path": str(failures_path) if failures_path.exists() else "",
    }



# ============================================================
# 9) Batch driver over the 40-stock VOLARE universe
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
        raise ValueError("No stock symbols supplied. Edit STOCK_SYMBOLS or set MSHAR_STOCK_SYMBOLS.")
    return out


def main() -> None:
    """Run MSHAR-X sequentially for a list of stocks.

    Environment overrides:
      - MSHAR_STOCK_SYMBOLS: comma-separated ticker list, e.g. AAPL,MSFT,NVDA
      - MSHAR_SKIP_COMPLETED=1: skip a stock if its master summary already exists
      - MSHAR_CONTINUE_ON_FAILURE=0: stop at the first stock-level failure
    """
    try:
        mp.freeze_support()
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    env_symbols = os.environ.get("MSHAR_STOCK_SYMBOLS", "").strip()
    STOCK_SYMBOLS = stock_batch.selected_tickers(env_symbols or None)

    CONTINUE_ON_STOCK_FAILURE = str(os.environ.get("MSHAR_CONTINUE_ON_FAILURE", "1")).strip().lower() not in {"0", "false", "no"}
    SKIP_COMPLETED_STOCKS = str(os.environ.get("MSHAR_SKIP_COMPLETED", "0")).strip().lower() in {"1", "true", "yes"}

    STOCK_RESULTS_ROOT = Path(os.environ.get("MSHAR_STOCK_RESULTS_ROOT", str(stock_batch.RESULTS_DIR)))
    BATCH_LOG_DIR = STOCK_RESULTS_ROOT / "MSHAR" / "_batch_logs"
    BATCH_LOG_DIR.mkdir(parents=True, exist_ok=True)
    BATCH_STATUS_CSV = BATCH_LOG_DIR / "MSHAR_X_stock_batch_status.csv"
    BATCH_MASTER_CSV = BATCH_LOG_DIR / "MSHAR_X_stock_batch_master_summary.csv"
    BATCH_FAILURES_CSV = BATCH_LOG_DIR / "MSHAR_X_stock_batch_failures.csv"

    batch_status_rows: List[Dict[str, Any]] = []
    batch_master_rows: List[Dict[str, Any]] = []
    batch_failure_rows: List[Dict[str, Any]] = []

    def _write_batch_logs() -> None:
        pd.DataFrame(batch_status_rows).to_csv(BATCH_STATUS_CSV, index=False)
        pd.DataFrame(batch_master_rows).to_csv(BATCH_MASTER_CSV, index=False)
        pd.DataFrame(batch_failure_rows).to_csv(BATCH_FAILURES_CSV, index=False)

    print("=" * 90)
    print("MSHAR-X stock batch run")
    print(f"Stocks to run ({len(STOCK_SYMBOLS)}): {', '.join(STOCK_SYMBOLS)}")
    print(f"Batch log dir: {BATCH_LOG_DIR}")
    print(f"Skip completed stocks: {SKIP_COMPLETED_STOCKS}")
    print("=" * 90)

    for i, stock_symbol in enumerate(STOCK_SYMBOLS, start=1):
        started_at = pd.Timestamp.now().isoformat()
        stock_root = STOCK_RESULTS_ROOT / "MSHAR" / stock_symbol
        stock_master_path = stock_root / "MSHAR_master_summary.csv"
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
                "failures_path": str(stock_root / "MSHAR_failures.csv") if n_failed else "",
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
    print("MSHAR-X stock batch finished")
    print(f"Successful/skipped stocks: {n_ok}; failed stocks: {n_fail}; total: {len(STOCK_SYMBOLS)}")
    print(f"Batch status: {BATCH_STATUS_CSV}")
    print(f"Batch master: {BATCH_MASTER_CSV}")
    print(f"Batch failures: {BATCH_FAILURES_CSV}")
    print("=" * 90)


if __name__ == "__main__":
    main()
