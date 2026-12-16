#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
LSTM_ATTN_X_parallel.py

Torch LSTM+Attention RV forecasting script with additional predictors and two predictor-set modes:
  - screened: use the same HAR-X Elastic-Net screened predictors for the matching
              window / retraining period / horizon / target transform / HAR variant
  - full:     use the full candidate predictor set (excluding z_* helper variables)

Key features
------------
- Ticker-specific TAQ or VOLARE rv5 target with common predictors and matching VOLARE activity
- Self-contained loaders; no stocks_volare_support.py dependency
- Standard or semivariance base block
- Target choices: none (100*sqrt(rv)) or log (log(100*sqrt(rv)))
- Early stopping + dropout + L2 regularization
- Optional LSTM hyperparameter tuning by time-series CV
- Yearly or quarterly re-estimation/testing
- Expanding or rolling-by-years windows
- Parallel execution across (window_type, retrain_freq, horizon) and optional inner period parallelism
- Clean outputs under: Results-X\LSTM_ATTN\...

Saved outputs include daily, period, overall, LSTM+Attention CV diagnostics, HAR-EN selection files,
attention-weight diagnostics, and input data snapshots.
"""
from __future__ import annotations

import stock_batch_settings as stock_batch
import json
import math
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

import torch
from torch import nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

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
    try:
        torch.set_num_threads(n)
    except Exception:
        pass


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
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device: str = "auto") -> torch.device:
    if device == "cpu":
        return torch.device("cpu")
    if device == "cuda":
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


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
# 1) Data loading / merging (same architecture as HAR-X)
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
    for path, expected in aux_files:
        aux = _read_csv_with_date_index(path, date_col=date_col)
        miss = [c for c in expected if c not in aux.columns]
        if miss:
            raise ValueError(f"{path} is missing required columns: {miss}")
        aux = aux[expected].copy()
        for c in expected:
            aux[c] = pd.to_numeric(aux[c], errors="coerce")
        out = out.join(aux, how="left")

    out = out.sort_index()
    aux_cols = ["NewsSInd", "ADS", "Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF",
                "T3M", "CISS", "T10Y3M", "EPU", "GPR_AI"]
    present = [c for c in aux_cols if c in out.columns]
    if ffill_auxiliary and present:
        out[present] = out[present].ffill()
    if bfill_auxiliary and present:
        out[present] = out[present].bfill()
    return out


def _first_present_column(df: pd.DataFrame, candidates: Sequence[str], label: str) -> str:
    """Find a column case-insensitively, allowing an explicit preferred name."""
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
    *, taq_data_dir: Union[str, Path], stock_symbol: str, rv_col: str = "rv5",
) -> pd.DataFrame:
    """Load one ticker's TAQ RV file and return a unique Date-indexed rv series."""
    symbol = str(stock_symbol).strip().upper()
    path = stock_batch.taq_files(taq_data_dir)[symbol]
    raw = pd.read_csv(path)
    if raw.empty:
        raise ValueError(f"TAQ file is empty: {path}")
    actual_date = _first_present_column(
        raw, ["Date", "date", "Unnamed: 0", str(raw.columns[0])], "TAQ date column",
    )
    actual_rv = _first_present_column(raw, [rv_col, "rv5"], "TAQ five-minute RV column")
    dates = _parse_mixed_date_series(raw[actual_date])
    values = pd.to_numeric(raw[actual_rv], errors="coerce")
    out = pd.DataFrame({"rv": values.to_numpy()}, index=pd.DatetimeIndex(dates, name="Date"))
    out = out.loc[~out.index.isna()].sort_index()
    out = out.loc[np.isfinite(out["rv"]) & (out["rv"] >= 0.0)]
    if out.index.has_duplicates:
        out = out.groupby(level=0).last().sort_index()
    if out.empty:
        raise ValueError(f"No valid nonnegative {actual_rv} observations found in {path}")
    out.attrs["source_file"] = str(path)
    out.attrs["source_column"] = str(actual_rv)
    return out


def load_volare_activity(
    *, stock_csv: Union[str, Path], stock_symbol: str, date_col: str = "Date",
    symbol_col: str = "symbol", volume_col: str = "", trades_col: str = "",
) -> pd.DataFrame:
    """Load volume and number of trades for one ticker from the VOLARE panel."""
    raw = pd.read_csv(stock_csv)
    actual_date = _first_present_column(raw, [date_col, "Date", "date"], "VOLARE date column")
    actual_symbol = _first_present_column(
        raw, [symbol_col, "symbol", "ticker", "Symbol"], "VOLARE ticker column",
    )
    actual_volume = _first_present_column(
        raw, [volume_col, "volume", "Volume", "total_volume", "totalvolume", "totalvol", "vol"],
        "VOLARE volume column",
    )
    actual_trades = _first_present_column(
        raw, [trades_col, "ntrades", "numtrades", "num_trades", "n_trades",
              "number_of_trades", "trades", "nobs", "N"],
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
    *, taq_data_dir: Union[str, Path], stock_csv: Union[str, Path], stock_symbol: str,
    taq_rv_col: str, volare_volume_col: str, volare_trades_col: str,
    main_csv: str, news_csv: str, ads_csv: str, ff_csv: str, t3m_csv: str,
    ciss_csv: str, t10y3m_csv: str, epu_csv: str, gpr_csv: str,
    date_col: str = "Date", ffill_auxiliary: bool = True, bfill_auxiliary: bool = False,
) -> pd.DataFrame:
    """Merge TAQ rv5 target, common daily predictors, and ticker-level VOLARE activity."""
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
    predictor_only = predictors.drop(columns=["rv"], errors="ignore")
    out = taq.join(predictor_only, how="left").join(activity, how="left").sort_index()

    # Compatibility placeholders only: TAQ files do not provide realized semivariances.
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
    specs: Sequence[Any], *, volume_mode: str = "dlog", trades_mode: str = "dlog",
) -> List[Any]:
    """Append ticker activity transformations to the common predictor list."""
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


def prepare_lstmx_datasets(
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
    # Exclude any z_* helper columns from the candidate pool by default.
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
# 4) LSTM model / tuning
# ============================================================

@dataclass
class TorchLSTMAttnConfig:
    seq_len: int = 22
    hidden_size: int = 64
    dropout: float = 0.10
    attn_size: int = 32
    attn_use_last: int = 1
    save_attn_yearly_mean: bool = True
    attn_topk: int = 5
    learning_rate: float = 1e-3
    batch_size: int = 128
    epochs: int = 200
    weight_decay: float = 1e-4
    l1_lambda: float = 0.0
    early_stopping: bool = True
    patience: int = 15
    min_delta: float = 0.0
    train_loss: str = "mse"
    huber_delta: float = 1.0


class AdditiveAttention(nn.Module):
    def __init__(self, hidden_size: int, attn_size: int, dropout: float = 0.0):
        super().__init__()
        self.proj = nn.Linear(int(hidden_size), int(attn_size), bias=True)
        self.v = nn.Linear(int(attn_size), 1, bias=False)
        self.drop = nn.Dropout(p=float(dropout)) if float(dropout) > 0 else nn.Identity()

    def forward(self, H: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        Z = torch.tanh(self.proj(H))
        Z = self.drop(Z)
        scores = self.v(Z).squeeze(-1)
        w = torch.softmax(scores, dim=1)
        context = torch.sum(H * w.unsqueeze(-1), dim=1)
        return context, w


class LSTMAttention1Layer(nn.Module):
    def __init__(self, input_dim: int, cfg: TorchLSTMAttnConfig):
        super().__init__()
        self.cfg = cfg
        self.lstm = nn.LSTM(input_size=int(input_dim), hidden_size=int(cfg.hidden_size), num_layers=1, batch_first=True)
        self.drop_h = nn.Dropout(p=float(cfg.dropout)) if float(cfg.dropout) > 0 else nn.Identity()
        self.attn = AdditiveAttention(hidden_size=int(cfg.hidden_size), attn_size=int(cfg.attn_size), dropout=float(cfg.dropout))
        out_dim = int(cfg.hidden_size) * (2 if int(cfg.attn_use_last) == 1 else 1)
        self.fc = nn.Linear(out_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        yhat, _ = self.forward_with_attn(x)
        return yhat

    def forward_with_attn(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        H, _ = self.lstm(x)
        H = self.drop_h(H)
        context, w = self.attn(H)
        if int(self.cfg.attn_use_last) == 1:
            last = H[:, -1, :]
            feat = torch.cat([context, last], dim=1)
        else:
            feat = context
        yhat = self.fc(feat)
        return yhat, w


def _make_train_loss(cfg: TorchLSTMAttnConfig) -> nn.Module:
    name = cfg.train_loss.lower()
    if name == "mse":
        return nn.MSELoss()
    if name == "mae":
        return nn.L1Loss()
    if name == "huber":
        return nn.SmoothL1Loss(beta=float(cfg.huber_delta))
    raise ValueError("train_loss must be one of {'mse','mae','huber'}")


def build_train_sequences(X: np.ndarray, y: np.ndarray, *, seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
    seq_len = int(seq_len)
    if len(X) < seq_len:
        return np.empty((0, seq_len, X.shape[1]), dtype=np.float32), np.empty((0,), dtype=np.float32)
    xs = [X[i - seq_len + 1:i + 1] for i in range(seq_len - 1, len(X))]
    ys = y[seq_len - 1:]
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def build_test_sequences_with_bridge(X_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray, *, seq_len: int, bridge_test: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    seq_len = int(seq_len)
    if len(X_test) == 0:
        return np.empty((0, seq_len, X_train.shape[1] if len(X_train) else X_test.shape[1]), dtype=np.float32), np.empty((0,), dtype=np.float32)
    if seq_len <= 1:
        return X_test.reshape(len(X_test), 1, X_test.shape[1]).astype(np.float32), np.asarray(y_test, dtype=np.float32)
    if bridge_test:
        if len(X_train) == 0:
            return np.empty((0, seq_len, X_test.shape[1]), dtype=np.float32), np.empty((0,), dtype=np.float32)
        prefix = X_train[-(seq_len - 1):]
        if len(prefix) < seq_len - 1:
            pad = np.repeat(X_train[:1], repeats=(seq_len - 1 - len(prefix)), axis=0)
            prefix = np.vstack([pad, prefix])
        Xfull = np.vstack([prefix, X_test])
        xs = [Xfull[i:i + seq_len] for i in range(len(X_test))]
        return np.asarray(xs, dtype=np.float32), np.asarray(y_test, dtype=np.float32)
    if len(X_test) < seq_len:
        return np.empty((0, seq_len, X_test.shape[1]), dtype=np.float32), np.empty((0,), dtype=np.float32)
    xs = [X_test[i - seq_len + 1:i + 1] for i in range(seq_len - 1, len(X_test))]
    ys = y_test[seq_len - 1:]
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def _attn_topk_pairs(w_mean: np.ndarray, k: int) -> List[Tuple[int, float]]:
    if w_mean is None:
        return []
    w = np.asarray(w_mean, dtype=float).ravel()
    if w.size == 0:
        return []
    k = max(1, min(int(k), w.size))
    idx = np.argsort(-w)[:k]
    return [(int(i), float(w[i])) for i in idx]


def _fit_torch_model(X_train_seq: np.ndarray, y_train_seq: np.ndarray, X_val_seq: np.ndarray, y_val_seq: np.ndarray,
                     *, cfg: TorchLSTMAttnConfig, seed: int, device: torch.device) -> Dict[str, Any]:
    set_global_seed(seed)
    Xtr = torch.tensor(X_train_seq, dtype=torch.float32)
    ytr = torch.tensor(y_train_seq.reshape(-1, 1), dtype=torch.float32)
    Xva = torch.tensor(X_val_seq, dtype=torch.float32)
    yva = torch.tensor(y_val_seq.reshape(-1, 1), dtype=torch.float32)
    train_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=int(cfg.batch_size), shuffle=False, drop_last=False)
    model = LSTMAttention1Layer(input_dim=X_train_seq.shape[2], cfg=cfg).to(device)
    crit = _make_train_loss(cfg)
    opt = optim.Adam(model.parameters(), lr=float(cfg.learning_rate), weight_decay=float(cfg.weight_decay))

    best_val = np.inf
    best_state = None
    best_epoch = 0
    bad_epochs = 0
    train_path: List[float] = []
    val_path: List[float] = []

    for _epoch in range(int(cfg.epochs)):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            pred = model(xb)
            loss = crit(pred, yb)
            if float(cfg.l1_lambda) > 0.0:
                l1 = 0.0
                for p in model.parameters():
                    l1 = l1 + p.abs().sum()
                loss = loss + float(cfg.l1_lambda) * l1
            loss.backward()
            opt.step()
            train_losses.append(loss.detach().cpu().item())
        model.eval()
        with torch.no_grad():
            pred_va = model(Xva.to(device))
            val_loss = crit(pred_va, yva.to(device)).detach().cpu().item()
        train_loss = float(np.mean(train_losses)) if train_losses else float("nan")
        train_path.append(train_loss)
        val_path.append(float(val_loss))
        improved = (best_val - val_loss) > float(cfg.min_delta)
        if improved:
            best_val = float(val_loss)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = int(len(train_path))
            bad_epochs = 0
        else:
            bad_epochs += 1
        if bool(cfg.early_stopping) and bad_epochs >= int(cfg.patience):
            break

    n_epochs_ran = int(len(train_path))
    train_loss_final = float(train_path[-1]) if train_path else np.nan
    val_loss_final = float(val_path[-1]) if val_path else np.nan
    early_stop_triggered = bool(bool(cfg.early_stopping) and n_epochs_ran < int(cfg.epochs))
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        yhat_val_best = model(Xva.to(device)).detach().cpu().numpy().ravel()

    return {
        "n_epochs_ran": n_epochs_ran,
        "best_epoch": int(best_epoch) if best_epoch else int(n_epochs_ran),
        "early_stop_triggered": early_stop_triggered,
        "train_loss_best": float(train_path[best_epoch - 1]) if best_epoch and len(train_path) >= best_epoch else np.nan,
        "val_loss_best": float(best_val) if np.isfinite(best_val) else val_loss_final,
        "train_loss_final": train_loss_final,
        "val_loss_final": val_loss_final,
        "val_gap_final_minus_best": float(val_loss_final - best_val) if np.isfinite(best_val) else np.nan,
        "train_loss_path": [float(x) for x in train_path],
        "val_loss_path": [float(x) for x in val_path],
        "val_mse_best": float(np.mean((y_val_seq - yhat_val_best) ** 2)),
        "val_mae_best": float(np.mean(np.abs(y_val_seq - yhat_val_best))),
        "model": model,
    }


def qlike_mean(y_true: np.ndarray, y_hat: np.ndarray, *, qlike_scale: str = "auto", eps: float = 1e-12) -> float:
    yt = pd.Series(y_true).astype(float)
    yh = pd.Series(y_hat).astype(float)
    if qlike_scale == "exp":
        yt = np.exp(yt)
        yh = np.exp(yh)
    elif qlike_scale == "auto":
        if (yt <= 0).any():
            yt = np.exp(yt)
            yh = np.exp(yh)
    yt = yt.abs().clip(lower=eps)
    yh = yh.abs().clip(lower=eps)
    return float((np.log(yh) + yt / yh).mean())


def time_series_cv_score(X: np.ndarray, y: np.ndarray, *, cfg: TorchLSTMAttnConfig, n_splits: int = 5, seed: int = 1,
                         tune_objective: str = "mse", qlike_scale: str = "level", eps: float = 1e-12,
                         min_train_size: int = 250, device: torch.device = torch.device("cpu"), bridge_test: bool = True) -> Dict[str, Any]:
    tscv = TimeSeriesSplit(n_splits=int(n_splits))
    fold_scores: List[float] = []
    seq_len = int(cfg.seq_len)
    for tr_idx, va_idx in tscv.split(X):
        if len(tr_idx) < max(int(min_train_size), seq_len + 5):
            continue
        Xtr_raw, ytr_raw = X[tr_idx], y[tr_idx]
        Xva_raw, yva_raw = X[va_idx], y[va_idx]
        Xtr_seq, ytr_seq = build_train_sequences(Xtr_raw, ytr_raw, seq_len=seq_len)
        Xva_seq, yva_seq2 = build_test_sequences_with_bridge(Xtr_raw, Xva_raw, yva_raw, seq_len=seq_len, bridge_test=bridge_test)
        if len(Xtr_seq) == 0 or len(Xva_seq) == 0:
            continue
        fit = _fit_torch_model(Xtr_seq, ytr_seq, Xva_seq, yva_seq2, cfg=cfg, seed=int(seed), device=device)
        model = fit["model"]
        model.eval()
        with torch.no_grad():
            yhat = model(torch.tensor(Xva_seq, dtype=torch.float32).to(device)).detach().cpu().numpy().ravel()
        obj = str(tune_objective).lower()
        if obj == "mse":
            score = float(np.mean((yva_seq2 - yhat) ** 2))
        elif obj == "mae":
            score = float(np.mean(np.abs(yva_seq2 - yhat)))
        else:
            score = float(qlike_mean(yva_seq2, yhat, qlike_scale=qlike_scale, eps=eps))
        fold_scores.append(score)
        del model
        torch.cuda.empty_cache()
    return {"cv_score": float(np.mean(fold_scores)) if fold_scores else np.inf,
            "fold_scores": [float(s) for s in fold_scores]}


def grid_search_lstm(X: np.ndarray, y: np.ndarray, *, base_cfg: TorchLSTMAttnConfig, grid: Dict[str, Sequence[Any]],
                     cv_splits: int, cv_seed: int, tune_objective: str, qlike_scale: str, eps: float,
                     min_train_size: int, device: torch.device, bridge_test: bool = True) -> Tuple[TorchLSTMAttnConfig, pd.DataFrame]:
    from itertools import product
    grid = grid or {}
    keys = list(grid.keys())
    vals = [list(grid[k]) for k in keys]
    rows = []
    best_cfg = TorchLSTMAttnConfig(**asdict(base_cfg))
    best_score = np.inf
    if len(keys) == 0:
        return best_cfg, pd.DataFrame()
    for combo in product(*vals):
        cfg_dict = asdict(base_cfg)
        for k, v in zip(keys, combo):
            cfg_dict[k] = v
        cfg = TorchLSTMAttnConfig(**cfg_dict)
        res = time_series_cv_score(X, y, cfg=cfg, n_splits=int(cv_splits), seed=int(cv_seed),
                                   tune_objective=tune_objective, qlike_scale=qlike_scale, eps=eps,
                                   min_train_size=min_train_size, device=device, bridge_test=bridge_test)
        row = asdict(cfg)
        row.update({"cv_score": float(res["cv_score"]), "fold_scores": compact_json(res["fold_scores"])})
        rows.append(row)
        if float(res["cv_score"]) < float(best_score):
            best_score = float(res["cv_score"])
            best_cfg = cfg
    return best_cfg, pd.DataFrame(rows).sort_values("cv_score", ascending=True).reset_index(drop=True)


def _standardize_train_test(X_train: pd.DataFrame, X_test: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    scaler = StandardScaler(with_mean=True, with_std=True)
    Xtr = scaler.fit_transform(X_train.values)
    Xte = scaler.transform(X_test.values)
    meta = {"x_mean": scaler.mean_.tolist(), "x_scale": scaler.scale_.tolist()}
    return Xtr, Xte, meta


def fit_predict_multi_seed(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray, *, base_cfg: TorchLSTMAttnConfig,
                           seeds: Sequence[int], val_frac: float, min_val_size: int, device: torch.device,
                           bridge_test: bool = True, return_models: bool = False) -> Dict[str, Any]:
    n = len(y_train)
    seq_len = int(base_cfg.seq_len)
    n_val = max(int(math.ceil(float(val_frac) * n)), int(min_val_size))
    n_val = min(max(n_val, 1), max(n - 1, 1))
    split = max(n - n_val, 1)
    preds = []
    diag_rows = []
    models = []
    attn_means: List[np.ndarray] = []

    Xtr_raw, ytr_raw = X_train[:split], y_train[:split]
    Xval_raw, yval_raw = X_train[split:], y_train[split:]
    Xtr_seq, ytr_seq = build_train_sequences(Xtr_raw, ytr_raw, seq_len=seq_len)
    Xval_seq, yval_seq = build_test_sequences_with_bridge(Xtr_raw, Xval_raw, yval_raw, seq_len=seq_len, bridge_test=True)
    Xtest_seq, ytest_seq = build_test_sequences_with_bridge(X_train, X_test, y_test, seq_len=seq_len, bridge_test=bridge_test)
    if len(Xtr_seq) == 0 or len(Xval_seq) == 0 or len(Xtest_seq) == 0:
        raise ValueError(f"Insufficient sequence data for LSTM-ATTN fit/predict (seq_len={seq_len}).")

    for seed in seeds:
        fit = _fit_torch_model(Xtr_seq, ytr_seq, Xval_seq, yval_seq, cfg=base_cfg, seed=int(seed), device=device)
        model = fit.pop("model")
        model.eval()
        with torch.no_grad():
            xt = torch.tensor(Xtest_seq, dtype=torch.float32).to(device)
            yhat_test = model(xt).detach().cpu().numpy().ravel()
            try:
                _yhat_tmp, w_te = model.forward_with_attn(xt)
                w_mean = w_te.detach().cpu().numpy().mean(axis=0)
                attn_means.append(w_mean)
            except Exception:
                pass
        preds.append(yhat_test)
        diag = dict(fit)
        diag["seed"] = int(seed)
        diag_rows.append(diag)
        models.append(model)
    yhat = np.mean(np.vstack(preds), axis=0)
    out = {"y_hat": yhat, "diag_rows": diag_rows, "n_train_raw": int(n), "n_train_fit": int(split), "n_val": int(n_val),
           "y_test_seq": ytest_seq, "X_test_seq": Xtest_seq, "X_train_seq": Xtr_seq}
    if bool(base_cfg.save_attn_yearly_mean) and len(attn_means) > 0:
        attn_year_mean = np.mean(np.vstack(attn_means), axis=0)
        out["attn_year_mean"] = attn_year_mean
        out["attn_topk"] = _attn_topk_pairs(attn_year_mean, int(base_cfg.attn_topk))
    if return_models:
        out["models"] = models
    else:
        for model in models:
            del model
        torch.cuda.empty_cache()
    return out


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
                   best_cfg=("best_cfg", "first"), message=("message", "first")))
    overall = pd.DataFrame([{
        "MSFE": float(daily["se"].mean()),
        "MAE": float(daily["ae"].mean()),
        "QLIKE": float(daily["qlike"].mean()),
        "N": int(len(daily)),
    }])
    return period, overall


def build_lstm_earlystop_summary(diag_df: pd.DataFrame) -> pd.DataFrame:
    if diag_df is None or len(diag_df) == 0:
        return pd.DataFrame()
    group_cols = [c for c in [
        "window_type", "retrain_freq", "horizon", "predictor_set_mode", "target_transform", "har_variant"
    ] if c in diag_df.columns]
    rows: List[Dict[str, Any]] = []
    for keys, g in diag_df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: val for col, val in zip(group_cols, keys)}
        row["n_fits"] = int(len(g))
        if "early_stop_triggered" in g.columns:
            row["pct_early_stopped"] = 100.0 * float(pd.to_numeric(g["early_stop_triggered"], errors="coerce").mean())
        for col in ["n_epochs_ran", "best_epoch", "train_loss_best", "train_loss_final", "val_loss_best", "val_loss_final", "val_gap_final_minus_best", "val_mse_best", "val_mae_best"]:
            if col in g.columns:
                s = pd.to_numeric(g[col], errors="coerce")
                row[f"mean_{col}"] = float(s.mean())
                row[f"median_{col}"] = float(s.median())
                row[f"std_{col}"] = float(s.std(ddof=1)) if s.notna().sum() > 1 else np.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    return out.sort_values(group_cols).reset_index(drop=True) if len(out) else out


def build_epoch_history_rows(diag_rows: Sequence[Dict[str, Any]], *, test_period: str, test_year: int, meta: Dict[str, Any],
                             best_cfg: TorchLSTMAttnConfig, horizon: int, predictor_set_mode: str,
                             target_transform: str, har_variant: str, epoch_history_mode: str = "key") -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    mode = str(epoch_history_mode).lower()
    for d in diag_rows:
        tr = list(map(float, d.get("train_loss_path", [])))
        va = list(map(float, d.get("val_loss_path", [])))
        if mode == "none":
            continue
        if mode == "key":
            key_epochs = sorted({1, len(tr), int(d.get("best_epoch", 1))})
        else:
            key_epochs = list(range(1, len(tr) + 1))
        for ep in key_epochs:
            if ep < 1 or ep > len(tr):
                continue
            rows.append({
                "window_type": str(meta.get("window_type", "")), "retrain_freq": str(meta.get("retrain_freq", "")),
                "horizon": int(horizon), "test_period": str(test_period), "test_year": int(test_year),
                "train_start_year": int(meta.get("train_start_year", np.nan)), "train_end_year": int(meta.get("train_end_year", np.nan)),
                "seed": int(d.get("seed", -1)), "epoch": int(ep),
                "train_loss": float(tr[ep - 1]), "val_loss": float(va[ep - 1]) if ep <= len(va) else np.nan,
                "best_epoch": int(d.get("best_epoch", 0)), "seq_len": int(best_cfg.seq_len), "hidden_size": int(best_cfg.hidden_size),
                "dropout": float(best_cfg.dropout), "learning_rate": float(best_cfg.learning_rate),
                "batch_size": int(best_cfg.batch_size), "weight_decay": float(best_cfg.weight_decay),
                "l1_lambda": float(best_cfg.l1_lambda), "predictor_set_mode": str(predictor_set_mode),
                "target_transform": str(target_transform), "har_variant": str(har_variant),
            })
    return rows
    for sf in diag_rows:
        trp = list(sf.get("train_loss_path", []))
        vap = list(sf.get("val_loss_path", []))
        n_ep = max(len(trp), len(vap))
        if n_ep <= 0:
            continue
        if mode == "all":
            keep = set(range(1, n_ep + 1))
        else:
            keep = {1, int(sf.get("best_epoch", 1)), int(sf.get("n_epochs_ran", n_ep))}
            if n_ep >= 2:
                keep.add(max(1, n_ep // 2))
        for ep in sorted(k for k in keep if 1 <= k <= n_ep):
            rows.append({
                "window_type": str(meta["window_type"]),
                "retrain_freq": str(meta.get("retrain_freq", "")),
                "horizon": int(horizon),
                "test_period": str(test_period),
                "test_year": int(test_year),
                "train_start_year": int(meta["train_start_year"]),
                "train_end_year": int(meta["train_end_year"]),
                "seed": int(sf.get("seed", -1)),
                "epoch": int(ep),
                "train_loss": float(trp[ep - 1]) if ep - 1 < len(trp) else np.nan,
                "val_loss": float(vap[ep - 1]) if ep - 1 < len(vap) else np.nan,
                "is_best_epoch": int(ep == int(sf.get("best_epoch", -999))),
                "is_final_epoch": int(ep == int(sf.get("n_epochs_ran", -999))),
                "seq_len": int(best_cfg.seq_len),
                "hidden_size": int(best_cfg.hidden_size),
                "attn_size": int(best_cfg.attn_size),
                "attn_use_last": int(best_cfg.attn_use_last),
                "dropout": float(best_cfg.dropout),
                "learning_rate": float(best_cfg.learning_rate),
                "batch_size": int(best_cfg.batch_size),
                "weight_decay": float(best_cfg.weight_decay),
                "predictor_set_mode": str(predictor_set_mode),
                "target_transform": str(target_transform),
                "har_variant": str(har_variant),
            })
    return rows


def _models_predict_avg(models: Sequence[nn.Module], X_seq: np.ndarray, *, device: torch.device) -> np.ndarray:
    preds = []
    tens = torch.tensor(X_seq, dtype=torch.float32).to(device)
    for model in models:
        model.eval()
        with torch.no_grad():
            preds.append(model(tens).detach().cpu().numpy().ravel())
    return np.mean(np.vstack(preds), axis=0)


def _loss_mean_from_arrays(y_true: np.ndarray, y_hat: np.ndarray, *, metric: str, target_transform: str, eps: float = 1e-12) -> float:
    metric = str(metric).lower()
    if str(target_transform) == "log":
        y_true_eval = np.exp(np.asarray(y_true, dtype=float))
        y_hat_eval = np.exp(np.asarray(y_hat, dtype=float))
    else:
        y_true_eval = np.asarray(y_true, dtype=float)
        y_hat_eval = np.asarray(y_hat, dtype=float)
    if metric == "mse":
        return float(np.mean((y_true_eval - y_hat_eval) ** 2))
    if metric == "mae":
        return float(np.mean(np.abs(y_true_eval - y_hat_eval)))
    return float(qlike_mean(y_true_eval, y_hat_eval, qlike_scale="level", eps=eps))


def compute_permutation_importance(models: Sequence[nn.Module], X_train: np.ndarray, X_test: np.ndarray, y_true: np.ndarray,
                                   feature_names: Sequence[str], *, seq_len: int, bridge_test: bool, device: torch.device,
                                   metric: str, target_transform: str, n_repeats: int = 3, random_state: int = 123,
                                   eps: float = 1e-12, test_period: str = "") -> pd.DataFrame:
    rng = np.random.default_rng(int(random_state))
    X_seq = build_test_sequences_with_bridge(X_train, X_test, y_true, seq_len=seq_len, bridge_test=bridge_test)[0]
    baseline_pred = _models_predict_avg(models, X_seq, device=device)
    baseline_loss = _loss_mean_from_arrays(y_true, baseline_pred, metric=metric, target_transform=target_transform, eps=eps)
    rows = []
    for j, feat in enumerate(feature_names):
        deltas = []
        for _ in range(int(n_repeats)):
            Xp = np.array(X_test, copy=True)
            perm = rng.permutation(len(Xp))
            Xp[:, j] = Xp[perm, j]
            Xp_seq = build_test_sequences_with_bridge(X_train, Xp, y_true, seq_len=seq_len, bridge_test=bridge_test)[0]
            pred = _models_predict_avg(models, Xp_seq, device=device)
            loss = _loss_mean_from_arrays(y_true, pred, metric=metric, target_transform=target_transform, eps=eps)
            deltas.append(float(loss - baseline_loss))
        rows.append({
            "test_period": str(test_period), "feature": str(feat), "method": "permutation", "metric": str(metric),
            "importance_mean": float(np.mean(deltas)) if deltas else np.nan,
            "importance_std": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0,
            "n_repeats": int(n_repeats), "n_test": int(len(y_true)), "message": "",
        })
    return pd.DataFrame(rows)


def compute_shap_importance(models: Sequence[nn.Module], X_train: np.ndarray, X_test: np.ndarray, y_true: np.ndarray,
                            feature_names: Sequence[str], *, seq_len: int, bridge_test: bool,
                            max_background: int = 256, max_test: int = 256, random_state: int = 123,
                            test_period: str = "") -> pd.DataFrame:
    import shap
    rng = np.random.default_rng(int(random_state))
    Xtr_seq, _ = build_train_sequences(X_train, np.zeros(len(X_train)), seq_len=seq_len)
    Xte_seq, _ = build_test_sequences_with_bridge(X_train, X_test, y_true, seq_len=seq_len, bridge_test=bridge_test)
    if len(Xtr_seq) == 0 or len(Xte_seq) == 0:
        return pd.DataFrame()
    bg_idx = np.arange(len(Xtr_seq))
    if len(bg_idx) > int(max_background):
        bg_idx = rng.choice(bg_idx, size=int(max_background), replace=False)
    te_idx = np.arange(len(Xte_seq))
    if len(te_idx) > int(max_test):
        te_idx = rng.choice(te_idx, size=int(max_test), replace=False)
    import torch
    background = torch.tensor(Xtr_seq[bg_idx], dtype=torch.float32)
    test_tensor = torch.tensor(Xte_seq[te_idx], dtype=torch.float32)
    vals_accum = []
    for model in models:
        model.eval()
        explainer = shap.GradientExplainer(model, background)
        shap_vals = explainer.shap_values(test_tensor)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[0]
        arr = np.asarray(shap_vals)
        if arr.ndim == 4:
            arr = arr[..., 0]
        vals_accum.append(np.abs(arr))
    vals = np.mean(np.stack(vals_accum, axis=0), axis=0)
    if vals.ndim == 3:
        feat_imp = vals.mean(axis=(0,1))
    elif vals.ndim == 2:
        feat_imp = vals.mean(axis=0)
    else:
        feat_imp = np.asarray(vals).reshape(-1)[:len(feature_names)]
    rows = []
    for feat, imp in zip(feature_names, feat_imp):
        rows.append({
            "test_period": str(test_period), "feature": str(feat), "method": "shap", "metric": "abs_shap",
            "importance_mean": float(imp), "importance_std": np.nan,
            "n_repeats": 1, "n_test": int(len(te_idx)), "message": "",
        })
    return pd.DataFrame(rows)


def init_period_worker(ctx: Dict[str, Any]) -> None:
    global _LSTM_PERIOD_CTX
    _LSTM_PERIOD_CTX = ctx
    limit_all_threads(int(ctx.get("cfg", {}).get("torch_threads_per_proc", 1)))


def _run_single_period_core(data_h: pd.DataFrame, forced_cols: Sequence[str], all_extra_cols: Sequence[str],
                            job: Dict[str, Any], cfg: Dict[str, Any], ts: pd.Timestamp,
                            *, pre_tuned_cfg: Optional[TorchLSTMAttnConfig] = None) -> Optional[Dict[str, Any]]:
    h = int(job["horizon"])
    device = get_device(str(cfg["device"]))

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
    lstm_cv_rows: List[Dict[str, Any]] = []
    diag_origin_rows: List[Dict[str, Any]] = []
    epoch_hist_rows: List[Dict[str, Any]] = []
    feature_importance_rows: List[Dict[str, Any]] = []
    attn_rows: List[Dict[str, Any]] = []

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
            "alpha": float(bundle.alpha_), "l1_ratio": float(bundle.l1_ratio_), "gap": int(bundle.gap),
            "cv_splits": int(bundle.n_splits), "n_forced": int(len(bundle.forced_cols)),
            "n_extra_candidates": int(len(bundle.extra_cols)), "n_nonzero_full": int(len(bundle.nonzero_extra_cols_full)),
            "n_selected": int(len(bundle.selected_extra_cols)),
        })
        for feat in bundle.extra_cols:
            fold_rows.append({"test_period": meta["test_period"], "feature": feat,
                              "selection_count": int(bundle.fold_selection_counts.get(feat, 0)),
                              "selected_full_refit": int(feat in bundle.nonzero_extra_cols_full),
                              "selected_final": int(feat in bundle.selected_extra_cols)})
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

    best_cfg = TorchLSTMAttnConfig(**asdict(cfg["base_cfg"]))
    cv_screen = None
    tuned_here = False
    if bool(cfg["tune"]):
        if pre_tuned_cfg is not None:
            best_cfg = TorchLSTMAttnConfig(**asdict(pre_tuned_cfg))
        else:
            best_cfg, cv_screen = grid_search_lstm(
                Xtr, y_train, base_cfg=cfg["base_cfg"], grid=cfg["grid"], cv_splits=int(cfg["cv_splits"]),
                cv_seed=int(cfg["cv_seed"]), tune_objective=str(cfg["tune_objective"]),
                qlike_scale=("exp" if str(cfg["target_transform"]) == "log" else "level"),
                eps=float(cfg["eps"]), min_train_size=int(cfg["min_obs_train"]), device=device,
                bridge_test=bool(cfg.get("bridge_test", True)),
            )
            tuned_here = True
            if cv_screen is not None and len(cv_screen) > 0:
                for _, row in cv_screen.iterrows():
                    rr = row.to_dict()
                    rr.update({"test_period": meta["test_period"]})
                    lstm_cv_rows.append(rr)

    need_feature_importance = bool(str(cfg.get("feature_importance_method", "none")).lower() != "none")
    fit = fit_predict_multi_seed(Xtr, y_train, Xte, y_test, base_cfg=best_cfg, seeds=cfg["seeds"],
                                 val_frac=float(cfg["val_frac"]), min_val_size=int(cfg["min_val_size"]), device=device,
                                 bridge_test=bool(cfg.get("bridge_test", True)), return_models=need_feature_importance)
    yhat = fit["y_hat"]
    y_test_seq = fit["y_test_seq"]
    test_index = test_est.index
    if len(y_test_seq) != len(test_index):
        if bool(cfg.get("bridge_test", True)):
            raise ValueError("LSTM-ATTN bridge_test produced mismatched test prediction length.")
        test_index = test_index[int(best_cfg.seq_len) - 1:]

    for sf in fit.get("diag_rows", []):
        diag_origin_rows.append({
            "window_type": str(meta["window_type"]), "retrain_freq": str(job["retrain_freq"]), "horizon": int(h),
            "test_period": str(meta["test_period"]), "test_year": int(meta["test_year"]),
            "train_start_year": int(meta["train_start_year"]), "train_end_year": int(meta["train_end_year"]),
            "seed": int(sf.get("seed", -1)), "seq_len": int(best_cfg.seq_len), "hidden_size": int(best_cfg.hidden_size),
            "attn_size": int(best_cfg.attn_size), "attn_use_last": int(best_cfg.attn_use_last),
            "dropout": float(best_cfg.dropout), "learning_rate": float(best_cfg.learning_rate), "batch_size": int(best_cfg.batch_size),
            "weight_decay": float(best_cfg.weight_decay), "l1_lambda": float(best_cfg.l1_lambda),
            "early_stop_triggered": bool(sf.get("early_stop_triggered", False)), "n_epochs_ran": int(sf.get("n_epochs_ran", 0)),
            "best_epoch": int(sf.get("best_epoch", 0)), "train_loss_best": float(sf.get("train_loss_best", np.nan)),
            "val_loss_best": float(sf.get("val_loss_best", np.nan)), "train_loss_final": float(sf.get("train_loss_final", np.nan)),
            "val_loss_final": float(sf.get("val_loss_final", np.nan)), "val_gap_final_minus_best": float(sf.get("val_gap_final_minus_best", np.nan)),
            "val_mse_best": float(sf.get("val_mse_best", np.nan)), "val_mae_best": float(sf.get("val_mae_best", np.nan)),
            "predictor_set_mode": str(cfg["predictor_set_mode"]), "target_transform": str(cfg["target_transform"]),
            "har_variant": str(cfg["har_variant"]),
        })
    epoch_hist_rows.extend(build_epoch_history_rows(
        fit.get("diag_rows", []), test_period=str(meta["test_period"]), test_year=int(meta["test_year"]),
        meta={**meta, "retrain_freq": str(job["retrain_freq"]), "window_type": str(meta["window_type"])}, best_cfg=best_cfg,
        horizon=int(h), predictor_set_mode=str(cfg["predictor_set_mode"]), target_transform=str(cfg["target_transform"]),
        har_variant=str(cfg["har_variant"]), epoch_history_mode=str(cfg.get("epoch_history_mode", "key"))
    ))

    if need_feature_importance:
        try:
            fi_method = str(cfg.get("feature_importance_method", "none")).lower()
            if fi_method == "permutation":
                fi_df = compute_permutation_importance(
                    fit.get("models", []), Xtr, Xte, y_test_seq, x_cols, seq_len=int(best_cfg.seq_len),
                    bridge_test=bool(cfg.get("bridge_test", True)), device=device,
                    metric=str(cfg.get("feature_importance_metric", "qlike")), target_transform=str(cfg["target_transform"]),
                    n_repeats=int(cfg.get("feature_importance_repeats", 3)), random_state=int(cfg.get("feature_importance_seed", 123)),
                    eps=float(cfg.get("eps", 1e-12)), test_period=str(meta["test_period"])
                )
            elif fi_method == "shap":
                fi_df = compute_shap_importance(
                    fit.get("models", []), Xtr, Xte, y_test_seq, x_cols, seq_len=int(best_cfg.seq_len),
                    bridge_test=bool(cfg.get("bridge_test", True)), max_background=int(cfg.get("shap_max_background", 256)),
                    max_test=int(cfg.get("shap_max_test", 256)), random_state=int(cfg.get("feature_importance_seed", 123)),
                    test_period=str(meta["test_period"])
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
                "test_period": str(meta["test_period"]), "window_type": str(meta["window_type"]), "retrain_freq": str(job["retrain_freq"]),
                "horizon": int(h), "predictor_set_mode": str(cfg["predictor_set_mode"]), "target_transform": str(cfg["target_transform"]),
                "har_variant": str(cfg["har_variant"]), "feature": "__ERROR__", "method": str(cfg.get("feature_importance_method", "none")),
                "metric": str(cfg.get("feature_importance_metric", "")), "importance_mean": np.nan, "importance_std": np.nan,
                "n_repeats": 0, "n_test": int(len(test_est)), "message": f"{type(fi_exc).__name__}: {fi_exc}"
            })
    w = fit.get("attn_year_mean", None)
    if bool(getattr(best_cfg, "save_attn_yearly_mean", True)) and w is not None:
        attn_row = {"test_period": str(meta["test_period"]), "test_year": int(meta["test_year"]),
                    "window_type": str(meta["window_type"]), "retrain_freq": str(job["retrain_freq"]),
                    "horizon": int(h), "seq_len": int(best_cfg.seq_len), "attn_size": int(best_cfg.attn_size),
                    "attn_use_last": int(best_cfg.attn_use_last), "attn_topk": compact_json(fit.get("attn_topk", None))}
        ww = np.asarray(w, dtype=float).ravel()
        for i in range(int(best_cfg.seq_len)):
            attn_row[f"w_{i}"] = float(ww[i]) if i < len(ww) else np.nan
        attn_rows.append(attn_row)

    for model in fit.get("models", []):
        del model
    if fit.get("models"):
        torch.cuda.empty_cache()

    daily = pd.DataFrame(index=test_index)
    daily["y_true"] = y_test_seq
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
    daily["message"] = ""
    daily = add_eval_losses(daily, target_transform=str(cfg["target_transform"]), eps=float(cfg["eps"]))

    return {"daily": daily, "enet_rows": enet_rows, "fold_rows": fold_rows, "sel_rows": sel_rows,
            "lstm_cv_rows": lstm_cv_rows, "diag_rows": diag_origin_rows, "epoch_rows": epoch_hist_rows,
            "fi_rows": feature_importance_rows, "attn_rows": attn_rows, "best_cfg_obj": best_cfg if tuned_here else None,
            "tuned_here": bool(tuned_here), "test_period": str(meta["test_period"]), "test_year": int(meta["test_year"]),
            "mse_period": float(daily["se"].mean()), "mae_period": float(daily["ae"].mean()), "qlike_period": float(daily["qlike"].mean())}


def worker_run_single_period(ts: pd.Timestamp) -> Optional[Dict[str, Any]]:
    ctx = _LSTM_PERIOD_CTX
    return _run_single_period_core(ctx["data_h"], ctx["forced_cols"], ctx["all_extra_cols"],
                                   ctx["job"], ctx["cfg"], pd.Timestamp(ts),
                                   pre_tuned_cfg=ctx.get("pre_tuned_cfg"))


def run_single_job(job: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:

    limit_all_threads(int(cfg.get("torch_threads_per_proc", 1)))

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
            epu_csv=cfg["epu_csv"], gpr_csv=cfg["gpr_csv"],
            ffill_auxiliary=bool(cfg["aux_ffill"]), bfill_auxiliary=bool(cfg["aux_bfill"]),
        )
    eng = add_engineered_columns(raw)
    data_dict = prepare_lstmx_datasets(
        eng,
        horizons=[int(job["horizon"])],
        target_transform=str(cfg["target_transform"]),
        har_variant=str(cfg["har_variant"]),
        extra_feature_specs=cfg["extra_feature_specs"],
        dropna=True,
    )
    h = int(job["horizon"])
    data_h = data_dict[h]
    forced_cols = list(data_h.attrs.get("forced_cols", []))
    all_extra_cols = list(data_h.attrs.get("extra_cols", []))
    if len(data_h) == 0:
        raise ValueError(f"Prepared LSTM-ATTN-X dataset is empty for h={h}.")

    test_starts = list_test_period_starts(data_h, retrain_freq=str(job["retrain_freq"]),
                                          oos_start_year=int(cfg["oos_start_year"]), oos_end_year=cfg["oos_end_year"])

    daily_rows: List[pd.DataFrame] = []
    enet_rows: List[Dict[str, Any]] = []
    fold_rows: List[Dict[str, Any]] = []
    sel_rows: List[Dict[str, Any]] = []
    lstm_cv_rows: List[Dict[str, Any]] = []
    diag_origin_rows: List[Dict[str, Any]] = []
    epoch_hist_rows: List[Dict[str, Any]] = []
    feature_importance_rows: List[Dict[str, Any]] = []
    attn_rows: List[Dict[str, Any]] = []

    period_parallel = bool(cfg.get("period_parallel", False)) and int(cfg.get("period_max_workers", 1)) > 1
    pre_tuned_cfg: Optional[TorchLSTMAttnConfig] = None

    def _collect_period_result(res: Optional[Dict[str, Any]]) -> bool:
        nonlocal pre_tuned_cfg
        if res is None:
            return False
        daily_rows.append(res["daily"])
        enet_rows.extend(res.get("enet_rows", []))
        fold_rows.extend(res.get("fold_rows", []))
        sel_rows.extend(res.get("sel_rows", []))
        lstm_cv_rows.extend(res.get("lstm_cv_rows", []))
        diag_origin_rows.extend(res.get("diag_rows", []))
        epoch_hist_rows.extend(res.get("epoch_rows", []))
        feature_importance_rows.extend(res.get("fi_rows", []))
        attn_rows.extend(res.get("attn_rows", []))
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
        raise ValueError(f"No LSTM-ATTN-X OOS results produced for wt={job['window_type']} freq={job['retrain_freq']} h={h}.")

    daily_all = pd.concat(daily_rows).sort_index()
    period_df, overall_df = summarize_periods(daily_all)
    diag_by_origin_df = pd.DataFrame(diag_origin_rows)
    diag_summary_df = build_lstm_earlystop_summary(diag_by_origin_df) if len(diag_by_origin_df) else pd.DataFrame()
    epoch_history_df = pd.DataFrame(epoch_hist_rows)
    attn_yearly_df = pd.DataFrame(attn_rows)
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

    model_root = model_symbol_dir(cfg["results_root"], "LSTM_ATTN", cfg.get("stock_symbol", ""))
    save_dir = model_root / str(job["window_type"]) / str(job["retrain_freq"]) / f"h{h}"
    save_dir.mkdir(parents=True, exist_ok=True)
    target_tag = "_log" if str(cfg["target_transform"]) == "log" else ""
    prefix = prefixed_name(f"LSTM_ATTN_X_{job['window_type']}_{job['retrain_freq']}_h{h}_{cfg['har_variant']}_{cfg['predictor_set_mode']}{target_tag}", cfg.get("stock_symbol", ""))

    daily_save = daily_all.reset_index().rename(columns={daily_all.index.name or "index": "Date"})
    daily_cols = ["Date", "y_true", "y_hat", "error", "train_start_year", "train_end_year", "test_year", "se", "ae", "qlike",
                  "y_true_eval", "y_hat_eval", "error_eval", "test_period", "window_type", "retrain_freq", "horizon",
                  "predictor_set_mode", "target_transform", "har_variant", "n_train_screen", "n_train", "n_test", "n_selected_predictors", "best_cfg"]
    daily_save[[c for c in daily_cols if c in daily_save.columns]].to_csv(save_dir / f"{prefix}_daily.csv", index=False)
    period_df.to_csv(save_dir / f"{prefix}_period.csv", index=False)
    overall_df.to_csv(save_dir / f"{prefix}_overall.csv", index=False)
    pd.DataFrame(enet_rows).to_csv(save_dir / f"{prefix}_enet_tuning.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(save_dir / f"{prefix}_enet_fold_counts.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(save_dir / f"{prefix}_selected_predictors.csv", index=False)
    pd.DataFrame(lstm_cv_rows).to_csv(save_dir / f"{prefix}_lstm_attn_cv_screen.csv", index=False)
    diag_by_origin_df.to_csv(save_dir / f"{prefix}_earlystop_by_origin.csv", index=False)
    diag_summary_df.to_csv(save_dir / f"{prefix}_earlystop_summary.csv", index=False)
    epoch_history_df.to_csv(save_dir / f"{prefix}_epoch_history_sample.csv", index=False)
    attn_yearly_df.to_csv(save_dir / f"{prefix}_attn_yearly.csv", index=False)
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
# 7) Batch Main: run LSTM-Attention-X sequentially over a list of stocks
# ============================================================

def _normalize_stock_symbol_list(symbols: Union[str, Sequence[str]]) -> List[str]:
    """Normalize comma-separated or sequence ticker input into a clean unique list."""
    if isinstance(symbols, str):
        raw = symbols.replace(";", ",").replace("\n", ",").split(",")
    else:
        raw = list(symbols)
    out: List[str] = []
    seen = set()
    for s in raw:
        sym = str(s).strip().upper()
        if not sym:
            continue
        if sym not in seen:
            out.append(sym)
            seen.add(sym)
    if not out:
        raise ValueError("No stock symbols supplied. Edit STOCK_SYMBOLS or set LSTM_ATTN_STOCK_SYMBOLS.")
    return out


def main() -> None:
    r"""
    Run LSTM-Attention-X sequentially over a list of stock tickers.

    Default behavior:
      - Uses the source and tickers selected in stock_batch_settings.py.
      - Runs one stock at a time to avoid manually editing STOCK_SYMBOL.
      - Keeps the existing within-stock parallel job logic across window x retrain frequency x horizon.
      - Writes per-stock outputs to Results-X\LSTM_ATTN\<TICKER>\... exactly as the one-stock script did.
      - Writes batch-level logs to Results-X\LSTM_ATTN\_batch_logs\...

    Optional runtime override without editing the script:
      Windows PowerShell:
        $env:LSTM_ATTN_STOCK_SYMBOLS = "AAPL,MSFT,NVDA"
        python LSTM_ATTN_X_parallel_stocks_batch.py

      Windows cmd:
        set LSTM_ATTN_STOCK_SYMBOLS=AAPL,MSFT,NVDA
        python LSTM_ATTN_X_parallel_stocks_batch.py

      Alias also supported:
        LSTM_A_STOCK_SYMBOLS
    """
    mp.set_start_method("spawn", force=True)

    # ------------------------------------------------------------
    # Base paths and stock controls
    # ------------------------------------------------------------
    BASE_DIR = str(stock_batch.REPLICATION_ROOT)  # [REPL-PATH] was: BASE_DIR = r"P:\qra\Rehim\Vol_RR"
#    BASE_DIR = "/rbops/qra/Rehim/Vol_RR"

    CODE_DIR = r""
    DATA_DIR = str(stock_batch.DATA_DIR)  # [REPL-PATH] was: DATA_DIR = r""
    RESULTS_ROOT = r""  # default -> BASE_DIR\Results-X

    USE_STOCK_DATA = True
    STOCK_RESULTS_ROOT = str(stock_batch.RESULTS_DIR)
    STOCK_DATA_CSV = str(stock_batch.VOLARE_CSV)
    TAQ_DATA_DIR = str(stock_batch.TAQ_DIR)
#    STOCK_RESULTS_ROOT = "/rbops/qra/Rehim/Vol_RR/Stocks/Results-X-RVs"
#    STOCK_DATA_CSV = "/rbops/qra/Rehim/Vol_RR/Stocks/Volare_Data/realized_variance_stocks.csv"

    # Optional runtime override without editing the script:
    #   set LSTM_ATTN_STOCK_SYMBOLS=AAPL,MSFT,NVDA
    # Short alias:
    #   set LSTM_A_STOCK_SYMBOLS=AAPL,MSFT,NVDA
    env_symbols = os.environ.get("LSTM_ATTN_STOCK_SYMBOLS", "").strip()
    if not env_symbols:
        env_symbols = os.environ.get("LSTM_A_STOCK_SYMBOLS", "").strip()
    STOCK_SYMBOLS = stock_batch.selected_tickers(env_symbols or None)

    TAQ_TARGET_RV_COL = "rv5"  
    # Leave blank for automatic detection; otherwise enter exact VOLARE column names.
    VOLARE_VOLUME_COL = ""
    VOLARE_TRADES_COL = ""
    STOCK_VOLUME_FEATURE_MODE = "dlog"
    STOCK_TRADES_FEATURE_MODE = "dlog"

    if USE_STOCK_DATA:
        RESULTS_ROOT = STOCK_RESULTS_ROOT

    paths = resolve_data_paths(base_dir=BASE_DIR, code_dir=CODE_DIR, data_dir=DATA_DIR, results_root=RESULTS_ROOT)

    # ------------------------------------------------------------
    # Forecast experiment controls
    # ------------------------------------------------------------
    HORIZONS = [1, 5, 22]  # [REPL-SETTING] paper setting; was: HORIZONS = [1,]
    WINDOW_TYPES = ["expanding", "rolling"]  # [REPL-SETTING] rv5 paper run (rk run: see README Step 4); was: WINDOW_TYPES = ["rolling",] 
    RETRAIN_FREQS = ["yearly"]  # can set to ["yearly", "quarterly"]
    HAR_VARIANT = "standard"    # required: TAQ files do not contain semivariances
    TARGET_TRANSFORM = "none"   # "none" or "log"
    PREDICTOR_SET_MODE = "screened"  # or "full"
    if USE_STOCK_DATA and HAR_VARIANT != "standard":
        raise ValueError("These stock batch runs require HAR_VARIANT='standard'.")

    EPOCH_HISTORY_MODE = "none"       # one of {"none", "key", "all"}
    FEATURE_IMPORTANCE_METHOD = "none"   # one of {"none", "permutation", "shap"}; set "none" for faster batch runs
    FEATURE_IMPORTANCE_METRIC = "mse"    # one of {"mse", "mae", "qlike"}
    FEATURE_IMPORTANCE_REPEATS = 3
    FEATURE_IMPORTANCE_SEED = 123
    SHAP_MAX_BACKGROUND = 256
    SHAP_MAX_TEST = 256

    BASE_EXTRA_FEATURE_SPECS: List[Any] = [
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

    # Elastic Net screening config
    L1_RATIO_GRID = [0.10, 0.30, 0.50, 0.70, 0.90, 0.95, 1.00]
    ENET_CV_SPLITS = 5
    STABILITY_MIN_FOLDS = 3

    # LSTM-Attention config
    BASE_CFG = TorchLSTMAttnConfig(
        seq_len=22,
        hidden_size=64,
        dropout=0.10,
        attn_size=32,
        attn_use_last=1,
        save_attn_yearly_mean=True,
        attn_topk=5,
        learning_rate=1e-3,
        batch_size=128,
        epochs=200,
        weight_decay=1e-4,
        l1_lambda=0.0,
        early_stopping=True,
        patience=15,
        min_delta=0.0,
        train_loss="mse",
    )
    TUNE = True
    TUNE_ONCE = True
    TUNE_OBJECTIVE = "mse"  # or "mae" / "qlike"
    CV_SPLITS = 5
    CV_SEED = 1
    GRID = {
        "seq_len": [5, 22],
        "hidden_size": [32, 64, 128],
        "attn_size": [16, 32],
        "attn_use_last": [1],
        "learning_rate": [1e-3, 5e-4],
        "batch_size": [128],
        "dropout": [0.0, 0.10],
        "weight_decay": [1e-5, 1e-4],
    }
    SEEDS = [1, 2, 3]
    VAL_FRAC = 0.2
    MIN_VAL_SIZE = 100

    # Backtest config for stock sample
    INITIAL_TRAIN_START_YEAR = 2015
    OOS_START_YEAR = 2020
    OOS_END_YEAR = None
    ROLLING_WINDOW_YEARS = 5
    MIN_OBS_TRAIN = 250

    # Parallelism within each stock.  Stocks themselves are run sequentially.
    PARALLEL = True
    PERIOD_PARALLEL = False
    PERIOD_MAX_WORKERS = 10
    MAX_WORKERS = min(len(HORIZONS) * len(WINDOW_TYPES) * len(RETRAIN_FREQS), max(1, (os.cpu_count() or 2) - 1))
    TORCH_THREADS_PER_PROC = 1
    DEVICE = "cpu"
    BRIDGE_TEST = True
    EPS = 1e-12

    # Batch controls
    CONTINUE_ON_STOCK_FAILURE = True
    SKIP_COMPLETED_STOCKS = True 
    BATCH_LOG_DIR = Path(paths["results_root"]) / "LSTM_ATTN" / "_batch_logs"
    BATCH_LOG_DIR.mkdir(parents=True, exist_ok=True)
    BATCH_STATUS_CSV = BATCH_LOG_DIR / "LSTM_ATTN_X_stock_batch_status.csv"
    BATCH_MASTER_CSV = BATCH_LOG_DIR / "LSTM_ATTN_X_stock_batch_master_summary.csv"
    BATCH_FAILURES_CSV = BATCH_LOG_DIR / "LSTM_ATTN_X_stock_batch_failures.csv"

    print("\n" + "=" * 90)
    print("LSTM-Attention-X sequential stock batch")
    print(f"Stocks to run ({len(STOCK_SYMBOLS)}): {', '.join(STOCK_SYMBOLS)}")
    print(f"Results root: {paths['results_root']}")
    print(f"Batch log dir: {BATCH_LOG_DIR}")
    print("=" * 90 + "\n")

    batch_status_rows: List[Dict[str, Any]] = []
    batch_master_rows: List[Dict[str, Any]] = []
    batch_failure_rows: List[Dict[str, Any]] = []

    def _write_batch_logs() -> None:
        pd.DataFrame(batch_status_rows).to_csv(BATCH_STATUS_CSV, index=False)
        pd.DataFrame(batch_master_rows).to_csv(BATCH_MASTER_CSV, index=False)
        pd.DataFrame(batch_failure_rows).to_csv(BATCH_FAILURES_CSV, index=False)

    def _run_one_stock(stock_symbol: str) -> Dict[str, Any]:
        stock_symbol = str(stock_symbol).strip().upper()
        stock_model_root = model_symbol_dir(paths["results_root"], "LSTM_ATTN", stock_symbol)
        stock_model_root.mkdir(parents=True, exist_ok=True)
        stock_master_path = stock_model_root / "LSTM_ATTN_X_master_summary.csv"
        stock_failures_path = stock_model_root / "LSTM_ATTN_X_failures.csv"

        if SKIP_COMPLETED_STOCKS and stock_master_path.exists():
            print(f"[SKIP] {stock_symbol}: existing master summary found at {stock_master_path}")
            return {
                "stock_symbol": stock_symbol,
                "status": "skipped_existing_master",
                "n_completed_jobs": np.nan,
                "n_failed_jobs": np.nan,
                "error": "",
                "master_summary_path": str(stock_master_path),
                "failures_path": "",
            }

        print("\n" + "-" * 90)
        print(f"START STOCK {stock_symbol}")
        print("-" * 90)

        # The preview/snapshot load is kept outside run_single_job so each stock has input diagnostics.
        if USE_STOCK_DATA:
            raw = stock_batch.load_selected_stock(
                load_taq_stock_merged_data,
                taq_data_dir=TAQ_DATA_DIR,
                stock_csv=STOCK_DATA_CSV,
                stock_symbol=stock_symbol,
                taq_rv_col=TAQ_TARGET_RV_COL,
                volare_volume_col=VOLARE_VOLUME_COL,
                volare_trades_col=VOLARE_TRADES_COL,
                main_csv=paths["main_csv"], news_csv=paths["news_csv"], ads_csv=paths["ads_csv"], ff_csv=paths["ff_csv"],
                t3m_csv=paths["t3m_csv"], ciss_csv=paths["ciss_csv"], t10y3m_csv=paths["t10y3m_csv"],
                epu_csv=paths["epu_csv"], gpr_csv=paths["gpr_csv"],
                ffill_auxiliary=True, bfill_auxiliary=False,
            )
        else:
            raw = load_and_merge_raw_data(
                main_csv=paths["main_csv"], news_csv=paths["news_csv"], ads_csv=paths["ads_csv"], ff_csv=paths["ff_csv"],
                t3m_csv=paths["t3m_csv"], ciss_csv=paths["ciss_csv"], t10y3m_csv=paths["t10y3m_csv"],
                epu_csv=paths["epu_csv"], gpr_csv=paths["gpr_csv"],
                ffill_auxiliary=True, bfill_auxiliary=False,
            )

        input_dir = stock_model_root / "input_data"
        save_dataframe_snapshot(raw, input_dir / "merged_raw_data.csv")
        save_merge_diagnostics(raw, input_dir)
        with open(input_dir / "merge_provenance.json", "w", encoding="utf-8") as f:
            json.dump({k: str(v) for k, v in raw.attrs.items()}, f, indent=2)
        eng = add_engineered_columns(raw)
        save_dataframe_snapshot(eng, input_dir / "merged_engineered_data.csv")
        print(f"Saved merged input snapshots to: {input_dir}")
        print(f"Merged raw data: n={len(raw)}, start={raw.index.min()}, end={raw.index.max()}")

        extra_feature_specs: List[Any] = list(BASE_EXTRA_FEATURE_SPECS)
        if USE_STOCK_DATA:
            extra_feature_specs = extend_stock_feature_specs(
                extra_feature_specs,
                volume_mode=STOCK_VOLUME_FEATURE_MODE,
                trades_mode=STOCK_TRADES_FEATURE_MODE,
            )

        data_preview = prepare_lstmx_datasets(
            eng,
            horizons=HORIZONS,
            target_transform=TARGET_TRANSFORM,
            har_variant=HAR_VARIANT,
            extra_feature_specs=extra_feature_specs,
            dropna=True,
        )
        print("Prepared LSTM-ATTN-X datasets:")
        for h in HORIZONS:
            dfh = data_preview[h]
            start = str(dfh.index.min().date()) if len(dfh) else "NA"
            end = str(dfh.index.max().date()) if len(dfh) else "NA"
            print(f"  {stock_symbol} h={h}: n={len(dfh)}, start={start}, end={end}")

        cfg = {
            **paths,
            "aux_ffill": True,
            "aux_bfill": False,
            "results_root": paths["results_root"],
            "stock_symbol": stock_symbol if USE_STOCK_DATA else "",
            "use_stock_data": bool(USE_STOCK_DATA),
            "stock_data_csv": STOCK_DATA_CSV if USE_STOCK_DATA else "",
            "target_source": stock_batch.STOCK_SOURCE if USE_STOCK_DATA else "",
            "taq_data_dir": TAQ_DATA_DIR if USE_STOCK_DATA and stock_batch.STOCK_SOURCE == "TAQ" else "",
            "taq_target_rv_col": TAQ_TARGET_RV_COL if USE_STOCK_DATA else "",
            "volare_volume_col": VOLARE_VOLUME_COL if USE_STOCK_DATA else "",
            "volare_trades_col": VOLARE_TRADES_COL if USE_STOCK_DATA else "",
            "extra_feature_specs": extra_feature_specs,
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
            "val_frac": VAL_FRAC,
            "min_val_size": MIN_VAL_SIZE,
            "initial_train_start_year": INITIAL_TRAIN_START_YEAR,
            "oos_start_year": OOS_START_YEAR,
            "oos_end_year": OOS_END_YEAR,
            "rolling_window_years": ROLLING_WINDOW_YEARS,
            "min_obs_train": MIN_OBS_TRAIN,
            "device": DEVICE,
            "eps": EPS,
            "torch_threads_per_proc": TORCH_THREADS_PER_PROC,
            "bridge_test": BRIDGE_TEST,
            "period_parallel": PERIOD_PARALLEL,
            "period_max_workers": PERIOD_MAX_WORKERS,
            "epoch_history_mode": EPOCH_HISTORY_MODE,
            "feature_importance_method": FEATURE_IMPORTANCE_METHOD,
            "feature_importance_metric": FEATURE_IMPORTANCE_METRIC,
            "feature_importance_repeats": FEATURE_IMPORTANCE_REPEATS,
            "feature_importance_seed": FEATURE_IMPORTANCE_SEED,
            "shap_max_background": SHAP_MAX_BACKGROUND,
            "shap_max_test": SHAP_MAX_TEST,
        }

        jobs = [
            {"window_type": wt, "retrain_freq": rf, "horizon": h}
            for wt in WINDOW_TYPES for rf in RETRAIN_FREQS for h in HORIZONS
        ]

        overall_rows: List[Dict[str, Any]] = []
        failures: List[Dict[str, Any]] = []
        use_outer_pool = bool(PARALLEL) and not (bool(PERIOD_PARALLEL) and int(PERIOD_MAX_WORKERS) > 1)

        if use_outer_pool:
            with ProcessPoolExecutor(max_workers=max(1, int(MAX_WORKERS))) as ex:
                futs = {ex.submit(run_single_job, job, cfg): job for job in jobs}
                for fut in as_completed(futs):
                    job = futs[fut]
                    try:
                        row = fut.result()
                        row["stock_symbol"] = stock_symbol
                        overall_rows.append(row)
                        print(
                            f"DONE | stock={stock_symbol} wt={job['window_type']} freq={job['retrain_freq']} h={job['horizon']} | "
                            f"MSFE={row.get('MSFE'):.6g} MAE={row.get('MAE'):.6g} QLIKE={row.get('QLIKE'):.6g}"
                        )
                    except Exception as e:
                        msg = f"{type(e).__name__}: {e}"
                        failures.append({
                            "stock_symbol": stock_symbol,
                            "window_type": job["window_type"],
                            "retrain_freq": job["retrain_freq"],
                            "horizon": job["horizon"],
                            "error": msg,
                            "traceback": traceback.format_exc(),
                        })
                        print(f"FAIL | stock={stock_symbol} wt={job['window_type']} freq={job['retrain_freq']} h={job['horizon']} | {msg}")
        else:
            for job in jobs:
                try:
                    row = run_single_job(job, cfg)
                    row["stock_symbol"] = stock_symbol
                    overall_rows.append(row)
                    print(
                        f"DONE | stock={stock_symbol} wt={job['window_type']} freq={job['retrain_freq']} h={job['horizon']} | "
                        f"MSFE={row.get('MSFE'):.6g} MAE={row.get('MAE'):.6g} QLIKE={row.get('QLIKE'):.6g}"
                    )
                except Exception as e:
                    msg = f"{type(e).__name__}: {e}"
                    failures.append({
                        "stock_symbol": stock_symbol,
                        "window_type": job["window_type"],
                        "retrain_freq": job["retrain_freq"],
                        "horizon": job["horizon"],
                        "error": msg,
                        "traceback": traceback.format_exc(),
                    })
                    print(f"FAIL | stock={stock_symbol} wt={job['window_type']} freq={job['retrain_freq']} h={job['horizon']} | {msg}")

        master = pd.DataFrame(overall_rows)
        if len(master) > 0:
            master = master.sort_values(["stock_symbol", "window_type", "retrain_freq", "horizon"]).reset_index(drop=True)
            master.to_csv(stock_master_path, index=False)
        if failures:
            pd.DataFrame(failures).to_csv(stock_failures_path, index=False)
        if len(master) == 0:
            raise RuntimeError(f"All LSTM_ATTN_X jobs failed for stock {stock_symbol}. See {stock_failures_path}.")

        batch_master_rows.extend(overall_rows)
        batch_failure_rows.extend(failures)

        status = "completed" if not failures else "completed_with_job_failures"
        print(f"END STOCK {stock_symbol} | status={status} | completed_jobs={len(overall_rows)} | failed_jobs={len(failures)}")
        return {
            "stock_symbol": stock_symbol,
            "status": status,
            "n_completed_jobs": int(len(overall_rows)),
            "n_failed_jobs": int(len(failures)),
            "error": "",
            "master_summary_path": str(stock_master_path),
            "failures_path": str(stock_failures_path) if failures else "",
        }

    for i, stock_symbol in enumerate(STOCK_SYMBOLS, start=1):
        started_at = pd.Timestamp.now().isoformat()
        try:
            print(f"\n[BATCH] {i}/{len(STOCK_SYMBOLS)}: {stock_symbol}")
            status_row = _run_one_stock(stock_symbol)
            status_row["started_at"] = started_at
            status_row["finished_at"] = pd.Timestamp.now().isoformat()
            batch_status_rows.append(status_row)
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
    print("LSTM-Attention-X stock batch finished")
    print(f"Successful/skipped stocks: {n_ok}; failed stocks: {n_fail}; total: {len(STOCK_SYMBOLS)}")
    print(f"Batch status: {BATCH_STATUS_CSV}")
    print(f"Batch master: {BATCH_MASTER_CSV}")
    print(f"Batch failures: {BATCH_FAILURES_CSV}")
    print("=" * 90)


if __name__ == "__main__":
    main()
