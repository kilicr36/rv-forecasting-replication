#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
STHAR_X_PARALLEL.PY

Spyder-friendly single-file THAR backtesting script with:
  - GRU/LSTM-style data loading and merging
  - smooth transition threshold HAR (STHAR) estimation based on the provided notebook
  - expanding and rolling-10y OOS evaluation
  - daily / yearly / overall metrics
  - parallel execution across 6 jobs = 2 window types x 3 horizons
  - CSV saving of daily, yearly, overall, and master summary outputs
  - path-safe output names for long Windows paths

Notes:
  - Most reliable in Spyder when run as a script.
  - Uses top-level workers and spawn-safe multiprocessing.
"""

from __future__ import annotations

import stock_batch_settings as stock_batch
import json
import os
import math
import hashlib
import re
from pathlib import Path
from typing import Iterable, Optional, Dict, List, Tuple, Any, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import traceback

import numpy as np
import pandas as pd
import statsmodels.api as sm

def model_symbol_dir(results_root, model, stock_symbol=""):
    root = Path(results_root) / str(model)
    symbol = str(stock_symbol).upper().strip()
    return root / symbol if symbol else root


def prefixed_name(name, stock_symbol=""):
    symbol = str(stock_symbol).upper().strip()
    return f"{symbol}_{name}" if symbol else str(name)


def _mixed_dates(values):
    text_values = values.astype(str).str.strip()
    dates = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    compact = text_values.str.fullmatch(r"\d{8}", na=False)
    dates.loc[compact] = pd.to_datetime(text_values.loc[compact], format="%Y%m%d", errors="coerce")
    dates.loc[~compact] = pd.to_datetime(text_values.loc[~compact], errors="coerce")
    return dates


def _find_column(df, candidates, label):
    lookup = {str(c).strip().lower(): str(c) for c in df.columns}
    for candidate in candidates:
        key = str(candidate).strip().lower()
        if key and key in lookup:
            return lookup[key]
    raise ValueError(f"Could not identify {label}. Tried {list(candidates)}; available={list(df.columns)}")


def load_taq_rv5(taq_data_dir, stock_symbol, rv_col="rv5"):
    symbol = str(stock_symbol).strip().upper()
    path = stock_batch.taq_files(taq_data_dir)[symbol]
    raw = pd.read_csv(path)
    date_col = _find_column(raw, ["Date", "date", "Unnamed: 0", str(raw.columns[0])], "TAQ date column")
    value_col = _find_column(raw, [rv_col, "rv5"], "TAQ rv5 column")
    out = pd.DataFrame({"rv": pd.to_numeric(raw[value_col], errors="coerce").to_numpy()},
                       index=pd.DatetimeIndex(_mixed_dates(raw[date_col]), name="Date"))
    out = out.loc[~out.index.isna()].sort_index()
    out = out.loc[np.isfinite(out["rv"]) & (out["rv"] >= 0)]
    if out.index.has_duplicates:
        out = out.groupby(level=0).last()
    out.attrs.update(source_file=str(path), source_column=str(value_col))
    return out


def load_volare_activity(stock_csv, stock_symbol, volume_col="", trades_col=""):
    raw = pd.read_csv(stock_csv)
    date_col = _find_column(raw, ["Date", "date"], "VOLARE date column")
    symbol_col = _find_column(raw, ["symbol", "ticker", "Symbol"], "VOLARE ticker column")
    volume_actual = _find_column(raw, [volume_col, "volume", "Volume", "total_volume", "totalvolume", "totalvol", "vol"], "VOLARE volume column")
    trades_actual = _find_column(raw, [trades_col, "ntrades", "numtrades", "num_trades", "n_trades", "number_of_trades", "trades", "nobs", "N"], "VOLARE trades column")
    symbol = str(stock_symbol).upper().strip()
    sub = raw.loc[raw[symbol_col].astype(str).str.upper().str.strip().eq(symbol), [date_col, volume_actual, trades_actual]].copy()
    if sub.empty:
        raise ValueError(f"Ticker {symbol} not found in {stock_csv}")
    sub[date_col] = _mixed_dates(sub[date_col])
    sub["stock_volume"] = pd.to_numeric(sub[volume_actual], errors="coerce")
    sub["stock_ntrades"] = pd.to_numeric(sub[trades_actual], errors="coerce")
    sub = sub.set_index(date_col)[["stock_volume", "stock_ntrades"]]
    sub.index.name = "Date"
    sub = sub.loc[~sub.index.isna()].sort_index()
    if sub.index.has_duplicates:
        sub = sub.groupby(level=0).last()
    sub.attrs.update(volume_source_column=volume_actual, trades_source_column=trades_actual)
    return sub


def load_taq_stock_merged_data(*, taq_data_dir, stock_csv, stock_symbol, taq_rv_col,
                               volare_volume_col, volare_trades_col, **predictor_paths):
    predictors = load_and_merge_raw_data(**predictor_paths)
    taq = load_taq_rv5(taq_data_dir, stock_symbol, taq_rv_col)
    activity = load_volare_activity(stock_csv, stock_symbol, volare_volume_col, volare_trades_col)
    out = taq.join(predictors.drop(columns=["rv"], errors="ignore"), how="left").join(activity, how="left").sort_index()
    out["rvD"], out["rvU"] = out["rv"], out["rv"]
    out.attrs.update(taq_source_file=taq.attrs.get("source_file", ""), taq_rv_column=taq.attrs.get("source_column", taq_rv_col),
                     volare_volume_column=activity.attrs.get("volume_source_column", ""),
                     volare_trades_column=activity.attrs.get("trades_source_column", ""))
    return out


def extend_stock_feature_specs(specs, *, volume_mode="dlog", trades_mode="dlog"):
    out = list(specs)
    for mode, source in [(volume_mode, "stock_volume"), (trades_mode, "stock_ntrades")]:
        mode = str(mode).lower()
        if mode == "raw": out.append(source)
        elif mode == "log": out.append({"source": source, "transform": "log", "name": f"log_{source}"})
        elif mode == "dlog": out.append(f"dlog_{source}")
        elif mode != "none": raise ValueError(f"Unsupported activity feature mode: {mode}")
    return out


def save_merge_diagnostics(df, out_dir):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for col in df.columns:
        s, n = df[col], int(df[col].notna().sum())
        rows.append({"column": col, "dtype": str(s.dtype), "nonmissing": n,
                     "missing": int(s.isna().sum()), "pct_missing": float(100 * s.isna().mean()),
                     "first_nonmissing_date": str(s.dropna().index.min().date()) if n else "",
                     "last_nonmissing_date": str(s.dropna().index.max().date()) if n else ""})
    pd.DataFrame(rows).to_csv(out_dir / "merged_data_column_coverage.csv", index=False)
    pd.DataFrame([{"n_rows": len(df), "start_date": str(df.index.min().date()) if len(df) else "",
                   "end_date": str(df.index.max().date()) if len(df) else "",
                   "n_duplicate_dates": int(df.index.duplicated().sum())}]).to_csv(out_dir / "merged_data_date_summary.csv", index=False)
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import norm, chi2, f


# ============================================================
# 0) Utility / thread limiting / path safety
# ============================================================

def limit_all_threads(n: int = 1) -> None:
    n = int(n)
    os.environ.setdefault("OMP_NUM_THREADS", str(n))
    os.environ.setdefault("MKL_NUM_THREADS", str(n))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(n))
    os.environ.setdefault("NUMEXPR_NUM_THREADS", str(n))


def _safe_name(name: str, *, max_len: int) -> tuple[str, str | None]:
    s = str(name)
    if len(s) <= int(max_len):
        return s, None
    digest = hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]
    keep = max(8, int(max_len) - 13)
    short = f"{s[:keep]}-{digest}"
    return short, s


def _derive_random_state(base_seed: Optional[int], *parts: Any) -> Optional[int]:
    """
    Deterministically perturb a base seed so each window / horizon can use a
    different seed while remaining reproducible.
    """
    if base_seed is None:
        return None
    seed = int(base_seed) & 0xFFFFFFFF
    for part in parts:
        seed = (seed * 1000003 + hash(str(part))) & 0xFFFFFFFF
    return int(seed)




# ============================================================
# 1) Data loading / merging (GRU-style)
# ============================================================

def load_and_merge_raw_data(
    *,
    data_csv: str,
    news_csv: Optional[str],
    ads_csv: Optional[str],
    ff_csv: Optional[str],
) -> pd.DataFrame:
    df = pd.read_csv(data_csv, parse_dates=["Date"], index_col="Date")
    df = df.sort_index()

    if news_csv and str(news_csv).strip():
        df_news_sent = pd.read_csv(news_csv, parse_dates=["Date"])
        df_news_sent.set_index("Date", inplace=True)
        df = pd.merge(df, df_news_sent, left_index=True, right_index=True, how="left")

    if ads_csv and str(ads_csv).strip():
        df_ads = pd.read_csv(ads_csv, parse_dates=["Date"], index_col="Date")
        df = pd.merge(df, df_ads, left_index=True, right_index=True, how="left")

    if ff_csv and str(ff_csv).strip():
        df_ff = pd.read_csv(ff_csv)
        df_ff["Date"] = pd.to_datetime(df_ff["Date"], format="%Y%m%d")
        df_ff.set_index("Date", inplace=True)
        df = pd.merge(df, df_ff, left_index=True, right_index=True, how="left")

    return df.sort_index()




def add_threshold_candidate_features(
    df: pd.DataFrame,
    z_feature_specs: Optional[Sequence[Dict[str, Any]]] = None,
    *,
    z_base_vars: Optional[Sequence[str]] = None,
    z_lags: Sequence[int] = (1, 2, 3),
    z_ma_windows: Sequence[int] = (),
    copy_df: bool = True,
    eps: float = 1e-12,
) -> tuple[pd.DataFrame, List[str]]:
    """
    Build threshold-candidate columns from user-provided specs.

    Preferred interface (matched to the STHAR script):
      - z_feature_specs: list of dicts, each with keys
            var: source column name
            lags: list[int]
            transform: one of {'lag', 'pct_change_lagged', 'pct_chg',
                               'pct_chg_lagged', 'rel_change_from_t'}
            ma_windows: list[int]
            prefix: optional custom output prefix

    Legacy interface (kept for backward compatibility):
      - z_base_vars / z_lags / z_ma_windows, which create simple lagged columns
        such as var_lag1 and var_lag1_ma5.
    """
    if copy_df:
        df = df.copy()

    created: List[str] = []

    if z_feature_specs is not None:
        for spec in z_feature_specs:
            var = str(spec.get("var", "")).strip()
            if not var:
                continue
            if var not in df.columns:
                continue

            lags = spec.get("lags", [1])
            transform = str(spec.get("transform", "lag")).strip().lower()
            ma_windows = spec.get("ma_windows", [])
            prefix = str(spec.get("prefix", "")).strip()

            s = df[var].astype(float)
            for lag in lags:
                d = int(lag)
                if d <= 0:
                    raise ValueError("All lags in z_feature_specs must be positive integers.")

                if transform == "lag":
                    nm = prefix if prefix else f"{var}_lag{d}"
                    if not prefix or len(list(lags)) > 1:
                        nm = f"{prefix}{d}" if prefix else nm
                    df[nm] = s.shift(d)
                elif transform in {"pct_change_lagged", "pct_chg", "pct_chg_lagged"}:
                    nm = prefix if prefix else f"z_{var}_{d}"
                    if not prefix or len(list(lags)) > 1:
                        nm = f"{prefix}{d}" if prefix else nm
                    num = s.shift(d) - s.shift(d + 1)
                    den = s.shift(d + 1).abs().clip(lower=eps)
                    df[nm] = num / den
                elif transform == "rel_change_from_t":
                    nm = prefix if prefix else f"z_{var}_{d}"
                    if not prefix or len(list(lags)) > 1:
                        nm = f"{prefix}{d}" if prefix else nm
                    num = s - s.shift(d)
                    den = s.shift(d).abs().clip(lower=eps)
                    df[nm] = num / den
                else:
                    raise ValueError(
                        "Unsupported z-feature transform. Use one of "
                        "{'lag','pct_change_lagged','pct_chg','pct_chg_lagged','rel_change_from_t'}."
                    )

                created.append(nm)
                for mw in ma_windows:
                    mw = int(mw)
                    if mw <= 1:
                        raise ValueError("ma_windows in z_feature_specs must contain integers >= 2.")
                    mnm = f"{nm}_ma{mw}"
                    df[mnm] = df[nm].rolling(window=mw, min_periods=mw).mean()
                    created.append(mnm)

        return df, list(dict.fromkeys(created))

    # Legacy path
    for var in list(z_base_vars or []):
        if var not in df.columns:
            raise ValueError(f"z_base_vars contains '{var}' but this column is not in df.")

        s = df[var].astype(float)
        for L in [int(x) for x in z_lags]:
            if L <= 0:
                raise ValueError("z_lags must contain positive integers.")
            lag_name = f"{var}_lag{L}"
            if lag_name not in df.columns:
                df[lag_name] = s.shift(L)
            created.append(lag_name)

            for mw in [int(x) for x in z_ma_windows]:
                if mw <= 1:
                    raise ValueError("z_ma_windows should contain integers >= 2.")
                ma_name = f"{lag_name}_ma{mw}"
                if ma_name not in df.columns:
                    df[ma_name] = df[lag_name].rolling(window=mw, min_periods=mw).mean()
                created.append(ma_name)

    return df, list(dict.fromkeys(created))


def build_threshold_candidate_names(
    rv_candidate_cols: Optional[Sequence[str]] = None,
    extra_candidate_cols: Optional[Sequence[str]] = None,
    *,
    rv_col: str = "rv",
    include_rv_transition_candidates: bool = True,
    transition_ds: Sequence[int] = (1, 2, 3),
    transition_ma_windows: Sequence[int] = (5, 22),
) -> List[str]:
    """
    Build the final z-candidate list.

    Preferred interface (matched to the STHAR script):
      build_threshold_candidate_names(rv_candidate_cols=[...], extra_candidate_cols=[...])

    Legacy interface:
      build_threshold_candidate_names(rv_col='rv', include_rv_transition_candidates=True,
                                      transition_ds=(...), transition_ma_windows=(...), ...)
    """
    out: List[str] = []

    if rv_candidate_cols is not None:
        out.extend(list(rv_candidate_cols))
    elif include_rv_transition_candidates:
        for d in [int(x) for x in transition_ds]:
            out.append(f"z_{rv_col}_{d}")
            for mw in [int(x) for x in transition_ma_windows]:
                out.append(f"z_{rv_col}_{d}_ma{mw}")

    out.extend(list(extra_candidate_cols or []))
    return list(dict.fromkeys(out))



def prepare_rv_forecast_data(
    df: pd.DataFrame,
    rv_col: str = "rv",
    horizons: Iterable[int] = (1, 5, 22),
    har_windows: Iterable[int] = (1, 5, 22),
    other_predictors: Optional[Iterable[str]] = None,
    include_other: bool = True,
    transform: str = "none",
    add_lags_of_other: Optional[Dict[str, List[int]]] = None,
    # --- transition/threshold vars ---
    include_transition_vars: bool = True,
    transition_ds: Iterable[int] = (1, 2, 3, 4, 5),
    transition_mode: str = "pct_chg_lagged",  # accepted aliases below
    transition_eps: float = 1e-12,
    # --- moving averages of z ---
    include_transition_mas: bool = True,
    transition_ma_windows: Iterable[int] = (5, 22),

    # --- NEW: controlled interpolation ---
    interpolate: bool = False,
    interpolation_method: str = "time",          # "time" (DatetimeIndex) or "linear"
    interpolation_limit_direction: str = "both", # {"forward","backward","both"}
    interpolation_limit: Optional[int] = None,   # max consecutive NaNs to fill; None = no limit
    interpolation_columns: str = "model_inputs", # {"none","rv_only","model_inputs","all"}
    interpolate_before_engineering: bool = True, # recommended True

    dropna: bool = True,
    copy_df: bool = True,
) -> Dict[int, pd.DataFrame]:
    """
    Prepare direct multi-horizon forecasting datasets for RV, including HAR features,
    optional other predictors, and transition/threshold variables.

    Interpolation is applied in a controlled way:
      - default interpolate=False
      - recommended: interpolate=True with interpolation_columns="model_inputs"
      - interpolation occurs BEFORE feature engineering so HAR/z use consistent inputs

    interpolation_columns:
      - "none": no interpolation
      - "rv_only": interpolate only rv_col
      - "model_inputs": interpolate rv_col and other_predictors (if include_other=True)
      - "all": interpolate all numeric columns

    Notes:
      - Avoid interpolating already-shifted targets; this function interpolates raw inputs only.
      - For QLIKE, you typically want y in level or log; choose qlike_scale downstream accordingly.
    """
    if copy_df:
        df = df.copy()

    df = df.sort_index()

    if rv_col not in df.columns:
        raise ValueError(f"rv_col='{rv_col}' not found in df.columns.")
    if not isinstance(df.index, pd.DatetimeIndex) and interpolation_method == "time":
        raise ValueError("interpolation_method='time' requires a DatetimeIndex.")

    # -------------------------
    # Decide which columns to interpolate
    # -------------------------
    def _get_interp_cols(_df: pd.DataFrame) -> List[str]:
        if not interpolate or interpolation_columns == "none":
            return []
        if interpolation_columns == "rv_only":
            return [rv_col]
        if interpolation_columns == "model_inputs":
            cols = [rv_col]
            if include_other and other_predictors is not None:
                missing = [c for c in other_predictors if c not in _df.columns]
                if missing:
                    raise ValueError(f"Missing other_predictors in df: {missing}")
                cols += list(other_predictors)
            return list(dict.fromkeys(cols))  # preserve order, unique
        if interpolation_columns == "all":
            # only numeric columns
            return [c for c in _df.columns if pd.api.types.is_numeric_dtype(_df[c])]
        raise ValueError("interpolation_columns must be one of {'none','rv_only','model_inputs','all'}.")

    def _interpolate_inplace(_df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
        if not cols:
            return _df
        # Interpolate only on numeric columns among cols (skip non-numeric safely)
        cols_num = [c for c in cols if pd.api.types.is_numeric_dtype(_df[c])]
        if not cols_num:
            return _df

        _df[cols_num] = (
            _df[cols_num]
            .interpolate(
                method=interpolation_method,
                limit=interpolation_limit,
                limit_direction=interpolation_limit_direction,
            )
        )
        return _df

    # -------------------------
    # Interpolate raw inputs (recommended) before engineering
    # -------------------------
    if interpolate and interpolate_before_engineering:
        interp_cols = _get_interp_cols(df)
        df = _interpolate_inplace(df, interp_cols)

    # -------------------------
    # Build transformed target base series (from RV)
    # -------------------------
    rv = df[rv_col].astype(float)

    # Your current annualization choice (kept exactly): annualized volatility = 100*sqrt(rv)
    rv_ann = 100 * (np.sqrt(rv))

    if transform == "none":
        rv_t = rv_ann
    elif transform == "log":
        if (rv_ann <= 0).any():
            raise ValueError("transform='log' requires annualized RV to be strictly > 0.")
        rv_t = np.log(rv_ann)
    elif transform == "log1p":
        rv_t = np.log1p(rv_ann)
    else:
        raise ValueError("transform must be one of {'none','log','log1p'}.")

    # HAR features (computed from transformed series rv_t)
    X_har = pd.DataFrame(index=df.index)
    for w in har_windows:
        w = int(w)
        if w <= 0:
            raise ValueError("HAR window sizes must be positive integers.")
        X_har[f"har_{rv_col}_{w}"] = rv_t.rolling(window=w, min_periods=w).mean()

    # Optional other predictors
    X_other = pd.DataFrame(index=df.index)
    if include_other and other_predictors is not None:
        missing = [c for c in other_predictors if c not in df.columns]
        if missing:
            raise ValueError(f"Missing other_predictors in df: {missing}")

        X_other = df[list(other_predictors)].copy()

        # If user wants interpolation AFTER engineering (less recommended), apply here to X_other/rv only.
        if interpolate and (not interpolate_before_engineering):
            interp_cols = _get_interp_cols(pd.concat([df[[rv_col]], X_other], axis=1))
            # _get_interp_cols expects df with those columns; easiest: interpolate X_other directly
            X_other = _interpolate_inplace(X_other, [c for c in interp_cols if c in X_other.columns])

        if add_lags_of_other is not None:
            for name, lags in add_lags_of_other.items():
                if name not in X_other.columns:
                    raise ValueError(f"add_lags_of_other refers to '{name}' not in other_predictors.")
                for L in lags:
                    L = int(L)
                    if L <= 0:
                        raise ValueError("Lags must be positive integers.")
                    X_other[f"{name}_lag{L}"] = X_other[name].shift(L)

    # Transition / threshold variables z and their moving averages
    X_trans = pd.DataFrame(index=df.index)
    if include_transition_vars:
        # Usually better to define transitions on RV in levels (your current choice)
        rv_for_trans = rv

        # Normalize transition_mode aliases
        mode = transition_mode
        if mode in {"pct_chg", "pct_chg_lagged"}:
            mode = "pct_change_lagged"

        for d in transition_ds:
            d = int(d)
            if d <= 0:
                raise ValueError("transition_ds must contain positive integers.")

            if mode == "pct_change_lagged":
                # z_t^(d) = (RV_{t-d} - RV_{t-d-1}) / RV_{t-d-1}
                num = rv_for_trans.shift(d) - rv_for_trans.shift(d + 1)
                den = rv_for_trans.shift(d + 1).abs().clip(lower=transition_eps)
                z = num / den
                base = f"z_{rv_col}_{d}"

            elif mode == "rel_change_from_t":
                # z_t^(d) = (RV_t - RV_{t-d}) / RV_{t-d}
                num = rv_for_trans - rv_for_trans.shift(d)
                den = rv_for_trans.shift(d).abs().clip(lower=transition_eps)
                z = num / den
                base = f"z_{rv_col}_{d}"

            else:
                raise ValueError("transition_mode must be one of {'pct_chg','pct_chg_lagged','pct_change_lagged','rel_change_from_t'}.")

            X_trans[base] = z

            if include_transition_mas:
                for mw in transition_ma_windows:
                    mw = int(mw)
                    if mw <= 1:
                        raise ValueError("transition_ma_windows should contain integers >= 2.")
                    X_trans[f"{base}_ma{mw}"] = z.rolling(window=mw, min_periods=mw).mean()

    # -------------------------
    # Assemble per-horizon datasets
    # -------------------------
    datasets: Dict[int, pd.DataFrame] = {}

    for h in horizons:
        h = int(h)
        if h <= 0:
            raise ValueError("Forecast horizons must be positive integers.")

        y = rv_t.shift(-h).rename("y")  # y(t) = RV_{t+h} (transformed scale)

        data_h = pd.concat([y, X_har, X_trans, X_other], axis=1)

        if dropna:
            data_h = data_h.dropna()

        datasets[h] = data_h

    return datasets

"""
END-TO-END THAR (Threshold HAR) backtesting with:

  Window types:
    1) expanding (train 1996..Y-1)
    2) rolling10y (train Y-10..Y-1)

  Auto-selection of threshold variable z within each training window among user-specified z_candidates.

  Supports MULTIPLE thresholds (m >= 0) using sequential estimation + optional IC selection:
    - Set nthresholds = m (fixed # thresholds), OR
    - Set optthresh = M and ictype in {"bic","aic","hqic"} to select m in {0,...,M} minimizing IC

  Selection rule for choosing z (threshold variable) across candidates:
    - "min_ssr"   : choose z with smallest final SSR
    - "min_bic"   : choose z with smallest BIC
    - "min_aic"   : choose z with smallest AIC
    - "min_hqic"  : choose z with smallest HQIC
    - "max_supLR" : choose z with largest supLR (meaningful primarily when m=1)

Outputs (standardized schema) for each (window_type, horizon):
  out = {
    "daily_results": DataFrame with y_true, y_hat, error, se, ae, qlike + metadata,
    "yearly_metrics": DataFrame with MSFE/MAE/QLIKE by year,
    "overall_metrics": 1-row DataFrame with MSFE/MAE/QLIKE overall
  }

Saving behavior:
  - Daily CSV: drops training-cycle diagnostics columns.
  - Yearly CSV: contains MSFE/MAE/QLIKE/N PLUS training-cycle diagnostics, including:
        nthresholds, thresholds (pipe-separated), nobs_by_regime (pipe-separated)

Assumptions:
  - You already have prepared datasets data_dict[h] (or data[h]) from prepare_rv_forecast_data(...)
  - Each data_h includes: y, har_rv_1, har_rv_5, har_rv_22, and z columns
  - DatetimeIndex on data_h.
"""

from scipy.stats import chi2
from pathlib import Path


# ============================================================
# 1) Losses: daily series + yearly/overall summaries
# ============================================================

def _to_positive_level(y: pd.Series, mode: str) -> pd.Series:
    y = y.astype(float)
    if mode == "level":
        return y
    if mode == "exp":
        return np.exp(y)
    if mode == "auto":
        return np.exp(y) if (y <= 0).any() else y
    raise ValueError("mode must be one of {'level','exp','auto'}")


def qlike_loss(y_true_pos: pd.Series, y_hat_pos: pd.Series, eps: float = 1e-12) -> pd.Series:
    y = y_true_pos.abs().clip(lower=eps)
    f = y_hat_pos.abs().clip(lower=eps)
    return np.log(f) + (y / f)


def add_daily_losses(
    results: pd.DataFrame,
    y_true_col: str = "y_true",
    y_hat_col: str = "y_hat",
    qlike_scale: str = "auto",   # {"auto","level","exp"}
    eps: float = 1e-12,
) -> pd.DataFrame:
    out = results.copy()
    y_true = out[y_true_col].astype(float)
    y_hat = out[y_hat_col].astype(float)

    out["se"] = (y_true - y_hat) ** 2
    out["ae"] = (y_true - y_hat).abs()

    y_true_pos = _to_positive_level(y_true, mode=qlike_scale)
    y_hat_pos = _to_positive_level(y_hat, mode=qlike_scale)
    out["qlike"] = qlike_loss(y_true_pos, y_hat_pos, eps=eps)
    return out


def summarize_losses(
    results_with_losses: pd.DataFrame,
    year_col: str = "test_year",
    loss_cols: Tuple[str, str, str] = ("se", "ae", "qlike"),
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    se_col, ae_col, ql_col = loss_cols

    yearly = (
        results_with_losses
        .groupby(year_col)
        .agg(
            MSFE=(se_col, "mean"),
            MAE=(ae_col, "mean"),
            QLIKE=(ql_col, "mean"),
            N=(se_col, "count"),
        )
        .reset_index()
        .sort_values(year_col)
    )

    overall = pd.DataFrame(
        {
            "MSFE": [results_with_losses[se_col].mean()],
            "MAE": [results_with_losses[ae_col].mean()],
            "QLIKE": [results_with_losses[ql_col].mean()],
            "N": [results_with_losses[se_col].count()],
        }
    )

    return yearly, overall


# ============================================================
# 2) Multi-threshold regression: sequential estimation + optional IC selection
# ============================================================

def _compute_regime_masks(w: np.ndarray, thresholds: List[float]) -> List[np.ndarray]:
    """
    Given w_t and ordered thresholds [g1 < g2 < ... < gm], return boolean masks for m+1 regimes:
      Regime 1: w <= g1
      Regime j: g_{j-1} < w <= g_j
      Regime m+1: w > g_m
    """
    thr = sorted([float(x) for x in thresholds])
    if len(thr) == 0:
        return [np.ones_like(w, dtype=bool)]

    masks = [w <= thr[0]]
    for j in range(1, len(thr)):
        masks.append((w > thr[j-1]) & (w <= thr[j]))
    masks.append(w > thr[-1])
    return masks




def _normalize_switching_spec(
    *,
    x_cols: Optional[Sequence[str]] = None,
    x_common: Optional[Sequence[str]] = None,
    x_switch: Optional[Sequence[str]] = None,
) -> tuple[list[str], list[str]]:
    """
    Backward-compatible predictor specification.
    If x_common/x_switch are not supplied, fall back to x_cols as fully regime-switching.
    """
    if x_common is None and x_switch is None:
        xs = list(x_cols or [])
        return [], xs
    xc = list(x_common or [])
    xs = list(x_switch or [])
    overlap = sorted(set(xc).intersection(xs))
    if overlap:
        raise ValueError(f"x_common and x_switch overlap: {overlap}")
    return xc, xs


def _build_regime_design_from_masks(
    df: pd.DataFrame,
    *,
    x_common: Sequence[str],
    x_switch: Sequence[str],
    masks: Sequence[np.ndarray],
    switch_intercept: bool = False,
) -> pd.DataFrame:
    """
    Build the final OLS design matrix with common terms and regime-specific interacted terms.

    Model form:
        y_t = alpha + W_t'gamma + sum_r I_r(t) X_t' beta_r + e_t
    where W_t = x_common, X_t = x_switch.

    If switch_intercept=True, the common intercept is replaced by regime-specific intercept dummies.
    """
    out = pd.DataFrame(index=df.index)

    if not bool(switch_intercept):
        out["const"] = 1.0

    for c in list(x_common):
        out[c] = df[c].astype(float)

    for r, mask in enumerate(masks, start=1):
        mask_f = mask.astype(float)
        if bool(switch_intercept):
            out[f"const__R{r}"] = mask_f
        for c in list(x_switch):
            out[f"{c}__R{r}"] = df[c].astype(float).values * mask_f

    return out


def _params_table_from_results(
    model_fit: Any,
    *,
    design_columns: Sequence[str],
    x_common: Sequence[str],
    x_switch: Sequence[str],
    n_regimes: int,
    switch_intercept: bool,
    alpha: float = 0.05,
) -> pd.DataFrame:
    params = pd.Series(np.asarray(model_fit.params).ravel(), index=list(design_columns), dtype=float)
    bse = pd.Series(np.asarray(model_fit.bse).ravel(), index=list(design_columns), dtype=float)
    tvals = pd.Series(np.asarray(model_fit.tvalues).ravel(), index=list(design_columns), dtype=float)
    pvals = pd.Series(np.asarray(model_fit.pvalues).ravel(), index=list(design_columns), dtype=float)
    ci = model_fit.conf_int(alpha=alpha)
    if isinstance(ci, np.ndarray):
        ci = pd.DataFrame(ci, index=list(design_columns), columns=["ci_lower", "ci_upper"])
    else:
        ci.columns = ["ci_lower", "ci_upper"]

    rows = []
    for col in design_columns:
        if col == "const":
            regime_index = np.nan
            parameter_group = "common"
            base_name = "const"
        elif col.startswith("const__R"):
            regime_index = int(col.split("__R")[-1])
            parameter_group = "switching"
            base_name = "const"
        elif "__R" in col:
            base_name, reg = col.rsplit("__R", 1)
            regime_index = int(reg)
            parameter_group = "switching"
        else:
            regime_index = np.nan
            parameter_group = "common"
            base_name = col

        rows.append({
            "parameter": col,
            "base_parameter": base_name,
            "parameter_group": parameter_group,
            "regime_index": regime_index,
            "coef": float(params[col]),
            "std_err": float(bse[col]),
            "t_value": float(tvals[col]),
            "p_value": float(pvals[col]),
            "ci_lower": float(ci.loc[col, "ci_lower"]),
            "ci_upper": float(ci.loc[col, "ci_upper"]),
        })

    out = pd.DataFrame(rows)
    out["n_regimes"] = int(n_regimes)
    out["switch_intercept"] = bool(switch_intercept)
    out["x_common"] = [json.dumps(list(x_common))] * len(out)
    out["x_switch"] = [json.dumps(list(x_switch))] * len(out)
    return out



def _fit_piecewise_ols_and_ssr(y: np.ndarray, X: np.ndarray, w: np.ndarray, thresholds: List[float]) -> Tuple[float, List[np.ndarray], List[int]]:
    """
    Fit separate OLS in each regime (intercept already included in X), return:
      - total SSR
      - list of betas per regime (each includes intercept + x_cols)
      - list of regime sample sizes
    Used only for the threshold-search step to keep search fast.
    """
    masks = _compute_regime_masks(w, thresholds)
    ssr_total = 0.0
    betas: List[np.ndarray] = []
    nobs: List[int] = []

    for m in masks:
        Xi = X[m]
        yi = y[m]
        nobs.append(int(len(yi)))

        beta_i = np.linalg.lstsq(Xi, yi, rcond=None)[0]
        res_i = yi - Xi @ beta_i
        ssr_i = float((res_i.T @ res_i)[0, 0])

        betas.append(beta_i.flatten())
        ssr_total += ssr_i

    return float(ssr_total), betas, nobs

def _trimmed_candidates(w: np.ndarray, trim: int) -> np.ndarray:
    """
    Trim candidates to [trim, 100-trim] percentile of w. trim integer in [1,49].
    """
    trim = int(trim)
    if not (1 <= trim <= 49):
        raise ValueError("trim must be an integer in [1,49].")
    lo = np.percentile(w, trim)
    hi = np.percentile(w, 100 - trim)
    return np.unique(w[(w >= lo) & (w <= hi)])


def _ic_values(ssr: float, T: int, k_params: int) -> Dict[str, float]:
    """
    AIC  = T ln(SSR/T) + 2k
    BIC  = T ln(SSR/T) + k ln(T)
    HQIC = T ln(SSR/T) + 2k ln(ln(T))
    """
    ssr = max(float(ssr), 1e-12)
    T = int(T)
    k = int(k_params)
    base = T * np.log(ssr / T)
    return {
        "aic": float(base + 2.0 * k),
        "bic": float(base + k * np.log(T)),
        "hqic": float(base + 2.0 * k * np.log(np.log(T))),
    }



def threshold_regression(
    df: pd.DataFrame,
    y_col: str,
    x_cols: Optional[List[str]] = None,
    q_col: str = "",
    d: int = 1,
    h: int = 0,
    # new flexible switching spec
    x_common: Optional[List[str]] = None,
    x_switch: Optional[List[str]] = None,
    switch_intercept: bool = False,
    cov_type: str = "nonrobust",
    # legacy / compatibility
    conf_level: float = 0.95,
    verbose: bool = False,
    plot_lr: bool = False,
    # multi-threshold controls
    trim: int = 10,
    nthresholds: int = 1,
    optthresh: Optional[int] = None,
    ictype: str = "bic",
    min_regime_obs: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Threshold regression with flexible common vs regime-switching coefficients.

    Standard errors are computed from the final conditional OLS fit given the selected
    threshold(s) and chosen threshold variable. They do NOT account for threshold-search
    uncertainty or z-variable selection uncertainty.
    """
    if plot_lr:
        import matplotlib.pyplot as plt

    xc, xs = _normalize_switching_spec(x_cols=x_cols, x_common=x_common, x_switch=x_switch)
    needed_cols = [y_col, q_col] + xc + xs
    df_clean = df.dropna(subset=list(dict.fromkeys(needed_cols))).copy()
    df_sorted = df_clean.sort_values(by=q_col)

    # Search step uses common intercept + common vars + fully switching block on xs only.
    y = df_sorted[y_col].astype(float).values.reshape(-1, 1)
    search_cols = list(xc) + list(xs)
    X_search = sm.add_constant(df_sorted[search_cols].astype(float).values, has_constant="add")
    w = df_sorted[q_col].astype(float).values

    T, k_search = X_search.shape
    if min_regime_obs is None:
        min_regime_obs = k_search + 1

    candidates = _trimmed_candidates(w, trim=trim)
    if len(candidates) == 0:
        raise ValueError("No threshold candidates after trimming. Check trim and data distribution.")

    model_global = sm.OLS(y, X_search).fit()
    resid_global = y - model_global.predict(X_search).reshape(-1,1)
    sigma2_global = float(np.var(resid_global, ddof=k_search))

    def estimate_sequential(m: int) -> Dict[str, Any]:
        thresholds: List[float] = []
        ssr_by_step: List[float] = []
        for step in range(1, m + 1):
            best_gamma = None
            best_ssr = np.inf
            for gamma in candidates:
                gamma = float(gamma)
                if gamma in thresholds:
                    continue
                trial = sorted(thresholds + [gamma])
                masks = _compute_regime_masks(w, trial)
                if any(int(mask.sum()) < int(min_regime_obs) for mask in masks):
                    continue
                ssr_trial, _, _ = _fit_piecewise_ols_and_ssr(y, X_search, w, trial)
                if ssr_trial < best_ssr:
                    best_ssr = ssr_trial
                    best_gamma = gamma
            if best_gamma is None:
                raise ValueError(
                    f"No feasible split at step {step} for m={m}. Consider lowering min_regime_obs or adjusting trim."
                )
            thresholds.append(best_gamma)
            thresholds = sorted(thresholds)
            ssr_by_step.append(float(best_ssr))
            if verbose:
                print(f"[{q_col}] step {step}/{m}: gamma={best_gamma:.6g}, SSR={best_ssr:.6g}")
        ssr_final, _, nobs = _fit_piecewise_ols_and_ssr(y, X_search, w, thresholds)
        # IC parameter count based on final flexible model, not just search approximation
        k_final = len(_build_regime_design_from_masks(df_sorted, x_common=xc, x_switch=xs,
                                                      masks=_compute_regime_masks(w, thresholds),
                                                      switch_intercept=bool(switch_intercept)).columns)
        ics = _ic_values(ssr_final, T=T, k_params=k_final)
        return {
            "m": m,
            "thresholds": thresholds,
            "ssr": float(ssr_final),
            "ics": ics,
            "nobs_by_regime": nobs,
            "ssr_by_step": ssr_by_step,
        }

    if optthresh is not None:
        max_m = int(optthresh)
        if max_m < 0:
            raise ValueError("optthresh must be >= 0.")
        ict = str(ictype).lower()
        if ict not in {"bic", "aic", "hqic"}:
            raise ValueError("ictype must be one of {'bic','aic','hqic'}.")
        ssr0, _, nobs0 = _fit_piecewise_ols_and_ssr(y, X_search, w, thresholds=[])
        k0 = len(_build_regime_design_from_masks(df_sorted, x_common=xc, x_switch=xs,
                                                 masks=_compute_regime_masks(w, []),
                                                 switch_intercept=bool(switch_intercept)).columns)
        best_fit = {
            "m": 0,
            "thresholds": [],
            "ssr": float(ssr0),
            "ics": _ic_values(ssr0, T=T, k_params=k0),
            "nobs_by_regime": nobs0,
            "ssr_by_step": [],
        }
        best_ic = float(best_fit["ics"][ict])
        for m in range(1, max_m + 1):
            fit_m = estimate_sequential(m)
            ic_m = float(fit_m["ics"][ict])
            if ic_m < best_ic:
                best_ic = ic_m
                best_fit = fit_m
        fit = best_fit
    else:
        m = int(nthresholds)
        if m < 0:
            raise ValueError("nthresholds must be >= 0.")
        if m == 0:
            ssr0, _, nobs0 = _fit_piecewise_ols_and_ssr(y, X_search, w, thresholds=[])
            k0 = len(_build_regime_design_from_masks(df_sorted, x_common=xc, x_switch=xs,
                                                     masks=_compute_regime_masks(w, []),
                                                     switch_intercept=bool(switch_intercept)).columns)
            fit = {
                "m": 0,
                "thresholds": [],
                "ssr": float(ssr0),
                "ics": _ic_values(ssr0, T=T, k_params=k0),
                "nobs_by_regime": nobs0,
                "ssr_by_step": [],
            }
        else:
            fit = estimate_sequential(m)

    m_sel = int(fit["m"])
    thresholds = list(fit["thresholds"])
    ssr_final = float(fit["ssr"])
    ics = fit["ics"]

    masks_final = _compute_regime_masks(w, thresholds)
    X_final_df = _build_regime_design_from_masks(
        df_sorted,
        x_common=xc,
        x_switch=xs,
        masks=masks_final,
        switch_intercept=bool(switch_intercept),
    )
    model_final = sm.OLS(df_sorted[y_col].astype(float).values, X_final_df.values)
    if str(cov_type).lower() == "nonrobust":
        fit_final = model_final.fit()
    else:
        fit_final = model_final.fit(cov_type=str(cov_type))
    params_table = _params_table_from_results(
        fit_final,
        design_columns=list(X_final_df.columns),
        x_common=xc,
        x_switch=xs,
        n_regimes=len(masks_final),
        switch_intercept=bool(switch_intercept),
        alpha=(1.0 - float(conf_level)),
    )

    # derive regime-specific coefficient vectors for prediction
    betas_by_regime = []
    for r in range(1, len(masks_final) + 1):
        coef_map = {}
        if not bool(switch_intercept):
            coef_map["const"] = float(fit_final.params[list(X_final_df.columns).index("const")])
        else:
            coef_map["const"] = float(fit_final.params[list(X_final_df.columns).index(f"const__R{r}")])
        for c in xc:
            coef_map[c] = float(fit_final.params[list(X_final_df.columns).index(c)])
        for c in xs:
            col = f"{c}__R{r}"
            coef_map[c] = float(fit_final.params[list(X_final_df.columns).index(col)])
        betas_by_regime.append(coef_map)

    supLR = float("nan")
    ci_lower = float("nan")
    ci_upper = float("nan")
    thr_est_legacy = float(thresholds[0]) if len(thresholds) > 0 else float("nan")
    regime1_obs = float("nan")
    regime2_obs = float("nan")
    if m_sel == 1:
        ssr_list = []
        q_stars = []
        for gamma in candidates:
            gamma = float(gamma)
            trial = [gamma]
            masks = _compute_regime_masks(w, trial)
            if any(int(mask.sum()) < int(min_regime_obs) for mask in masks):
                continue
            ssr_g, _, nobs_g = _fit_piecewise_ols_and_ssr(y, X_search, w, trial)
            ssr_list.append(ssr_g)
            q_stars.append(gamma)
        if len(ssr_list) > 0:
            ssr_vals = np.array(ssr_list, dtype=float)
            q_stars = np.array(q_stars, dtype=float)
            lr_stat = (ssr_vals - ssr_final) / max(sigma2_global, 1e-12)
            supLR = float(np.max(lr_stat))
            crit_value = chi2.ppf(conf_level, df=1)
            ci_mask = lr_stat <= crit_value
            if np.any(ci_mask):
                ci_lower = float(q_stars[ci_mask].min())
                ci_upper = float(q_stars[ci_mask].max())
            nobs = fit["nobs_by_regime"]
            if len(nobs) >= 2:
                regime1_obs = int(nobs[0])
                regime2_obs = int(nobs[1])
            if plot_lr:
                import matplotlib.pyplot as plt
                plt.figure(figsize=(8, 5))
                plt.plot(q_stars, lr_stat, label="LR Statistic")
                plt.axhline(y=crit_value, linestyle="dashed", color="red", label=f"{conf_level*100:.0f}% Critical Value")
                plt.axvline(x=thr_est_legacy, linestyle="dashed", color="black", label="Estimated Threshold")
                plt.xlabel(f"{q_col} (d={d}, h={h})")
                plt.ylabel("Likelihood Ratio")
                plt.title("Threshold Estimation Confidence Interval (m=1)")
                plt.legend(); plt.tight_layout(); plt.show()

    out = {
        "nthresholds": m_sel,
        "thresholds": thresholds,
        "betas_by_regime": betas_by_regime,
        "nobs_by_regime": fit["nobs_by_regime"],
        "ssr": ssr_final,
        "aic": float(ics["aic"]),
        "bic": float(ics["bic"]),
        "hqic": float(ics["hqic"]),
        "trim": int(trim),
        "min_regime_obs": int(min_regime_obs),
        "k_per_regime": int(k_search),
        "T": int(T),
        "ssr_by_step": fit["ssr_by_step"],
        "SSR_opt": ssr_final,
        "supLR": float(supLR),
        "Threshold Estimate": float(thr_est_legacy),
        "Confidence Interval": (ci_lower, ci_upper),
        "Regime 1 Obs": regime1_obs,
        "Regime 2 Obs": regime2_obs,
        "params_table": params_table,
        "design_columns": list(X_final_df.columns),
        "x_common": list(xc),
        "x_switch": list(xs),
        "switch_intercept": bool(switch_intercept),
        "cov_type": str(cov_type),
        "selection_uncertainty_note": "Standard errors are conditional on the selected threshold(s) and z-variable; they do not account for threshold-selection uncertainty.",
    }
    return out



# ============================================================
# 3) Formal linearity test: H0 linear HAR vs H1 one-threshold THAR
# ============================================================

def _build_linear_design(
    df: pd.DataFrame,
    *,
    x_common: Sequence[str],
    x_switch: Sequence[str],
) -> pd.DataFrame:
    """
    Under H0 all coefficients are common across the sample. Variables in
    x_switch therefore enter once, not interacted with regimes.
    """
    out = pd.DataFrame(index=df.index)
    out["const"] = 1.0
    for c in list(x_common):
        out[c] = df[c].astype(float)
    for c in list(x_switch):
        out[c] = df[c].astype(float)
    return out


def _ols_fit_ssr(y: np.ndarray, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    fitted = X @ beta
    resid = y - fitted
    ssr = float((resid.T @ resid).item())
    return beta, fitted, ssr, resid


def _candidate_thresholds(
    w: np.ndarray,
    *,
    trim: int,
    grid_size: Optional[int] = None,
) -> np.ndarray:
    cand = _trimmed_candidates(w, trim=trim)
    if grid_size is not None and len(cand) > int(grid_size):
        probs = np.linspace(trim / 100.0, 1.0 - trim / 100.0, int(grid_size))
        cand = np.unique(np.quantile(w, probs))
    return cand


def _fit_fixed_gamma_alt_ssr(
    df: pd.DataFrame,
    *,
    y_col: str,
    z_col: str,
    gamma: float,
    x_common: Sequence[str],
    x_switch: Sequence[str],
    switch_intercept: bool,
) -> Tuple[float, int, pd.DataFrame]:
    w = df[z_col].astype(float).to_numpy()
    masks = [w <= gamma, w > gamma]
    X_alt_df = _build_regime_design_from_masks(
        df,
        x_common=x_common,
        x_switch=x_switch,
        masks=masks,
        switch_intercept=bool(switch_intercept),
    )
    y = df[y_col].astype(float).to_numpy().reshape(-1, 1)
    X_alt = X_alt_df.to_numpy(dtype=float)
    _, _, ssr1, _ = _ols_fit_ssr(y, X_alt)
    return float(ssr1), int(X_alt.shape[1]), X_alt_df


def _sup_lr_for_one_z(
    df: pd.DataFrame,
    *,
    y_col: str,
    z_col: str,
    x_common: Sequence[str],
    x_switch: Sequence[str],
    switch_intercept: bool,
    trim: int,
    min_regime_obs: Optional[int],
    grid_size: Optional[int],
    null_ssr: Optional[float] = None,
) -> Dict[str, Any]:
    """
    supLR(z) = sup_gamma n * log(SSR0 / SSR1(gamma))
    where SSR0 is the linear HAR SSR and SSR1(gamma) is the THAR SSR at gamma.
    """
    needed = [y_col, z_col] + list(x_common) + list(x_switch)
    dfi = df.dropna(subset=list(dict.fromkeys(needed))).copy()
    if len(dfi) == 0:
        raise ValueError(f"No usable observations for z_col='{z_col}'.")

    y = dfi[y_col].astype(float).to_numpy().reshape(-1, 1)
    X0_df = _build_linear_design(dfi, x_common=x_common, x_switch=x_switch)
    X0 = X0_df.to_numpy(dtype=float)
    _, _, ssr0_local, _ = _ols_fit_ssr(y, X0)
    ssr0 = float(ssr0_local if null_ssr is None else null_ssr)

    w = dfi[z_col].astype(float).to_numpy()
    k0 = X0.shape[1]
    if min_regime_obs is None:
        min_regime_obs = k0 + 1

    candidates = _candidate_thresholds(w, trim=trim, grid_size=grid_size)
    if len(candidates) == 0:
        raise ValueError(f"No threshold candidates remain after trimming for z_col='{z_col}'.")

    rows: List[Dict[str, Any]] = []
    best_lr = -np.inf
    best_gamma = np.nan
    best_ssr1 = np.nan
    best_k1 = np.nan

    for gamma in candidates:
        gamma = float(gamma)
        n_left = int(np.sum(w <= gamma))
        n_right = int(np.sum(w > gamma))
        if (n_left < int(min_regime_obs)) or (n_right < int(min_regime_obs)):
            continue

        ssr1, k1, _ = _fit_fixed_gamma_alt_ssr(
            dfi,
            y_col=y_col,
            z_col=z_col,
            gamma=gamma,
            x_common=x_common,
            x_switch=x_switch,
            switch_intercept=bool(switch_intercept),
        )
        lr = float(len(dfi) * np.log(max(ssr0, 1e-12) / max(ssr1, 1e-12)))
        rows.append({
            "z_col": z_col,
            "gamma": gamma,
            "n_left": n_left,
            "n_right": n_right,
            "SSR0": float(ssr0),
            "SSR1": float(ssr1),
            "k0": int(k0),
            "k1": int(k1),
            "LR": lr,
        })
        if lr > best_lr:
            best_lr = lr
            best_gamma = gamma
            best_ssr1 = ssr1
            best_k1 = k1

    if not np.isfinite(best_lr):
        raise ValueError(
            f"No feasible gamma for z_col='{z_col}'. Try lowering min_regime_obs or increasing the sample."
        )

    return {
        "z_col": z_col,
        "supLR": float(best_lr),
        "gamma_hat": float(best_gamma),
        "SSR0": float(ssr0),
        "SSR1_best": float(best_ssr1),
        "k0": int(k0),
        "k1": int(best_k1),
        "nobs": int(len(dfi)),
        "grid": pd.DataFrame(rows).sort_values("gamma").reset_index(drop=True),
    }


def _wild_weights_rademacher(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.choice(np.array([-1.0, 1.0]), size=int(n), replace=True)


def _wild_weights_mammen(n: int, rng: np.random.Generator) -> np.ndarray:
    a = (1.0 - np.sqrt(5.0)) / 2.0
    b = (1.0 + np.sqrt(5.0)) / 2.0
    p_b = (np.sqrt(5.0) - 1.0) / (2.0 * np.sqrt(5.0))
    u = rng.uniform(size=int(n))
    return np.where(u < p_b, b, a)


def _bootstrap_null_y(
    fitted0: np.ndarray,
    resid0: np.ndarray,
    *,
    bootstrap_type: str,
    wild_dist: str,
    rng: np.random.Generator,
) -> np.ndarray:
    e = resid0.reshape(-1, 1).astype(float)
    e = e - e.mean()
    n = e.shape[0]

    btype = str(bootstrap_type).lower()
    if btype == "residual":
        draw = rng.choice(e.ravel(), size=n, replace=True).reshape(-1, 1)
        return fitted0 + draw

    if btype == "wild":
        if str(wild_dist).lower() == "mammen":
            w = _wild_weights_mammen(n, rng).reshape(-1, 1)
        else:
            w = _wild_weights_rademacher(n, rng).reshape(-1, 1)
        return fitted0 + e * w

    raise ValueError("bootstrap_type must be one of {'wild','residual'}.")


def hansen_linear_vs_thar_test(
    train: pd.DataFrame,
    *,
    y_col: str,
    z_candidates: Sequence[str],
    x_cols: Optional[Sequence[str]] = None,
    x_common: Optional[Sequence[str]] = None,
    x_switch: Optional[Sequence[str]] = None,
    switch_intercept: bool = False,
    trim: int = 10,
    min_regime_obs: Optional[int] = None,
    grid_size: Optional[int] = None,
    bootstrap: int = 499,
    bootstrap_type: str = "wild",
    wild_dist: str = "rademacher",
    random_state: Optional[int] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Formal bootstrap sup-LR test of:

        H0: linear HAR (no threshold effect)
        H1: one-threshold THAR

    The bootstrap recomputes the full search over both threshold variable z and
    threshold value gamma, so the p-value reflects data-driven z-selection.
    """
    xc, xs = _normalize_switching_spec(x_cols=x_cols, x_common=x_common, x_switch=x_switch)
    z_cols = [z for z in list(z_candidates) if z in train.columns]
    if len(z_cols) == 0:
        raise ValueError("None of the requested z_candidates are present in `train`.")

    needed = [y_col] + z_cols + list(xc) + list(xs)
    df = train.dropna(subset=list(dict.fromkeys(needed))).copy()
    if len(df) == 0:
        raise ValueError("No usable observations remain after dropping NaNs for the linearity test.")

    X0_df = _build_linear_design(df, x_common=xc, x_switch=xs)
    X0 = X0_df.to_numpy(dtype=float)
    y = df[y_col].astype(float).to_numpy().reshape(-1, 1)
    _, fitted0, ssr0, resid0 = _ols_fit_ssr(y, X0)

    obs_rows: List[Dict[str, Any]] = []
    obs_grids: Dict[str, pd.DataFrame] = {}
    for z in z_cols:
        out_z = _sup_lr_for_one_z(
            df,
            y_col=y_col,
            z_col=z,
            x_common=xc,
            x_switch=xs,
            switch_intercept=bool(switch_intercept),
            trim=int(trim),
            min_regime_obs=min_regime_obs,
            grid_size=grid_size,
            null_ssr=float(ssr0),
        )
        obs_rows.append({
            "z_col": z,
            "supLR": out_z["supLR"],
            "gamma_hat": out_z["gamma_hat"],
            "SSR0": out_z["SSR0"],
            "SSR1_best": out_z["SSR1_best"],
            "k0": out_z["k0"],
            "k1": out_z["k1"],
            "nobs": out_z["nobs"],
        })
        obs_grids[z] = out_z["grid"]

    screen_obs = pd.DataFrame(obs_rows).sort_values(["supLR", "SSR1_best"], ascending=[False, True]).reset_index(drop=True)
    best_obs = screen_obs.iloc[0]
    supLR_obs = float(best_obs["supLR"])
    best_z = str(best_obs["z_col"])
    best_gamma = float(best_obs["gamma_hat"])

    rng = np.random.default_rng(random_state)
    boot_stats = np.empty(int(bootstrap), dtype=float)
    for b in range(int(bootstrap)):
        y_star = _bootstrap_null_y(
            fitted0=fitted0,
            resid0=resid0,
            bootstrap_type=str(bootstrap_type),
            wild_dist=str(wild_dist),
            rng=rng,
        )
        df_star = df.copy()
        df_star[y_col] = y_star.ravel()

        sup_vals = []
        for z in z_cols:
            out_z_star = _sup_lr_for_one_z(
                df_star,
                y_col=y_col,
                z_col=z,
                x_common=xc,
                x_switch=xs,
                switch_intercept=bool(switch_intercept),
                trim=int(trim),
                min_regime_obs=min_regime_obs,
                grid_size=grid_size,
                null_ssr=None,
            )
            sup_vals.append(float(out_z_star["supLR"]))
        boot_stats[b] = float(np.max(sup_vals))
        if verbose and ((b + 1) % 50 == 0 or (b + 1) == int(bootstrap)):
            pcur = (1.0 + np.sum(boot_stats[: b + 1] >= supLR_obs)) / (b + 2.0)
            print(f"[linearity test] bootstrap {b + 1}/{bootstrap} done | current p~{pcur:.4f}")

    pval = float((1.0 + np.sum(boot_stats >= supLR_obs)) / (int(bootstrap) + 1.0))

    return {
        "null_model": "linear HAR",
        "alternative_model": "one-threshold THAR",
        "statistic": "supLR = sup_{z,gamma} n * log(SSR0 / SSR1(z,gamma))",
        "bootstrap_type": str(bootstrap_type),
        "wild_dist": str(wild_dist),
        "bootstrap_reps": int(bootstrap),
        "trim": int(trim),
        "grid_size": None if grid_size is None else int(grid_size),
        "supLR_obs": float(supLR_obs),
        "p_value": float(pval),
        "reject_10pct": bool(pval < 0.10),
        "reject_5pct": bool(pval < 0.05),
        "reject_1pct": bool(pval < 0.01),
        "best_z": best_z,
        "best_gamma": float(best_gamma),
        "screen_obs": screen_obs,
        "grid_obs_best_z": obs_grids[best_z],
        "bootstrap_stats": pd.DataFrame({"supLR_boot": boot_stats}),
    }


def select_threshold_variable_with_linearity_gate(
    train: pd.DataFrame,
    y_col: str,
    x_cols: Optional[List[str]],
    z_candidates: List[str],
    d_for_label: int = 1,
    h_for_label: int = 0,
    trim: int = 10,
    nthresholds: int = 1,
    optthresh: Optional[int] = None,
    ictype: str = "bic",
    min_regime_obs: Optional[int] = None,
    selection: str = "min_ssr",
    conf_level: float = 0.95,
    verbose: bool = False,
    x_common: Optional[List[str]] = None,
    x_switch: Optional[List[str]] = None,
    switch_intercept: bool = False,
    cov_type: str = "nonrobust",
    alpha_gate: float = 0.05,
    force_linear_if_not_reject: bool = True,
    bootstrap: int = 499,
    bootstrap_type: str = "wild",
    wild_dist: str = "rademacher",
    grid_size: Optional[int] = None,
    random_state: Optional[int] = None,
) -> Tuple[str, Dict[str, Any], pd.DataFrame, Dict[str, Any]]:
    """
    1) Run the formal bootstrap linearity test.
    2) Run the usual threshold-variable selection.
    3) Optionally force the final fitted model back to linear if the null of
       linear HAR is not rejected.
    """
    test_out = hansen_linear_vs_thar_test(
        train,
        y_col=y_col,
        z_candidates=z_candidates,
        x_cols=x_cols,
        x_common=x_common,
        x_switch=x_switch,
        switch_intercept=bool(switch_intercept),
        trim=int(trim),
        min_regime_obs=min_regime_obs,
        grid_size=grid_size,
        bootstrap=int(bootstrap),
        bootstrap_type=str(bootstrap_type),
        wild_dist=str(wild_dist),
        random_state=random_state,
        verbose=verbose,
    )

    z_best, fit_best, screen = select_threshold_variable(
        train=train,
        y_col=y_col,
        x_cols=x_cols,
        z_candidates=z_candidates,
        d_for_label=d_for_label,
        h_for_label=h_for_label,
        trim=int(trim),
        nthresholds=int(nthresholds),
        optthresh=optthresh,
        ictype=str(ictype),
        min_regime_obs=min_regime_obs,
        selection=str(selection),
        conf_level=float(conf_level),
        verbose=verbose,
        x_common=x_common,
        x_switch=x_switch,
        switch_intercept=bool(switch_intercept),
        cov_type=str(cov_type),
    )

    fit_best["linearity_test"] = test_out
    fit_best["linearity_gate_alpha"] = float(alpha_gate)
    fit_best["linearity_gate_forced_linear"] = False
    fit_best["selected_by"] = "usual_threshold_selection"

    if force_linear_if_not_reject and (float(test_out["p_value"]) >= float(alpha_gate)):
        z_gate = str(test_out["best_z"])
        fit_linear = threshold_regression(
            train,
            y_col=y_col,
            x_cols=x_cols,
            q_col=z_gate,
            d=d_for_label,
            h=h_for_label,
            x_common=x_common,
            x_switch=x_switch,
            switch_intercept=bool(switch_intercept),
            cov_type=str(cov_type),
            conf_level=float(conf_level),
            verbose=False,
            plot_lr=False,
            trim=int(trim),
            nthresholds=0,
            optthresh=None,
            ictype=str(ictype),
            min_regime_obs=min_regime_obs,
        )
        fit_linear["linearity_test"] = test_out
        fit_linear["linearity_gate_alpha"] = float(alpha_gate)
        fit_linear["linearity_gate_forced_linear"] = True
        fit_linear["selected_by"] = "formal_linearity_gate"
        return z_gate, fit_linear, screen, test_out

    return z_best, fit_best, screen, test_out


def _linearity_summary_fields(thr_fit: Dict[str, Any]) -> Dict[str, Any]:
    lt = thr_fit.get("linearity_test", {}) if isinstance(thr_fit, dict) else {}
    if not isinstance(lt, dict):
        lt = {}
    return {
        "linearity_test_enabled": bool(len(lt) > 0),
        "linearity_gate_alpha": float(thr_fit.get("linearity_gate_alpha", np.nan)) if isinstance(thr_fit, dict) else np.nan,
        "linearity_pvalue": float(lt.get("p_value", np.nan)),
        "linearity_supLR_obs": float(lt.get("supLR_obs", np.nan)),
        "linearity_reject_10pct": bool(lt.get("reject_10pct", False)),
        "linearity_reject_5pct": bool(lt.get("reject_5pct", False)),
        "linearity_reject_1pct": bool(lt.get("reject_1pct", False)),
        "linearity_best_z": str(lt.get("best_z", "")),
        "linearity_best_gamma": float(lt.get("best_gamma", np.nan)),
        "linearity_bootstrap_reps": int(lt.get("bootstrap_reps", 0)) if len(lt) > 0 else np.nan,
        "linearity_bootstrap_type": str(lt.get("bootstrap_type", "")),
        "linearity_wild_dist": str(lt.get("wild_dist", "")),
        "linearity_grid_size": int(lt.get("grid_size")) if lt.get("grid_size") is not None else np.nan,
        "linearity_forced_linear": bool(thr_fit.get("linearity_gate_forced_linear", False)) if isinstance(thr_fit, dict) else False,
        "selected_by": str(thr_fit.get("selected_by", "")) if isinstance(thr_fit, dict) else "",
        "final_model_is_linear": bool(int(thr_fit.get("nthresholds", 1)) == 0) if isinstance(thr_fit, dict) else False,
    }



# ============================================================
# 4) z-selection helper (updated for multi-threshold support)
# ============================================================

def _resolve_z_candidate(df: pd.DataFrame, z: str) -> Optional[str]:
    return z if z in df.columns else None



def select_threshold_variable(
    train: pd.DataFrame,
    y_col: str,
    x_cols: Optional[List[str]],
    z_candidates: List[str],
    d_for_label: int = 1,
    h_for_label: int = 0,
    trim: int = 10,
    nthresholds: int = 1,
    optthresh: Optional[int] = None,
    ictype: str = "bic",
    min_regime_obs: Optional[int] = None,
    selection: str = "min_ssr",
    conf_level: float = 0.95,
    verbose: bool = False,
    x_common: Optional[List[str]] = None,
    x_switch: Optional[List[str]] = None,
    switch_intercept: bool = False,
    cov_type: str = "nonrobust",
) -> Tuple[str, Dict[str, Any], pd.DataFrame]:
    rows = []
    fits: Dict[str, Dict[str, Any]] = {}
    for z in z_candidates:
        if z not in train.columns:
            continue
        fit = threshold_regression(
            train,
            y_col=y_col,
            x_cols=x_cols,
            q_col=z,
            d=d_for_label,
            h=h_for_label,
            x_common=x_common,
            x_switch=x_switch,
            switch_intercept=switch_intercept,
            cov_type=cov_type,
            conf_level=conf_level,
            verbose=False,
            plot_lr=False,
            trim=trim,
            nthresholds=nthresholds,
            optthresh=optthresh,
            ictype=ictype,
            min_regime_obs=min_regime_obs,
        )
        fits[z] = fit
        rows.append({
            "z_col": z,
            "nthresholds": fit["nthresholds"],
            "thresholds": fit["thresholds"],
            "nobs_by_regime": fit["nobs_by_regime"],
            "SSR_opt": fit["SSR_opt"],
            "supLR": fit["supLR"],
            "aic": fit["aic"],
            "bic": fit["bic"],
            "hqic": fit["hqic"],
            "c_hat": fit["Threshold Estimate"],
            "ci_lower": fit["Confidence Interval"][0],
            "ci_upper": fit["Confidence Interval"][1],
            "regime1_obs": fit["Regime 1 Obs"],
            "regime2_obs": fit["Regime 2 Obs"],
        })
    screen = pd.DataFrame(rows)
    if len(screen) == 0:
        raise ValueError("None of the z_candidates were found / estimable in the training sample.")
    sel = str(selection).lower()
    if sel == "min_ssr":
        z_best = screen.sort_values(["SSR_opt", "bic", "aic"]).iloc[0]["z_col"]
    elif sel == "max_suplr":
        z_best = screen.sort_values(["supLR", "SSR_opt"], ascending=[False, True]).iloc[0]["z_col"]
    elif sel == "min_bic":
        z_best = screen.sort_values(["bic", "SSR_opt"]).iloc[0]["z_col"]
    elif sel == "min_aic":
        z_best = screen.sort_values(["aic", "SSR_opt"]).iloc[0]["z_col"]
    elif sel == "min_hqic":
        z_best = screen.sort_values(["hqic", "SSR_opt"]).iloc[0]["z_col"]
    else:
        raise ValueError("selection must be one of {'min_ssr','max_supLR','min_bic','min_aic','min_hqic'}")
    if verbose:
        print(f"Selected threshold variable: {z_best}")
    return str(z_best), fits[str(z_best)], screen.sort_values(["SSR_opt"]).reset_index(drop=True)


# ============================================================
# 4) THAR prediction (UPDATED: multi-threshold regimes)
# ============================================================


def predict_thar_from_threshold_regression(
    test: pd.DataFrame,
    x_cols: Optional[List[str]],
    z_col: str,
    thr_results: Dict[str, Any],
    x_common: Optional[List[str]] = None,
    x_switch: Optional[List[str]] = None,
) -> pd.Series:
    thresholds = list(thr_results.get("thresholds", []))
    xc, xs = _normalize_switching_spec(x_cols=x_cols, x_common=x_common, x_switch=x_switch)
    masks = _compute_regime_masks(test[z_col].astype(float).values, thresholds)
    X_df = _build_regime_design_from_masks(
        test,
        x_common=xc,
        x_switch=xs,
        masks=masks,
        switch_intercept=bool(thr_results.get("switch_intercept", False)),
    )
    design_columns = list(thr_results.get("design_columns", list(X_df.columns)))
    if list(X_df.columns) != design_columns:
        X_df = X_df.reindex(columns=design_columns)
    params = []
    for c in design_columns:
        if c == "const":
            params.append(float(thr_results["betas_by_regime"][0].get("const", 0.0)))
        elif c.startswith("const__R"):
            r = int(c.split("__R")[-1]) - 1
            params.append(float(thr_results["betas_by_regime"][r].get("const", 0.0)))
        elif "__R" in c:
            base, reg = c.rsplit("__R", 1)
            params.append(float(thr_results["betas_by_regime"][int(reg)-1].get(base, 0.0)))
        else:
            params.append(float(thr_results["betas_by_regime"][0].get(c, 0.0)))
    y_hat = X_df.values @ np.asarray(params, dtype=float).reshape(-1, 1)
    return pd.Series(y_hat.ravel(), index=test.index, name="y_hat")


# ============================================================
# 5) Window slicing helpers
# ============================================================

def _assert_datetime_index(df: pd.DataFrame) -> None:
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame index must be a pandas DatetimeIndex.")

def _year_slice(df: pd.DataFrame, start_year: int, end_year: int) -> pd.DataFrame:
    return df.loc[f"{start_year}-01-01": f"{end_year}-12-31"]



# ============================================================
# 6) THAR OOS loops: expanding and rolling10y (annual refits)
# ============================================================


def _attach_param_metadata(
    params_df: pd.DataFrame,
    *,
    test_year: int,
    train_start_year: int,
    train_end_year: int,
    z_chosen: str,
    thresholds: Sequence[float],
    nthresholds: int,
    nobs_by_regime: Sequence[int],
    window_type: str,
    horizon: int,
    selection_rule: str,
    cov_type: str,
    linearity_summary: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    out = params_df.copy()
    out["test_year"] = int(test_year)
    out["train_start_year"] = int(train_start_year)
    out["train_end_year"] = int(train_end_year)
    out["z_chosen"] = str(z_chosen)
    out["thresholds"] = json.dumps(list(thresholds))
    out["nthresholds"] = int(nthresholds)
    out["nobs_by_regime"] = json.dumps(list(nobs_by_regime))
    out["window_type"] = str(window_type)
    out["horizon"] = int(horizon)
    out["selection_rule"] = str(selection_rule)
    out["cov_type"] = str(cov_type)
    if linearity_summary:
        for k, v in linearity_summary.items():
            out[k] = v
    return out



def thar_forecast_by_year_expanding_autoselect_z(
    data_h: pd.DataFrame,
    x_cols: Optional[List[str]],
    z_candidates: List[str],
    y_col: str = "y",
    selection: str = "min_ssr",
    d_for_label: int = 1,
    conf_level: float = 0.95,
    trim: int = 10,
    nthresholds: int = 1,
    optthresh: Optional[int] = None,
    ictype: str = "bic",
    min_regime_obs: Optional[int] = None,
    initial_train_start_year: int = 1996,
    initial_train_end_year: int = 2005,
    oos_start_year: int = 2006,
    oos_end_year: Optional[int] = None,
    min_obs_train: int = 200,
    verbose_select: bool = False,
    x_common: Optional[List[str]] = None,
    x_switch: Optional[List[str]] = None,
    switch_intercept: bool = False,
    cov_type: str = "nonrobust",
    horizon: int = 1,
    enable_linearity_test: bool = False,
    linearity_alpha: float = 0.05,
    linearity_force_linear_if_not_reject: bool = True,
    linearity_bootstrap: int = 499,
    linearity_bootstrap_type: str = "wild",
    linearity_wild_dist: str = "rademacher",
    linearity_grid_size: Optional[int] = 100,
    linearity_random_state: Optional[int] = 123,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    _assert_datetime_index(data_h)
    df = data_h.sort_index().copy()
    if oos_end_year is None:
        oos_end_year = int(df.index.max().year)
    out_rows = []
    param_rows = []
    for test_year in range(oos_start_year, oos_end_year + 1):
        train_start_year = initial_train_start_year
        train_end_year = test_year - 1
        if test_year == oos_start_year and train_end_year != initial_train_end_year:
            raise ValueError(f"Expanding implied initial train_end_year={train_end_year}, but initial_train_end_year={initial_train_end_year}.")
        train = _year_slice(df, train_start_year, train_end_year)
        test = _year_slice(df, test_year, test_year)
        if len(test) == 0:
            continue
        if len(train) < min_obs_train:
            continue
        z_resolved = [zr for z in z_candidates if (zr := _resolve_z_candidate(train, z)) is not None]
        if len(z_resolved) == 0:
            raise ValueError(f"No z candidates found in training data columns for year {test_year}.")

        if bool(enable_linearity_test):
            seed_i = _derive_random_state(linearity_random_state, "expanding", horizon, test_year)
            z_chosen, thr_fit, _screen, _lin_test = select_threshold_variable_with_linearity_gate(
                train=train,
                y_col=y_col,
                x_cols=x_cols,
                x_common=x_common,
                x_switch=x_switch,
                z_candidates=z_resolved,
                d_for_label=d_for_label,
                h_for_label=0,
                trim=trim,
                nthresholds=nthresholds,
                optthresh=optthresh,
                ictype=ictype,
                min_regime_obs=min_regime_obs,
                conf_level=conf_level,
                selection=selection,
                verbose=verbose_select,
                switch_intercept=switch_intercept,
                cov_type=cov_type,
                alpha_gate=linearity_alpha,
                force_linear_if_not_reject=linearity_force_linear_if_not_reject,
                bootstrap=linearity_bootstrap,
                bootstrap_type=linearity_bootstrap_type,
                wild_dist=linearity_wild_dist,
                grid_size=linearity_grid_size,
                random_state=seed_i,
            )
        else:
            z_chosen, thr_fit, _screen = select_threshold_variable(
                train=train, y_col=y_col, x_cols=x_cols, x_common=x_common, x_switch=x_switch,
                z_candidates=z_resolved, d_for_label=d_for_label, h_for_label=0,
                trim=trim, nthresholds=nthresholds, optthresh=optthresh, ictype=ictype,
                min_regime_obs=min_regime_obs, conf_level=conf_level, selection=selection,
                verbose=verbose_select, switch_intercept=switch_intercept, cov_type=cov_type,
            )

        y_hat = predict_thar_from_threshold_regression(
            test=test, x_cols=x_cols, x_common=x_common, x_switch=x_switch,
            z_col=z_chosen, thr_results=thr_fit
        )
        res = pd.DataFrame({"y_true": test[y_col].astype(float), "y_hat": y_hat.astype(float)}, index=test.index)
        res["error"] = res["y_true"] - res["y_hat"]
        res["train_start_year"] = train_start_year
        res["train_end_year"] = train_end_year
        res["test_year"] = test_year
        res["n_train"] = len(train)
        res["n_test"] = len(test)
        res["n_train_screen"] = len(train)
        res["n_train_full_window"] = len(train)
        res["z_chosen"] = z_chosen
        res["selection_rule"] = selection
        res["SSR_opt"] = thr_fit["SSR_opt"]
        res["supLR"] = thr_fit["supLR"]
        res["c_hat"] = thr_fit["Threshold Estimate"]
        res["ci_lower"] = thr_fit["Confidence Interval"][0]
        res["ci_upper"] = thr_fit["Confidence Interval"][1]
        res["regime1_obs"] = thr_fit["Regime 1 Obs"]
        res["regime2_obs"] = thr_fit["Regime 2 Obs"]
        res["nthresholds"] = thr_fit["nthresholds"]
        res["thresholds"] = [thr_fit["thresholds"]] * len(res)
        res["nobs_by_regime"] = [thr_fit["nobs_by_regime"]] * len(res)
        res["x_common"] = [json.dumps(thr_fit.get("x_common", []))] * len(res)
        res["x_switch"] = [json.dumps(thr_fit.get("x_switch", []))] * len(res)
        res["switch_intercept"] = bool(thr_fit.get("switch_intercept", False))
        res["cov_type"] = str(thr_fit.get("cov_type", cov_type))

        lin_fields = _linearity_summary_fields(thr_fit)
        for k, v in lin_fields.items():
            res[k] = v

        out_rows.append(res)
        param_rows.append(_attach_param_metadata(
            thr_fit["params_table"],
            test_year=test_year,
            train_start_year=train_start_year,
            train_end_year=train_end_year,
            z_chosen=z_chosen,
            thresholds=thr_fit["thresholds"],
            nthresholds=thr_fit["nthresholds"],
            nobs_by_regime=thr_fit["nobs_by_regime"],
            window_type="expanding",
            horizon=horizon,
            selection_rule=selection,
            cov_type=thr_fit.get("cov_type", cov_type),
            linearity_summary=lin_fields,
        ))
    if len(out_rows) == 0:
        raise ValueError("No THAR OOS results were produced. Check date index and year ranges.")
    return pd.concat(out_rows).sort_index(), pd.concat(param_rows, ignore_index=True) if param_rows else pd.DataFrame()



def thar_forecast_by_year_rolling10y_autoselect_z(
    data_h: pd.DataFrame,
    x_cols: Optional[List[str]],
    z_candidates: List[str],
    y_col: str = "y",
    selection: str = "min_ssr",
    d_for_label: int = 1,
    conf_level: float = 0.95,
    trim: int = 10,
    nthresholds: int = 1,
    optthresh: Optional[int] = None,
    ictype: str = "bic",
    min_regime_obs: Optional[int] = None,
    window_years: int = 10,
    initial_train_start_year: int = 1996,
    initial_train_end_year: int = 2005,
    oos_start_year: int = 2006,
    oos_end_year: Optional[int] = None,
    min_obs_train: int = 200,
    verbose_select: bool = False,
    x_common: Optional[List[str]] = None,
    x_switch: Optional[List[str]] = None,
    switch_intercept: bool = False,
    cov_type: str = "nonrobust",
    horizon: int = 1,
    enable_linearity_test: bool = False,
    linearity_alpha: float = 0.05,
    linearity_force_linear_if_not_reject: bool = True,
    linearity_bootstrap: int = 499,
    linearity_bootstrap_type: str = "wild",
    linearity_wild_dist: str = "rademacher",
    linearity_grid_size: Optional[int] = 100,
    linearity_random_state: Optional[int] = 123,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    _assert_datetime_index(data_h)
    df = data_h.sort_index().copy()
    if oos_end_year is None:
        oos_end_year = int(df.index.max().year)
    out_rows = []
    param_rows = []
    for test_year in range(oos_start_year, oos_end_year + 1):
        train_end_year = test_year - 1
        train_start_year = train_end_year - window_years + 1
        if test_year == oos_start_year:
            if train_start_year != initial_train_start_year or train_end_year != initial_train_end_year:
                raise ValueError(f"Initial rolling window implied [{train_start_year},{train_end_year}] does not match specified initial [{initial_train_start_year},{initial_train_end_year}].")
        train = _year_slice(df, train_start_year, train_end_year)
        test = _year_slice(df, test_year, test_year)
        if len(test) == 0:
            continue
        if len(train) < min_obs_train:
            continue
        z_resolved = [zr for z in z_candidates if (zr := _resolve_z_candidate(train, z)) is not None]
        if len(z_resolved) == 0:
            raise ValueError(f"No z candidates found in training data columns for year {test_year}.")

        if bool(enable_linearity_test):
            seed_i = _derive_random_state(linearity_random_state, "rolling10y", horizon, test_year)
            z_chosen, thr_fit, _screen, _lin_test = select_threshold_variable_with_linearity_gate(
                train=train,
                y_col=y_col,
                x_cols=x_cols,
                x_common=x_common,
                x_switch=x_switch,
                z_candidates=z_resolved,
                d_for_label=d_for_label,
                h_for_label=0,
                trim=trim,
                nthresholds=nthresholds,
                optthresh=optthresh,
                ictype=ictype,
                min_regime_obs=min_regime_obs,
                conf_level=conf_level,
                selection=selection,
                verbose=verbose_select,
                switch_intercept=switch_intercept,
                cov_type=cov_type,
                alpha_gate=linearity_alpha,
                force_linear_if_not_reject=linearity_force_linear_if_not_reject,
                bootstrap=linearity_bootstrap,
                bootstrap_type=linearity_bootstrap_type,
                wild_dist=linearity_wild_dist,
                grid_size=linearity_grid_size,
                random_state=seed_i,
            )
        else:
            z_chosen, thr_fit, _screen = select_threshold_variable(
                train=train, y_col=y_col, x_cols=x_cols, x_common=x_common, x_switch=x_switch,
                z_candidates=z_resolved, d_for_label=d_for_label, h_for_label=0,
                trim=trim, nthresholds=nthresholds, optthresh=optthresh, ictype=ictype,
                min_regime_obs=min_regime_obs, conf_level=conf_level, selection=selection,
                verbose=verbose_select, switch_intercept=switch_intercept, cov_type=cov_type,
            )

        y_hat = predict_thar_from_threshold_regression(
            test=test, x_cols=x_cols, x_common=x_common, x_switch=x_switch,
            z_col=z_chosen, thr_results=thr_fit
        )
        res = pd.DataFrame({"y_true": test[y_col].astype(float), "y_hat": y_hat.astype(float)}, index=test.index)
        res["error"] = res["y_true"] - res["y_hat"]
        res["train_start_year"] = train_start_year
        res["train_end_year"] = train_end_year
        res["test_year"] = test_year
        res["n_train"] = len(train)
        res["n_test"] = len(test)
        res["n_train_screen"] = len(train)
        res["n_train_full_window"] = len(train)
        res["z_chosen"] = z_chosen
        res["selection_rule"] = selection
        res["SSR_opt"] = thr_fit["SSR_opt"]
        res["supLR"] = thr_fit["supLR"]
        res["c_hat"] = thr_fit["Threshold Estimate"]
        res["ci_lower"] = thr_fit["Confidence Interval"][0]
        res["ci_upper"] = thr_fit["Confidence Interval"][1]
        res["regime1_obs"] = thr_fit["Regime 1 Obs"]
        res["regime2_obs"] = thr_fit["Regime 2 Obs"]
        res["nthresholds"] = thr_fit["nthresholds"]
        res["thresholds"] = [thr_fit["thresholds"]] * len(res)
        res["nobs_by_regime"] = [thr_fit["nobs_by_regime"]] * len(res)
        res["x_common"] = [json.dumps(thr_fit.get("x_common", []))] * len(res)
        res["x_switch"] = [json.dumps(thr_fit.get("x_switch", []))] * len(res)
        res["switch_intercept"] = bool(thr_fit.get("switch_intercept", False))
        res["cov_type"] = str(thr_fit.get("cov_type", cov_type))

        lin_fields = _linearity_summary_fields(thr_fit)
        for k, v in lin_fields.items():
            res[k] = v

        out_rows.append(res)
        param_rows.append(_attach_param_metadata(
            thr_fit["params_table"],
            test_year=test_year,
            train_start_year=train_start_year,
            train_end_year=train_end_year,
            z_chosen=z_chosen,
            thresholds=thr_fit["thresholds"],
            nthresholds=thr_fit["nthresholds"],
            nobs_by_regime=thr_fit["nobs_by_regime"],
            window_type="rolling10y",
            horizon=horizon,
            selection_rule=selection,
            cov_type=thr_fit.get("cov_type", cov_type),
            linearity_summary=lin_fields,
        ))
    if len(out_rows) == 0:
        raise ValueError("No THAR OOS results were produced. Check date index and year ranges.")
    return pd.concat(out_rows).sort_index(), pd.concat(param_rows, ignore_index=True) if param_rows else pd.DataFrame()


# ============================================================
# 7) Runner wrappers with metrics (standardized schema)
# ============================================================


def _append_overall_linearity_summary(
    overall_metrics: pd.DataFrame,
    daily_results: pd.DataFrame,
) -> pd.DataFrame:
    out = overall_metrics.copy()
    needed = [
        "linearity_test_enabled", "linearity_pvalue", "linearity_reject_10pct",
        "linearity_reject_5pct", "linearity_reject_1pct",
        "linearity_forced_linear", "final_model_is_linear"
    ]
    if not any(c in daily_results.columns for c in needed):
        return out

    cols = [c for c in needed if c in daily_results.columns]
    yearly = daily_results.groupby("test_year", as_index=False)[cols].first()

    out["linearity_years"] = int(len(yearly))
    if "linearity_test_enabled" in yearly.columns:
        out["linearity_test_enabled"] = bool(yearly["linearity_test_enabled"].fillna(False).any())
    if "linearity_pvalue" in yearly.columns:
        out["linearity_mean_pvalue"] = float(pd.to_numeric(yearly["linearity_pvalue"], errors="coerce").mean())
    if "linearity_reject_10pct" in yearly.columns:
        out["linearity_reject_10pct_share"] = float(pd.to_numeric(yearly["linearity_reject_10pct"], errors="coerce").mean())
    if "linearity_reject_5pct" in yearly.columns:
        out["linearity_reject_5pct_share"] = float(pd.to_numeric(yearly["linearity_reject_5pct"], errors="coerce").mean())
    if "linearity_reject_1pct" in yearly.columns:
        out["linearity_reject_1pct_share"] = float(pd.to_numeric(yearly["linearity_reject_1pct"], errors="coerce").mean())
    if "linearity_forced_linear" in yearly.columns:
        out["linearity_forced_linear_share"] = float(pd.to_numeric(yearly["linearity_forced_linear"], errors="coerce").mean())
    if "final_model_is_linear" in yearly.columns:
        out["final_model_is_linear_share"] = float(pd.to_numeric(yearly["final_model_is_linear"], errors="coerce").mean())
    return out


def run_thar_with_metrics_expanding(
    data_h: pd.DataFrame,
    x_cols: Optional[List[str]],
    z_candidates: List[str],
    y_col: str = "y",
    selection: str = "min_ssr",
    conf_level: float = 0.95,
    d_for_label: int = 1,
    trim: int = 10,
    nthresholds: int = 1,
    optthresh: Optional[int] = None,
    ictype: str = "bic",
    min_regime_obs: Optional[int] = None,
    oos_start_year: int = 2006,
    oos_end_year: Optional[int] = None,
    qlike_scale: str = "auto",
    eps: float = 1e-12,
    x_common: Optional[List[str]] = None,
    x_switch: Optional[List[str]] = None,
    switch_intercept: bool = False,
    cov_type: str = "nonrobust",
    horizon: int = 1,
    enable_linearity_test: bool = False,
    linearity_alpha: float = 0.05,
    linearity_force_linear_if_not_reject: bool = True,
    linearity_bootstrap: int = 499,
    linearity_bootstrap_type: str = "wild",
    linearity_wild_dist: str = "rademacher",
    linearity_grid_size: Optional[int] = 100,
    linearity_random_state: Optional[int] = 123,
) -> Dict[str, Any]:
    forecasts, params_df = thar_forecast_by_year_expanding_autoselect_z(
        data_h=data_h,
        x_cols=x_cols,
        z_candidates=z_candidates,
        y_col=y_col,
        selection=selection,
        conf_level=conf_level,
        d_for_label=d_for_label,
        trim=trim,
        nthresholds=nthresholds,
        optthresh=optthresh,
        ictype=ictype,
        min_regime_obs=min_regime_obs,
        oos_start_year=oos_start_year,
        oos_end_year=oos_end_year,
        x_common=x_common,
        x_switch=x_switch,
        switch_intercept=switch_intercept,
        cov_type=cov_type,
        horizon=horizon,
        enable_linearity_test=enable_linearity_test,
        linearity_alpha=linearity_alpha,
        linearity_force_linear_if_not_reject=linearity_force_linear_if_not_reject,
        linearity_bootstrap=linearity_bootstrap,
        linearity_bootstrap_type=linearity_bootstrap_type,
        linearity_wild_dist=linearity_wild_dist,
        linearity_grid_size=linearity_grid_size,
        linearity_random_state=linearity_random_state,
    )
    daily_results = add_daily_losses(forecasts, qlike_scale=qlike_scale, eps=eps)
    yearly_metrics, overall_metrics = summarize_losses(daily_results, year_col="test_year")
    overall_metrics = _append_overall_linearity_summary(overall_metrics, daily_results)
    return {"daily_results": daily_results, "yearly_metrics": yearly_metrics, "overall_metrics": overall_metrics, "params_df": params_df}


def run_thar_with_metrics_rolling10y(
    data_h: pd.DataFrame,
    x_cols: Optional[List[str]],
    z_candidates: List[str],
    y_col: str = "y",
    selection: str = "min_ssr",
    conf_level: float = 0.95,
    d_for_label: int = 1,
    trim: int = 10,
    nthresholds: int = 1,
    optthresh: Optional[int] = None,
    ictype: str = "bic",
    min_regime_obs: Optional[int] = None,
    window_years: int = 10,
    oos_start_year: int = 2006,
    oos_end_year: Optional[int] = None,
    qlike_scale: str = "auto",
    eps: float = 1e-12,
    x_common: Optional[List[str]] = None,
    x_switch: Optional[List[str]] = None,
    switch_intercept: bool = False,
    cov_type: str = "nonrobust",
    horizon: int = 1,
    enable_linearity_test: bool = False,
    linearity_alpha: float = 0.05,
    linearity_force_linear_if_not_reject: bool = True,
    linearity_bootstrap: int = 499,
    linearity_bootstrap_type: str = "wild",
    linearity_wild_dist: str = "rademacher",
    linearity_grid_size: Optional[int] = 100,
    linearity_random_state: Optional[int] = 123,
) -> Dict[str, Any]:
    forecasts, params_df = thar_forecast_by_year_rolling10y_autoselect_z(
        data_h=data_h,
        x_cols=x_cols,
        z_candidates=z_candidates,
        y_col=y_col,
        selection=selection,
        conf_level=conf_level,
        d_for_label=d_for_label,
        trim=trim,
        nthresholds=nthresholds,
        optthresh=optthresh,
        ictype=ictype,
        min_regime_obs=min_regime_obs,
        window_years=window_years,
        oos_start_year=oos_start_year,
        oos_end_year=oos_end_year,
        x_common=x_common,
        x_switch=x_switch,
        switch_intercept=switch_intercept,
        cov_type=cov_type,
        horizon=horizon,
        enable_linearity_test=enable_linearity_test,
        linearity_alpha=linearity_alpha,
        linearity_force_linear_if_not_reject=linearity_force_linear_if_not_reject,
        linearity_bootstrap=linearity_bootstrap,
        linearity_bootstrap_type=linearity_bootstrap_type,
        linearity_wild_dist=linearity_wild_dist,
        linearity_grid_size=linearity_grid_size,
        linearity_random_state=linearity_random_state,
    )
    daily_results = add_daily_losses(forecasts, qlike_scale=qlike_scale, eps=eps)
    yearly_metrics, overall_metrics = summarize_losses(daily_results, year_col="test_year")
    overall_metrics = _append_overall_linearity_summary(overall_metrics, daily_results)
    return {"daily_results": daily_results, "yearly_metrics": yearly_metrics, "overall_metrics": overall_metrics, "params_df": params_df}


# ============================================================
# 8) Training-cycle -> Yearly CSV (UPDATED: store multi-threshold fields)
# ============================================================


BASE_TRAIN_CYCLE_COLS = [
    "n_train", "n_test", "z_chosen", "SSR_opt", "supLR", "selection_rule",
    "x_common", "x_switch", "switch_intercept", "cov_type"
]
LEGACY_SINGLE_THR_COLS = [
    "c_hat", "ci_lower", "ci_upper", "regime1_obs", "regime2_obs"
]
MULTI_THR_COLS = [
    "nthresholds", "thresholds", "nobs_by_regime"
]
LINEARITY_TEST_COLS = [
    "linearity_test_enabled", "linearity_gate_alpha", "linearity_pvalue",
    "linearity_supLR_obs", "linearity_reject_10pct", "linearity_reject_5pct",
    "linearity_reject_1pct", "linearity_best_z", "linearity_best_gamma",
    "linearity_bootstrap_reps", "linearity_bootstrap_type", "linearity_wild_dist",
    "linearity_grid_size", "linearity_forced_linear", "selected_by",
    "final_model_is_linear"
]

def _serialize_list(x: Any, sep: str = "|", float_fmt: str = ".6g") -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    if isinstance(x, (list, tuple, np.ndarray)):
        out = []
        for v in x:
            if v is None or (isinstance(v, float) and np.isnan(v)):
                out.append("")
            elif isinstance(v, (int, np.integer)):
                out.append(str(int(v)))
            else:
                try:
                    out.append(format(float(v), float_fmt))
                except Exception:
                    out.append(str(v))
        return sep.join(out)
    return str(x)

def build_yearly_training_cycle_table(daily_results: pd.DataFrame) -> pd.DataFrame:
    if "test_year" not in daily_results.columns:
        raise ValueError("daily_results must include 'test_year'.")

    cols = ["test_year"] + [
        c for c in (BASE_TRAIN_CYCLE_COLS + LEGACY_SINGLE_THR_COLS + MULTI_THR_COLS + LINEARITY_TEST_COLS)
        if c in daily_results.columns
    ]

    tc = (
        daily_results[cols]
        .groupby("test_year", as_index=False)
        .first()
    )

    # Coerce some to Int64 (nullable integer)
    for c in ["n_train", "n_test", "regime1_obs", "regime2_obs", "nthresholds", "linearity_bootstrap_reps", "linearity_grid_size"]:
        if c in tc.columns:
            tc[c] = pd.to_numeric(tc[c], errors="coerce").astype("Int64")

    # Serialize list-like multi-threshold columns
    if "thresholds" in tc.columns:
        tc["thresholds"] = tc["thresholds"].apply(lambda v: _serialize_list(v, sep="|", float_fmt=".6g"))
    if "nobs_by_regime" in tc.columns:
        tc["nobs_by_regime"] = tc["nobs_by_regime"].apply(lambda v: _serialize_list(v, sep="|", float_fmt=".0f"))

    return tc

def drop_training_cycle_cols_from_daily(daily_results: pd.DataFrame) -> pd.DataFrame:
    cols_to_drop = [
        c for c in (BASE_TRAIN_CYCLE_COLS + LEGACY_SINGLE_THR_COLS + MULTI_THR_COLS + LINEARITY_TEST_COLS)
        if c in daily_results.columns
    ]
    return daily_results.drop(columns=cols_to_drop)


# ============================================================
# 9) End-to-end driver: run BOTH window types for ALL horizons and save
# ============================================================


def run_thar_all_windows_all_horizons(
    data_dict: Dict[int, pd.DataFrame],
    horizons: Tuple[int, ...] = (1, 5, 22),
    window_types: Tuple[str, ...] = ("expanding", "rolling10y"),
    x_cols: Optional[List[str]] = None,
    z_candidates: Optional[List[str]] = None,
    selection: str = "min_ssr",
    conf_level: float = 0.95,
    d_for_label: int = 1,
    trim: int = 10,
    nthresholds: int = 1,
    optthresh: Optional[int] = None,
    ictype: str = "bic",
    min_regime_obs: Optional[int] = None,
    window_years: int = 10,
    oos_start_year: int = 2006,
    oos_end_year: Optional[int] = None,
    qlike_scale: str = "level",
    results_root: str = "results",
    save: bool = True,
    enable_linearity_test: bool = False,
    linearity_alpha: float = 0.05,
    linearity_force_linear_if_not_reject: bool = True,
    linearity_bootstrap: int = 499,
    linearity_bootstrap_type: str = "wild",
    linearity_wild_dist: str = "rademacher",
    linearity_grid_size: Optional[int] = 100,
    linearity_random_state: Optional[int] = 123,
) -> pd.DataFrame:
    """
    Runs THAR for each horizon and window_type, saves outputs, and returns master summary.
    """
    if x_cols is None:
        x_cols = ["har_rv_1", "har_rv_5", "har_rv_22"]
    if z_candidates is None:
        z_candidates = ["z_rv_1", "z_rv_1_ma5", "z_rv_1_ma22"]

    results_root = Path(results_root)
    master_rows: List[Dict[str, Any]] = []

    for h in horizons:
        if h not in data_dict:
            raise ValueError(f"h={h} not found in data_dict keys: {list(data_dict.keys())}")
        data_h = data_dict[h]

        for wt in window_types:
            if wt == "expanding":
                out = run_thar_with_metrics_expanding(
                    data_h=data_h,
                    x_cols=x_cols,
                    z_candidates=z_candidates,
                    selection=selection,
                    conf_level=conf_level,
                    d_for_label=d_for_label,
                    trim=trim,
                    nthresholds=nthresholds,
                    optthresh=optthresh,
                    ictype=ictype,
                    min_regime_obs=min_regime_obs,
                    oos_start_year=oos_start_year,
                    oos_end_year=oos_end_year,
                    qlike_scale=qlike_scale,
                    enable_linearity_test=enable_linearity_test,
                    linearity_alpha=linearity_alpha,
                    linearity_force_linear_if_not_reject=linearity_force_linear_if_not_reject,
                    linearity_bootstrap=linearity_bootstrap,
                    linearity_bootstrap_type=linearity_bootstrap_type,
                    linearity_wild_dist=linearity_wild_dist,
                    linearity_grid_size=linearity_grid_size,
                    linearity_random_state=_derive_random_state(linearity_random_state, wt, h),
                )
            elif wt == "rolling10y":
                out = run_thar_with_metrics_rolling10y(
                    data_h=data_h,
                    x_cols=x_cols,
                    z_candidates=z_candidates,
                    selection=selection,
                    conf_level=conf_level,
                    d_for_label=d_for_label,
                    trim=trim,
                    nthresholds=nthresholds,
                    optthresh=optthresh,
                    ictype=ictype,
                    min_regime_obs=min_regime_obs,
                    window_years=window_years,
                    oos_start_year=oos_start_year,
                    oos_end_year=oos_end_year,
                    qlike_scale=qlike_scale,
                    enable_linearity_test=enable_linearity_test,
                    linearity_alpha=linearity_alpha,
                    linearity_force_linear_if_not_reject=linearity_force_linear_if_not_reject,
                    linearity_bootstrap=linearity_bootstrap,
                    linearity_bootstrap_type=linearity_bootstrap_type,
                    linearity_wild_dist=linearity_wild_dist,
                    linearity_grid_size=linearity_grid_size,
                    linearity_random_state=_derive_random_state(linearity_random_state, wt, h),
                )
            else:
                raise ValueError("window_types must be a subset of {'expanding','rolling10y'}")

            if save:
                save_dir = results_root / "THAR" / wt / f"h{h}" / f"auto-{selection}"
                save_dir.mkdir(parents=True, exist_ok=True)
                prefix = f"THAR_{wt}_h{h}_auto-{selection}"

                daily_results = out["daily_results"].copy()
                yearly_metrics = out["yearly_metrics"].copy()
                overall_metrics = out["overall_metrics"].copy()

                yearly_tc = build_yearly_training_cycle_table(daily_results)
                yearly_out = yearly_metrics.merge(yearly_tc, on="test_year", how="left")

                yearly_cols_front = (
                    ["test_year", "MSFE", "MAE", "QLIKE", "N"]
                    + [c for c in BASE_TRAIN_CYCLE_COLS if c in yearly_out.columns]
                    + [c for c in LEGACY_SINGLE_THR_COLS if c in yearly_out.columns]
                    + [c for c in MULTI_THR_COLS if c in yearly_out.columns]
                    + [c for c in LINEARITY_TEST_COLS if c in yearly_out.columns]
                )
                yearly_cols_rest = [c for c in yearly_out.columns if c not in yearly_cols_front]
                yearly_out = yearly_out[yearly_cols_front + yearly_cols_rest]

                daily_out = drop_training_cycle_cols_from_daily(daily_results)

                daily_out.to_csv(save_dir / f"{prefix}_daily.csv", index=True)
                yearly_out.to_csv(save_dir / f"{prefix}_yearly.csv", index=False)
                overall_metrics.to_csv(save_dir / f"{prefix}_overall.csv", index=False)

            overall = out["overall_metrics"].iloc[0].to_dict()
            overall.update({
                "model": "THAR",
                "window_type": wt,
                "horizon": h,
                "selection": selection,
                "qlike_scale": qlike_scale,
                "oos_start_year": oos_start_year,
                "oos_end_year": oos_end_year if oos_end_year is not None else int(data_h.index.max().year),
                "N": int(overall.get("N", float("nan"))),
                "trim": trim,
                "nthresholds_setting": nthresholds,
                "optthresh": optthresh,
                "ictype": ictype,
                "enable_linearity_test": bool(enable_linearity_test),
                "linearity_alpha": float(linearity_alpha),
                "linearity_bootstrap": int(linearity_bootstrap),
                "linearity_bootstrap_type": str(linearity_bootstrap_type),
                "linearity_wild_dist": str(linearity_wild_dist),
                "linearity_grid_size": linearity_grid_size,
                "linearity_force_linear_if_not_reject": bool(linearity_force_linear_if_not_reject),
            })
            master_rows.append(overall)

    master = pd.DataFrame(master_rows)
    cols_front = [
        "model", "window_type", "horizon", "selection",
        "MSFE", "MAE", "QLIKE", "N",
        "oos_start_year", "oos_end_year", "qlike_scale",
        "trim", "nthresholds_setting", "optthresh", "ictype",
        "enable_linearity_test", "linearity_alpha", "linearity_bootstrap",
        "linearity_bootstrap_type", "linearity_wild_dist", "linearity_grid_size",
        "linearity_force_linear_if_not_reject"
    ]
    cols_rest = [c for c in master.columns if c not in cols_front]
    master = master[cols_front + cols_rest].sort_values(["window_type", "horizon"]).reset_index(drop=True)

    if save:
        results_root.mkdir(parents=True, exist_ok=True)
        master.to_csv(results_root / "THAR_master_summary.csv", index=False)

    return master



# ============================================================
# 2) Save helpers and parallel wrappers
# ============================================================


def save_job_outputs_thar(
    out: Dict[str, Any],
    *,
    results_root: str,
    horizon: int,
    window_type: str,
    tag: str,
    qlike_scale: str,
    save: bool = True,
) -> Tuple[Optional[str], Dict[str, Any], Optional[str]]:
    results_root_p = Path(results_root)
    daily_results = out["daily_results"].copy()
    yearly_metrics = out["yearly_metrics"].copy()
    overall_metrics = out["overall_metrics"].copy()
    params_df = out.get("params_df", pd.DataFrame()).copy()

    max_full_path = 255
    base_dir = results_root_p / "THAR" / str(window_type) / f"h{int(horizon)}"
    fixed_suffix = len(str(Path("qlike-" + str(qlike_scale)) / "THAR_x_daily.csv"))
    avail_tag = max(24, max_full_path - len(str(base_dir)) - fixed_suffix - 4)
    safe_tag, orig_tag = _safe_name(str(tag), max_len=avail_tag)
    save_dir = base_dir / str(safe_tag) / f"qlike-{str(qlike_scale)}"

    raw_prefix = f"THAR_{window_type}_h{int(horizon)}_{tag}_qlike-{str(qlike_scale)}"
    avail_prefix = max(40, max_full_path - len(str(save_dir)) - len(str(Path("x_daily.csv"))) - 4)
    safe_prefix, orig_prefix = _safe_name(raw_prefix, max_len=avail_prefix)

    yearly_tc = build_yearly_training_cycle_table(daily_results)
    yearly_out = yearly_metrics.merge(yearly_tc, on="test_year", how="left")
    yearly_cols_front = (
        ["test_year", "MSFE", "MAE", "QLIKE", "N"]
        + [c for c in BASE_TRAIN_CYCLE_COLS if c in yearly_out.columns]
        + [c for c in LEGACY_SINGLE_THR_COLS if c in yearly_out.columns]
        + [c for c in MULTI_THR_COLS if c in yearly_out.columns]
        + [c for c in LINEARITY_TEST_COLS if c in yearly_out.columns]
    )
    yearly_cols_rest = [c for c in yearly_out.columns if c not in yearly_cols_front]
    yearly_out = yearly_out[yearly_cols_front + yearly_cols_rest]
    daily_out = drop_training_cycle_cols_from_daily(daily_results)

    params_path = None
    if save:
        save_dir.mkdir(parents=True, exist_ok=True)
        daily_out.to_csv(save_dir / f"{safe_prefix}_daily.csv", index=True)
        yearly_out.to_csv(save_dir / f"{safe_prefix}_yearly.csv", index=False)
        overall_metrics.to_csv(save_dir / f"{safe_prefix}_overall.csv", index=False)
        if isinstance(params_df, pd.DataFrame) and len(params_df) > 0:
            params_path = str(save_dir / f"{safe_prefix}_params.csv")
            params_df.to_csv(params_path, index=False)
        if orig_tag is not None or orig_prefix is not None:
            with open(save_dir / "NAME_MAPPING.json", "w", encoding="utf-8") as f:
                json.dump({
                    "safe_tag": safe_tag,
                    "original_tag": orig_tag or safe_tag,
                    "safe_prefix": safe_prefix,
                    "original_prefix": orig_prefix or safe_prefix,
                }, f, indent=2)

    overall = out["overall_metrics"].iloc[0].to_dict()
    overall.update({
        "model": "THAR",
        "window_type": str(window_type),
        "horizon": int(horizon),
        "MSFE": float(overall.get("MSFE", np.nan)),
        "MAE": float(overall.get("MAE", np.nan)),
        "QLIKE": float(overall.get("QLIKE", np.nan)),
        "N": int(overall.get("N", float("nan"))),
        "tag": str(tag),
        "save_dir": str(save_dir) if save else "",
        "params_file": params_path or "",
    })
    return (str(save_dir) if save else None), overall, params_path



def run_single_job_and_save_thar(
    data_h: pd.DataFrame,
    *,
    horizon: int,
    window_type: str,
    x_cols: Optional[Sequence[str]],
    x_common: Optional[Sequence[str]],
    x_switch: Optional[Sequence[str]],
    switch_intercept: bool,
    cov_type: str,
    z_candidates: Sequence[str],
    selection: str,
    trim: int,
    nthresholds: int,
    optthresh: Optional[int],
    ictype: str,
    min_regime_obs: Optional[int],
    window_years: int,
    oos_start_year: int,
    oos_end_year: Optional[int],
    qlike_scale: str,
    conf_level: float,
    d_for_label: int,
    results_root: str,
    tag: str,
    save: bool = True,
    enable_linearity_test: bool = False,
    linearity_alpha: float = 0.05,
    linearity_force_linear_if_not_reject: bool = True,
    linearity_bootstrap: int = 499,
    linearity_bootstrap_type: str = "wild",
    linearity_wild_dist: str = "rademacher",
    linearity_grid_size: Optional[int] = 100,
    linearity_random_state: Optional[int] = 123,
) -> Dict[str, Any]:
    if str(window_type) == "expanding":
        out = run_thar_with_metrics_expanding(
            data_h=data_h,
            x_cols=list(x_cols or []),
            x_common=list(x_common or []),
            x_switch=list(x_switch or []),
            switch_intercept=bool(switch_intercept),
            cov_type=str(cov_type),
            z_candidates=list(z_candidates),
            selection=str(selection),
            conf_level=float(conf_level),
            d_for_label=int(d_for_label),
            trim=int(trim),
            nthresholds=int(nthresholds),
            optthresh=optthresh,
            ictype=str(ictype),
            min_regime_obs=min_regime_obs,
            oos_start_year=int(oos_start_year),
            oos_end_year=oos_end_year,
            qlike_scale=str(qlike_scale),
            horizon=int(horizon),
            enable_linearity_test=enable_linearity_test,
            linearity_alpha=float(linearity_alpha),
            linearity_force_linear_if_not_reject=bool(linearity_force_linear_if_not_reject),
            linearity_bootstrap=int(linearity_bootstrap),
            linearity_bootstrap_type=str(linearity_bootstrap_type),
            linearity_wild_dist=str(linearity_wild_dist),
            linearity_grid_size=linearity_grid_size,
            linearity_random_state=_derive_random_state(linearity_random_state, window_type, horizon),
        )
    elif str(window_type) == "rolling10y":
        out = run_thar_with_metrics_rolling10y(
            data_h=data_h,
            x_cols=list(x_cols or []),
            x_common=list(x_common or []),
            x_switch=list(x_switch or []),
            switch_intercept=bool(switch_intercept),
            cov_type=str(cov_type),
            z_candidates=list(z_candidates),
            selection=str(selection),
            conf_level=float(conf_level),
            d_for_label=int(d_for_label),
            trim=int(trim),
            nthresholds=int(nthresholds),
            optthresh=optthresh,
            ictype=str(ictype),
            min_regime_obs=min_regime_obs,
            window_years=int(window_years),
            oos_start_year=int(oos_start_year),
            oos_end_year=oos_end_year,
            qlike_scale=str(qlike_scale),
            horizon=int(horizon),
            enable_linearity_test=enable_linearity_test,
            linearity_alpha=float(linearity_alpha),
            linearity_force_linear_if_not_reject=bool(linearity_force_linear_if_not_reject),
            linearity_bootstrap=int(linearity_bootstrap),
            linearity_bootstrap_type=str(linearity_bootstrap_type),
            linearity_wild_dist=str(linearity_wild_dist),
            linearity_grid_size=linearity_grid_size,
            linearity_random_state=_derive_random_state(linearity_random_state, window_type, horizon),
        )
    else:
        raise ValueError("window_type must be one of {'expanding','rolling10y'}")

    save_dir, overall_row, params_file = save_job_outputs_thar(
        out, results_root=results_root, horizon=int(horizon), window_type=str(window_type),
        tag=str(tag), qlike_scale=str(qlike_scale), save=bool(save),
    )
    overall_row.update({
        "selection": str(selection),
        "trim": int(trim),
        "nthresholds_setting": int(nthresholds),
        "optthresh": optthresh,
        "ictype": str(ictype),
        "oos_start_year": int(oos_start_year),
        "oos_end_year": int(oos_end_year) if oos_end_year is not None else int(data_h.index.max().year),
        "qlike_scale": str(qlike_scale),
        "save_dir": str(save_dir) if save_dir is not None else "",
        "params_file": params_file or "",
        "x_common": json.dumps(list(x_common or [])),
        "x_switch": json.dumps(list(x_switch or [])),
        "switch_intercept": bool(switch_intercept),
        "cov_type": str(cov_type),
        "enable_linearity_test": bool(enable_linearity_test),
        "linearity_alpha": float(linearity_alpha),
        "linearity_bootstrap": int(linearity_bootstrap),
        "linearity_bootstrap_type": str(linearity_bootstrap_type),
        "linearity_wild_dist": str(linearity_wild_dist),
        "linearity_grid_size": linearity_grid_size,
        "linearity_force_linear_if_not_reject": bool(linearity_force_linear_if_not_reject),
    })
    return {"overall_row": overall_row, "save_dir": save_dir or ""}


_WORKER_CFG: Optional[Dict[str, Any]] = None



def init_worker(worker_cfg: Dict[str, Any]) -> None:
    global _WORKER_CFG
    _WORKER_CFG = worker_cfg
    limit_all_threads(int(worker_cfg.get("threads_per_proc", 1)))


def worker_run_job(job: Dict[str, Any]) -> Dict[str, Any]:
    if _WORKER_CFG is None:
        raise RuntimeError("Worker not initialized.")

    cfg = _WORKER_CFG
    h = int(job["horizon"])
    wt = str(job["window_type"])

    df = load_and_merge_raw_data(
        data_csv=cfg["data_csv"],
        news_csv=cfg["news_csv"],
        ads_csv=cfg["ads_csv"],
        ff_csv=cfg["ff_csv"],
    )

    df, z_auto_cols = add_threshold_candidate_features(
        df,
        z_feature_specs=cfg.get("z_feature_specs"),
        z_base_vars=cfg.get("z_base_vars", []),
        z_lags=cfg.get("z_lags", [1, 2, 3]),
        z_ma_windows=cfg.get("z_ma_windows", []),
        copy_df=False,
    )

    z_candidates_final = build_threshold_candidate_names(
        rv_candidate_cols=cfg.get("rv_candidate_cols"),
        extra_candidate_cols=[*z_auto_cols, *list(cfg.get("z_extra_columns", []))],
        rv_col=str(cfg["rv_col"]),
        include_rv_transition_candidates=bool(cfg.get("include_rv_transition_candidates", True)),
        transition_ds=tuple(cfg["transition_ds"]),
        transition_ma_windows=tuple(cfg["transition_ma_windows"]),
    )

    data_dict = prepare_rv_forecast_data(
        df=df,
        rv_col=cfg["rv_col"],
        horizons=tuple(cfg["horizons"]),
        har_windows=tuple(cfg["har_windows"]),
        other_predictors=cfg["other_predictors"],
        include_other=bool(cfg["include_other"]),
        transform=cfg["transform"],
        include_transition_vars=bool(cfg["include_transition_vars"]),
        transition_ds=tuple(cfg["transition_ds"]),
        transition_mode=cfg["transition_mode"],
        include_transition_mas=bool(cfg["include_transition_mas"]),
        transition_ma_windows=tuple(cfg["transition_ma_windows"]),
        interpolate=bool(cfg["interpolate"]),
        interpolation_method=cfg["interpolation_method"],
        interpolation_limit_direction=cfg["interpolation_limit_direction"],
        interpolation_limit=cfg["interpolation_limit"],
        interpolation_columns=cfg["interpolation_columns"],
    )

    data_h = data_dict[h]
    out = run_single_job_and_save_thar(
        data_h=data_h,
        horizon=h,
        window_type=wt,
        x_cols=cfg.get("x_cols"),
        x_common=cfg.get("x_common", []),
        x_switch=cfg.get("x_switch", []),
        switch_intercept=bool(cfg.get("switch_intercept", False)),
        cov_type=str(cfg.get("cov_type", "nonrobust")),
        z_candidates=z_candidates_final,
        selection=cfg["selection"],
        trim=int(cfg["trim"]),
        nthresholds=int(cfg["nthresholds"]),
        optthresh=cfg["optthresh"],
        ictype=cfg["ictype"],
        min_regime_obs=cfg["min_regime_obs"],
        window_years=int(cfg["window_years"]),
        oos_start_year=int(cfg["oos_start_year"]),
        oos_end_year=cfg["oos_end_year"],
        qlike_scale=cfg["qlike_scale"],
        conf_level=float(cfg["conf_level"]),
        d_for_label=int(cfg["d_for_label"]),
        results_root=cfg["results_root"],
        tag=cfg["tag"],
        save=bool(cfg["save"]),
        enable_linearity_test=bool(cfg.get("enable_linearity_test", False)),
        linearity_alpha=float(cfg.get("linearity_alpha", 0.05)),
        linearity_force_linear_if_not_reject=bool(cfg.get("linearity_force_linear_if_not_reject", True)),
        linearity_bootstrap=int(cfg.get("linearity_bootstrap", 499)),
        linearity_bootstrap_type=str(cfg.get("linearity_bootstrap_type", "wild")),
        linearity_wild_dist=str(cfg.get("linearity_wild_dist", "rademacher")),
        linearity_grid_size=cfg.get("linearity_grid_size", 100),
        linearity_random_state=cfg.get("linearity_random_state", 123),
    )
    return out["overall_row"]




# ============================================================
# X) Updated THAR-X protocol utilities (data, features, screening, schedules)
# ============================================================

from dataclasses import dataclass
from sklearn.linear_model import ElasticNetCV, ElasticNet
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def ensure_datetime_index(df: pd.DataFrame) -> None:
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame index must be a pandas DatetimeIndex.")


def safe_log(x: pd.Series, eps: float = 1e-12) -> pd.Series:
    return np.log(pd.Series(x, index=x.index).astype(float).clip(lower=eps))


def save_dataframe_snapshot(df: pd.DataFrame, csv_path: Path, *, save_missingness: bool = True) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    if isinstance(out.index, pd.DatetimeIndex):
        out.index.name = out.index.name or "Date"
    out.to_csv(csv_path, index=True)
    if save_missingness:
        miss = pd.DataFrame({
            "column": list(out.columns),
            "missing_count": [int(out[c].isna().sum()) for c in out.columns],
            "missing_pct": [float(out[c].isna().mean()) for c in out.columns],
            "dtype": [str(out[c].dtype) for c in out.columns],
        }).sort_values(["missing_count", "column"], ascending=[False, True])
        miss.to_csv(csv_path.with_name(csv_path.stem + "_missingness.csv"), index=False)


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


MAIN_REQUIRED_COLS_X = [
    "rv", "close", "log_return", "scaled_rv", "vix",
    "expsmooth_scaled_rv", "expsmooth_scaled_rvol", "rvD", "rvU", "scaled_rvD", "scaled_rvU",
]
OPTIONAL_MAIN_COLS_X = ["vxmt", "vxv", "vix1d"]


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
    missing = [c for c in MAIN_REQUIRED_COLS_X if c not in main.columns]
    if missing:
        raise ValueError(f"Main data file is missing required columns: {missing}")
    missing_optional = [c for c in OPTIONAL_MAIN_COLS_X if c not in main.columns]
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

    df = main.copy().sort_index()
    for path, cols in aux_files:
        aux = _read_csv_with_date_index(path, date_col=date_col)
        keep = [c for c in cols if c in aux.columns]
        if len(keep) != len(cols):
            missing_aux = [c for c in cols if c not in aux.columns]
            raise ValueError(f"{path} is missing required columns: {missing_aux}")
        aux = aux[keep].copy()
        for c in keep:
            aux[c] = pd.to_numeric(aux[c], errors="coerce")
        df = df.merge(aux, left_index=True, right_index=True, how="left")

    # Coerce all known numeric columns
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    if ffill_auxiliary:
        aux_cols = ["NewsSInd", "ADS", "Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF", "T3M", "CISS", "T10Y3M", "EPU", "GPR_AI"]
        aux_cols = [c for c in aux_cols if c in df.columns]
        if aux_cols:
            df[aux_cols] = df[aux_cols].ffill()
    if bfill_auxiliary:
        aux_cols = ["NewsSInd", "ADS", "Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF", "T3M", "CISS", "T10Y3M", "EPU", "GPR_AI"]
        aux_cols = [c for c in aux_cols if c in df.columns]
        if aux_cols:
            df[aux_cols] = df[aux_cols].bfill()

    return df.sort_index()


def add_engineered_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().sort_index()
    for source in ("stock_volume", "stock_ntrades"):
        if source in df.columns:
            df[f"dlog_{source}"] = np.log(df[source].astype(float).clip(lower=1e-12)).diff()
    ensure_datetime_index(df)

    df["rv_level"] = 100.0 * np.sqrt(df["rv"].astype(float).clip(lower=0.0))
    df["rvD_level"] = 100.0 * np.sqrt(df["rvD"].astype(float).clip(lower=0.0))
    df["rvU_level"] = 100.0 * np.sqrt(df["rvU"].astype(float).clip(lower=0.0))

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

    for col in ["vix", "vxmt", "vxv", "vix1d", "EPU", "T3M", "T10Y3M", "CISS", "GPR_AI"]:
        if col in df.columns:
            df[f"log_{col}"] = safe_log(df[col])
            df[f"diff_{col}"] = df[col].astype(float).diff(1)
            df[f"pctchg_{col}"] = df[col].astype(float).pct_change(1, fill_method=None)

    return df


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


def build_candidate_extra_features(
    df: pd.DataFrame,
    feature_specs: Optional[Sequence[Any]] = None,
) -> pd.DataFrame:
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
    hv = str(har_variant)
    if hv == "standard":
        return ["har_5", "har_22"], ["har_1"]
    if hv == "semivariance":
        return ["har_5", "har_22"], ["har_pos_1", "har_neg_1"]
    raise ValueError("har_variant must be one of {'standard','semivariance'}.")


def prepare_tharx_datasets(
    df: pd.DataFrame,
    *,
    horizons: Iterable[int] = (1, 5, 22),
    target_transform: str = "none",
    har_variant: str = "standard",
    extra_feature_specs: Optional[Sequence[Any]] = None,
    rv_candidate_cols: Optional[Sequence[str]] = None,
    z_feature_specs: Optional[Sequence[Dict[str, Any]]] = None,
    z_extra_columns: Optional[Sequence[str]] = None,
    include_rv_transition_candidates: bool = False,
    transition_ds: Sequence[int] = (1, 2, 3, 4, 5),
    transition_ma_windows: Sequence[int] = (5, 22),
    dropna: bool = True,
) -> Tuple[Dict[int, pd.DataFrame], List[str]]:
    df = add_engineered_columns(df)
    ensure_datetime_index(df)

    # If the user did not pass explicit z_feature_specs but requested classic
    # RV-based threshold candidates such as z_rv_1, z_rv_1_ma5, ...,
    # auto-generate them from the raw rv column so the downstream THAR logic
    # can resolve the requested z-candidate names.
    z_feature_specs_eff = list(z_feature_specs or [])
    need_default_rv_z = (
        len(z_feature_specs_eff) == 0
        and (
            (rv_candidate_cols is not None and len(list(rv_candidate_cols)) > 0)
            or bool(include_rv_transition_candidates)
        )
    )
    if need_default_rv_z:
        z_feature_specs_eff = [{
            "var": "rv",
            "lags": [int(x) for x in transition_ds],
            "transform": "pct_change_lagged",
            "ma_windows": [int(x) for x in transition_ma_windows],
            "prefix": "z_rv_",
        }]

    df_z, z_auto_cols = add_threshold_candidate_features(
        df.copy(),
        z_feature_specs=z_feature_specs_eff,
        copy_df=False,
    )

    if rv_candidate_cols is not None:
        # Respect the user-supplied RV candidate list exactly. Helper columns may
        # still be auto-generated above so the requested names exist in df_z, but
        # they are not automatically appended to the final threshold-search menu.
        z_candidates_final = list(rv_candidate_cols) + list(z_extra_columns or [])
    else:
        z_candidates_final = build_threshold_candidate_names(
            rv_candidate_cols=None,
            extra_candidate_cols=[*(list(z_auto_cols or [])), *(list(z_extra_columns or []))],
            rv_col="rv",
            include_rv_transition_candidates=bool(include_rv_transition_candidates),
            transition_ds=tuple(transition_ds),
            transition_ma_windows=tuple(transition_ma_windows),
        )
    z_candidates_final = list(dict.fromkeys(z_candidates_final))
    z_candidate_cols_in_df = [c for c in z_candidates_final if c in df_z.columns]

    if target_transform == "none":
        target_base = df_z["rv_level"].astype(float)
        semivar_pos = df_z["rvU_level"].astype(float)
        semivar_neg = df_z["rvD_level"].astype(float)
    elif target_transform == "log":
        target_base = safe_log(df_z["rv_level"])
        semivar_pos = safe_log(df_z["rvU_level"])
        semivar_neg = safe_log(df_z["rvD_level"])
    else:
        raise ValueError("target_transform must be one of {'none','log'}.")

    base = pd.DataFrame(index=df_z.index)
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
    extra = build_candidate_extra_features(df_z, feature_specs=feature_specs_resolved)
    z_df = df_z[z_candidate_cols_in_df].copy() if len(z_candidate_cols_in_df) > 0 else pd.DataFrame(index=df_z.index)

    out: Dict[int, pd.DataFrame] = {}
    for h in horizons:
        h = int(h)
        y = target_base.shift(-h).rename("y")

        # HAR-X screening sample: exact same construction as HAR-X.
        screen_h = pd.concat([y, base, extra], axis=1)
        if dropna:
            screen_h = screen_h.dropna()
        screen_h = screen_h.sort_index()

        # THAR estimation frame: keep z-candidate columns attached, but do not
        # globally drop rows because that would let z-helper columns change the
        # Elastic Net screening sample relative to HAR-X. Period-specific THAR
        # estimation later drops only the rows needed for the chosen regressors
        # and chosen threshold variable.
        data_h = pd.concat([y, base, extra, z_df], axis=1).sort_index()

        data_h.attrs["forced_cols"] = list(forced_cols)
        data_h.attrs["screen_extra_cols"] = list(extra.columns)
        data_h.attrs["z_candidates"] = list(z_candidate_cols_in_df)
        data_h.attrs["screen_index"] = list(screen_h.index)
        data_h.attrs["screen_start_date"] = str(screen_h.index.min().date()) if len(screen_h) else None
        data_h.attrs["screen_end_date"] = str(screen_h.index.max().date()) if len(screen_h) else None
        data_h.attrs["screen_n_rows"] = int(len(screen_h))
        data_h.attrs["target_transform"] = str(target_transform)
        data_h.attrs["har_variant"] = str(har_variant)
        data_h.attrs["n_rows"] = int(len(data_h))
        if len(data_h):
            data_h.attrs["start_date"] = str(data_h.index.min().date())
            data_h.attrs["end_date"] = str(data_h.index.max().date())
        out[h] = data_h

    return out, z_candidate_cols_in_df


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
            forced_cols=list(forced_cols),
            extra_cols=[],
            selected_extra_cols=[],
            nonzero_extra_cols_full=[],
            alpha_=0.0,
            l1_ratio_=0.0,
            n_splits=cv_splits,
            gap=gap,
            fold_selection_counts={},
            stability_threshold=stability_min_folds,
        )

    forced_model = _fit_ols(train[y_col], train[list(forced_cols)])
    yhat_forced = forced_model.predict(sm.add_constant(train[list(forced_cols)].astype(float), has_constant="add"))
    y_resid = train[y_col].astype(float) - yhat_forced
    Xr_train, _ = _residualize_extras(train=train, test=train, forced_cols=forced_cols, extra_cols=extra_cols)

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

    return ElasticNetScreenBundle(
        forced_cols=list(forced_cols),
        extra_cols=list(extra_cols),
        selected_extra_cols=list(selected),
        nonzero_extra_cols_full=list(nonzero_full),
        alpha_=alpha_star,
        l1_ratio_=l1_star,
        n_splits=cv_splits,
        gap=gap,
        fold_selection_counts={k: int(v) for k, v in counts.items()},
        stability_threshold=int(stability_min_folds),
    )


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
        .agg(MSFE=("se", "mean"), MAE=("ae", "mean"), QLIKE=("qlike", "mean"), N=("se", "count"))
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




# ============================================================
# STHAR-X model estimation / testing
# ============================================================

def _make_blocks(
    df: pd.DataFrame,
    y_col: str,
    x_common: Sequence[str],
    x_switch: Sequence[str],
    z_col: str,
    switch_intercept: bool,
):
    cols = [y_col, z_col] + list(x_common) + list(x_switch)
    df0 = df.dropna(subset=list(dict.fromkeys(cols))).copy().sort_index()
    y = df0[y_col].astype(float).values.reshape(-1, 1)
    z = df0[z_col].astype(float).values.reshape(-1, 1)

    if len(x_common) > 0:
        W = df0[list(x_common)].astype(float).values
        W = sm.add_constant(W, has_constant="add")
        w_names = ["const_common"] + list(x_common)
    else:
        if switch_intercept:
            W = np.empty((len(df0), 0))
            w_names = []
        else:
            W = np.ones((len(df0), 1), dtype=float)
            w_names = ["const_common"]

    Xs = df0[list(x_switch)].astype(float).values if len(x_switch) > 0 else np.empty((len(df0), 0))
    x_names = list(x_switch)
    if switch_intercept:
        Xs = sm.add_constant(Xs, has_constant="add")
        x_names = ["const_switch"] + x_names
    return df0, y, W, Xs, z, w_names, x_names


def _grid_start_gamma_c(
    y: np.ndarray,
    W: np.ndarray,
    Xs: np.ndarray,
    z: np.ndarray,
    trim: int = 10,
    n_c: int = 100,
    n_gamma: int = 200,
):
    zflat = z.ravel()
    z_std = float(np.std(zflat))
    if not np.isfinite(z_std) or z_std <= 0:
        z_std = 1.0
    lo = float(np.percentile(zflat, trim))
    hi = float(np.percentile(zflat, 100 - trim))
    c_grid = np.linspace(lo, hi, n_c)
    gamma_grid = np.geomspace(0.01 / z_std, 25.0 / z_std, n_gamma)
    best_ssr = np.inf
    best_g, best_c = None, None
    for g in gamma_grid:
        for c in c_grid:
            G = expit(float(g) * (zflat - float(c))).reshape(-1, 1)
            Z = np.hstack([W, Xs, Xs * G])
            res = sm.OLS(y, Z).fit()
            ssr = float(np.sum(res.resid ** 2))
            if ssr < best_ssr:
                best_ssr = ssr
                best_g, best_c = float(g), float(c)
    return best_g, best_c, (lo, hi), z_std


def estimate_sthar(
    df: pd.DataFrame,
    y_col: str,
    x_common: Sequence[str],
    x_switch: Sequence[str],
    z_col: str,
    switch_intercept: bool = False,
    trim: int = 10,
    trace: bool = False,
    cov_type: str = "HC1",
    standardize_z: bool = False,
) -> Dict[str, Any]:
    df0, y, W, Xs, z, w_names, x_names = _make_blocks(df, y_col, x_common, x_switch, z_col, switch_intercept)
    z_mean = 0.0
    z_std = 1.0
    if bool(standardize_z):
        z_mean = float(np.mean(z))
        z_std = float(np.std(z, ddof=0))
        if (not np.isfinite(z_std)) or z_std <= 0:
            z_std = 1.0
        z = (z - z_mean) / z_std

    Tw = W.shape[1]
    Tx = Xs.shape[1]
    if Tx == 0:
        raise ValueError("x_switch must contain at least one predictor (or switch_intercept=True).")
    T = int(len(df0))

    g0, c0, (c_lo, c_hi), z_std_grid = _grid_start_gamma_c(y, W, Xs, z, trim=trim)
    gamma_lo = 1e-6 / max(z_std_grid, 1e-6)
    gamma_hi = 20.0 / max(z_std_grid, 1e-6)

    def ssr_obj(theta_gc):
        g, c = float(theta_gc[0]), float(theta_gc[1])
        G = expit(g * (z.ravel() - c)).reshape(-1, 1)
        Z = np.hstack([W, Xs, Xs * G])
        res = sm.OLS(y, Z).fit()
        return float(np.sum(res.resid ** 2))

    opt = minimize(
        ssr_obj,
        x0=np.array([g0, c0]),
        method="L-BFGS-B",
        bounds=[(gamma_lo, gamma_hi), (c_lo, c_hi)],
    )
    gamma_hat, c_hat = float(opt.x[0]), float(opt.x[1])
    G = expit(gamma_hat * (z.ravel() - c_hat)).reshape(-1, 1)
    Z = np.hstack([W, Xs, Xs * G])
    ols = sm.OLS(y, Z).fit()
    params = np.asarray(ols.params).reshape(-1)

    alpha = params[:Tw]
    beta = params[Tw:Tw + Tx]
    delta = params[Tw + Tx:Tw + 2 * Tx]
    resid = np.asarray(ols.resid).reshape(-1, 1)
    ssr = float(np.sum(resid ** 2))

    Xd = Xs @ delta.reshape(-1, 1)
    gp = G * (1.0 - G)
    J = np.hstack([
        W,
        Xs,
        Xs * G,
        ((z - c_hat) * gp) * Xd,
        ((-gamma_hat) * gp) * Xd,
    ])
    k_params = int(J.shape[1])
    JTJ_inv = np.linalg.pinv(J.T @ J)
    dof = max(T - k_params, 1)
    sigma2 = ssr / dof
    cov_key = str(cov_type).upper()
    if cov_key in {"NONROBUST", "CLASSIC"}:
        cov = sigma2 * JTJ_inv
    elif cov_key == "HC0":
        middle = J.T @ (J * (resid ** 2))
        cov = JTJ_inv @ middle @ JTJ_inv
    elif cov_key == "HC1":
        middle = J.T @ (J * (resid ** 2))
        cov = (T / dof) * (JTJ_inv @ middle @ JTJ_inv)
    else:
        raise ValueError("cov_type must be one of {'nonrobust','HC0','HC1'}.")

    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    se_alpha = se[:Tw]
    se_beta = se[Tw:Tw + Tx]
    se_delta = se[Tw + Tx:Tw + 2 * Tx]
    se_gamma = float(se[-2])
    se_c = float(se[-1])

    ics = _ic_values(ssr, T=T, k_params=k_params)
    if trace:
        print(f"[STHAR:{z_col}] gamma={gamma_hat:.6g}, c={c_hat:.6g}, SSR={ssr:.6g}, BIC={ics['bic']:.6g}")

    return {
        "model_class": "sthar",
        "z_col": z_col,
        "gamma_hat": gamma_hat,
        "c_hat": c_hat,
        "alpha": alpha,
        "beta": beta,
        "delta": delta,
        "alpha_names": w_names,
        "beta_names": x_names,
        "delta_names": x_names,
        "se_alpha": se_alpha,
        "se_beta": se_beta,
        "se_delta": se_delta,
        "se_gamma_hat": se_gamma,
        "se_c_hat": se_c,
        "SSR_opt": ssr,
        "aic": ics["aic"],
        "bic": ics["bic"],
        "hqic": ics["hqic"],
        "T": T,
        "k_params": k_params,
        "cov_type": str(cov_type),
        "switch_intercept": bool(switch_intercept),
        "standardize_z": bool(standardize_z),
        "z_mean": float(z_mean),
        "z_std": float(z_std),
    }


def predict_sthar(
    test: pd.DataFrame,
    x_common: Sequence[str],
    x_switch: Sequence[str],
    z_col: str,
    fit: Dict[str, Any],
) -> pd.Series:
    switch_intercept = bool(fit.get("switch_intercept", False))
    cols = [z_col] + list(x_common) + list(x_switch)
    df0 = test.dropna(subset=list(dict.fromkeys(cols))).copy()
    z = df0[z_col].astype(float).values.reshape(-1, 1)
    if bool(fit.get("standardize_z", False)):
        z_mean = float(fit.get("z_mean", 0.0))
        z_std = float(fit.get("z_std", 1.0))
        if (not np.isfinite(z_std)) or z_std <= 0:
            z_std = 1.0
        z = (z - z_mean) / z_std

    if len(x_common) > 0:
        W = sm.add_constant(df0[list(x_common)].astype(float).values, has_constant="add")
    else:
        W = np.empty((len(df0), 0)) if switch_intercept else np.ones((len(df0), 1), dtype=float)

    Xs = df0[list(x_switch)].astype(float).values if len(x_switch) > 0 else np.empty((len(df0), 0))
    if switch_intercept:
        Xs = sm.add_constant(Xs, has_constant="add")

    G = expit(float(fit["gamma_hat"]) * (z.ravel() - float(fit["c_hat"])))
    y_hat = (
        (W @ np.asarray(fit["alpha"]).reshape(-1, 1)).ravel()
        + (Xs @ np.asarray(fit["beta"]).reshape(-1, 1)).ravel()
        + G * (Xs @ np.asarray(fit["delta"]).reshape(-1, 1)).ravel()
    )
    return pd.Series(y_hat, index=df0.index)


def _make_linear_blocks(
    df: pd.DataFrame,
    y_col: str,
    x_common: Sequence[str],
    x_switch: Sequence[str],
    switch_intercept: bool,
):
    cols = [y_col] + list(x_common) + list(x_switch)
    df0 = df.dropna(subset=list(dict.fromkeys(cols))).copy().sort_index()
    y = df0[y_col].astype(float).values.reshape(-1, 1)

    if len(x_common) > 0:
        W = df0[list(x_common)].astype(float).values
        W = sm.add_constant(W, has_constant="add")
        w_names = ["const_common"] + list(x_common)
    else:
        if switch_intercept:
            W = np.empty((len(df0), 0))
            w_names = []
        else:
            W = np.ones((len(df0), 1), dtype=float)
            w_names = ["const_common"]

    Xs = df0[list(x_switch)].astype(float).values if len(x_switch) > 0 else np.empty((len(df0), 0))
    x_names = list(x_switch)
    if switch_intercept:
        Xs = sm.add_constant(Xs, has_constant="add")
        x_names = ["const_switch"] + x_names
    return df0, y, W, Xs, w_names, x_names


def estimate_linear_har(
    df: pd.DataFrame,
    y_col: str,
    x_common: Sequence[str],
    x_switch: Sequence[str],
    switch_intercept: bool = False,
    cov_type: str = "HC0",
) -> Dict[str, Any]:
    df0, y, W, Xs, w_names, x_names = _make_linear_blocks(df, y_col, x_common, x_switch, switch_intercept)
    Z = np.hstack([W, Xs])
    ols = sm.OLS(y, Z).fit()

    cov_key = str(cov_type).upper()
    if cov_key in {"NONROBUST", "CLASSIC"}:
        rob = ols
    elif cov_key in {"HC0", "HC1", "HC2", "HC3"}:
        rob = ols.get_robustcov_results(cov_type=cov_key)
    else:
        raise ValueError("cov_type must be one of {'nonrobust','HC0','HC1','HC2','HC3'}.")

    params = np.asarray(rob.params).reshape(-1)
    bse = np.asarray(rob.bse).reshape(-1)
    Tw = W.shape[1]
    Tx = Xs.shape[1]
    alpha = params[:Tw]
    beta = params[Tw:Tw + Tx]
    se_alpha = bse[:Tw]
    se_beta = bse[Tw:Tw + Tx]
    resid = np.asarray(ols.resid).reshape(-1, 1)
    ssr = float(np.sum(resid ** 2))
    T = int(len(df0))
    k_params = int(Z.shape[1])
    ics = _ic_values(ssr, T=T, k_params=k_params)

    return {
        "model_class": "linear_har",
        "alpha": alpha,
        "beta": beta,
        "delta": np.array([], dtype=float),
        "alpha_names": w_names,
        "beta_names": x_names,
        "delta_names": [],
        "se_alpha": se_alpha,
        "se_beta": se_beta,
        "se_delta": np.array([], dtype=float),
        "se_gamma_hat": np.nan,
        "se_c_hat": np.nan,
        "gamma_hat": np.nan,
        "c_hat": np.nan,
        "SSR_opt": ssr,
        "aic": ics["aic"],
        "bic": ics["bic"],
        "hqic": ics["hqic"],
        "T": T,
        "k_params": k_params,
        "cov_type": str(cov_type),
        "switch_intercept": bool(switch_intercept),
        "standardize_z": False,
        "z_mean": np.nan,
        "z_std": np.nan,
    }


def predict_linear_har(
    test: pd.DataFrame,
    x_common: Sequence[str],
    x_switch: Sequence[str],
    fit: Dict[str, Any],
) -> pd.Series:
    switch_intercept = bool(fit.get("switch_intercept", False))
    cols = list(x_common) + list(x_switch)
    df0 = test.dropna(subset=list(dict.fromkeys(cols))).copy()
    if len(x_common) > 0:
        W = sm.add_constant(df0[list(x_common)].astype(float).values, has_constant="add")
    else:
        W = np.empty((len(df0), 0)) if switch_intercept else np.ones((len(df0), 1), dtype=float)
    Xs = df0[list(x_switch)].astype(float).values if len(x_switch) > 0 else np.empty((len(df0), 0))
    if switch_intercept:
        Xs = sm.add_constant(Xs, has_constant="add")
    y_hat = (W @ np.asarray(fit["alpha"]).reshape(-1, 1)).ravel() + (Xs @ np.asarray(fit["beta"]).reshape(-1, 1)).ravel()
    return pd.Series(y_hat, index=df0.index)


def terasvirta_linearity_test(
    df: pd.DataFrame,
    y_col: str,
    x_common: Sequence[str],
    x_switch: Sequence[str],
    z_col: str,
    switch_intercept: bool = False,
    standardize_z: bool = False,
    decision_pvalue: str = "lm",
    alpha: float = 0.05,
) -> Dict[str, Any]:
    cols = [y_col, z_col] + list(x_common) + list(x_switch)
    df0 = df.dropna(subset=list(dict.fromkeys(cols))).copy().sort_index()
    if len(df0) == 0:
        raise ValueError(f"No usable observations for z_col='{z_col}'.")

    y = df0[y_col].astype(float).values.reshape(-1, 1)
    z = df0[z_col].astype(float).values.reshape(-1, 1)
    z_mean = 0.0
    z_std = 1.0
    if bool(standardize_z):
        z_mean = float(np.mean(z))
        z_std = float(np.std(z, ddof=0))
        if (not np.isfinite(z_std)) or z_std <= 0:
            z_std = 1.0
        z = (z - z_mean) / z_std

    _, _, W, Xs, w_names, x_names = _make_linear_blocks(df0, y_col, x_common, x_switch, switch_intercept)
    Tx = Xs.shape[1]
    if Tx == 0:
        raise ValueError("x_switch must contain at least one predictor (or switch_intercept=True) for STHAR linearity testing.")

    Zr = np.hstack([W, Xs])
    s = z.ravel().reshape(-1, 1)
    Xs1 = Xs * s
    Xs2 = Xs * (s ** 2)
    Xs3 = Xs * (s ** 3)
    Zu = np.hstack([Zr, Xs1, Xs2, Xs3])

    T = int(len(df0))
    k_r = int(Zr.shape[1])
    k_u = int(Zu.shape[1])
    m = int(3 * Tx)
    if T <= k_u:
        raise ValueError(f"Insufficient observations for Terasvirta auxiliary regression: T={T}, k_u={k_u}.")

    fit_r = sm.OLS(y, Zr).fit()
    fit_u = sm.OLS(y, Zu).fit()
    ssr_r = float(np.sum(np.asarray(fit_r.resid).reshape(-1) ** 2))
    ssr_u = float(np.sum(np.asarray(fit_u.resid).reshape(-1) ** 2))
    if ssr_r <= 0:
        lm_stat = 0.0
        lm_pvalue = 1.0
    else:
        lm_stat = float(T * max(0.0, (ssr_r - ssr_u) / ssr_r))
        lm_pvalue = float(chi2.sf(lm_stat, df=m))

    denom_df = max(T - k_u, 1)
    num = max(ssr_r - ssr_u, 0.0) / max(m, 1)
    den = ssr_u / denom_df
    if den <= 0:
        f_stat = np.inf if num > 0 else 0.0
        f_pvalue = 0.0 if num > 0 else 1.0
    else:
        f_stat = float(num / den)
        f_pvalue = float(f.sf(f_stat, dfn=m, dfd=denom_df))

    p_key = str(decision_pvalue).lower()
    if p_key not in {"lm", "f"}:
        raise ValueError("decision_pvalue must be one of {'lm','f'}.")
    pval = lm_pvalue if p_key == "lm" else f_pvalue

    return {
        "z_col": z_col,
        "test_type": "Terasvirta_LST_LSTAR",
        "decision_pvalue": p_key,
        "alpha": float(alpha),
        "reject": bool(np.isfinite(pval) and (pval <= float(alpha))),
        "lm_stat": lm_stat,
        "lm_pvalue": lm_pvalue,
        "f_stat": f_stat,
        "f_pvalue": f_pvalue,
        "ssr_linear": ssr_r,
        "ssr_aux": ssr_u,
        "T": T,
        "k_linear": k_r,
        "k_aux": k_u,
        "m_restr": m,
        "n_switch_regressors": Tx,
        "aux_terms": [f"{nm}*z" for nm in x_names] + [f"{nm}*z2" for nm in x_names] + [f"{nm}*z3" for nm in x_names],
        "z_mean": float(z_mean),
        "z_std": float(z_std),
        "standardize_z": bool(standardize_z),
        "w_names": list(w_names),
        "x_names": list(x_names),
    }


def select_transition_variable_by_linearity_test(
    train: pd.DataFrame,
    y_col: str,
    x_common: Sequence[str],
    x_switch: Sequence[str],
    z_candidates: Sequence[str],
    switch_intercept: bool = False,
    standardize_z: bool = False,
    alpha: float = 0.05,
    decision_pvalue: str = "lm",
    selection: str = "min_pvalue",
    verbose: bool = False,
) -> Tuple[str, Dict[str, Any], pd.DataFrame]:
    rows = []
    tests: Dict[str, Dict[str, Any]] = {}
    failed_rows: List[Dict[str, Any]] = []
    min_required = max(20, len(list(x_common)) + len(list(x_switch)) + 5)
    for z in z_candidates:
        if z not in train.columns:
            continue
        cols = [c for c in [y_col, *list(x_common), *list(x_switch), z] if c in train.columns]
        train_z = train.loc[:, cols].dropna().copy()
        if len(train_z) < min_required:
            failed_rows.append({"z_col": z, "error": f"insufficient usable observations: {len(train_z)}"})
            continue
        zvals = pd.to_numeric(train_z[z], errors="coerce")
        if zvals.nunique(dropna=True) < 2:
            failed_rows.append({"z_col": z, "error": "insufficient variation in z"})
            continue
        try:
            tst = terasvirta_linearity_test(
                train_z,
                y_col=y_col,
                x_common=x_common,
                x_switch=x_switch,
                z_col=z,
                switch_intercept=switch_intercept,
                standardize_z=standardize_z,
                decision_pvalue=decision_pvalue,
                alpha=alpha,
            )
        except Exception as e:
            failed_rows.append({"z_col": z, "error": str(e)})
            continue
        tests[z] = tst
        rows.append({
            "z_col": z,
            "lm_stat": tst["lm_stat"],
            "lm_pvalue": tst["lm_pvalue"],
            "f_stat": tst["f_stat"],
            "f_pvalue": tst["f_pvalue"],
            "reject": tst["reject"],
            "T": tst["T"],
            "m_restr": tst["m_restr"],
            "k_linear": tst["k_linear"],
            "k_aux": tst["k_aux"],
        })
    if not rows:
        raise ValueError("No feasible z candidates found for the STHAR linearity test after alignment / dropna / variation checks.")
    screen = pd.DataFrame(rows)
    sel = str(selection).lower()
    if sel == "min_pvalue":
        pcol = "lm_pvalue" if str(decision_pvalue).lower() == "lm" else "f_pvalue"
        chosen = str(screen.sort_values([pcol, "lm_stat", "f_stat"], ascending=[True, False, False]).iloc[0]["z_col"])
    elif sel == "max_lm":
        chosen = str(screen.sort_values(["lm_stat", "f_stat"], ascending=[False, False]).iloc[0]["z_col"])
    elif sel == "max_f":
        chosen = str(screen.sort_values(["f_stat", "lm_stat"], ascending=[False, False]).iloc[0]["z_col"])
    else:
        raise ValueError("selection must be one of {'min_pvalue','max_lm','max_f'}.")
    if verbose:
        print(f"Selected z_col='{chosen}' using Terasvirta linearity test selection='{selection}'.")
        print(screen.sort_values(['lm_pvalue', 'f_pvalue']))
    return chosen, tests[chosen], screen.sort_values(["lm_pvalue", "f_pvalue"]).reset_index(drop=True)


def select_sthar_transition_variable(
    train: pd.DataFrame,
    y_col: str,
    x_common: Sequence[str],
    x_switch: Sequence[str],
    z_candidates: Sequence[str],
    switch_intercept: bool = False,
    trim: int = 10,
    trace: bool = False,
    cov_type: str = "HC0",
    standardize_z: bool = False,
    selection: str = "min_ssr",
    verbose: bool = False,
) -> Tuple[str, Dict[str, Any], pd.DataFrame]:
    rows = []
    fits: Dict[str, Dict[str, Any]] = {}
    failed_rows: List[Dict[str, Any]] = []
    min_required = max(20, len(list(x_common)) + len(list(x_switch)) + 5)
    for z in z_candidates:
        if z not in train.columns:
            continue
        cols = [c for c in [y_col, *list(x_common), *list(x_switch), z] if c in train.columns]
        train_z = train.loc[:, cols].dropna().copy()
        if len(train_z) < min_required:
            failed_rows.append({"z_col": z, "error": f"insufficient usable observations: {len(train_z)}"})
            continue
        zvals = pd.to_numeric(train_z[z], errors="coerce")
        if zvals.nunique(dropna=True) < 2:
            failed_rows.append({"z_col": z, "error": "insufficient variation in z"})
            continue
        try:
            fit = estimate_sthar(
                train_z,
                y_col=y_col,
                x_common=x_common,
                x_switch=x_switch,
                z_col=z,
                switch_intercept=switch_intercept,
                trim=trim,
                trace=trace,
                cov_type=cov_type,
                standardize_z=standardize_z,
            )
        except Exception as e:
            failed_rows.append({"z_col": z, "error": str(e)})
            continue
        fits[z] = fit
        rows.append({
            "z_col": z,
            "SSR_opt": fit["SSR_opt"],
            "aic": fit["aic"],
            "bic": fit["bic"],
            "hqic": fit["hqic"],
            "gamma_hat": fit["gamma_hat"],
            "c_hat": fit["c_hat"],
            "se_gamma_hat": fit["se_gamma_hat"],
            "se_c_hat": fit["se_c_hat"],
            "T": fit["T"],
            "k_params": fit["k_params"],
        })
    if not rows:
        raise ValueError("No feasible z candidates found for STHAR estimation after alignment / dropna / variation checks.")
    screen = pd.DataFrame(rows)
    sel = str(selection).lower()
    if sel == "min_ssr":
        chosen = str(screen.sort_values("SSR_opt", ascending=True).iloc[0]["z_col"])
    elif sel == "min_bic":
        chosen = str(screen.sort_values("bic", ascending=True).iloc[0]["z_col"])
    elif sel == "min_aic":
        chosen = str(screen.sort_values("aic", ascending=True).iloc[0]["z_col"])
    elif sel == "min_hqic":
        chosen = str(screen.sort_values("hqic", ascending=True).iloc[0]["z_col"])
    else:
        raise ValueError("selection must be one of {'min_ssr','min_bic','min_aic','min_hqic'}.")
    if verbose:
        print(f"Selected z_col='{chosen}' using selection='{selection}'.")
        print(screen)
    return chosen, fits[chosen], screen.reset_index(drop=True)


def _sthar_linearity_summary_fields(
    fit: Dict[str, Any],
    *,
    enabled: bool,
    alpha: float,
    decision_pvalue: str,
    selection: str,
    best_z: Any,
    lm_stat: Any,
    lm_pvalue: Any,
    f_stat: Any,
    f_pvalue: Any,
    reject: Any,
    force_linear_if_not_reject: bool,
    use_test_selected_z: bool,
    gate_forced_linear: bool,
) -> Dict[str, Any]:
    return {
        "model_class": str(fit.get("model_class", "sthar")),
        "linearity_test_enabled": bool(enabled),
        "linearity_alpha": float(alpha),
        "linearity_decision_pvalue": str(decision_pvalue),
        "linearity_selection": str(selection),
        "linearity_best_z": best_z,
        "linearity_lm_stat": lm_stat,
        "linearity_lm_pvalue": lm_pvalue,
        "linearity_f_stat": f_stat,
        "linearity_f_pvalue": f_pvalue,
        "linearity_reject": reject,
        "linearity_force_linear_if_not_reject": bool(force_linear_if_not_reject),
        "linearity_use_test_selected_z": bool(use_test_selected_z),
        "linearity_gate_forced_linear": bool(gate_forced_linear),
    }


def _sthar_params_table_from_fit(
    fit: Dict[str, Any],
    *,
    test_period: str,
    train_start: pd.Timestamp,
    train_end: pd.Timestamp,
    z_chosen: str,
    x_common: Sequence[str],
    x_switch: Sequence[str],
    screened_extra_selected: Sequence[str],
    linearity_fields: Dict[str, Any],
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    def _append(block: str, names: Sequence[str], vals: Sequence[float], ses: Sequence[float]):
        for nm, val, se in zip(list(names), list(vals), list(ses)):
            val = float(val)
            se = float(se)
            tval = float(val / se) if np.isfinite(se) and se > 0 else np.nan
            pval = float(2.0 * (1.0 - norm.cdf(abs(tval)))) if np.isfinite(tval) else np.nan
            ci_low = float(val - 1.96 * se) if np.isfinite(se) else np.nan
            ci_high = float(val + 1.96 * se) if np.isfinite(se) else np.nan
            row = {
                "test_period": str(test_period),
                "train_start": str(pd.Timestamp(train_start).date()),
                "train_end": str(pd.Timestamp(train_end).date()),
                "z_chosen": str(z_chosen),
                "parameter_block": str(block),
                "parameter": str(nm),
                "coef": val,
                "std_err": se,
                "t_value": tval,
                "p_value": pval,
                "ci_lower": ci_low,
                "ci_upper": ci_high,
                "model_class": str(fit.get("model_class", "sthar")),
                "x_common": json.dumps(list(x_common)),
                "x_switch": json.dumps(list(x_switch)),
                "screened_extra_selected": json.dumps(list(screened_extra_selected)),
            }
            row.update(linearity_fields)
            rows.append(row)

    _append("alpha_common", fit.get("alpha_names", []), np.asarray(fit.get("alpha", [])).reshape(-1), np.asarray(fit.get("se_alpha", [])).reshape(-1))
    beta_block = "beta_linear" if str(fit.get("model_class", "sthar")) == "linear_har" else "beta_base"
    _append(beta_block, fit.get("beta_names", []), np.asarray(fit.get("beta", [])).reshape(-1), np.asarray(fit.get("se_beta", [])).reshape(-1))
    if str(fit.get("model_class", "sthar")) != "linear_har":
        _append("delta_smooth", fit.get("delta_names", []), np.asarray(fit.get("delta", [])).reshape(-1), np.asarray(fit.get("se_delta", [])).reshape(-1))
        for nm, val, se in [("gamma", fit.get("gamma_hat", np.nan), fit.get("se_gamma_hat", np.nan)),
                            ("c", fit.get("c_hat", np.nan), fit.get("se_c_hat", np.nan))]:
            val = float(val)
            se = float(se)
            tval = float(val / se) if np.isfinite(se) and se > 0 else np.nan
            pval = float(2.0 * (1.0 - norm.cdf(abs(tval)))) if np.isfinite(tval) else np.nan
            ci_low = float(val - 1.96 * se) if np.isfinite(se) else np.nan
            ci_high = float(val + 1.96 * se) if np.isfinite(se) else np.nan
            row = {
                "test_period": str(test_period),
                "train_start": str(pd.Timestamp(train_start).date()),
                "train_end": str(pd.Timestamp(train_end).date()),
                "z_chosen": str(z_chosen),
                "parameter_block": "transition",
                "parameter": str(nm),
                "coef": val,
                "std_err": se,
                "t_value": tval,
                "p_value": pval,
                "ci_lower": ci_low,
                "ci_upper": ci_high,
                "model_class": str(fit.get("model_class", "sthar")),
                "x_common": json.dumps(list(x_common)),
                "x_switch": json.dumps(list(x_switch)),
                "screened_extra_selected": json.dumps(list(screened_extra_selected)),
            }
            row.update(linearity_fields)
            rows.append(row)

    return pd.DataFrame(rows)


def run_stharx_backtest(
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
    switch_intercept: bool = True,
    cov_type: str = "HC1",
    z_candidates: Optional[Sequence[str]] = None,
    selection: str = "min_ssr",
    trim: int = 10,
    trace: bool = False,
    standardize_z_candidates: bool = True,
    enable_linearity_test: bool = True,
    linearity_alpha: float = 0.10,
    linearity_decision_pvalue: str = "lm",
    linearity_selection: str = "min_pvalue",
    linearity_force_linear_if_not_reject: bool = False,
    linearity_use_test_selected_z: bool = True,
) -> Dict[str, Any]:
    df = data_h.copy().sort_index()
    ensure_datetime_index(df)
    if len(df) == 0 or df.index.isna().all():
        raise ValueError(
            "Prepared STHAR-X dataset is empty after feature construction / dropna. "
            "Check date alignment across merged files and transformed predictors."
        )

    forced_cols = list(df.attrs.get("forced_cols", []))
    if not forced_cols:
        raise ValueError("Prepared STHAR-X dataset is missing forced_cols metadata.")
    if base_x_common is None and base_x_switch is None:
        base_x_common, base_x_switch = _default_base_switching(str(df.attrs.get("har_variant", "standard")))
    base_x_common = list(base_x_common or [])
    base_x_switch = list(base_x_switch or [])
    screen_extra_cols = list(df.attrs.get("screen_extra_cols", []))
    z_candidates_all = list(z_candidates or df.attrs.get("z_candidates", []))

    window_kind, rolling_years, window_label = _resolve_window_type_and_years(window_type, rolling_window_years)

    if oos_start is None:
        oos_start_ts = pd.Timestamp(year=initial_train_end_year + 1, month=1, day=1)
    else:
        oos_start_ts = pd.Timestamp(oos_start)
    if oos_end is None:
        max_idx = df.index.max()
        if pd.isna(max_idx):
            raise ValueError("Prepared STHAR-X dataset has no valid maximum date.")
        oos_end_ts = pd.Timestamp(max_idx).normalize()
    else:
        oos_end_ts = pd.Timestamp(oos_end)

    rows = []
    tuning_rows = []
    fold_count_rows = []
    selected_rows = []
    zscreen_rows = []
    param_rows = []

    train_end = pd.Timestamp(year=initial_train_end_year, month=12, day=31)
    first_test_start = _next_period_start(train_end, retrain_freq)
    current_test_start = max(first_test_start, oos_start_ts) if first_test_start != oos_start_ts else first_test_start

    while current_test_start <= oos_end_ts:
        test_end = _period_end(current_test_start, retrain_freq)
        test = df.loc[current_test_start:test_end].copy()
        if len(test) == 0:
            current_test_start = _next_period_start(test_end, retrain_freq)
            continue

        if window_kind == "expanding":
            train_start = pd.Timestamp(year=initial_train_start_year, month=1, day=1)
        elif window_kind == "rolling":
            train_start = pd.Timestamp(year=current_test_start.year - int(rolling_years), month=1, day=1)
        else:
            raise ValueError("Unsupported window kind.")
        train_end = current_test_start - pd.Timedelta(days=1)
        train = df.loc[train_start:train_end].copy()
        if len(train) < min_obs_train:
            current_test_start = _next_period_start(test_end, retrain_freq)
            continue

        # HAR-X-style EN screening sample only
        screen_cols = ["y", *forced_cols, *screen_extra_cols]
        train_screen = train.loc[:, [c for c in screen_cols if c in train.columns]].dropna().copy()
        if len(train_screen) < min_obs_train:
            current_test_start = _next_period_start(test_end, retrain_freq)
            continue

        bundle = None
        linearity_best_z = np.nan
        linearity_lm_stat = np.nan
        linearity_lm_pvalue = np.nan
        linearity_f_stat = np.nan
        linearity_f_pvalue = np.nan
        linearity_reject = np.nan
        linearity_modeled_as_linear = False
        sthar_failure_fallback = False
        sthar_failure_message = ""

        try:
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
    
            # Restrict the nonlinear-estimation frame to the exact HAR-X screening sample
            # dates, then keep only z-candidates that have enough usable observations and
            # variation on that aligned sample.
            z_resolved = []
            for z in z_candidates_all:
                if z not in train.columns:
                    continue
                s = pd.to_numeric(train.loc[train_screen.index, z], errors="coerce")
                if s.notna().sum() < max(20, min_obs_train):
                    continue
                if s.nunique(dropna=True) < 2:
                    continue
                z_resolved.append(z)
            if len(z_resolved) == 0:
                raise ValueError(
                    f"No feasible z candidates found on the HAR-X screening sample for period starting {current_test_start.date()}."
                )
    
            train_model_cols = ["y", *x_common, *x_switch, *z_resolved]
            train_model = train.loc[train_screen.index, [c for c in train_model_cols if c in train.columns]].copy()
    
            linearity_best_z = np.nan
            linearity_lm_stat = np.nan
            linearity_lm_pvalue = np.nan
            linearity_f_stat = np.nan
            linearity_f_pvalue = np.nan
            linearity_reject = np.nan
            linearity_modeled_as_linear = False
            sthar_failure_fallback = False
            sthar_failure_message = ""
    
            try:
                if bool(enable_linearity_test):
                    linearity_best_z, linearity_test_best, linearity_screen = select_transition_variable_by_linearity_test(
                        train=train_model,
                        y_col="y",
                        x_common=x_common,
                        x_switch=x_switch,
                        z_candidates=z_resolved,
                        switch_intercept=switch_intercept,
                        standardize_z=standardize_z_candidates,
                        alpha=linearity_alpha,
                        decision_pvalue=linearity_decision_pvalue,
                        selection=linearity_selection,
                        verbose=False,
                    )
                    linearity_lm_stat = float(linearity_test_best["lm_stat"])
                    linearity_lm_pvalue = float(linearity_test_best["lm_pvalue"])
                    linearity_f_stat = float(linearity_test_best["f_stat"])
                    linearity_f_pvalue = float(linearity_test_best["f_pvalue"])
                    linearity_reject = bool(linearity_test_best["reject"])
    
                    if bool(linearity_force_linear_if_not_reject) and (not linearity_reject):
                        z_chosen = str(linearity_best_z)
                        sth_fit = estimate_linear_har(
                            train_model,
                            y_col="y",
                            x_common=x_common,
                            x_switch=x_switch,
                            switch_intercept=switch_intercept,
                            cov_type=cov_type,
                        )
                        z_screen = linearity_screen.copy()
                        linearity_modeled_as_linear = True
                    else:
                        if bool(linearity_use_test_selected_z):
                            z_chosen = str(linearity_best_z)
                            sth_fit = estimate_sthar(
                                train_model,
                                y_col="y",
                                x_common=x_common,
                                x_switch=x_switch,
                                z_col=z_chosen,
                                switch_intercept=switch_intercept,
                                trim=trim,
                                trace=trace,
                                cov_type=cov_type,
                                standardize_z=standardize_z_candidates,
                            )
                            z_screen = linearity_screen.copy()
                        else:
                            z_chosen, sth_fit, z_screen = select_sthar_transition_variable(
                                train=train_model,
                                y_col="y",
                                x_common=x_common,
                                x_switch=x_switch,
                                z_candidates=z_resolved,
                                switch_intercept=switch_intercept,
                                trim=trim,
                                trace=trace,
                                cov_type=cov_type,
                                standardize_z=standardize_z_candidates,
                                selection=selection,
                                verbose=False,
                            )
                            z_screen = z_screen.copy()
                else:
                    z_chosen, sth_fit, z_screen = select_sthar_transition_variable(
                        train=train_model,
                        y_col="y",
                        x_common=x_common,
                        x_switch=x_switch,
                        z_candidates=z_resolved,
                        switch_intercept=switch_intercept,
                        trim=trim,
                        trace=trace,
                        cov_type=cov_type,
                        standardize_z=standardize_z_candidates,
                        selection=selection,
                        verbose=False,
                    )
            except Exception as e:
                sthar_failure_fallback = True
                sthar_failure_message = f"{type(e).__name__}: {e}"
                z_chosen = str(z_resolved[0]) if len(z_resolved) else ""
                z_screen = pd.DataFrame([{"z_col": z_chosen, "error": sthar_failure_message}])
                sth_fit = estimate_linear_har(
                    train_model,
                    y_col="y",
                    x_common=x_common,
                    x_switch=x_switch,
                    switch_intercept=switch_intercept,
                    cov_type=cov_type,
                )
                linearity_modeled_as_linear = True
    
            test_model_cols = ["y", *x_common, *x_switch, z_chosen]
            test_model = test.loc[:, [c for c in test_model_cols if c in test.columns]].copy()
            if str(sth_fit.get("model_class", "sthar")) == "linear_har":
                y_hat = predict_linear_har(test_model, x_common=x_common, x_switch=x_switch, fit=sth_fit)
            else:
                y_hat = predict_sthar(test_model, x_common=x_common, x_switch=x_switch, z_col=z_chosen, fit=sth_fit)
    
            if len(y_hat) == 0:
                current_test_start = _next_period_start(test_end, retrain_freq)
                continue
    
            res = pd.DataFrame({"y_true": test_model.loc[y_hat.index, "y"].astype(float), "y_hat": y_hat.astype(float)}, index=y_hat.index)
            res["error"] = res["y_true"] - res["y_hat"]
            res["train_start"] = train_start
            res["train_end"] = train_end
            res["test_start"] = current_test_start
            res["test_end"] = test_end
            res["test_period"] = _period_label_from_index(res.index, retrain_freq).values
            res["n_train"] = int(sth_fit.get("T", len(train_model)))
            res["n_test"] = len(y_hat)
            res["n_train_screen"] = len(train_screen)
            res["n_train_full_window"] = len(train)
            res["z_chosen"] = z_chosen
            res["selection_rule"] = str(selection)
            res["SSR_opt"] = float(sth_fit.get("SSR_opt", np.nan))
            res["gamma_hat"] = float(sth_fit.get("gamma_hat", np.nan)) if np.isfinite(sth_fit.get("gamma_hat", np.nan)) else np.nan
            res["c_hat"] = float(sth_fit.get("c_hat", np.nan)) if np.isfinite(sth_fit.get("c_hat", np.nan)) else np.nan
            res["aic"] = float(sth_fit.get("aic", np.nan))
            res["bic"] = float(sth_fit.get("bic", np.nan))
            res["hqic"] = float(sth_fit.get("hqic", np.nan))
            res["se_gamma_hat"] = float(sth_fit.get("se_gamma_hat", np.nan)) if np.isfinite(sth_fit.get("se_gamma_hat", np.nan)) else np.nan
            res["se_c_hat"] = float(sth_fit.get("se_c_hat", np.nan)) if np.isfinite(sth_fit.get("se_c_hat", np.nan)) else np.nan
            res["alpha_hat"] = [json.dumps(list(map(float, np.asarray(sth_fit.get("alpha", [])).reshape(-1))))] * len(res)
            res["beta_hat"] = [json.dumps(list(map(float, np.asarray(sth_fit.get("beta", [])).reshape(-1))))] * len(res)
            res["delta_hat"] = [json.dumps(list(map(float, np.asarray(sth_fit.get("delta", [])).reshape(-1))))] * len(res)
            res["se_alpha"] = [json.dumps(list(map(float, np.asarray(sth_fit.get("se_alpha", [])).reshape(-1))))] * len(res)
            res["se_beta"] = [json.dumps(list(map(float, np.asarray(sth_fit.get("se_beta", [])).reshape(-1))))] * len(res)
            res["se_delta"] = [json.dumps(list(map(float, np.asarray(sth_fit.get("se_delta", [])).reshape(-1))))] * len(res)
            linearity_fields = _sthar_linearity_summary_fields(
                sth_fit,
                enabled=enable_linearity_test,
                alpha=linearity_alpha,
                decision_pvalue=linearity_decision_pvalue,
                selection=linearity_selection,
                best_z=linearity_best_z,
                lm_stat=linearity_lm_stat,
                lm_pvalue=linearity_lm_pvalue,
                f_stat=linearity_f_stat,
                f_pvalue=linearity_f_pvalue,
                reject=linearity_reject,
                force_linear_if_not_reject=linearity_force_linear_if_not_reject,
                use_test_selected_z=linearity_use_test_selected_z,
                gate_forced_linear=linearity_modeled_as_linear,
            )
            for k, v in linearity_fields.items():
                res[k] = v
            res["sthar_failure_fallback"] = bool(sthar_failure_fallback)
            res["sthar_failure_message"] = str(sthar_failure_message)
    
            rows.append(res)
    
            period_label = str(res["test_period"].iloc[0])
            tuning_rows.append({
                "test_period": period_label,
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
                "z_chosen": str(z_chosen),
                "model_class": str(sth_fit.get("model_class", "sthar")),
                "linearity_best_z": linearity_best_z,
                "linearity_lm_pvalue": linearity_lm_pvalue,
                "linearity_f_pvalue": linearity_f_pvalue,
                "linearity_reject": linearity_reject,
                "linearity_gate_forced_linear": bool(linearity_modeled_as_linear),
                "sthar_failure_fallback": bool(sthar_failure_fallback),
                "sthar_failure_message": str(sthar_failure_message),
            })
            for feat, cnt in bundle.fold_selection_counts.items():
                fold_count_rows.append({
                    "test_period": period_label,
                    "feature": feat,
                    "selection_count": int(cnt),
                    "selected_full_refit": int(feat in bundle.nonzero_extra_cols_full),
                    "selected_final": int(feat in bundle.selected_extra_cols),
                })
            for feat in bundle.selected_extra_cols:
                selected_rows.append({"test_period": period_label, "feature": feat})
    
            if isinstance(z_screen, pd.DataFrame) and len(z_screen) > 0:
                zs = z_screen.copy()
                zs["test_period"] = period_label
                zs["train_start"] = str(train_start.date())
                zs["train_end"] = str(train_end.date())
                zs["z_chosen"] = str(z_chosen)
                zscreen_rows.append(zs)
    
            params_df = _sthar_params_table_from_fit(
                sth_fit,
                test_period=period_label,
                train_start=train_start,
                train_end=train_end,
                z_chosen=z_chosen,
                x_common=x_common,
                x_switch=x_switch,
                screened_extra_selected=bundle.selected_extra_cols,
                linearity_fields=linearity_fields,
            )
            if len(params_df):
                param_rows.append(params_df)
        except Exception as e:
            # Coarse period-level safeguard: any remaining numerical edge case in the
            # STHAR period workflow falls back to the linear HAR-X specification for
            # that period rather than aborting the whole window-horizon job.
            sthar_failure_fallback = True
            sthar_failure_message = f"{type(e).__name__}: {e}"

            bundle_selected = list(bundle.selected_extra_cols) if bundle is not None else []
            x_common = list(base_x_common) + list(bundle_selected)
            x_switch = list(base_x_switch)
            z_chosen = ""
            z_screen = pd.DataFrame([{"z_col": "", "error": sthar_failure_message}])

            train_linear_cols = ["y", *x_common, *x_switch]
            train_linear = train.loc[:, [c for c in train_linear_cols if c in train.columns]].dropna().copy()
            test_linear = test.loc[:, [c for c in train_linear_cols if c in test.columns]].dropna().copy()

            if len(train_linear) < min_obs_train or len(test_linear) == 0:
                current_test_start = _next_period_start(test_end, retrain_freq)
                continue

            sth_fit = estimate_linear_har(
                train_linear,
                y_col="y",
                x_common=x_common,
                x_switch=x_switch,
                switch_intercept=switch_intercept,
                cov_type=cov_type,
            )
            linearity_modeled_as_linear = True

            y_hat = predict_linear_har(test_linear, x_common=x_common, x_switch=x_switch, fit=sth_fit)
            if len(y_hat) == 0:
                current_test_start = _next_period_start(test_end, retrain_freq)
                continue

            res = pd.DataFrame({"y_true": test_linear.loc[y_hat.index, "y"].astype(float), "y_hat": y_hat.astype(float)}, index=y_hat.index)
            res["error"] = res["y_true"] - res["y_hat"]
            res["train_start"] = train_start
            res["train_end"] = train_end
            res["test_start"] = current_test_start
            res["test_end"] = test_end
            res["test_period"] = _period_label_from_index(res.index, retrain_freq).values
            res["n_train"] = int(sth_fit.get("T", len(train_linear)))
            res["n_test"] = len(y_hat)
            res["n_train_screen"] = len(train_screen)
            res["n_train_full_window"] = len(train)
            res["z_chosen"] = z_chosen
            res["selection_rule"] = str(selection)
            res["SSR_opt"] = float(sth_fit.get("SSR_opt", np.nan))
            res["gamma_hat"] = np.nan
            res["c_hat"] = np.nan
            res["aic"] = float(sth_fit.get("aic", np.nan))
            res["bic"] = float(sth_fit.get("bic", np.nan))
            res["hqic"] = float(sth_fit.get("hqic", np.nan))
            res["se_gamma_hat"] = np.nan
            res["se_c_hat"] = np.nan
            res["alpha_hat"] = [json.dumps(list(map(float, np.asarray(sth_fit.get("alpha", [])).reshape(-1))))] * len(res)
            res["beta_hat"] = [json.dumps(list(map(float, np.asarray(sth_fit.get("beta", [])).reshape(-1))))] * len(res)
            res["delta_hat"] = [json.dumps(list(map(float, np.asarray(sth_fit.get("delta", [])).reshape(-1))))] * len(res)
            res["se_alpha"] = [json.dumps(list(map(float, np.asarray(sth_fit.get("se_alpha", [])).reshape(-1))))] * len(res)
            res["se_beta"] = [json.dumps(list(map(float, np.asarray(sth_fit.get("se_beta", [])).reshape(-1))))] * len(res)
            res["se_delta"] = [json.dumps(list(map(float, np.asarray(sth_fit.get("se_delta", [])).reshape(-1))))] * len(res)
            linearity_fields = _sthar_linearity_summary_fields(
                sth_fit,
                enabled=enable_linearity_test,
                alpha=linearity_alpha,
                decision_pvalue=linearity_decision_pvalue,
                selection=linearity_selection,
                best_z=linearity_best_z,
                lm_stat=linearity_lm_stat,
                lm_pvalue=linearity_lm_pvalue,
                f_stat=linearity_f_stat,
                f_pvalue=linearity_f_pvalue,
                reject=linearity_reject,
                force_linear_if_not_reject=linearity_force_linear_if_not_reject,
                use_test_selected_z=linearity_use_test_selected_z,
                gate_forced_linear=True,
            )
            for k, v in linearity_fields.items():
                res[k] = v
            res["sthar_failure_fallback"] = True
            res["sthar_failure_message"] = str(sthar_failure_message)

            rows.append(res)

            period_label = str(res["test_period"].iloc[0])
            tuning_rows.append({
                "test_period": period_label,
                "train_start": str(train_start.date()),
                "train_end": str(train_end.date()),
                "alpha": float(bundle.alpha_) if bundle is not None else np.nan,
                "l1_ratio": float(bundle.l1_ratio_) if bundle is not None else np.nan,
                "gap": int(bundle.gap) if bundle is not None else np.nan,
                "cv_splits": int(bundle.n_splits) if bundle is not None else np.nan,
                "n_forced": len(bundle.forced_cols) if bundle is not None else len(forced_cols),
                "n_extra_candidates": len(bundle.extra_cols) if bundle is not None else len(screen_extra_cols),
                "n_nonzero_full": len(bundle.nonzero_extra_cols_full) if bundle is not None else 0,
                "n_selected": len(bundle.selected_extra_cols) if bundle is not None else 0,
                "z_chosen": str(z_chosen),
                "model_class": str(sth_fit.get("model_class", "linear_har")),
                "linearity_best_z": linearity_best_z,
                "linearity_lm_pvalue": linearity_lm_pvalue,
                "linearity_f_pvalue": linearity_f_pvalue,
                "linearity_reject": linearity_reject,
                "linearity_gate_forced_linear": True,
                "sthar_failure_fallback": True,
                "sthar_failure_message": str(sthar_failure_message),
            })
            if bundle is not None:
                for feat, cnt in bundle.fold_selection_counts.items():
                    fold_count_rows.append({
                        "test_period": period_label,
                        "feature": feat,
                        "selection_count": int(cnt),
                        "selected_full_refit": int(feat in bundle.nonzero_extra_cols_full),
                        "selected_final": int(feat in bundle.selected_extra_cols),
                    })
                for feat in bundle.selected_extra_cols:
                    selected_rows.append({"test_period": period_label, "feature": feat})

            params_df = _sthar_params_table_from_fit(
                sth_fit,
                test_period=period_label,
                train_start=train_start,
                train_end=train_end,
                z_chosen=z_chosen,
                x_common=x_common,
                x_switch=x_switch,
                screened_extra_selected=bundle_selected,
                linearity_fields=linearity_fields,
            )
            if len(params_df):
                param_rows.append(params_df)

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
        "z_screen": pd.concat(zscreen_rows, ignore_index=True) if zscreen_rows else pd.DataFrame(),
        "params_df": pd.concat(param_rows, ignore_index=True) if param_rows else pd.DataFrame(),
        "window_label": window_label,
    }


@dataclass(frozen=True)
class STHARXExperimentSpec:
    window_types: Tuple[str, ...] = ("expanding", "rolling10y")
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
    tag: str = "stharx_haren_screen"
    selection: str = "min_ssr"
    trim: int = 10
    trace: bool = False
    cov_type: str = "HC1"
    switch_intercept: bool = True
    standardize_z_candidates: bool = True
    enable_linearity_test: bool = True
    linearity_alpha: float = 0.10
    linearity_decision_pvalue: str = "lm"
    linearity_selection: str = "min_pvalue"
    linearity_force_linear_if_not_reject: bool = False
    linearity_use_test_selected_z: bool = True
    stock_symbol: str = ""


def save_stharx_outputs(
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
    stock_symbol = str(out.get("stock_symbol", "")).upper().strip()
    window_folder = _output_window_folder(window_type)
    model_root = model_symbol_dir(results_root, "STHAR", stock_symbol)
    save_dir = (
        model_root
        / window_folder
        / str(retrain_freq)
        / f"h{int(horizon)}"
    )
    save_dir.mkdir(parents=True, exist_ok=True)

    transform_part = ""
    if str(target_transform).lower() not in {"none", "level", ""}:
        transform_part = f"_{str(target_transform).lower()}"
    prefix = prefixed_name(f"STHAR_X_{window_folder}_{retrain_freq}_h{int(horizon)}_{har_variant}{transform_part}", stock_symbol)

    out["daily_results"].to_csv(save_dir / f"{prefix}_daily.csv", index=True)
    out["period_metrics"].to_csv(save_dir / f"{prefix}_period.csv", index=False)
    out["overall_metrics"].to_csv(save_dir / f"{prefix}_overall.csv", index=False)
    out["tuning"].to_csv(save_dir / f"{prefix}_enet_tuning.csv", index=False)
    out["fold_counts"].to_csv(save_dir / f"{prefix}_enet_fold_counts.csv", index=False)
    out["selected_predictors"].to_csv(save_dir / f"{prefix}_selected_predictors.csv", index=False)
    if isinstance(out.get("z_screen"), pd.DataFrame):
        out["z_screen"].to_csv(save_dir / f"{prefix}_z_screen.csv", index=False)
    if isinstance(out.get("params_df"), pd.DataFrame):
        out["params_df"].to_csv(save_dir / f"{prefix}_params.csv", index=False)

    meta = {
        "window_type": str(window_folder),
        "requested_window_type": str(window_type),
        "retrain_freq": str(retrain_freq),
        "horizon": int(horizon),
        "target_transform": str(target_transform),
        "har_variant": str(har_variant),
        "tag": str(tag),
        "stock_symbol": stock_symbol,
        "save_dir": str(save_dir),
    }
    meta.update(out["overall_metrics"].iloc[0].to_dict())
    return str(save_dir), meta


_WORKER_STHARX_CFG: Optional[Dict[str, Any]] = None


def init_stharx_worker(cfg: Dict[str, Any]) -> None:
    global _WORKER_STHARX_CFG
    _WORKER_STHARX_CFG = cfg
    limit_all_threads(int(cfg.get("threads_per_proc", 1)))


def worker_run_stharx_job(job: Dict[str, Any]) -> Dict[str, Any]:
    if _WORKER_STHARX_CFG is None:
        raise RuntimeError("STHAR-X worker not initialized.")
    cfg = _WORKER_STHARX_CFG
    h = int(job["horizon"])
    out = run_stharx_backtest(
        cfg["data_dict"][h],
        window_type=str(job["window_type"]),
        retrain_freq=str(job["retrain_freq"]),
        initial_train_start_year=int(cfg["initial_train_start_year"]),
        initial_train_end_year=int(cfg["initial_train_end_year"]),
        rolling_window_years=int(cfg["rolling_window_years"]),
        min_obs_train=int(cfg["min_obs_train"]),
        cv_splits=int(cfg["cv_splits"]),
        horizon=h,
        qlike_scale=str(cfg["qlike_scale"]),
        l1_ratio_grid=tuple(cfg["l1_ratio_grid"]),
        stability_min_folds=int(cfg["stability_min_folds"]),
        base_x_common=list(cfg["base_x_common"]),
        base_x_switch=list(cfg["base_x_switch"]),
        switch_intercept=bool(cfg["switch_intercept"]),
        cov_type=str(cfg["cov_type"]),
        z_candidates=list(cfg["z_candidates"]),
        selection=str(cfg["selection"]),
        trim=int(cfg["trim"]),
        trace=bool(cfg["trace"]),
        standardize_z_candidates=bool(cfg["standardize_z_candidates"]),
        enable_linearity_test=bool(cfg["enable_linearity_test"]),
        linearity_alpha=float(cfg["linearity_alpha"]),
        linearity_decision_pvalue=str(cfg["linearity_decision_pvalue"]),
        linearity_selection=str(cfg["linearity_selection"]),
        linearity_force_linear_if_not_reject=bool(cfg["linearity_force_linear_if_not_reject"]),
        linearity_use_test_selected_z=bool(cfg["linearity_use_test_selected_z"]),
    )
    out["stock_symbol"] = str(cfg.get("stock_symbol", ""))
    _, row = save_stharx_outputs(
        out,
        results_root=str(cfg["results_root"]),
        window_type=str(job["window_type"]),
        retrain_freq=str(job["retrain_freq"]),
        horizon=h,
        target_transform=str(cfg["target_transform"]),
        har_variant=str(cfg["har_variant"]),
        tag=str(cfg["tag"]),
    )
    return row


def run_stharx_experiment_grid_parallel(
    data_dict: Dict[int, pd.DataFrame],
    z_candidates: Sequence[str],
    spec: STHARXExperimentSpec,
    *,
    qlike_scale: str,
    base_x_common: Sequence[str],
    base_x_switch: Sequence[str],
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
        "z_candidates": list(z_candidates),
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
        "qlike_scale": str(qlike_scale),
        "threads_per_proc": int(threads_per_proc),
        "stock_symbol": str(spec.stock_symbol),
        "base_x_common": list(base_x_common),
        "base_x_switch": list(base_x_switch),
        "switch_intercept": bool(spec.switch_intercept),
        "cov_type": str(spec.cov_type),
        "selection": str(spec.selection),
        "trim": int(spec.trim),
        "trace": bool(spec.trace),
        "standardize_z_candidates": bool(spec.standardize_z_candidates),
        "enable_linearity_test": bool(spec.enable_linearity_test),
        "linearity_alpha": float(spec.linearity_alpha),
        "linearity_decision_pvalue": str(spec.linearity_decision_pvalue),
        "linearity_selection": str(spec.linearity_selection),
        "linearity_force_linear_if_not_reject": bool(spec.linearity_force_linear_if_not_reject),
        "linearity_use_test_selected_z": bool(spec.linearity_use_test_selected_z),
    }

    rows: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    with ProcessPoolExecutor(
        max_workers=max(1, int(max_workers)),
        initializer=init_stharx_worker,
        initargs=(cfg,),
        mp_context=mp.get_context("spawn"),
    ) as ex:
        futs = {ex.submit(worker_run_stharx_job, job): job for job in jobs}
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
                print(
                    f"FAIL | wt={job['window_type']} freq={job['retrain_freq']} h={job['horizon']} "
                    f"| {type(e).__name__}: {e}"
                )

    master = pd.DataFrame(rows)
    root = model_symbol_dir(spec.results_root, "STHAR", spec.stock_symbol)
    root.mkdir(parents=True, exist_ok=True)
    if len(master):
        master = master.sort_values(["window_type", "retrain_freq", "horizon"]).reset_index(drop=True)
        master.to_csv(root / "STHAR_master_summary.csv", index=False)
    if failures:
        pd.DataFrame(failures).to_csv(root / "STHAR_failures.csv", index=False)
    if len(master) == 0:
        raise RuntimeError("All STHAR-X jobs failed. See STHAR_failures.csv.")
    return master


def _run_one_stock(stock_symbol: str) -> Dict[str, Any]:
    BASE_DIR = str(stock_batch.REPLICATION_ROOT)  # [REPL-PATH] was: BASE_DIR = r"P:\qra\Rehim\Vol_RR"
    CODE_DIR = ""
    DATA_DIR = str(stock_batch.DATA_DIR)  # [REPL-PATH] was: DATA_DIR = ""
    RESULTS_ROOT = ""

    THREADS_PER_PROC = 1
    MAX_WORKERS = 6

    DATA_CSV = "data-2025-11-26.csv"
    NEWS_CSV = "news_sentiment_data_frsf_Dec2025.csv"
    ADS_CSV = "ADS_Index_Dec2025.csv"
    FF_CSV = "F-F_Research_Data_5_Factors_Dec2025.csv"
    T3M_CSV = "T3M.csv"
    CISS_CSV = "US_CISS_Data.csv"
    T10Y3M_CSV = "T10Y3M_Dec2025.csv"
    EPU_CSV = "EPU_Index.csv"
    GPR_CSV = "GPR.csv"

    USE_STOCK_DATA = True
    STOCK_RESULTS_ROOT = os.environ.get("STHAR_STOCK_RESULTS_ROOT", str(stock_batch.RESULTS_DIR))
    TAQ_DATA_DIR = str(stock_batch.TAQ_DIR)
    STOCK_DATA_CSV = str(stock_batch.VOLARE_CSV)
    STOCK_SYMBOL = str(stock_symbol).upper().strip()
    if not STOCK_SYMBOL:
        raise ValueError("stock_symbol must be nonempty.")
    print("=" * 90)
    print(f"STHAR-X stock run | {STOCK_SYMBOL}")
    print("=" * 90)
    TAQ_RV_COL = "rv5"  # [REPL-SETTING] rv5 paper run (rk run: see README Step 4); was: TAQ_RV_COL = "rk" #"rv5"
    VOLARE_VOLUME_COL = ""
    VOLARE_TRADES_COL = ""
    STOCK_VOLUME_FEATURE_MODE = "dlog"
    STOCK_TRADES_FEATURE_MODE = "dlog"

    if USE_STOCK_DATA:
        RESULTS_ROOT = STOCK_RESULTS_ROOT


    TARGET_TRANSFORM = "none"
    HAR_VARIANT = "standard"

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

    BASE_X_COMMON: Optional[List[str]] = None
    BASE_X_SWITCH: Optional[List[str]] = None

    SWITCH_INTERCEPT = True
    COV_TYPE = "HC1"

    RV_CANDIDATE_COLS = [
        "z_rv_1", #"z_rv_2", "z_rv_3", "z_rv_4", "z_rv_5",
        "z_rv_1_ma5", "z_rv_1_ma22",
#        "z_rv_2_ma5", "z_rv_2_ma22",
#        "z_rv_3_ma5", "z_rv_3_ma22",
#        "z_rv_4_ma5", "z_rv_4_ma22",
#        "z_rv_5_ma5", "z_rv_5_ma22",
    ]
    Z_FEATURE_SPECS: List[Dict[str, Any]] = []
    Z_EXTRA_COLUMNS: List[str] = []
    INCLUDE_RV_TRANSITION_CANDIDATES = False

    WINDOW_TYPES = ("expanding", "rolling")  # [REPL-SETTING] rv5 paper run (rk run: see README Step 4); WINDOW_TYPES = ("rolling",) 
    RETRAIN_FREQS = ("yearly",)
    HORIZONS = (1, 5, 22) 
    INITIAL_TRAIN_START_YEAR = 2015
    INITIAL_TRAIN_END_YEAR = 2019
    ROLLING_WINDOW_YEARS = 5

    CV_SPLITS = 5
    L1_RATIO_GRID = (0.10, 0.30, 0.50, 0.70, 0.90, 0.95, 1.00)
    STABILITY_MIN_FOLDS = 3
    MIN_OBS_TRAIN = 200

    SELECTION = "min_ssr"
    TRIM = 10
    TRACE = False
    STANDARDIZE_Z_CANDIDATES = True

    ENABLE_LINEARITY_TEST = True
    LINEARITY_ALPHA = 0.10
    LINEARITY_DECISION_PVALUE = "lm"
    LINEARITY_SELECTION = "min_pvalue"
    LINEARITY_FORCE_LINEAR_IF_NOT_REJECT = False
    LINEARITY_USE_TEST_SELECTED_Z = True

    if USE_STOCK_DATA:
        EXTRA_FEATURE_SPECS = extend_stock_feature_specs(EXTRA_FEATURE_SPECS, volume_mode=STOCK_VOLUME_FEATURE_MODE, trades_mode=STOCK_TRADES_FEATURE_MODE)
        INITIAL_TRAIN_START_YEAR = 2015
        INITIAL_TRAIN_END_YEAR = 2019
        ROLLING_WINDOW_YEARS = 5

    SAVE_INPUT_SNAPSHOTS = True
    TAG = "stharx_haren_screen"

    paths = resolve_data_paths(
        base_dir=BASE_DIR,
        code_dir=CODE_DIR,
        data_dir=DATA_DIR,
        results_root=RESULTS_ROOT,
        main_csv=DATA_CSV,
        news_csv=NEWS_CSV,
        ads_csv=ADS_CSV,
        ff_csv=FF_CSV,
        t3m_csv=T3M_CSV,
        ciss_csv=CISS_CSV,
        t10y3m_csv=T10Y3M_CSV,
        epu_csv=EPU_CSV,
        gpr_csv=GPR_CSV,
    )
    results_root = Path(paths["results_root"])
    results_root.mkdir(parents=True, exist_ok=True)

    if USE_STOCK_DATA:
        raw = stock_batch.load_selected_stock(
            load_taq_stock_merged_data,
            taq_data_dir=TAQ_DATA_DIR, stock_csv=STOCK_DATA_CSV, stock_symbol=STOCK_SYMBOL,
            taq_rv_col=TAQ_RV_COL, volare_volume_col=VOLARE_VOLUME_COL, volare_trades_col=VOLARE_TRADES_COL,
            main_csv=paths["main_csv"], news_csv=paths["news_csv"], ads_csv=paths["ads_csv"], ff_csv=paths["ff_csv"],
            t3m_csv=paths["t3m_csv"], ciss_csv=paths["ciss_csv"], t10y3m_csv=paths["t10y3m_csv"],
            epu_csv=paths["epu_csv"], gpr_csv=paths["gpr_csv"], ffill_auxiliary=True, bfill_auxiliary=False,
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
            ffill_auxiliary=True,
            bfill_auxiliary=False,
        )

    if SAVE_INPUT_SNAPSHOTS:
        inp_dir = model_symbol_dir(results_root, "STHAR", STOCK_SYMBOL if USE_STOCK_DATA else "") / "input_data"
        save_dataframe_snapshot(raw, inp_dir / "merged_raw_data.csv", save_missingness=True)
        save_merge_diagnostics(raw, inp_dir)
        with open(inp_dir / "merge_provenance.json", "w", encoding="utf-8") as fh:
            json.dump({"stock_symbol": STOCK_SYMBOL, "target_source": stock_batch.STOCK_SOURCE, "target_transform": "100*sqrt(rv5)",
                       "taq_source_file": raw.attrs.get("taq_source_file", ""),
                       "taq_rv_column": raw.attrs.get("taq_rv_column", ""),
                       "volare_source_file": STOCK_DATA_CSV,
                       "volare_volume_column": raw.attrs.get("volare_volume_column", ""),
                       "volare_trades_column": raw.attrs.get("volare_trades_column", ""),
                       "predictor_data_dir": paths["data_dir"]}, fh, indent=2)

    data_dict, z_candidates = prepare_tharx_datasets(
        raw,
        horizons=HORIZONS,
        target_transform=TARGET_TRANSFORM,
        har_variant=HAR_VARIANT,
        extra_feature_specs=EXTRA_FEATURE_SPECS,
        rv_candidate_cols=RV_CANDIDATE_COLS,
        z_feature_specs=Z_FEATURE_SPECS,
        z_extra_columns=Z_EXTRA_COLUMNS,
        include_rv_transition_candidates=INCLUDE_RV_TRANSITION_CANDIDATES,
        transition_ds=(1, 2, 3, 4, 5),
        transition_ma_windows=(5, 22),
        dropna=True,
    )

    engineered = add_engineered_columns(raw.copy())
    if SAVE_INPUT_SNAPSHOTS:
        inp_dir = model_symbol_dir(results_root, "STHAR", STOCK_SYMBOL if USE_STOCK_DATA else "") / "input_data"
        save_dataframe_snapshot(engineered, inp_dir / "merged_engineered_data.csv", save_missingness=True)

    print(
        "Merged raw data:",
        f"n={len(raw)}, start={raw.index.min() if len(raw) else 'NA'}, end={raw.index.max() if len(raw) else 'NA'}",
    )
    print("STHAR z-candidates:", z_candidates)
    print("Prepared STHAR-X datasets:")
    for h in HORIZONS:
        d = data_dict[int(h)]
        if len(d):
            print(f"  h={h}: n={len(d)}, start={d.index.min().date()}, end={d.index.max().date()}")
        else:
            print(f"  h={h}: n=0, start=NA, end=NA")

    if BASE_X_COMMON is None and BASE_X_SWITCH is None:
        base_x_common, base_x_switch = _default_base_switching(HAR_VARIANT)
    else:
        base_x_common = list(BASE_X_COMMON or [])
        base_x_switch = list(BASE_X_SWITCH or [])
    forced = list(data_dict[int(HORIZONS[0])].attrs.get("forced_cols", []))
    miss_base = [c for c in list(base_x_common) + list(base_x_switch) if c not in forced]
    if miss_base:
        raise ValueError(
            f"BASE_X_COMMON / BASE_X_SWITCH must be a subset of forced base regressors. Missing: {miss_base}. "
            f"Forced base set: {forced}"
        )

    qlike_scale = "level" if TARGET_TRANSFORM == "none" else "exp"
    spec = STHARXExperimentSpec(
        window_types=tuple(WINDOW_TYPES),
        retrain_freqs=tuple(RETRAIN_FREQS),
        horizons=tuple(int(h) for h in HORIZONS),
        results_root=str(results_root),
        initial_train_start_year=int(INITIAL_TRAIN_START_YEAR),
        initial_train_end_year=int(INITIAL_TRAIN_END_YEAR),
        rolling_window_years=int(ROLLING_WINDOW_YEARS),
        min_obs_train=int(MIN_OBS_TRAIN),
        cv_splits=int(CV_SPLITS),
        l1_ratio_grid=tuple(float(x) for x in L1_RATIO_GRID),
        stability_min_folds=int(STABILITY_MIN_FOLDS),
        target_transform=str(TARGET_TRANSFORM),
        har_variant=str(HAR_VARIANT),
        tag=str(TAG),
        selection=str(SELECTION),
        trim=int(TRIM),
        trace=bool(TRACE),
        cov_type=str(COV_TYPE),
        switch_intercept=bool(SWITCH_INTERCEPT),
        standardize_z_candidates=bool(STANDARDIZE_Z_CANDIDATES),
        enable_linearity_test=bool(ENABLE_LINEARITY_TEST),
        linearity_alpha=float(LINEARITY_ALPHA),
        linearity_decision_pvalue=str(LINEARITY_DECISION_PVALUE),
        linearity_selection=str(LINEARITY_SELECTION),
        linearity_force_linear_if_not_reject=bool(LINEARITY_FORCE_LINEAR_IF_NOT_REJECT),
        linearity_use_test_selected_z=bool(LINEARITY_USE_TEST_SELECTED_Z),
        stock_symbol=STOCK_SYMBOL if USE_STOCK_DATA else "",
    )

    master = run_stharx_experiment_grid_parallel(
        data_dict=data_dict,
        z_candidates=z_candidates,
        spec=spec,
        qlike_scale=qlike_scale,
        base_x_common=base_x_common,
        base_x_switch=base_x_switch,
        max_workers=MAX_WORKERS,
        threads_per_proc=THREADS_PER_PROC,
    )
    print("\nMASTER SUMMARY")
    print(master)
    stock_out_dir = model_symbol_dir(paths["results_root"], "STHAR", STOCK_SYMBOL if USE_STOCK_DATA else "")
    failures_path = stock_out_dir / "STHAR_failures.csv"
    failures = pd.read_csv(failures_path) if failures_path.exists() else pd.DataFrame()
    return {
        "stock_symbol": STOCK_SYMBOL,
        "master": master,
        "failures": failures,
        "stock_out_dir": str(stock_out_dir),
        "master_summary_path": str(stock_out_dir / "STHAR_master_summary.csv"),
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
        raise ValueError("No stock symbols supplied. Edit STOCK_SYMBOLS or set STHAR_STOCK_SYMBOLS.")
    return out


def main() -> None:
    """Run STHAR-X sequentially for a list of stocks.

    Environment overrides:
      - STHAR_STOCK_SYMBOLS: comma-separated ticker list, e.g. AAPL,MSFT,NVDA
      - STHAR_SKIP_COMPLETED=1: skip a stock if its master summary already exists
      - STHAR_CONTINUE_ON_FAILURE=0: stop at the first stock-level failure
    """
    try:
        mp.freeze_support()
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    env_symbols = os.environ.get("STHAR_STOCK_SYMBOLS", "").strip()
    STOCK_SYMBOLS = stock_batch.selected_tickers(env_symbols or None)

    CONTINUE_ON_STOCK_FAILURE = str(os.environ.get("STHAR_CONTINUE_ON_FAILURE", "1")).strip().lower() not in {"0", "false", "no"}
    SKIP_COMPLETED_STOCKS = str(os.environ.get("STHAR_SKIP_COMPLETED", "0")).strip().lower() in {"1", "true", "yes"}

    STOCK_RESULTS_ROOT = Path(os.environ.get("STHAR_STOCK_RESULTS_ROOT", str(stock_batch.RESULTS_DIR)))
    BATCH_LOG_DIR = STOCK_RESULTS_ROOT / "STHAR" / "_batch_logs"
    BATCH_LOG_DIR.mkdir(parents=True, exist_ok=True)
    BATCH_STATUS_CSV = BATCH_LOG_DIR / "STHAR_X_stock_batch_status.csv"
    BATCH_MASTER_CSV = BATCH_LOG_DIR / "STHAR_X_stock_batch_master_summary.csv"
    BATCH_FAILURES_CSV = BATCH_LOG_DIR / "STHAR_X_stock_batch_failures.csv"

    batch_status_rows: List[Dict[str, Any]] = []
    batch_master_rows: List[Dict[str, Any]] = []
    batch_failure_rows: List[Dict[str, Any]] = []

    def _write_batch_logs() -> None:
        pd.DataFrame(batch_status_rows).to_csv(BATCH_STATUS_CSV, index=False)
        pd.DataFrame(batch_master_rows).to_csv(BATCH_MASTER_CSV, index=False)
        pd.DataFrame(batch_failure_rows).to_csv(BATCH_FAILURES_CSV, index=False)

    print("=" * 90)
    print("STHAR-X stock batch run")
    print(f"Stocks to run ({len(STOCK_SYMBOLS)}): {', '.join(STOCK_SYMBOLS)}")
    print(f"Batch log dir: {BATCH_LOG_DIR}")
    print(f"Skip completed stocks: {SKIP_COMPLETED_STOCKS}")
    print("=" * 90)

    for i, stock_symbol in enumerate(STOCK_SYMBOLS, start=1):
        started_at = pd.Timestamp.now().isoformat()
        stock_root = STOCK_RESULTS_ROOT / "STHAR" / stock_symbol
        stock_master_path = stock_root / "STHAR_master_summary.csv"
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
                "failures_path": str(stock_root / "STHAR_failures.csv") if n_failed else "",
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
    print("STHAR-X stock batch finished")
    print(f"Successful/skipped stocks: {n_ok}; failed stocks: {n_fail}; total: {len(STOCK_SYMBOLS)}")
    print(f"Batch status: {BATCH_STATUS_CSV}")
    print(f"Batch master: {BATCH_MASTER_CSV}")
    print(f"Batch failures: {BATCH_FAILURES_CSV}")
    print("=" * 90)


if __name__ == "__main__":
    main()
