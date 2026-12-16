from __future__ import annotations

import stock_batch_settings as stock_batch
import re
import os
import json
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize
from sklearn.linear_model import ElasticNet, ElasticNetCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def model_symbol_dir(results_root: Union[str, Path], model: str, stock_symbol: str = "") -> Path:
    """Return ResultsRoot/model[/ticker] without an external support module."""
    out = Path(results_root) / str(model)
    if str(stock_symbol).strip():
        out = out / str(stock_symbol).upper().strip()
    return out


def prefixed_name(name: str, stock_symbol: str = "") -> str:
    """Prefix saved model files with the ticker for easier auditing."""
    symbol = str(stock_symbol).upper().strip()
    return f"{symbol}_{name}" if symbol else str(name)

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

MAIN_REQUIRED_COLS = [
    "rv", "close", "log_return", "scaled_rv", "vix",
    "expsmooth_scaled_rv", "expsmooth_scaled_rvol", "rvD", "rvU", "scaled_rvD", "scaled_rvU",
]

OPTIONAL_MAIN_COLS = ["vxmt", "vxv", "vix1d"]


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


# ============================================================
# Generic utilities
# ============================================================

def validate_one_form_per_source(feature_specs: Optional[Sequence[Any]]) -> None:
    if not feature_specs:
        return
    seen: Dict[str, Any] = {}
    for item in feature_specs:
        source = str(item if isinstance(item, str) else item.get("source", "")).strip()
        if not source:
            continue
        if source in seen:
            raise ValueError(
                f"Feature source '{source}' appears more than once in EXTRA_FEATURE_SPECS. "
                f"Use only one representation per source variable."
            )
        seen[source] = item


def add_daily_losses_eval_scale(
    results: pd.DataFrame,
    *,
    qlike_scale: str = "level",
    y_true_col: str = "y_true",
    y_hat_col: str = "y_hat",
    eps: float = 1e-12,
) -> pd.DataFrame:
    out = results.copy()
    y_true = out[y_true_col].astype(float)
    y_hat = out[y_hat_col].astype(float)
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
        results_with_losses.groupby(period_col)
        .agg(MSFE=("se", "mean"), MAE=("ae", "mean"), QLIKE=("qlike", "mean"), N=("se", "count"))
        .reset_index().sort_values(period_col)
    )
    overall = pd.DataFrame({
        "MSFE": [results_with_losses["se"].mean()],
        "MAE": [results_with_losses["ae"].mean()],
        "QLIKE": [results_with_losses["qlike"].mean()],
        "N": [results_with_losses["se"].count()],
    })
    return period, overall



def _json_or_scalar(x: Any) -> Any:
    if isinstance(x, (list, tuple, dict)):
        return json.dumps(x)
    if isinstance(x, np.ndarray):
        return json.dumps(np.asarray(x).tolist())
    return x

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


# ============================================================
# ARFIMAX conditional MLE core
# ============================================================

def qlike_loss(y_true_pos: pd.Series, y_hat_pos: pd.Series, eps: float = 1e-12) -> pd.Series:
    y = y_true_pos.abs().clip(lower=eps)
    f = y_hat_pos.abs().clip(lower=eps)
    return np.log(f) + (y / f)

def fracdiff_weights(d: float, m: int) -> np.ndarray:
    """Weights for (1-L)^d truncated at lag m."""
    w = np.zeros(m + 1, dtype=float)
    w[0] = 1.0
    for k in range(1, m + 1):
        w[k] = w[k - 1] * ((k - 1 - d) / k)
    return w

def fracinv_weights(d: float, m: int) -> np.ndarray:
    """Weights for (1-L)^(-d) truncated at lag m."""
    a = np.zeros(m + 1, dtype=float)
    a[0] = 1.0
    for k in range(1, m + 1):
        a[k] = a[k - 1] * ((k - 1 + d) / k)
    return a

def apply_fracdiff_centered(x: np.ndarray, d: float, m: int) -> np.ndarray:
    """u_t = (1-L)^d x_t with truncation m."""
    x = np.asarray(x, float).ravel()
    w = fracdiff_weights(d, m)
    n = len(x)
    u = np.zeros(n, dtype=float)
    for t in range(n):
        kmax = min(m, t)
        u[t] = float(np.dot(w[:kmax + 1], x[t - np.arange(0, kmax + 1)]))
    return u


# ============================================================
# 4) ARMA recursion for conditional innovations and loglik
# ============================================================

def _arma_innovations(u: np.ndarray, phi: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """
    Conditional innovations e_t from:
      u_t = sum_i phi_i u_{t-i} + e_t + sum_j theta_j e_{t-j}
    with initial u_{<=0}=0 and e_{<=0}=0.
    """
    u = np.asarray(u, float).ravel()
    phi = np.asarray(phi, float).ravel()
    theta = np.asarray(theta, float).ravel()
    n = len(u)
    p = len(phi)
    q = len(theta)

    e = np.zeros(n, dtype=float)
    for t in range(n):
        ar_part = 0.0
        ma_part = 0.0
        for i in range(1, p + 1):
            if t - i >= 0:
                ar_part += phi[i - 1] * u[t - i]
        for j in range(1, q + 1):
            if t - j >= 0:
                ma_part += theta[j - 1] * e[t - j]
        e[t] = u[t] - ar_part - ma_part
    return e

def _roots_penalty_ar_ma(
    phi: np.ndarray,
    theta: np.ndarray,
    mode: str = "penalty",
    lam: float = 1e4,
    eps: float = 1e-8,
) -> float:
    """
    Root-constraint handler for ARMA parameters.

    Parameters
    ----------
    phi, theta : arrays
        AR and MA coefficient vectors.
    mode : {"penalty", "hard", "none"}
        - "penalty": add a smooth penalty proportional to squared root violations
        - "hard": return a very large value when any root violates the constraint
        - "none": no constraint contribution
    lam : float
        Penalty multiplier used when mode="penalty".
    eps : float
        Small tolerance around the unit circle.

    Returns
    -------
    float
        Penalty contribution to add directly to the objective.
    """
    mode = str(mode or "penalty").lower()
    if mode == "none":
        return 0.0

    phi = np.asarray(phi, float).ravel()
    theta = np.asarray(theta, float).ravel()

    pen_raw = 0.0

    if len(phi) > 0:
        ar_poly = np.r_[1.0, -phi]  # 1 - phi1 z - ... - phip z^p
        ar_roots = np.roots(ar_poly)
        viol = np.maximum(0.0, 1.0 + eps - np.abs(ar_roots))
        pen_raw += float(np.sum(viol**2))

    if len(theta) > 0:
        ma_poly = np.r_[1.0, theta]  # 1 + theta1 z + ... + thetaq z^q
        ma_roots = np.roots(ma_poly)
        viol = np.maximum(0.0, 1.0 + eps - np.abs(ma_roots))
        pen_raw += float(np.sum(viol**2))

    if mode == "hard":
        return 1e12 if pen_raw > 0.0 else 0.0

    # default: smooth penalty
    lam = float(lam if lam is not None else 1e4)
    return lam * pen_raw

def _numeric_hessian(fun, x0: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Finite-difference Hessian (central). O(k^2) evaluations; suitable for small k."""
    x0 = np.asarray(x0, float).ravel()
    k = len(x0)
    H = np.zeros((k, k), float)
    f0 = float(fun(x0))

    for i in range(k):
        ei = np.zeros(k); ei[i] = 1.0
        for j in range(i, k):
            ej = np.zeros(k); ej[j] = 1.0
            if i == j:
                fpp = float(fun(x0 + eps * ei))
                fmm = float(fun(x0 - eps * ei))
                H[i, i] = (fpp - 2.0 * f0 + fmm) / (eps ** 2)
            else:
                fpp = float(fun(x0 + eps * ei + eps * ej))
                fpm = float(fun(x0 + eps * ei - eps * ej))
                fmp = float(fun(x0 - eps * ei + eps * ej))
                fmm = float(fun(x0 - eps * ei - eps * ej))
                H[i, j] = (fpp - fpm - fmp + fmm) / (4.0 * eps ** 2)
                H[j, i] = H[i, j]
    return H



def _as_2d_exog(X: Optional[Union[pd.DataFrame, np.ndarray]], n: int) -> Tuple[np.ndarray, List[str]]:
    if X is None:
        return np.empty((n, 0), dtype=float), []
    if isinstance(X, pd.DataFrame):
        arr = X.astype(float).values
        cols = list(X.columns)
    else:
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        cols = [f"x{j+1}" for j in range(arr.shape[1])]
    if arr.shape[0] != n:
        raise ValueError("X and y must have the same number of rows.")
    return arr, cols


def arfimax_conditional_negloglik(
    params: np.ndarray,
    *,
    y: np.ndarray,
    X: Optional[np.ndarray],
    p: int,
    q: int,
    frac_trunc: int,
    include_mean: bool,
    d_bounds: Tuple[float, float],
    constraint_mode: str,
    penalty_lambda: float,
) -> float:
    y = np.asarray(y, float).ravel()
    X_arr, _ = _as_2d_exog(X, len(y)) if X is not None else (np.empty((len(y), 0)), [])
    kx = X_arr.shape[1]

    idx = 0
    d = float(params[idx]); idx += 1
    phi = np.asarray(params[idx:idx+p], float).ravel(); idx += p
    theta = np.asarray(params[idx:idx+q], float).ravel(); idx += q
    beta = np.asarray(params[idx:idx+kx], float).ravel(); idx += kx
    mu = float(params[idx]) if include_mean else 0.0
    if include_mean:
        idx += 1
    log_sigma2 = float(params[idx])

    if not (d_bounds[0] <= d <= d_bounds[1]):
        return 1e12 + 1e8 * abs(d - np.clip(d, d_bounds[0], d_bounds[1]))
    sigma2 = float(np.exp(log_sigma2))
    if not np.isfinite(sigma2) or sigma2 <= 0:
        return 1e12

    xb = X_arr @ beta if kx else 0.0
    resid = y - mu - xb
    u = apply_fracdiff_centered(resid, d, frac_trunc)
    e = _arma_innovations(u, phi, theta)

    n = len(y)
    nll = 0.5 * n * np.log(2.0 * np.pi) + 0.5 * n * np.log(sigma2) + 0.5 * float(np.dot(e, e)) / sigma2
    nll += _roots_penalty_ar_ma(phi, theta, mode=constraint_mode, lam=penalty_lambda)
    return float(nll)


def fit_arfimax_conditional_mle(
    y_train: pd.Series,
    X_train: Optional[pd.DataFrame] = None,
    *,
    p: int = 1,
    q: int = 1,
    include_mean: bool = True,
    frac_trunc: Optional[int] = None,
    d_bounds: Tuple[float, float] = (-0.49, 0.99),
    constraint_mode: str = "penalty",
    penalty_lambda: float = 1e4,
    maxiter: int = 2000,
    tol: float = 1e-8,
    compute_se: bool = True,
    hess_eps: float = 1e-5,
    start_d: float = 0.3,
    start_phi: Optional[np.ndarray] = None,
    start_theta: Optional[np.ndarray] = None,
    start_beta: Optional[np.ndarray] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    y = y_train.astype(float).values
    n = len(y)
    if n < 100:
        raise ValueError("Training sample too short for stable ARFIMA/ARFIMAX CMLE (recommend >=100).")

    X_arr, x_cols = _as_2d_exog(X_train, n) if X_train is not None else (np.empty((n, 0)), [])
    kx = X_arr.shape[1]
    frac_trunc = int(frac_trunc) if frac_trunc is not None else int(min(800, max(120, np.floor(n ** 0.5))))
    p = int(p); q = int(q)

    if start_phi is None:
        start_phi = np.zeros(p, float)
        if p >= 1:
            start_phi[0] = 0.2
    else:
        start_phi = np.asarray(start_phi, float).ravel()
    if start_theta is None:
        start_theta = np.zeros(q, float)
        if q >= 1:
            start_theta[0] = 0.2
    else:
        start_theta = np.asarray(start_theta, float).ravel()
    if start_beta is None:
        start_beta = np.zeros(kx, float)
    else:
        start_beta = np.asarray(start_beta, float).ravel()
        if len(start_beta) != kx:
            raise ValueError("start_beta length mismatch with exogenous dimension.")

    mu0 = float(np.mean(y)) if include_mean else 0.0
    if kx:
        try:
            X0 = sm.add_constant(pd.DataFrame(X_arr, columns=x_cols), has_constant="add")
            ols = sm.OLS(y, X0, missing="drop").fit()
            if include_mean:
                mu0 = float(ols.params.get("const", mu0))
            start_beta = np.asarray([float(ols.params.get(c, 0.0)) for c in x_cols], float)
            resid0 = y - ols.predict(X0)
        except Exception:
            resid0 = y - mu0 - (X_arr @ start_beta if kx else 0.0)
    else:
        resid0 = y - mu0
    s20 = float(np.var(resid0, ddof=1))
    log_s20 = float(np.log(max(s20, 1e-8)))

    x0 = np.r_[float(start_d), start_phi, start_theta, start_beta]
    if include_mean:
        x0 = np.r_[x0, mu0]
    x0 = np.r_[x0, log_s20]

    bounds: List[Tuple[Optional[float], Optional[float]]] = []
    bounds.append((float(d_bounds[0]), float(d_bounds[1])))
    for _ in range(p + q + kx):
        bounds.append((-5.0, 5.0))
    if include_mean:
        bounds.append((None, None))
    bounds.append((None, None))

    def obj(par):
        return arfimax_conditional_negloglik(
            par, y=y, X=X_arr, p=p, q=q, frac_trunc=frac_trunc,
            include_mean=include_mean, d_bounds=d_bounds,
            constraint_mode=constraint_mode, penalty_lambda=penalty_lambda,
        )

    res = minimize(obj, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": int(maxiter), "ftol": float(tol)})
    xhat = np.asarray(res.x, float).ravel()
    converged = bool(res.success)

    idx = 0
    d_hat = float(xhat[idx]); idx += 1
    phi_hat = np.asarray(xhat[idx:idx+p], float).ravel(); idx += p
    theta_hat = np.asarray(xhat[idx:idx+q], float).ravel(); idx += q
    beta_hat = np.asarray(xhat[idx:idx+kx], float).ravel(); idx += kx
    if include_mean:
        mu_hat = float(xhat[idx]); idx += 1
    else:
        mu_hat = 0.0
    log_sigma2_hat = float(xhat[idx])
    sigma2_hat = float(np.exp(log_sigma2_hat))

    nll = float(obj(xhat))
    k_params = 1 + p + q + kx + (1 if include_mean else 0) + 1
    llf = float(-nll)
    aic = float(2.0 * k_params - 2.0 * llf)
    bic = float(np.log(n) * k_params - 2.0 * llf)

    se_d = se_mu = se_logsigma2 = np.nan
    se_phi = [np.nan] * p
    se_theta = [np.nan] * q
    se_beta = [np.nan] * kx
    if compute_se:
        H = _numeric_hessian(obj, xhat, eps=float(hess_eps))
        try:
            cov = np.linalg.inv(H)
            se = np.sqrt(np.clip(np.diag(cov), 0.0, np.inf))
            j = 0
            se_d = float(se[j]); j += 1
            se_phi = [float(v) for v in se[j:j+p]]; j += p
            se_theta = [float(v) for v in se[j:j+q]]; j += q
            se_beta = [float(v) for v in se[j:j+kx]]; j += kx
            if include_mean:
                se_mu = float(se[j]); j += 1
            se_logsigma2 = float(se[j])
        except Exception:
            pass

    return {
        "converged": converged,
        "opt_message": str(res.message),
        "nobs": int(n),
        "p": int(p),
        "q": int(q),
        "x_cols": list(x_cols),
        "frac_trunc": int(frac_trunc),
        "d_hat": d_hat,
        "phi_hat": phi_hat,
        "theta_hat": theta_hat,
        "beta_hat": beta_hat,
        "mu_hat": mu_hat,
        "sigma2_hat": sigma2_hat,
        "log_sigma2_hat": log_sigma2_hat,
        "llf": llf,
        "aic": aic,
        "bic": bic,
        "se_d": se_d,
        "se_phi": se_phi,
        "se_theta": se_theta,
        "se_beta": se_beta,
        "se_mu": se_mu,
        "se_logsigma2": se_logsigma2,
        "x_opt": xhat,
    }


def select_pq_by_ic_arfimax(
    y_train: pd.Series,
    X_train: Optional[pd.DataFrame] = None,
    *,
    criterion: str = "bic",
    p_max: int = 2,
    q_max: int = 2,
    pq_candidates: Optional[List[Tuple[int, int]]] = None,
    verbose: bool = False,
    **fit_kwargs,
) -> Tuple[Tuple[int, int], Dict[str, Any], pd.DataFrame]:
    crit = str(criterion).lower()
    if crit not in {"bic", "aic"}:
        raise ValueError("criterion must be one of {'bic','aic'}.")
    if pq_candidates is None:
        pq_candidates = [(p, q) for p in range(int(p_max) + 1) for q in range(int(q_max) + 1)]
    rows: List[Dict[str, Any]] = []
    best_val = np.inf
    best_pq = None
    best_fit = None
    for (p, q) in pq_candidates:
        p_i, q_i = int(p), int(q)
        try:
            fit = fit_arfimax_conditional_mle(y_train, X_train, p=p_i, q=q_i, **fit_kwargs)
            val = float(fit[crit])
            rows.append({"p": p_i, "q": q_i, "aic": float(fit["aic"]), "bic": float(fit["bic"]), "ic": val, "llf": float(fit["llf"]), "converged": bool(fit["converged"]), "d_hat": float(fit["d_hat"]), "sigma2_hat": float(fit["sigma2_hat"])})
            if np.isfinite(val) and val < best_val:
                best_val = val
                best_pq = (p_i, q_i)
                best_fit = fit
        except Exception as e:
            rows.append({"p": p_i, "q": q_i, "aic": np.inf, "bic": np.inf, "ic": np.inf, "llf": np.nan, "converged": False, "err": str(e)})
    screen = pd.DataFrame(rows).sort_values(["ic", "p", "q"]).reset_index(drop=True)
    if best_pq is None or best_fit is None:
        raise RuntimeError("IC selection failed: all ARFIMA-X CMLE fits failed.")
    if verbose:
        print(f"ARFIMA-X order selection by {crit.upper()}: best={best_pq}, {crit}={best_val}")
    return best_pq, best_fit, screen


def forecast_arfimax_cmle_one_step_path(
    y_hist: pd.Series,
    y_test: pd.Series,
    fit: Dict[str, Any],
    X_hist: Optional[pd.DataFrame] = None,
    X_test: Optional[pd.DataFrame] = None,
) -> pd.Series:
    mu = float(fit["mu_hat"])
    d = float(fit["d_hat"])
    phi = np.asarray(fit["phi_hat"], float)
    theta = np.asarray(fit["theta_hat"], float)
    beta = np.asarray(fit.get("beta_hat", []), float)
    p = int(fit["p"])
    q = int(fit["q"])
    m = int(fit["frac_trunc"])

    a = fracinv_weights(d, m)
    w = fracdiff_weights(d, m)

    y_full = pd.concat([y_hist, y_test], axis=0).astype(float)
    idx_hist = y_hist.index
    idx_test = y_test.index
    n_hist = len(idx_hist)
    n_full = len(y_full)

    if X_hist is None:
        X_hist_df = pd.DataFrame(index=idx_hist)
    else:
        X_hist_df = X_hist.copy().astype(float)
    if X_test is None:
        X_test_df = pd.DataFrame(index=idx_test)
    else:
        X_test_df = X_test.copy().astype(float)
    X_full_df = pd.concat([X_hist_df, X_test_df], axis=0)
    X_arr = X_full_df.astype(float).values if X_full_df.shape[1] else np.empty((n_full, 0))
    xb_full = X_arr @ beta if X_arr.shape[1] else np.zeros(n_full)

    u_full = np.zeros(n_full, float)
    e_full = np.zeros(n_full, float)

    def _compute_u_at(pos: int) -> float:
        start = max(0, pos - m)
        resid_block = (y_full.iloc[start:pos+1].values - mu - xb_full[start:pos+1])
        kmax = len(resid_block) - 1
        return float(np.dot(w[:kmax+1], resid_block[::-1]))

    for t in range(n_hist):
        u_full[t] = _compute_u_at(t)
        ar_part = 0.0
        ma_part = 0.0
        for i in range(1, p+1):
            if t-i >= 0:
                ar_part += phi[i-1] * u_full[t-i]
        for j in range(1, q+1):
            if t-j >= 0:
                ma_part += theta[j-1] * e_full[t-j]
        e_full[t] = u_full[t] - ar_part - ma_part

    yhat = np.zeros(len(idx_test), float)
    for i, _ in enumerate(idx_test):
        pos = n_hist + i
        ar_part = 0.0
        ma_part = 0.0
        for ii in range(1, p+1):
            if pos-ii >= 0:
                ar_part += phi[ii-1] * u_full[pos-ii]
        for jj in range(1, q+1):
            if pos-jj >= 0:
                ma_part += theta[jj-1] * e_full[pos-jj]
        u_hat = ar_part + ma_part
        u_full[pos] = u_hat
        kmax = min(m, pos)
        rhat = float(np.dot(a[:kmax+1], u_full[pos - np.arange(0, kmax+1)]))
        yhat[i] = mu + xb_full[pos] + rhat

        u_full[pos] = _compute_u_at(pos)
        ar_part2 = 0.0
        ma_part2 = 0.0
        for ii in range(1, p+1):
            if pos-ii >= 0:
                ar_part2 += phi[ii-1] * u_full[pos-ii]
        for jj in range(1, q+1):
            if pos-jj >= 0:
                ma_part2 += theta[jj-1] * e_full[pos-jj]
        e_full[pos] = u_full[pos] - ar_part2 - ma_part2

    return pd.Series(yhat, index=idx_test, name="y_hat")


# ============================================================
# Data preparation and EN screening
# ============================================================

def prepare_arfimax_datasets(
    df: pd.DataFrame,
    *,
    horizons: Iterable[int] = (1, 5, 22),
    target_transform: str = "none",
    extra_feature_specs: Optional[Sequence[Any]] = None,
    dropna: bool = True,
) -> Dict[int, pd.DataFrame]:
    validate_one_form_per_source(extra_feature_specs)
    df = add_engineered_columns(df)
    ensure_datetime_index(df)
    if target_transform == "none":
        target_base = df["rv_level"].astype(float)
    elif target_transform == "log":
        target_base = safe_log(df["rv_level"])
    else:
        raise ValueError("target_transform must be one of {'none','log'}.")
    extra = build_candidate_extra_features(df, feature_specs=extra_feature_specs)
    out: Dict[int, pd.DataFrame] = {}
    for h in horizons:
        h = int(h)
        y = target_base.shift(-h).rename("y")
        data_h = pd.concat([y, extra], axis=1)
        if dropna:
            data_h = data_h.dropna()
        data_h = data_h.sort_index()
        data_h.attrs["extra_cols"] = list(extra.columns)
        data_h.attrs["target_transform"] = target_transform
        out[h] = data_h
    return out


# ============================================================
# ARFIMA-X backtest engine
# ============================================================

def run_arfimax_backtest(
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
    order_mode: str = "ic",
    p: int = 1,
    q: int = 1,
    ic: str = "bic",
    p_max: int = 2,
    q_max: int = 2,
    pq_candidates: Optional[List[Tuple[int, int]]] = None,
    include_mean: bool = True,
    frac_trunc: Optional[int] = None,
    d_bounds: Tuple[float, float] = (-0.49, 0.99),
    constraint_mode: str = "penalty",
    penalty_lambda: float = 1e4,
    maxiter: int = 1000,
    tol: float = 1e-8,
    compute_se: bool = True,
    hess_eps: float = 1e-5,
    verbose_select: bool = False,
) -> Dict[str, Any]:
    data_h = data_h.copy().sort_index()
    ensure_datetime_index(data_h)

    wt_mode, wt_years, wt_label = _resolve_window_type_and_years(window_type, rolling_window_years)
    freq = str(retrain_freq).lower()
    if oos_start is not None:
        cur_test_start = pd.Timestamp(oos_start).normalize()
    else:
        cur_test_start = pd.Timestamp(year=initial_train_end_year + 1, month=1, day=1)
    oos_end_ts = pd.Timestamp(oos_end).normalize() if oos_end is not None else data_h.index.max().normalize()

    rows: List[pd.DataFrame] = []
    period_rows: List[Dict[str, Any]] = []
    en_tuning_rows: List[Dict[str, Any]] = []
    fold_count_rows: List[Dict[str, Any]] = []
    selected_rows: List[Dict[str, Any]] = []
    ic_rows: List[pd.DataFrame] = []

    while cur_test_start <= oos_end_ts:
        train_end = cur_test_start - pd.Timedelta(days=1)
        test_end = min(_period_end(cur_test_start, freq), oos_end_ts)
        if wt_mode == "expanding":
            train_start = pd.Timestamp(year=initial_train_start_year, month=1, day=1)
        else:
            train_start_year = train_end.year - int(wt_years) + 1
            train_start = pd.Timestamp(year=train_start_year, month=1, day=1)

        train_screen = data_h.loc[train_start:train_end].copy()
        test_full = data_h.loc[cur_test_start:test_end].copy()
        if len(test_full) == 0:
            cur_test_start = _next_period_start(cur_test_start, freq)
            continue
        if len(train_screen) < int(min_obs_train):
            raise ValueError(
                f"Training sample too short for screening in period starting {cur_test_start.date()}: len(train)={len(train_screen)}."
            )

        bundle = fit_harx_en(
            train_screen,
            forced_cols=[],
            y_col="y",
            l1_ratio_grid=l1_ratio_grid,
            cv_splits=cv_splits,
            gap=max(0, int(horizon) - 1),
            stability_min_folds=stability_min_folds,
        )
        selected_extra_cols = list(bundle.selected_extra_cols)
        period_label = str(_period_label_from_index(test_full.index, freq).iloc[0])

        en_tuning_rows.append({
            "test_period": period_label,
            "train_start": str(train_screen.index.min().date()),
            "train_end": str(train_screen.index.max().date()),
            "alpha": float(bundle.alpha_),
            "l1_ratio": float(bundle.l1_ratio_),
            "gap": int(bundle.gap),
            "cv_splits": int(bundle.n_splits),
            "n_forced": 0,
            "n_extra_candidates": int(len(bundle.extra_cols)),
            "n_nonzero_full": int(len(bundle.nonzero_extra_cols_full)),
            "n_selected": int(len(bundle.selected_extra_cols)),
        })
        for feat in bundle.extra_cols:
            fold_count_rows.append({
                "test_period": period_label,
                "feature": feat,
                "selection_count": int(bundle.fold_selection_counts.get(feat, 0)),
                "selected_full_refit": int(feat in bundle.nonzero_extra_cols_full),
                "selected_final": int(feat in bundle.selected_extra_cols),
            })
        for feat in selected_extra_cols:
            selected_rows.append({"test_period": period_label, "feature": feat})

        cols_est = ["y"] + selected_extra_cols
        train = train_screen[cols_est].dropna().copy() if cols_est else train_screen[["y"]].copy()
        test = test_full[cols_est].dropna().copy() if cols_est else test_full[["y"]].copy()
        if len(test) == 0:
            cur_test_start = _next_period_start(cur_test_start, freq)
            continue
        if len(train) < int(min_obs_train):
            raise ValueError(
                f"Training sample too short after EN selection in period starting {cur_test_start.date()}: len(train)={len(train)}."
            )

        X_train = train[selected_extra_cols].astype(float) if selected_extra_cols else None
        X_test = test[selected_extra_cols].astype(float) if selected_extra_cols else None
        y_train = train["y"].astype(float)
        y_test = test["y"].astype(float)

        if str(order_mode).lower() == "ic":
            (p_sel, q_sel), fit, ic_screen = select_pq_by_ic_arfimax(
                y_train,
                X_train,
                criterion=ic,
                p_max=p_max,
                q_max=q_max,
                pq_candidates=pq_candidates,
                verbose=verbose_select,
                include_mean=include_mean,
                frac_trunc=frac_trunc,
                d_bounds=d_bounds,
                constraint_mode=constraint_mode,
                penalty_lambda=penalty_lambda,
                maxiter=maxiter,
                tol=tol,
                compute_se=compute_se,
                hess_eps=hess_eps,
            )
            screen = ic_screen.copy()
            screen.insert(0, "test_period", period_label)
            ic_rows.append(screen)
        elif str(order_mode).lower() == "fixed":
            fit = fit_arfimax_conditional_mle(
                y_train,
                X_train,
                p=p,
                q=q,
                include_mean=include_mean,
                frac_trunc=frac_trunc,
                d_bounds=d_bounds,
                constraint_mode=constraint_mode,
                penalty_lambda=penalty_lambda,
                maxiter=maxiter,
                tol=tol,
                compute_se=compute_se,
                hess_eps=hess_eps,
            )
            p_sel, q_sel = int(fit["p"]), int(fit["q"])
        else:
            raise ValueError("order_mode must be one of {'fixed','ic'}.")

        y_hat = forecast_arfimax_cmle_one_step_path(y_train, y_test, fit, X_train, X_test)
        res = pd.DataFrame({"y_true": y_test.values, "y_hat": y_hat.values}, index=y_test.index)
        res["error"] = res["y_true"] - res["y_hat"]
        res["test_period"] = period_label
        res["train_start_year"] = int(train_start.year)
        res["train_end_year"] = int(train_end.year)
        res["test_year"] = int(cur_test_start.year)
        rows.append(res)

        period_rows.append({
            "test_period": period_label,
            "train_start_year": int(train_start.year),
            "train_end_year": int(train_end.year),
            "test_year": int(cur_test_start.year),
            "n_train_screen": int(len(train_screen)),
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            "window_type": wt_label,
            "retrain_freq": freq,
            "horizon": int(horizon),
            "order_mode": str(order_mode).lower(),
            "ic_used": str(ic).lower() if str(order_mode).lower() == "ic" else "",
            "p": int(p_sel),
            "q": int(q_sel),
            "converged": bool(fit.get("converged", False)),
            "message": str(fit.get("message", fit.get("opt_message", ""))),
            "mu_hat": float(fit.get("mu_hat", np.nan)),
            "se_mu": float(fit.get("se_mu", np.nan)),
            "d_hat": float(fit.get("d_hat", np.nan)),
            "se_d": float(fit.get("se_d", np.nan)),
            "phi_hat": _json_or_scalar(fit.get("phi_hat", [])),
            "theta_hat": _json_or_scalar(fit.get("theta_hat", [])),
            "se_phi": _json_or_scalar(fit.get("se_phi", [])),
            "se_theta": _json_or_scalar(fit.get("se_theta", [])),
            "sigma2_hat": float(fit.get("sigma2_hat", np.nan)),
            "log_sigma2_hat": float(fit.get("log_sigma2_hat", np.nan)),
            "se_logsigma2": float(fit.get("se_logsigma2", np.nan)),
            "llf": float(fit.get("llf", np.nan)),
            "aic": float(fit.get("aic", np.nan)),
            "bic": float(fit.get("bic", np.nan)),
            "frac_trunc": int(fit.get("frac_trunc", np.nan)) if pd.notna(fit.get("frac_trunc", np.nan)) else np.nan,
            "d_bounds_lo": float(fit.get("d_bounds_lo", np.nan)),
            "d_bounds_hi": float(fit.get("d_bounds_hi", np.nan)),
            "constraint_mode": str(fit.get("constraint_mode", "")),
            "penalty_lambda": float(fit.get("penalty_lambda", np.nan)),
            "n_selected_predictors": int(len(selected_extra_cols)),
        })

        cur_test_start = _next_period_start(cur_test_start, freq)

    if not rows:
        raise RuntimeError("No out-of-sample periods were produced.")

    daily = pd.concat(rows).sort_index()
    daily = add_daily_losses_eval_scale(daily, qlike_scale=qlike_scale)
    period, overall = summarize_results(daily, period_col="test_period")
    period_meta = pd.DataFrame(period_rows)
    if not period_meta.empty:
        period = period.merge(period_meta, on="test_period", how="left")
        preferred_cols = [
            "test_period", "MSFE", "MAE", "QLIKE", "n_train_screen", "n_train", "n_test", "window_type", "retrain_freq",
            "horizon", "order_mode", "ic_used", "p", "q", "converged", "message", "mu_hat", "se_mu",
            "d_hat", "se_d", "phi_hat", "theta_hat", "se_phi", "se_theta", "sigma2_hat", "log_sigma2_hat",
            "se_logsigma2", "llf", "aic", "bic", "frac_trunc", "d_bounds_lo", "d_bounds_hi",
            "constraint_mode", "penalty_lambda", "n_selected_predictors", "train_start_year", "train_end_year", "test_year", "N",
        ]
        existing = [c for c in preferred_cols if c in period.columns]
        remaining = [c for c in period.columns if c not in existing]
        period = period[existing + remaining]
    return {
        "daily_results": daily,
        "period_metrics": period,
        "overall_metrics": overall,
        "enet_tuning": pd.DataFrame(en_tuning_rows),
        "enet_fold_counts": pd.DataFrame(fold_count_rows),
        "selected_predictors": pd.DataFrame(selected_rows),
        "ic_screen": pd.concat(ic_rows, ignore_index=True) if ic_rows else pd.DataFrame(),
    }


def _order_label_from_kwargs(kwargs: Dict[str, Any]) -> str:
    order_mode = str(kwargs.get("order_mode", "ic")).lower()
    if order_mode == "fixed":
        return f"fixed_p{int(kwargs.get('p', 1))}_q{int(kwargs.get('q', 1))}"
    return f"{str(kwargs.get('ic', 'bic')).lower()}_pmax{int(kwargs.get('p_max', 2))}_qmax{int(kwargs.get('q_max', 2))}"


def _save_arfimax_outputs(
    out: Dict[str, Any],
    *,
    results_root: str,
    wt_label: str,
    retrain_freq: str,
    horizon: int,
    target_transform: str,
    order_label: str,
    prefix_model: str = "ARFIMA_X",
) -> None:
    results_root_p = Path(results_root)
    symbol = str(out["overall_metrics"].attrs.get("stock_symbol", ""))
    prefix = prefixed_name(f"{prefix_model}_{wt_label}_{retrain_freq}_h{int(horizon)}" + ("_log" if target_transform == "log" else ""), symbol)
    save_dir = model_symbol_dir(results_root_p, "ARFIMA", symbol) / wt_label / retrain_freq / f"h{int(horizon)}" / order_label
    save_dir.mkdir(parents=True, exist_ok=True)

    daily_save_cols = [
        "y_true", "y_hat", "error", "train_start_year", "train_end_year", "test_year", "se", "ae", "qlike"
    ]
    daily_to_save = out["daily_results"].copy()
    daily_to_save.index.name = "Date"
    daily_existing = [c for c in daily_save_cols if c in daily_to_save.columns]
    daily_to_save = daily_to_save[daily_existing]
    daily_to_save.to_csv(save_dir / f"{prefix}_daily.csv", index=True, index_label="Date")
    out["period_metrics"].to_csv(save_dir / f"{prefix}_period.csv", index=False)
    out["overall_metrics"].to_csv(save_dir / f"{prefix}_overall.csv", index=False)
    out["enet_tuning"].to_csv(save_dir / f"{prefix}_enet_tuning.csv", index=False)
    out["enet_fold_counts"].to_csv(save_dir / f"{prefix}_enet_fold_counts.csv", index=False)
    out["selected_predictors"].to_csv(save_dir / f"{prefix}_selected_predictors.csv", index=False)
    if not out["ic_screen"].empty:
        out["ic_screen"].to_csv(save_dir / f"{prefix}_ic_screen.csv", index=False)


def _run_arfimax_combo(job: Dict[str, Any]) -> Dict[str, Any]:
    h = int(job["horizon"])
    wt = str(job["window_type"])
    rf = str(job["retrain_freq"])
    target_transform = str(job["target_transform"])
    results_root = str(job["results_root"])
    save = bool(job["save"])
    kwargs = dict(job["kwargs"])
    data_h = job["data_h"]
    use_stock_data = bool(job.get("use_stock_data", False))
    stock_symbol = str(job.get("stock_symbol", "")) if use_stock_data else ""

    # kwargs is allowed to carry batch/meta keys used for output routing.
    # Remove them before calling run_arfimax_backtest(), whose signature does
    # not accept these fields.
    backtest_kwargs = dict(kwargs)
    backtest_kwargs.pop("use_stock_data", None)
    backtest_kwargs.pop("stock_symbol", None)

    try:
        qscale = "exp" if target_transform == "log" else "level"
        _, _, wt_label = _resolve_window_type_and_years(wt, int(backtest_kwargs.get("rolling_window_years", 10)))
        order_label = _order_label_from_kwargs(backtest_kwargs)
        out = run_arfimax_backtest(
            data_h,
            window_type=wt,
            retrain_freq=rf,
            horizon=h,
            qlike_scale=qscale,
            **backtest_kwargs,
        )
        out["overall_metrics"].attrs["stock_symbol"] = stock_symbol
        if save:
            _save_arfimax_outputs(
                out,
                results_root=results_root,
                wt_label=wt_label,
                retrain_freq=rf,
                horizon=h,
                target_transform=target_transform,
                order_label=order_label,
                prefix_model="ARFIMA_X",
            )
        ov = out["overall_metrics"].iloc[0].to_dict()
        ov.update({
            "model": "ARFIMA_X",
            "stock_symbol": stock_symbol,
            "window_type": wt_label,
            "retrain_freq": rf,
            "horizon": h,
            "target_transform": target_transform,
            "order_label": order_label,
        })
        return {"ok": True, "summary": ov, "window_type": wt_label, "retrain_freq": rf, "horizon": h}
    except Exception as e:
        return {
            "ok": False,
            "window_type": wt,
            "retrain_freq": rf,
            "horizon": h,
            "error": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc(),
        }


def run_arfimax_all(
    data_dict: Dict[int, pd.DataFrame],
    *,
    horizons: Sequence[int] = (1, 5, 22),
    window_types: Sequence[str] = ("expanding", "rolling10y"),
    retrain_freqs: Sequence[str] = ("yearly",),
    results_root: str = "results",
    target_transform: str = "none",
    save: bool = True,
    max_workers: Optional[int] = None,
    parallel: bool = True,
    **kwargs,
) -> pd.DataFrame:
    results_root_p = Path(results_root)
    results_root_p.mkdir(parents=True, exist_ok=True)

    jobs: List[Dict[str, Any]] = []
    for h in horizons:
        data_h = data_dict[int(h)]
        for wt in window_types:
            for rf in retrain_freqs:
                jobs.append({
                    "data_h": data_h,
                    "horizon": int(h),
                    "window_type": str(wt),
                    "retrain_freq": str(rf),
                    "results_root": str(results_root_p),
                    "target_transform": str(target_transform),
                    "save": bool(save),
                    "use_stock_data": bool(kwargs.get("use_stock_data", False)),
                    "stock_symbol": str(kwargs.get("stock_symbol", "")),
                    "kwargs": dict(kwargs),
                })

    master_rows: List[Dict[str, Any]] = []
    failure_rows: List[Dict[str, Any]] = []

    if not jobs:
        raise ValueError("No ARFIMA_X jobs to run.")

    use_parallel = bool(parallel and len(jobs) > 1)
    if max_workers is None:
        max_workers = min(len(jobs), max(1, (os.cpu_count() or 1)))
    else:
        max_workers = max(1, int(max_workers))

    if use_parallel:
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            fut_map = {ex.submit(_run_arfimax_combo, job): job for job in jobs}
            for fut in as_completed(fut_map):
                res = fut.result()
                if res.get("ok"):
                    master_rows.append(res["summary"])
                    print(f"DONE | wt={res['window_type']} freq={res['retrain_freq']} h={res['horizon']}")
                else:
                    failure_rows.append({
                        "window_type": res.get("window_type"),
                        "retrain_freq": res.get("retrain_freq"),
                        "horizon": res.get("horizon"),
                        "error": res.get("error"),
                        "traceback": res.get("traceback", ""),
                    })
                    print(f"FAIL | wt={res.get('window_type')} freq={res.get('retrain_freq')} h={res.get('horizon')} | {res.get('error')}")
    else:
        for job in jobs:
            res = _run_arfimax_combo(job)
            if res.get("ok"):
                master_rows.append(res["summary"])
                print(f"DONE | wt={res['window_type']} freq={res['retrain_freq']} h={res['horizon']}")
            else:
                failure_rows.append({
                    "window_type": res.get("window_type"),
                    "retrain_freq": res.get("retrain_freq"),
                    "horizon": res.get("horizon"),
                    "error": res.get("error"),
                    "traceback": res.get("traceback", ""),
                })
                print(f"FAIL | wt={res.get('window_type')} freq={res.get('retrain_freq')} h={res.get('horizon')} | {res.get('error')}")

    master = pd.DataFrame(master_rows)
    failures = pd.DataFrame(failure_rows)

    stock_symbol = str(kwargs.get("stock_symbol", "")) if bool(kwargs.get("use_stock_data", False)) else ""
    model_out_dir = model_symbol_dir(results_root_p, "ARFIMA", stock_symbol)
    model_out_dir.mkdir(parents=True, exist_ok=True)

    if save:
        if not master.empty:
            if stock_symbol and "stock_symbol" not in master.columns:
                master.insert(0, "stock_symbol", stock_symbol)
            master.to_csv(model_out_dir / "ARFIMA_X_master_summary.csv", index=False)
        if not failures.empty:
            if stock_symbol and "stock_symbol" not in failures.columns:
                failures.insert(0, "stock_symbol", stock_symbol)
            failures.to_csv(model_out_dir / "ARFIMA_X_failures.csv", index=False)

    if master.empty:
        raise RuntimeError(f"All ARFIMA_X jobs failed. See {model_out_dir / 'ARFIMA_X_failures.csv'}.")

    return master



# ============================================================
# 7) Stock-batch driver
# ============================================================

VOLARE_40_TICKERS: List[str] = [
    "AAPL", "ADBE", "AMD", "AMGN", "AMZN", "AXP", "BA", "CAT", "CRM", "CSCO",
    "CVX", "DIS", "GE", "GOOGL", "GS", "HD", "HON", "IBM", "JNJ", "JPM",
    "KO", "MCD", "META", "MMM", "MRK", "MSFT", "NFLX", "NKE", "NVDA", "ORCL",
    "PG", "PM", "SHW", "TRV", "TSLA", "UNH", "V", "VZ", "WMT", "XOM",
]


def _normalize_stock_symbol_list(value: Any) -> List[str]:
    """Parse a list, tuple, or comma/semicolon/space-separated string of stock tickers."""
    if value is None:
        return []
    if isinstance(value, str):
        raw = value.replace(";", ",").replace("\n", ",").replace(" ", ",").split(",")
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
        raise ValueError("No stock symbols supplied. Edit STOCK_SYMBOLS or set ARFIMA_STOCK_SYMBOLS / ARFIMA_X_STOCK_SYMBOLS.")
    return out


def _write_csv_safe(rows: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _run_one_stock(stock_symbol: str) -> Dict[str, Any]:
    """Run the ARFIMA-X pipeline for one stock ticker and save ticker-level outputs."""

    BASE_DIR = str(stock_batch.REPLICATION_ROOT)  # [REPL-PATH] was: BASE_DIR = r"P:\qra\Rehim\Vol_RR"
    CODE_DIR = ""
    DATA_DIR = str(stock_batch.DATA_DIR)  # [REPL-PATH] was: DATA_DIR = ""

    USE_STOCK_DATA = True
    STOCK_RESULTS_ROOT = str(stock_batch.RESULTS_DIR)
    TAQ_DATA_DIR = str(stock_batch.TAQ_DIR)
    STOCK_DATA_CSV = str(stock_batch.VOLARE_CSV)

    STOCK_SYMBOL = str(stock_symbol).upper().strip()

    TAQ_RV_COL = "rv5"
    VOLARE_VOLUME_COL = ""  # blank = automatic detection
    VOLARE_TRADES_COL = ""  # blank = automatic detection
    STOCK_VOLUME_FEATURE_MODE = "dlog"
    STOCK_TRADES_FEATURE_MODE = "dlog"

    RESULTS_ROOT = STOCK_RESULTS_ROOT if USE_STOCK_DATA else str(stock_batch.repl_paths.SP500_RESULTS_DIR)  # [REPL-PATH] was: RESULTS_ROOT = STOCK_RESULTS_ROOT if USE_STOCK_DATA else r"P:\qra\Rehim\Vol_RR\Results-X"

    TARGET_TRANSFORM = "none"        # "none" or "log"
    HORIZONS = (1, 5, 22)  # [REPL-SETTING] paper setting; was: HORIZONS = (1,)
    WINDOW_TYPES = ("expanding", "rolling",)  # [REPL-SETTING] for realized kernel replication, setting is: WINDOW_TYPES = ("rolling",)      # stock analysis uses rolling 5-year windows here
    RETRAIN_FREQS = ("yearly",)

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

    CV_SPLITS = 5
    L1_RATIO_GRID = (0.10, 0.30, 0.50, 0.70, 0.90, 0.95, 1.00)
    STABILITY_MIN_FOLDS = 3

    ORDER_MODE = "fixed"             # "fixed" or "ic"
    P_FIXED = 0
    Q_FIXED = 1
    IC = "bic"
    P_MAX = 2
    Q_MAX = 2

    INITIAL_TRAIN_START_YEAR = 2015
    INITIAL_TRAIN_END_YEAR = 2019
    ROLLING_WINDOW_YEARS = 5
    MIN_OBS_TRAIN = 200

    INCLUDE_MEAN = True
    FRAC_TRUNC = None
    D_BOUNDS = (-0.49, 0.99)
    CONSTRAINT_MODE = "penalty"
    PENALTY_LAMBDA = 1e4
    MAXITER = 1000
    TOL = 1e-8
    COMPUTE_SE = True
    HESS_EPS = 1e-5
    SAVE = True

    # Parallelism is inside a stock, across horizon/window jobs. The batch loop over stocks
    # remains sequential to avoid oversubscribing CPU and memory.
    MAX_WORKERS = 6
    PARALLEL = True

    validate_one_form_per_source(EXTRA_FEATURE_SPECS)

    paths = resolve_data_paths(base_dir=BASE_DIR, code_dir=CODE_DIR, data_dir=DATA_DIR, results_root=RESULTS_ROOT)
    input_dir = model_symbol_dir(paths["results_root"], "ARFIMA", STOCK_SYMBOL if USE_STOCK_DATA else "") / "input_data"

    if USE_STOCK_DATA:
        df_raw = stock_batch.load_selected_stock(
            load_taq_stock_merged_data,
            taq_data_dir=TAQ_DATA_DIR,
            stock_csv=STOCK_DATA_CSV,
            stock_symbol=STOCK_SYMBOL,
            taq_rv_col=TAQ_RV_COL,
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
        df_raw = load_and_merge_raw_data(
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

    save_dataframe_snapshot(df_raw, input_dir / "merged_raw_data.csv", save_missingness=True)
    save_merge_diagnostics(df_raw, input_dir)
    with open(input_dir / "merge_provenance.json", "w", encoding="utf-8") as fh:
        json.dump({
            "stock_symbol": STOCK_SYMBOL,
            "target_source": stock_batch.STOCK_SOURCE,
            "target_transform": "100*sqrt(rv5) in add_engineered_columns",
            "taq_source_file": df_raw.attrs.get("taq_source_file", ""),
            "taq_rv_column": df_raw.attrs.get("taq_rv_column", ""),
            "volare_source_file": STOCK_DATA_CSV,
            "volare_volume_column": df_raw.attrs.get("volare_volume_column", ""),
            "volare_trades_column": df_raw.attrs.get("volare_trades_column", ""),
            "predictor_data_dir": paths["data_dir"],
        }, fh, indent=2)
    df_eng = add_engineered_columns(df_raw)
    save_dataframe_snapshot(df_eng, input_dir / "merged_engineered_data.csv", save_missingness=True)
    print(f"Merged raw data for {STOCK_SYMBOL}: n={len(df_raw)}, start={df_raw.index.min()}, end={df_raw.index.max()}")

    data_dict = prepare_arfimax_datasets(
        df_eng,
        horizons=HORIZONS,
        target_transform=TARGET_TRANSFORM,
        extra_feature_specs=EXTRA_FEATURE_SPECS,
        dropna=True,
    )
    print(f"Prepared ARFIMA-X datasets for {STOCK_SYMBOL}:")
    for h in HORIZONS:
        d = data_dict[int(h)]
        print(f"  h={h}: n={len(d)}, start={d.index.min().date() if len(d) else 'NA'}, end={d.index.max().date() if len(d) else 'NA'}")

    master = run_arfimax_all(
        data_dict,
        horizons=HORIZONS,
        window_types=WINDOW_TYPES,
        retrain_freqs=RETRAIN_FREQS,
        results_root=paths["results_root"],
        target_transform=TARGET_TRANSFORM,
        save=SAVE,
        cv_splits=CV_SPLITS,
        l1_ratio_grid=L1_RATIO_GRID,
        stability_min_folds=STABILITY_MIN_FOLDS,
        order_mode=ORDER_MODE,
        p=P_FIXED,
        q=Q_FIXED,
        ic=IC,
        p_max=P_MAX,
        q_max=Q_MAX,
        include_mean=INCLUDE_MEAN,
        frac_trunc=FRAC_TRUNC,
        d_bounds=D_BOUNDS,
        constraint_mode=CONSTRAINT_MODE,
        penalty_lambda=PENALTY_LAMBDA,
        maxiter=MAXITER,
        tol=TOL,
        compute_se=COMPUTE_SE,
        hess_eps=HESS_EPS,
        initial_train_start_year=INITIAL_TRAIN_START_YEAR,
        initial_train_end_year=INITIAL_TRAIN_END_YEAR,
        rolling_window_years=ROLLING_WINDOW_YEARS,
        min_obs_train=MIN_OBS_TRAIN,
        max_workers=MAX_WORKERS,
        parallel=PARALLEL,
        use_stock_data=USE_STOCK_DATA,
        stock_symbol=STOCK_SYMBOL,
    )

    stock_out_dir = model_symbol_dir(paths["results_root"], "ARFIMA", STOCK_SYMBOL if USE_STOCK_DATA else "")
    stock_failures_path = stock_out_dir / "ARFIMA_X_failures.csv"
    failures = pd.read_csv(stock_failures_path) if stock_failures_path.exists() else pd.DataFrame()

    return {
        "stock_symbol": STOCK_SYMBOL,
        "master": master,
        "failures": failures,
        "stock_out_dir": str(stock_out_dir),
    }




def main() -> None:
    """Run ARFIMA-X sequentially for a list of stock tickers.

    Edit SELECTED_TICKERS in stock_batch_settings.py for a permanent list, or use an environment variable
    for a one-off subset without changing the script:

        PowerShell:
            $env:ARFIMA_STOCK_SYMBOLS = "AAPL,MSFT,NVDA"
            python ARFIMA_X_parallel_stocks_batch.py

        cmd.exe:
            set ARFIMA_STOCK_SYMBOLS=AAPL,MSFT,NVDA
            python ARFIMA_X_parallel_stocks_batch.py

    The script runs stocks sequentially. Within each stock, it preserves the
    original script's parallelism across horizons/windows.
    """

    env_symbols = os.environ.get("ARFIMA_STOCK_SYMBOLS", "").strip()
    if not env_symbols:
        env_symbols = os.environ.get("ARFIMA_X_STOCK_SYMBOLS", "").strip()
    STOCK_SYMBOLS = stock_batch.selected_tickers(env_symbols or None)

    CONTINUE_ON_STOCK_FAILURE = str(os.environ.get("ARFIMA_CONTINUE_ON_FAILURE", "1")).strip().lower() not in {"0", "false", "no"}
    SKIP_COMPLETED_STOCKS = str(os.environ.get("ARFIMA_SKIP_COMPLETED", "0")).strip().lower() in {"1", "true", "yes"}

    STOCK_RESULTS_ROOT = Path(str(stock_batch.RESULTS_DIR))
    BATCH_LOG_DIR = STOCK_RESULTS_ROOT / "ARFIMA" / "_batch_logs"
    BATCH_LOG_DIR.mkdir(parents=True, exist_ok=True)
    BATCH_STATUS_CSV = BATCH_LOG_DIR / "ARFIMA_X_stock_batch_status.csv"
    BATCH_MASTER_CSV = BATCH_LOG_DIR / "ARFIMA_X_stock_batch_master_summary.csv"
    BATCH_FAILURES_CSV = BATCH_LOG_DIR / "ARFIMA_X_stock_batch_failures.csv"

    batch_status_rows: List[Dict[str, Any]] = []
    batch_master_rows: List[Dict[str, Any]] = []
    batch_failure_rows: List[Dict[str, Any]] = []

    def _write_batch_logs() -> None:
        _write_csv_safe(batch_status_rows, BATCH_STATUS_CSV)
        _write_csv_safe(batch_master_rows, BATCH_MASTER_CSV)
        _write_csv_safe(batch_failure_rows, BATCH_FAILURES_CSV)

    print("=" * 90)
    print("ARFIMA-X stock batch run")
    print(f"Stocks to run ({len(STOCK_SYMBOLS)}): {', '.join(STOCK_SYMBOLS)}")
    print(f"Batch log dir: {BATCH_LOG_DIR}")
    print(f"Skip completed stocks: {SKIP_COMPLETED_STOCKS}")
    print("=" * 90)

    for i, stock_symbol in enumerate(STOCK_SYMBOLS, start=1):
        started_at = pd.Timestamp.now().isoformat()
        stock_master_path = STOCK_RESULTS_ROOT / "ARFIMA" / stock_symbol / "ARFIMA_X_master_summary.csv"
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
                    master.insert(0, "stock_symbol", stock_symbol)
                batch_master_rows.extend(master.to_dict("records"))
            if isinstance(failures, pd.DataFrame) and len(failures) > 0:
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
                "failures_path": str(STOCK_RESULTS_ROOT / "ARFIMA" / stock_symbol / "ARFIMA_X_failures.csv") if n_failed else "",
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
    print("ARFIMA-X stock batch finished")
    print(f"Successful/skipped stocks: {n_ok}; failed stocks: {n_fail}; total: {len(STOCK_SYMBOLS)}")
    print(f"Batch status: {BATCH_STATUS_CSV}")
    print(f"Batch master: {BATCH_MASTER_CSV}")
    print(f"Batch failures: {BATCH_FAILURES_CSV}")
    print("=" * 90)


if __name__ == "__main__":
    main()
