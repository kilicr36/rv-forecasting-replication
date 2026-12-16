from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


MARKET_MAIN_OPTIONAL_COLS = [
    "vix", "vxmt", "vxv", "vix1d",
]
AUX_EXPECTED = {
    "news_csv": ["NewsSInd"],
    "ads_csv": ["ADS"],
    "ff_csv": ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"],
    "t3m_csv": ["T3M"],
    "ciss_csv": ["CISS"],
    "t10y3m_csv": ["T10Y3M"],
    "epu_csv": ["EPU"],
    "gpr_csv": ["GPR_AI"],
}


def safe_log(x: pd.Series, eps: float = 1e-12) -> pd.Series:
    return np.log(pd.Series(x, index=x.index).astype(float).clip(lower=eps))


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


def read_csv_with_date_index(path: str, date_col: str = "Date") -> pd.DataFrame:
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


def infer_stock_semivariance_cols(target_rv_col: str, pos_col: Optional[str] = None, neg_col: Optional[str] = None) -> Tuple[str, str]:
    if pos_col and neg_col:
        return str(pos_col), str(neg_col)
    t = str(target_rv_col)
    if t.endswith("5_ss"):
        return "rsp5_ss", "rsn5_ss"
    if t.endswith("1"):
        return "rsp1", "rsn1"
    return "rsp5", "rsn5"


def _build_market_macro_panel(
    *,
    main_csv: str,
    news_csv: Optional[str] = None,
    ads_csv: Optional[str] = None,
    ff_csv: Optional[str] = None,
    t3m_csv: Optional[str] = None,
    ciss_csv: Optional[str] = None,
    t10y3m_csv: Optional[str] = None,
    epu_csv: Optional[str] = None,
    gpr_csv: Optional[str] = None,
    date_col: str = "Date",
    ffill_auxiliary: bool = True,
    bfill_auxiliary: bool = False,
) -> pd.DataFrame:
    main = read_csv_with_date_index(main_csv, date_col=date_col)
    keep = [c for c in MARKET_MAIN_OPTIONAL_COLS if c in main.columns]
    out = main[keep].copy() if keep else pd.DataFrame(index=main.index)

    file_map = {
        "news_csv": news_csv,
        "ads_csv": ads_csv,
        "ff_csv": ff_csv,
        "t3m_csv": t3m_csv,
        "ciss_csv": ciss_csv,
        "t10y3m_csv": t10y3m_csv,
        "epu_csv": epu_csv,
        "gpr_csv": gpr_csv,
    }
    for key, path in file_map.items():
        if not path or not str(path).strip():
            continue
        aux = read_csv_with_date_index(path, date_col=date_col)
        expected = AUX_EXPECTED[key]
        miss = [c for c in expected if c not in aux.columns]
        if miss:
            raise ValueError(f"{path} is missing required columns: {miss}")
        aux = aux[expected].copy()
        for c in expected:
            aux[c] = pd.to_numeric(aux[c], errors="coerce")
        out = out.join(aux, how="left")

    aux_cols = [c for cols in AUX_EXPECTED.values() for c in cols]
    present = [c for c in aux_cols if c in out.columns]
    if ffill_auxiliary and present:
        out[present] = out[present].ffill()
    if bfill_auxiliary and present:
        out[present] = out[present].bfill()
    return out.sort_index()


def extend_stock_feature_specs(
    extra_feature_specs: Sequence,
    *,
    volume_mode: str = "dlog",
    trades_mode: str = "dlog",
) -> list:
    out = list(extra_feature_specs)
    def _cols(source: str, mode: str) -> list[str]:
        mode = str(mode).lower()
        if mode in {"", "none", "off"}:
            return []
        if mode == "raw":
            return [source]
        if mode == "log":
            return [f"log_{source}"]
        if mode in {"dlog", "logdiff", "diff_log"}:
            return [f"dlog_{source}"]
        if mode == "pct":
            return [f"pctchg_{source}"]
        if mode == "both":
            return [f"log_{source}", f"dlog_{source}"]
        raise ValueError(f"Unsupported stock feature mode '{mode}' for {source}.")
    for c in _cols("volume", volume_mode) + _cols("trades", trades_mode):
        if c not in out:
            out.append(c)
    return out


def load_stock_merged_data(
    *,
    stock_csv: str,
    stock_symbol: str,
    target_rv_col: str = "rv5",
    semivar_pos_col: Optional[str] = None,
    semivar_neg_col: Optional[str] = None,
    main_csv: str,
    news_csv: Optional[str] = None,
    ads_csv: Optional[str] = None,
    ff_csv: Optional[str] = None,
    t3m_csv: Optional[str] = None,
    ciss_csv: Optional[str] = None,
    t10y3m_csv: Optional[str] = None,
    epu_csv: Optional[str] = None,
    gpr_csv: Optional[str] = None,
    date_col: str = "Date",
    ffill_auxiliary: bool = True,
    bfill_auxiliary: bool = False,
) -> pd.DataFrame:
    symbol = str(stock_symbol).upper().strip()
    stocks = pd.read_csv(stock_csv)
    if date_col not in stocks.columns:
        raise ValueError(f"{stock_csv} does not contain '{date_col}'.")
    if "symbol" not in stocks.columns:
        raise ValueError(f"{stock_csv} does not contain 'symbol'.")
    dt = _parse_mixed_date_series(stocks[date_col])
    if getattr(dt.dt, "tz", None) is not None:
        dt = dt.dt.tz_localize(None)
    dt = dt.dt.normalize()
    stocks = stocks.loc[~dt.isna()].copy()
    stocks[date_col] = dt.loc[~dt.isna()]
    stocks["symbol"] = stocks["symbol"].astype(str).str.upper().str.strip()
    stocks = stocks.loc[stocks["symbol"] == symbol].copy()
    if stocks.empty:
        raise ValueError(f"Symbol '{symbol}' not found in {stock_csv}.")
    stocks = stocks.set_index(date_col).sort_index()
    if stocks.index.has_duplicates:
        stocks = stocks.groupby(level=0).last().sort_index()

    if target_rv_col not in stocks.columns:
        raise ValueError(f"Target realized variance column '{target_rv_col}' not found in stock data.")
    pos_col, neg_col = infer_stock_semivariance_cols(target_rv_col, semivar_pos_col, semivar_neg_col)
    for c in [pos_col, neg_col, "close_price", "volume", "trades"]:
        if c not in stocks.columns:
            raise ValueError(f"Required stock column '{c}' not found in {stock_csv}.")

    market = _build_market_macro_panel(
        main_csv=main_csv,
        news_csv=news_csv,
        ads_csv=ads_csv,
        ff_csv=ff_csv,
        t3m_csv=t3m_csv,
        ciss_csv=ciss_csv,
        t10y3m_csv=t10y3m_csv,
        epu_csv=epu_csv,
        gpr_csv=gpr_csv,
        date_col=date_col,
        ffill_auxiliary=ffill_auxiliary,
        bfill_auxiliary=bfill_auxiliary,
    )

    out = stocks.copy()
    for c in out.columns:
        if c != "symbol":
            out[c] = pd.to_numeric(out[c], errors="coerce") if c != "asset_type" and c != "index" else out[c]

    out["target_rv_col"] = target_rv_col
    out["rv"] = pd.to_numeric(out[target_rv_col], errors="coerce")
    out["rvU"] = pd.to_numeric(out[pos_col], errors="coerce")
    out["rvD"] = pd.to_numeric(out[neg_col], errors="coerce")
    out["close"] = pd.to_numeric(out["close_price"], errors="coerce")
    out["log_return"] = np.log(out["close"].clip(lower=1e-12)).diff()
    out["scaled_rv"] = 100.0 * np.sqrt(out["rv"].clip(lower=0.0))
    out["scaled_rvU"] = 100.0 * np.sqrt(out["rvU"].clip(lower=0.0))
    out["scaled_rvD"] = 100.0 * np.sqrt(out["rvD"].clip(lower=0.0))
    out["expsmooth_scaled_rv"] = out["scaled_rv"].ewm(span=22, adjust=False, min_periods=1).mean()
    out["expsmooth_scaled_rvol"] = out["scaled_rv"].ewm(span=22, adjust=False, min_periods=1).mean()
    out["log_volume"] = safe_log(pd.to_numeric(out["volume"], errors="coerce"))
    out["dlog_volume"] = out["log_volume"].diff(1)
    out["pctchg_volume"] = pd.to_numeric(out["volume"], errors="coerce").pct_change(1, fill_method=None)
    out["log_trades"] = safe_log(pd.to_numeric(out["trades"], errors="coerce"))
    out["dlog_trades"] = out["log_trades"].diff(1)
    out["pctchg_trades"] = pd.to_numeric(out["trades"], errors="coerce").pct_change(1, fill_method=None)

    out = out.join(market, how="left")
    out = out.sort_index()
    out.attrs["stock_symbol"] = symbol
    out.attrs["target_rv_col"] = str(target_rv_col)
    out.attrs["semivar_pos_col"] = str(pos_col)
    out.attrs["semivar_neg_col"] = str(neg_col)
    return out


def model_symbol_dir(results_root: str | Path, model_name: str, stock_symbol: str = "") -> Path:
    root = Path(results_root) / str(model_name)
    sym = str(stock_symbol).upper().strip()
    if sym:
        root = root / sym
    return root


def prefixed_name(base: str, stock_symbol: str = "") -> str:
    sym = str(stock_symbol).upper().strip()
    return f"{base}_{sym}" if sym else base
