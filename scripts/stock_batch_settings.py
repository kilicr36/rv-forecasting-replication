"""Shared inputs for the stock model batches and cross-sectional performance tables."""
from pathlib import Path
import re
import warnings

import pandas as pd
from stocks_volare_support import load_stock_merged_data
import replication_paths as repl_paths  # [REPL-PATH] added

# Edit these settings before running a model in Spyder or from the command line.
STOCK_SOURCE = "VOLARE"  # "TAQ" or "VOLARE"  # [REPL-SETTING] paper setting; was: STOCK_SOURCE = "TAQ"  # "TAQ" or "VOLARE"
SELECTED_TICKERS = None  # None = all eligible tickers (40 VOLARE stocks)  # [REPL-SETTING] paper setting; was: SELECTED_TICKERS = ["AAPL", "DIS", "KO", "NKE", "WMT"]  # None = all eligible tickers
STOCKS_DIR = repl_paths.STOCKS_DIR  # [REPL-PATH] was: STOCKS_DIR = Path(r"P:\qra\Rehim\Vol_RR\Stocks")
VOLARE_CSV = STOCKS_DIR / "Volare_Data" / "realized_variance_stocks.csv"
TAQ_DIR = STOCKS_DIR / "TAQ_Data"
REPLICATION_ROOT = repl_paths.REPLICATION_ROOT  # [REPL-PATH] added
DATA_DIR = repl_paths.DATA_DIR  # common predictors and the S&P 500 file  # [REPL-PATH] added

STOCK_SOURCE = STOCK_SOURCE.strip().upper()
if STOCK_SOURCE not in {"TAQ", "VOLARE"}:
    raise ValueError("STOCK_SOURCE must be TAQ or VOLARE.")
RESULTS_DIR = repl_paths.forecast_results_dir(STOCK_SOURCE)  # [REPL-PATH] was: RESULTS_DIR = STOCKS_DIR / ("Results-X-TAQ" if STOCK_SOURCE == "TAQ" else "Results-X")


def taq_files(directory):
    """Index the two supported TAQ RV filename conventions by exact ticker."""
    files = {}
    for path in sorted(Path(directory).iterdir()):
        match = re.fullmatch(r"(.+)_rv(?:_csv)?\.csv", path.name, re.IGNORECASE)
        if not path.is_file() or not match:
            continue
        ticker = match[1].upper()
        if ticker in files:
            raise ValueError(f"Two TAQ files match {ticker}: {files[ticker]} and {path}")
        files[ticker] = path
    return files


def selected_tickers(override=None):
    """Model-specific environment overrides take precedence over the shared selection."""
    symbols = pd.read_csv(VOLARE_CSV, usecols=["symbol"])["symbol"].dropna()
    eligible = set(symbols.astype(str).str.strip().str.upper()) - {""}
    requested = SELECTED_TICKERS if override is None else override
    if STOCK_SOURCE == "TAQ":
        available = set(taq_files(TAQ_DIR))
        missing_activity = sorted(available - eligible)
        if requested is None and missing_activity:
            warnings.warn("TAQ tickers without matching VOLARE activity: " + ", ".join(missing_activity))
        eligible &= available
    if requested is None:
        result = sorted(eligible)
    else:
        if isinstance(requested, str):
            requested = re.split(r"[,;\n]", requested)
        result = list(dict.fromkeys(str(t).strip().upper() for t in requested if str(t).strip()))
        missing = set(result) - eligible
        if missing:
            raise ValueError(f"Unavailable {STOCK_SOURCE} ticker(s): {sorted(missing)}. "
                             "TAQ runs require a TAQ RV file and matching VOLARE activity.")
    if not result:
        raise ValueError(f"No eligible {STOCK_SOURCE} tickers selected.")
    return result


def load_selected_stock(taq_loader, *, taq_data_dir, stock_csv, stock_symbol, taq_rv_col,
                        volare_volume_col, volare_trades_col, **predictor_paths):
    if STOCK_SOURCE == "TAQ":
        return taq_loader(taq_data_dir=taq_data_dir, stock_csv=stock_csv, stock_symbol=stock_symbol,
                          taq_rv_col=taq_rv_col, volare_volume_col=volare_volume_col,
                          volare_trades_col=volare_trades_col, **predictor_paths)
    frame = load_stock_merged_data(stock_csv=stock_csv, stock_symbol=stock_symbol,
                                  target_rv_col=taq_rv_col, **predictor_paths)
    # The TAQ batch models use these names for the stock activity predictors.
    frame["stock_volume"] = frame[volare_volume_col or "volume"]
    frame["stock_ntrades"] = frame[volare_trades_col or "trades"]
    frame.attrs.update(volare_volume_column=volare_volume_col or "volume",
                       volare_trades_column=volare_trades_col or "trades")
    return frame
