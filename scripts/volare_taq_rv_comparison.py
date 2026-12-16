"""
Compare VOLARE and TAQ daily realized volatility for common stocks/dates.

Daily realized volatility is defined as 100 * sqrt(rv5), without annualization.

Examples
--------
Run for every ticker available in both sources:
    python volare_taq_rv_comparison.py

Run for a selected subset:
    python volare_taq_rv_comparison.py --tickers AAPL ADBE AMZN MSFT

Override paths:
    python volare_taq_rv_comparison.py ^
      --volare-file "P:\\...\\realized_variance_stocks.csv" ^
      --taq-dir "P:\\...\\TAQ_Data" ^
      --output-dir "P:\\...\\VOLARE_TAQ_comparison"
"""

from __future__ import annotations

import replication_paths as repl_paths  # [REPL-PATH] added
import argparse
import re
import warnings
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


DEFAULT_VOLARE_FILE = repl_paths.VOLARE_CSV  # [REPL-PATH] was: Path(r"P:\qra\Rehim\Vol_RR\Stocks\Volare_Data\realized_variance_stocks.csv")
DEFAULT_TAQ_DIR = repl_paths.TAQ_DIR  # [REPL-PATH] was: DEFAULT_TAQ_DIR = Path(r"P:\qra\Rehim\Vol_RR\Stocks\TAQ_Data")
DEFAULT_OUTPUT_DIR = repl_paths.APPENDIX_J_DIR  # [REPL-PATH] was: DEFAULT_OUTPUT_DIR = DEFAULT_TAQ_DIR / "VOLARE_TAQ_comparison"

VOLARE_DATE_COL = "Date"
VOLARE_TICKER_COL = "symbol"
VOLARE_RV_COL = "rv5"
TAQ_RV_COL = "rv5"

# Summary statistics requested in the referee report/revision plan.
STAT_COLUMNS = [
    "N",
    "Mean",
    "Median",
    "Std. dev.",
    "Minimum",
    "Maximum",
    "Skewness",
    "Kurtosis",
    "AC(1)",
    "AC(5)",
    "AC(22)",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare VOLARE and TAQ realized volatility on common dates."
    )
    parser.add_argument("--volare-file", type=Path, default=DEFAULT_VOLARE_FILE)
    parser.add_argument("--taq-dir", type=Path, default=DEFAULT_TAQ_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--tickers",
        nargs="*",
        default= None, #["AAPL", "CAT", "JPM", "KO", "NVDA"],# None,
        help="Ticker subset. If omitted, use every ticker found in both sources.",
    )
    parser.add_argument(
        "--start-date",
        default=None,
        help="Optional inclusive comparison start date, e.g. 2015-01-02.",
    )
    parser.add_argument(
        "--end-date",
        default=None,
        help="Optional inclusive comparison end date, e.g. 2025-12-31.",
    )
    return parser.parse_args()


def canonical_ticker(value: object) -> str:
    return str(value).strip().upper().replace(".", "-")


def ticker_from_filename(path: Path) -> str:
    """Infer ticker from AAPL_RV.csv, AAPL_RV_csv.csv, AAPL.csv, etc."""
    stem = path.stem.strip()
    stem = re.sub(r"(?i)(?:_RV(?:_CSV)?)$", "", stem)
    return canonical_ticker(stem)


def find_csv_files(taq_dir: Path) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for path in sorted(taq_dir.glob("*.csv")):
        ticker = ticker_from_filename(path)
        if ticker in files:
            raise ValueError(
                f"More than one TAQ CSV maps to ticker {ticker}: "
                f"{files[ticker].name}, {path.name}"
            )
        files[ticker] = path
    if not files:
        raise FileNotFoundError(f"No CSV files found in {taq_dir}")
    return files


def identify_date_column(df: pd.DataFrame, path: Path) -> str:
    normalized = {str(c).strip().lower(): c for c in df.columns}
    if "date" in normalized:
        return normalized["date"]

    unnamed = [c for c in df.columns if str(c).strip().lower().startswith("unnamed")]
    candidates = unnamed or [df.columns[0]]
    for col in candidates:
        parsed = pd.to_datetime(df[col], errors="coerce")
        if parsed.notna().mean() >= 0.90:
            return col
    raise ValueError(f"Could not identify a date column in {path.name}")


def identify_column(df: pd.DataFrame, requested: str, path: Path) -> str:
    normalized = {str(c).strip().lower(): c for c in df.columns}
    key = requested.strip().lower()
    if key not in normalized:
        raise ValueError(
            f"{path.name} does not contain '{requested}'. "
            f"Columns are: {list(df.columns)}"
        )
    return normalized[key]


def clean_variance_series(
    dates: pd.Series,
    values: pd.Series,
    *,
    ticker: str,
    source: str,
) -> tuple[pd.Series, dict[str, object]]:
    frame = pd.DataFrame(
        {
            "Date": pd.to_datetime(dates, errors="coerce"),
            "variance": pd.to_numeric(values, errors="coerce"),
        }
    )
    raw_rows = len(frame)
    invalid_dates = int(frame["Date"].isna().sum())
    invalid_values = int(frame["variance"].isna().sum())
    negative_values = int((frame["variance"] < 0).sum())

    frame = frame.dropna(subset=["Date", "variance"])
    frame = frame.loc[frame["variance"] >= 0].copy()
    duplicate_dates = int(frame["Date"].duplicated(keep=False).sum())
    if duplicate_dates:
        warnings.warn(
            f"{ticker} {source}: {duplicate_dates} rows occur on duplicated dates; "
            "variance is averaged within date.",
            stacklevel=2,
        )
        frame = frame.groupby("Date", as_index=False)["variance"].mean()

    frame["rv_pct"] = 100.0 * np.sqrt(frame["variance"])
    series = frame.set_index("Date")["rv_pct"].sort_index()
    series.name = source

    audit = {
        "Ticker": ticker,
        "Source": source,
        "Raw rows": raw_rows,
        "Invalid dates": invalid_dates,
        "Missing/non-numeric rv5": invalid_values,
        "Negative rv5": negative_values,
        "Rows on duplicate dates": duplicate_dates,
        "Clean observations": len(series),
        "First clean date": series.index.min() if len(series) else pd.NaT,
        "Last clean date": series.index.max() if len(series) else pd.NaT,
    }
    return series, audit


def load_volare(path: Path) -> tuple[dict[str, pd.Series], list[dict[str, object]]]:
    df = pd.read_csv(path, low_memory=False)
    required = [VOLARE_DATE_COL, VOLARE_TICKER_COL, VOLARE_RV_COL]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"VOLARE file is missing columns {missing}: {path}")

    df[VOLARE_TICKER_COL] = df[VOLARE_TICKER_COL].map(canonical_ticker)
    series_by_ticker: dict[str, pd.Series] = {}
    audits: list[dict[str, object]] = []
    for ticker, group in df.groupby(VOLARE_TICKER_COL, sort=True):
        series, audit = clean_variance_series(
            group[VOLARE_DATE_COL],
            group[VOLARE_RV_COL],
            ticker=ticker,
            source="VOLARE",
        )
        series_by_ticker[ticker] = series
        audits.append(audit)
    return series_by_ticker, audits


def load_taq(
    ticker: str, path: Path
) -> tuple[pd.Series, dict[str, object]]:
    df = pd.read_csv(path, low_memory=False)
    date_col = identify_date_column(df, path)
    rv_col = identify_column(df, TAQ_RV_COL, path)
    return clean_variance_series(
        df[date_col], df[rv_col], ticker=ticker, source="TAQ"
    )


def restrict_dates(
    series: pd.Series, start_date: str | None, end_date: str | None
) -> pd.Series:
    if start_date is not None:
        series = series.loc[series.index >= pd.Timestamp(start_date)]
    if end_date is not None:
        series = series.loc[series.index <= pd.Timestamp(end_date)]
    return series


def descriptive_stats(series: pd.Series) -> dict[str, float]:
    # pandas kurt() is excess kurtosis (normal distribution = 0).
    return {
        "N": int(series.count()),
        "Mean": series.mean(),
        "Median": series.median(),
        "Std. dev.": series.std(ddof=1),
        "Minimum": series.min(),
        "Maximum": series.max(),
        "Skewness": series.skew(),
        "Kurtosis": series.kurt(),
        "AC(1)": series.autocorr(lag=1),
        "AC(5)": series.autocorr(lag=5),
        "AC(22)": series.autocorr(lag=22),
    }


def comparison_metrics(matched: pd.DataFrame) -> dict[str, float]:
    volare = matched["VOLARE"]
    taq = matched["TAQ"]
    difference = volare - taq
    return {
        "N common": len(matched),
        "Pearson correlation": volare.corr(taq, method="pearson"),
        "Spearman correlation": volare.corr(taq, method="spearman"),
        "Mean difference": difference.mean(),
        "Mean absolute difference": difference.abs().mean(),
        "RMSE": np.sqrt(np.mean(np.square(difference))),
        "VOLARE/TAQ mean ratio": (
            volare.mean() / taq.mean() if taq.mean() != 0 else np.nan
        ),
    }


def latex_escape(value: object) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in text)


def format_value(column: str, value: object) -> str:
    if pd.isna(value):
        return "--"
    if column in {"N", "N common", "VOLARE N", "TAQ N"}:
        return f"{int(value):,}"
    if "date" in column.lower():
        return pd.Timestamp(value).strftime("%Y-%m-%d")
    return f"{float(value):.4f}"


def dataframe_to_latex(
    df: pd.DataFrame,
    path: Path,
    *,
    caption: str,
    label: str,
    note: str,
    landscape: bool = False,
) -> None:
    columns = list(df.columns)
    align = "l" + "r" * (len(columns) - 1)
    lines = []
    if landscape:
        lines.append(r"\begin{sidewaystable}[!htbp]")
    else:
        lines.append(r"\begin{table}[!htbp]")
    lines.extend(
        [
            r"\centering",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
            r"\small",
            rf"\begin{{tabular}}{{{align}}}",
            r"\toprule",
            " & ".join(latex_escape(c) for c in columns) + r" \\",
            r"\midrule",
        ]
    )
    for _, row in df.iterrows():
        cells = []
        for col in columns:
            value = row[col]
            if col in {"Ticker", "Source"}:
                cells.append(latex_escape(value))
            else:
                cells.append(format_value(col, value))
        lines.append(" & ".join(cells) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\begin{minipage}{0.98\textwidth}",
            r"\footnotesize\textit{Notes:} " + note,
            r"\end{minipage}",
            r"\end{sidewaystable}" if landscape else r"\end{table}",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def order_tickers(
    requested: Iterable[str] | None,
    volare_tickers: set[str],
    taq_files: dict[str, Path],
) -> list[str]:
    common = volare_tickers.intersection(taq_files)
    if requested is None or len(list(requested)) == 0:
        return sorted(common)

    selected = [canonical_ticker(ticker) for ticker in requested]
    unavailable = [ticker for ticker in selected if ticker not in common]
    if unavailable:
        details = []
        for ticker in unavailable:
            locations = []
            if ticker not in volare_tickers:
                locations.append("VOLARE")
            if ticker not in taq_files:
                locations.append("TAQ")
            details.append(f"{ticker} (missing from {' and '.join(locations)})")
        raise ValueError("Requested tickers unavailable: " + ", ".join(details))
    return list(dict.fromkeys(selected))


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading VOLARE panel: {args.volare_file}")
    volare, volare_audits = load_volare(args.volare_file)
    print(f"Scanning TAQ directory: {args.taq_dir}")
    taq_files = find_csv_files(args.taq_dir)
    tickers = order_tickers(args.tickers, set(volare), taq_files)
    if not tickers:
        raise ValueError("No common tickers were found across VOLARE and TAQ.")
    print(f"Comparing {len(tickers)} ticker(s): {', '.join(tickers)}")

    summary_rows: list[dict[str, object]] = []
    correlation_rows: list[dict[str, object]] = []
    overlap_rows: list[dict[str, object]] = []
    audit_rows: list[dict[str, object]] = [
        row for row in volare_audits if row["Ticker"] in tickers
    ]
    matched_panels: list[pd.DataFrame] = []

    for ticker in tickers:
        taq, taq_audit = load_taq(ticker, taq_files[ticker])
        audit_rows.append(taq_audit)
        vol = restrict_dates(volare[ticker], args.start_date, args.end_date)
        taq = restrict_dates(taq, args.start_date, args.end_date)
        matched = pd.concat([vol, taq], axis=1, join="inner").dropna()
        matched.index.name = "Date"
        if matched.empty:
            warnings.warn(f"{ticker}: no common valid dates; skipped.", stacklevel=2)
            continue

        matched_export = matched.reset_index()
        matched_export.insert(0, "Ticker", ticker)
        matched_panels.append(matched_export)

        for source in ["VOLARE", "TAQ"]:
            summary_rows.append(
                {"Ticker": ticker, "Source": source, **descriptive_stats(matched[source])}
            )

        correlation_rows.append(
            {"Ticker": ticker, **comparison_metrics(matched)}
        )
        overlap_rows.append(
            {
                "Ticker": ticker,
                "VOLARE N": len(vol),
                "TAQ N": len(taq),
                "N common": len(matched),
                "First common date": matched.index.min(),
                "Last common date": matched.index.max(),
                "Common/VOLARE (%)": 100 * len(matched) / len(vol) if len(vol) else np.nan,
                "Common/TAQ (%)": 100 * len(matched) / len(taq) if len(taq) else np.nan,
            }
        )
        print(
            f"  {ticker}: {len(matched):,} common dates; "
            f"Pearson r={correlation_rows[-1]['Pearson correlation']:.4f}"
        )

    if not correlation_rows:
        raise ValueError("No ticker had overlapping valid observations.")

    summary = pd.DataFrame(summary_rows)[["Ticker", "Source", *STAT_COLUMNS]]
    correlations = pd.DataFrame(correlation_rows)
    overlap = pd.DataFrame(overlap_rows)
    audit = pd.DataFrame(audit_rows)
    matched_all = pd.concat(matched_panels, ignore_index=True)

    summary.to_csv(args.output_dir / "summary_statistics_common_sample.csv", index=False)
    correlations.to_csv(args.output_dir / "correlations_common_sample.csv", index=False)
    overlap.to_csv(args.output_dir / "sample_overlap_diagnostics.csv", index=False)
    audit.to_csv(args.output_dir / "data_cleaning_audit.csv", index=False)
    matched_all.to_csv(args.output_dir / "matched_daily_rv.csv", index=False)

    common_note = (
        r"Daily realized volatility equals $100\sqrt{\mathrm{rv5}}$ and is not "
        r"annualized. For each ticker, both sources are summarized over the same "
        r"intersection of valid trading dates. Kurtosis is excess kurtosis. "
        r"AC($k$) denotes the sample autocorrelation at lag $k$."
    )
    dataframe_to_latex(
        summary,
        args.output_dir / "table_volare_taq_summary_statistics.tex",
        caption="VOLARE and TAQ Realized-Volatility Summary Statistics",
        label="tab:volare_taq_summary",
        note=common_note,
        landscape=True,
    )
    dataframe_to_latex(
        correlations,
        args.output_dir / "table_volare_taq_correlations.tex",
        caption="Agreement Between VOLARE and TAQ Realized Volatility",
        label="tab:volare_taq_correlations",
        note=(
            r"All calculations use ticker-specific common-date samples. Mean "
            r"difference is VOLARE minus TAQ, in daily percentage-volatility "
            r"points. RMSE uses the same units."
        ),
    )
    dataframe_to_latex(
        overlap,
        args.output_dir / "table_volare_taq_sample_overlap.tex",
        caption="VOLARE--TAQ Sample-Overlap Diagnostics",
        label="tab:volare_taq_overlap",
        note=(
            r"Counts shown for each individual source reflect valid observations "
            r"after the optional date restrictions. Common counts reflect the "
            r"intersection used for all summary statistics and correlations."
        ),
    )

    print(f"\nFinished. Outputs written to: {args.output_dir}")


if __name__ == "__main__":
    main()
