# -*- coding: utf-8 -*-
"""
Plot annualized realized volatility series for selected stocks and the S&P 500,
export a LaTeX summary-statistics table, shade selected episodes in the
S&P 500 RV plots using distinct light colors, and compute / plot ACFs.

Outputs
-------
1. Stock RV plot: selected equities on one graph
2. Stock RV smoothed plot: 22-day moving average
3. S&P 500 RV plot: annualized realized volatility over time with shaded episodes
4. S&P 500 RV smoothed plot: 22-day moving average with shaded episodes
5. LaTeX table of summary statistics for the selected stocks and S&P 500
6. One combined ACF plot for all 40 stock RV series plus S&P 500 with 95% band
   (Figure 1), and the same plot without the S&P 500 line. Each figure is saved
   as PNG (300 dpi) and PDF (vector, TrueType fonts embedded).
7. CSV file containing ACF values up to the chosen lag for each series
8. CSV file containing lag-by-lag minimum, maximum, and average stock ACFs

Summary-statistics table columns
--------------------------------
Average, Median, Min, Max, 25th percentile, 75th percentile, Skewness, Kurtosis

All series are constructed as:
    100 * sqrt(RV)

Notes
-----
- Kurtosis is reported in non-excess form, i.e., pandas kurtosis + 3.
- Sample periods are reported in the LaTeX table note rather than as columns.
- The combined ACF plot uses a conservative common 95% band based on the
  minimum sample size across all plotted series.
- The ACF plot overlays all 40 stock ACFs lightly and highlights the S&P 500,
  the cross-sectional minimum, maximum, and average stock ACF at each lag.
- S&P 500 switch (INCLUDE_SP500 below, or environment variable FIG1_INCLUDE_SP500):
    "auto" (default): use the S&P 500 file if it exists and has the RV column;
                      otherwise run stock-only.
    "yes": require the S&P 500 file (error if missing).
    "no":  ignore the S&P 500 file.
  With the S&P 500, the script writes both the full Figure 1
  (all40_stocks_sp500_rv_acf_lags_<L>) and the stock-only version
  (all40_stocks_rv_acf_lags_<L>). Without it, it writes the stock-only version,
  skips the two S&P 500 time-series plots, and omits the S&P 500 row from the
  summary table and ACF CSV. No computation changes between the modes.
"""

import replication_paths as repl_paths  # [REPL-PATH] added
import os
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path

# Publication output: TrueType (Type 42) fonts are embedded in PDF/PS output.
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42


# ============================================================
# User inputs
# ============================================================

# Stock RV data (VOLARE)
stock_file_path = str(repl_paths.VOLARE_CSV)  # [REPL-PATH] was: stock_file_path = r"P:\qra\Rehim\Vol_RR\Stocks\Volare_Data\realized_variance_stocks.csv"

# Selected stocks for the time-series RV plot and summary-statistics table.
# These are intentionally kept separate from the ACF universe below.
stocks = ["AAPL", "CAT", "JPM", "KO", "NVDA"]

# Full 40-stock VOLARE universe used for the ACF plot and ACF cross-sectional summaries.
VOLARE_40_TICKERS = [
    "AAPL", "ADBE", "AMD", "AMGN", "AMZN", "AXP", "BA", "CAT", "CRM", "CSCO",
    "CVX", "DIS", "GE", "GOOGL", "GS", "HD", "HON", "IBM", "JNJ", "JPM",
    "KO", "MCD", "META", "MMM", "MRK", "MSFT", "NFLX", "NKE", "NVDA", "ORCL",
    "PG", "PM", "SHW", "TRV", "TSLA", "UNH", "V", "VZ", "WMT", "XOM",
]
acf_stocks = VOLARE_40_TICKERS
plot_individual_stock_acfs = True  # set False to show only S&P 500 + stock min/max/average

stock_rv_col = "rv5"   # e.g. rv5, rr5, bv5

# S&P 500 benchmark RV data
sp500_file_path = str(repl_paths.SP500_MAIN_CSV)  # [REPL-PATH] was: sp500_file_path = r"P:\qra\Rehim\Vol_RR\Data\data-2025-11-26.csv"
sp500_rv_col = "rv"    # original benchmark realized variance column
# "auto" | "yes" | "no" -- see the module docstring. FIG1_INCLUDE_SP500 overrides it.
INCLUDE_SP500 = os.environ.get("FIG1_INCLUDE_SP500", "auto").strip().lower()

# Output directory
output_dir = repl_paths.FIGURES_DIR / "Figure1"  # [REPL-PATH] was: output_dir = Path(r"P:\qra\Rehim\Vol_RR\Stocks\Output")
output_dir.mkdir(parents=True, exist_ok=True)

# Plot options
smooth_window = 22
save_figures = True
show_figures = True
FIGURE_DPI = 300
FIGURE_FORMATS = ("png", "pdf")   # raster + vector copies of each figure

# ACF options
acf_max_lag = 60   # <-- user-defined maximum lag for ACF plots and CSV export

# Episodes to shade in the S&P 500 plot
# Colors are intentionally light/pastel so the RV line remains visible.
EPISODES = [
    {"label": "GFC",       "start": "2007-12-01", "end": "2009-06-30", "alpha": 0.18, "color": "#f4cccc"},
    {"label": "ESDC",      "start": "2010-01-01", "end": "2013-06-30", "alpha": 0.16, "color": "#d9e2f3"},
    {"label": "COVID",     "start": "2020-02-01", "end": "2020-04-30", "alpha": 0.20, "color": "#fff2cc"},
    {"label": "Inflation", "start": "2021-06-01", "end": "2024-12-31", "alpha": 0.14, "color": "#d9ead3"},
]


# ============================================================
# Helpers
# ============================================================

def save_figure(fig, stem: str) -> list:
    """Save fig as <stem>.<fmt> for each format in FIGURE_FORMATS; return the paths."""
    paths = []
    for fmt in FIGURE_FORMATS:
        path = output_dir / f"{stem}.{fmt}"
        fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
        paths.append(path)
    return paths


def annualized_rv(x: pd.Series) -> pd.Series:
    """Convert realized variance to daily percent realized volatility."""
    return 100.0 * np.sqrt(pd.to_numeric(x, errors="coerce").clip(lower=0.0))


def format_num(x: float) -> str:
    return f"{x:.3f}" if pd.notnull(x) else ""


def build_summary_row(name: str, s: pd.Series) -> dict:
    s = pd.to_numeric(s, errors="coerce").dropna()
    return {
        "Series": name,
        "Average": s.mean(),
        "Median": s.median(),
        "Min": s.min(),
        "Max": s.max(),
        "25th pct.": s.quantile(0.25),
        "75th pct.": s.quantile(0.75),
        "Skewness": s.skew(),
        "Kurtosis": s.kurt() + 3.0,  # report non-excess kurtosis
        "Start": s.index.min().strftime("%Y-%m-%d") if len(s) else "",
        "End": s.index.max().strftime("%Y-%m-%d") if len(s) else "",
    }


def add_episode_shading(ax, series_index, episodes):
    """Shade episodes on a time-series axis and return deduplicated legend items."""
    for ep in episodes:
        start = pd.to_datetime(ep["start"])
        end = pd.to_datetime(ep["end"])
        if end < series_index.min() or start > series_index.max():
            continue
        ax.axvspan(
            start,
            end,
            alpha=ep.get("alpha", 0.15),
            facecolor=ep.get("color", None),
            edgecolor=None,
            label=ep["label"],
        )

    handles, labels = ax.get_legend_handles_labels()
    seen = set()
    uniq_handles = []
    uniq_labels = []
    for h, l in zip(handles, labels):
        if l not in seen:
            uniq_handles.append(h)
            uniq_labels.append(l)
            seen.add(l)
    return uniq_handles, uniq_labels


def compute_acf(series: pd.Series, max_lag: int) -> np.ndarray:
    """
    Compute sample autocorrelation function up to max_lag.
    Returns array of length max_lag + 1, including lag 0 = 1.
    """
    x = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    n = len(x)
    if n <= 1:
        return np.full(max_lag + 1, np.nan)

    x = x - x.mean()
    denom = np.dot(x, x)
    if denom <= 0:
        return np.full(max_lag + 1, np.nan)

    acf_vals = np.empty(max_lag + 1, dtype=float)
    acf_vals[0] = 1.0
    for lag in range(1, max_lag + 1):
        if lag >= n:
            acf_vals[lag] = np.nan
        else:
            acf_vals[lag] = np.dot(x[:-lag], x[lag:]) / denom
    return acf_vals


def acf_band(n: int) -> float:
    """Approximate 95% confidence band for white-noise ACF."""
    return 1.96 / np.sqrt(n) if n > 0 else np.nan


def label_line_end(ax, x_vals, y_vals, label: str, *, x_offset: int = 5, fontsize: int = 8) -> None:
    """Add a compact label at the right end of a plotted line."""
    x_arr = np.asarray(x_vals, dtype=float)
    y_arr = np.asarray(y_vals, dtype=float)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    if not mask.any():
        return
    x_last = x_arr[mask][-1]
    y_last = y_arr[mask][-1]
    ax.annotate(
        label,
        xy=(x_last, y_last),
        xytext=(x_offset, 0),
        textcoords="offset points",
        va="center",
        fontsize=fontsize,
    )


# ============================================================
# Load stock data
# ============================================================

stocks_raw = pd.read_csv(stock_file_path)
stocks_raw["Date"] = pd.to_datetime(stocks_raw["Date"], errors="coerce")

required_stock_cols = {"Date", "symbol", stock_rv_col}
missing_stock_cols = required_stock_cols.difference(stocks_raw.columns)
if missing_stock_cols:
    raise ValueError(f"Stock file is missing required columns: {sorted(missing_stock_cols)}")

plot_stocks = list(dict.fromkeys(stocks))
acf_stocks = list(dict.fromkeys(acf_stocks))
all_needed_stock_symbols = list(dict.fromkeys(plot_stocks + acf_stocks))

stocks_df = stocks_raw.loc[
    stocks_raw["symbol"].isin(all_needed_stock_symbols),
    ["Date", "symbol", stock_rv_col]
].copy()

stocks_df[stock_rv_col] = pd.to_numeric(stocks_df[stock_rv_col], errors="coerce")
stocks_df = stocks_df.dropna(subset=["Date", "symbol", stock_rv_col])
stocks_df["ann_rv"] = annualized_rv(stocks_df[stock_rv_col])

# Pivot selected stocks for the existing time-series RV plots.
stock_plot_df = (
    stocks_df.loc[stocks_df["symbol"].isin(plot_stocks)]
    .pivot_table(index="Date", columns="symbol", values="ann_rv", aggfunc="last")
    .sort_index()
)
stock_plot_df = stock_plot_df[[c for c in plot_stocks if c in stock_plot_df.columns]]
stock_plot_smooth = stock_plot_df.rolling(smooth_window).mean()

# Pivot all 40 stocks for the ACF plot and ACF cross-sectional summaries.
acf_stock_plot_df = (
    stocks_df.loc[stocks_df["symbol"].isin(acf_stocks)]
    .pivot_table(index="Date", columns="symbol", values="ann_rv", aggfunc="last")
    .sort_index()
)
acf_stock_plot_df = acf_stock_plot_df[[c for c in acf_stocks if c in acf_stock_plot_df.columns]]
missing_acf_stocks = [s for s in acf_stocks if s not in acf_stock_plot_df.columns]
if missing_acf_stocks:
    print(f"Warning: {len(missing_acf_stocks)} requested ACF stocks were not found or had no valid RV data: {missing_acf_stocks}")
if acf_stock_plot_df.empty:
    raise ValueError("No valid stock RV series are available for the ACF plot.")


# ============================================================
# Load S&P 500 benchmark data
# ============================================================

if INCLUDE_SP500 not in {"auto", "yes", "no"}:
    raise ValueError(f"INCLUDE_SP500 must be 'auto', 'yes' or 'no', not {INCLUDE_SP500!r}")

HAVE_SP500 = False
if INCLUDE_SP500 != "no":
    if Path(sp500_file_path).is_file():
        HAVE_SP500 = True
    elif INCLUDE_SP500 == "yes":
        raise FileNotFoundError(f"INCLUDE_SP500='yes' but the S&P 500 file was not found: {sp500_file_path}")
    else:
        print(f"S&P 500 file not found ({sp500_file_path}); producing stock-only outputs.")

sp500_series = None
if HAVE_SP500:
    sp500_df = pd.read_csv(sp500_file_path)
    sp500_df["Date"] = pd.to_datetime(sp500_df["Date"], errors="coerce")

    if sp500_rv_col not in sp500_df.columns:
        raise ValueError(f"Column '{sp500_rv_col}' not found in {sp500_file_path}")

    sp500_df = sp500_df[["Date", sp500_rv_col]].copy()
    sp500_df[sp500_rv_col] = pd.to_numeric(sp500_df[sp500_rv_col], errors="coerce")
    sp500_df = sp500_df.dropna(subset=["Date", sp500_rv_col]).sort_values("Date")

    sp500_df["ann_rv"] = annualized_rv(sp500_df[sp500_rv_col])
    sp500_series = sp500_df.set_index("Date")["ann_rv"]
    sp500_smooth = sp500_series.rolling(smooth_window).mean()


# ============================================================
# Plots
# ============================================================

# 1. Raw stock RV plot
fig1 = plt.figure(figsize=(12, 6))
for s in stocks:
    if s in stock_plot_df.columns:
        plt.plot(stock_plot_df.index, stock_plot_df[s], label=s, linewidth=1.2)
plt.title("Daily Realized Volatility for Selected Stocks")
plt.xlabel("Date")
plt.ylabel("RV (%)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

if save_figures:
    save_figure(fig1, "stocks_rv_raw")

# 2. Smoothed stock RV plot
fig2 = plt.figure(figsize=(12, 6))
for s in stocks:
    if s in stock_plot_smooth.columns:
        plt.plot(stock_plot_smooth.index, stock_plot_smooth[s], label=s, linewidth=1.5)
plt.title(f"{smooth_window}-Day Smoothed Realized Volatility for Selected Stocks")
plt.xlabel("Date")
plt.ylabel("RV (%)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

if save_figures:
    save_figure(fig2, f"stocks_rv_smoothed_{smooth_window}d")

if HAVE_SP500:
    # 3. S&P 500 RV plot with shaded episodes
    fig3, ax = plt.subplots(figsize=(12, 6))
    ax.plot(sp500_series.index, sp500_series.values, linewidth=1.2, label="S&P 500 RV")
    uniq_handles, uniq_labels = add_episode_shading(ax, sp500_series.index, EPISODES)

    ax.set_title("S&P 500 Daily Realized Volatility")
    ax.set_xlabel("Date")
    ax.set_ylabel("RV (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(uniq_handles, uniq_labels, loc="upper right", ncol=2, frameon=True)
    fig3.tight_layout()

    if save_figures:
        save_figure(fig3, "sp500_rv_raw_shaded_episodes")

    # 4. Smoothed S&P 500 RV plot with shaded episodes
    fig4, ax = plt.subplots(figsize=(12, 6))
    ax.plot(sp500_smooth.index, sp500_smooth.values, linewidth=1.5, label=f"S&P 500 RV ({smooth_window}D MA)")
    uniq_handles, uniq_labels = add_episode_shading(ax, sp500_series.index, EPISODES)

    ax.set_title(f"S&P 500 {smooth_window}-Day Smoothed Realized Volatility")
    ax.set_xlabel("Date")
    ax.set_ylabel("RV (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(uniq_handles, uniq_labels, loc="upper right", ncol=2, frameon=True)
    fig4.tight_layout()

    if save_figures:
        save_figure(fig4, f"sp500_rv_smoothed_{smooth_window}d_shaded_episodes")


# ============================================================
# ACF computation and plot
# ============================================================

acf_rows = []
lags = np.arange(acf_max_lag + 1)

stock_ns = []
stock_acf_dict = {}

# 40 individual stock ACFs (computed once; drawn in both figure versions below).
for s in acf_stock_plot_df.columns:
    ser = acf_stock_plot_df[s].dropna()
    n = len(ser)
    stock_ns.append(n)
    vals = compute_acf(ser, acf_max_lag)
    stock_acf_dict[s] = vals
    for lag, val in enumerate(vals):
        acf_rows.append({
            "Series": s,
            "Group": "Stock",
            "Lag": lag,
            "ACF": val,
            "N": n,
        })

# Cross-sectional stock ACF summaries at each lag.
stock_acf_wide = pd.DataFrame(stock_acf_dict, index=lags)
stock_acf_min = stock_acf_wide.min(axis=1, skipna=True)
stock_acf_max = stock_acf_wide.max(axis=1, skipna=True)
stock_acf_mean = stock_acf_wide.mean(axis=1, skipna=True)
stock_acf_min_symbol = stock_acf_wide.idxmin(axis=1, skipna=True)
stock_acf_max_symbol = stock_acf_wide.idxmax(axis=1, skipna=True)

acf_summary_df = pd.DataFrame({
    "Lag": lags,
    "Stock_ACF_Min": stock_acf_min.values,
    "Stock_ACF_Min_Symbol": stock_acf_min_symbol.values,
    "Stock_ACF_Max": stock_acf_max.values,
    "Stock_ACF_Max_Symbol": stock_acf_max_symbol.values,
    "Stock_ACF_Average": stock_acf_mean.values,
    "N_Stocks": int(stock_acf_wide.shape[1]),
})

# S&P 500 ACF (only when the S&P 500 data are available).
sp500_acf = None
sp500_n = None
if HAVE_SP500:
    sp500_acf = compute_acf(sp500_series.dropna(), acf_max_lag)
    sp500_n = len(sp500_series.dropna())
    for lag, val in enumerate(sp500_acf):
        acf_rows.append({
            "Series": "S&P 500",
            "Group": "S&P 500",
            "Lag": lag,
            "ACF": val,
            "N": sp500_n,
        })


def draw_acf_figure(include_sp500: bool):
    """Draw the combined ACF figure, with or without the S&P 500 line."""
    fig, ax = plt.subplots(figsize=(12, 6))
    series_ns = list(stock_ns)

    # Individual stock ACFs are plotted lightly to show the full cross-section
    # without making the figure unreadable.
    if plot_individual_stock_acfs:
        for i, s in enumerate(stock_acf_wide.columns):
            ax.plot(
                lags,
                stock_acf_wide[s].values,
                linewidth=0.7,
                alpha=0.25,
                color="tab:gray",
                label="Individual stocks" if i == 0 else "_nolegend_",
            )

    ax.plot(lags, stock_acf_min.values, linewidth=2.2, linestyle="--", label="40-stock minimum")
    ax.plot(lags, stock_acf_max.values, linewidth=2.2, linestyle="--", label="40-stock maximum")
    ax.plot(lags, stock_acf_mean.values, linewidth=2.4, linestyle="-", label="40-stock average")

    if include_sp500:
        series_ns.append(sp500_n)
        ax.plot(lags, sp500_acf, linewidth=2.6, marker="o", markersize=3, label="S&P 500")

    # Add right-edge labels so the highlighted objects are identified even outside the legend.
    ax.set_xlim(0, acf_max_lag + 8)
    if include_sp500:
        label_line_end(ax, lags, sp500_acf, "S&P 500")
    label_line_end(ax, lags, stock_acf_max.values, "40-stock max")
    label_line_end(ax, lags, stock_acf_mean.values, "40-stock avg")
    label_line_end(ax, lags, stock_acf_min.values, "40-stock min")

    common_band = acf_band(min(series_ns))
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.axhline(common_band, color="gray", linestyle="--", linewidth=1.0, label="95% band")
    ax.axhline(-common_band, color="gray", linestyle="--", linewidth=1.0)

    who = "40 Stocks and S&P 500" if include_sp500 else "40 Stocks"
    ax.set_title(f"Autocorrelation Functions of Daily Realized Volatility: {who} (lags 0--{acf_max_lag})")
    ax.set_xlabel("Lag")
    ax.set_ylabel("ACF")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", ncol=2, frameon=True)
    fig.tight_layout()
    return fig


acf_fig_stem_sp500 = f"all40_stocks_sp500_rv_acf_lags_{acf_max_lag}"
acf_fig_stem_stocks = f"all40_stocks_rv_acf_lags_{acf_max_lag}"

if HAVE_SP500:
    fig5 = draw_acf_figure(include_sp500=True)
    if save_figures:
        save_figure(fig5, acf_fig_stem_sp500)

fig6 = draw_acf_figure(include_sp500=False)
if save_figures:
    save_figure(fig6, acf_fig_stem_stocks)

if show_figures:
    plt.show()
else:
    plt.close("all")


# ============================================================
# Summary statistics table
# ============================================================

summary_rows = []

# Stocks
for s in stocks:
    if s in stock_plot_df.columns:
        summary_rows.append(build_summary_row(s, stock_plot_df[s].dropna()))

# S&P 500
if HAVE_SP500:
    summary_rows.append(build_summary_row("S&P 500", sp500_series.dropna()))

summary_df = pd.DataFrame(summary_rows)

# Save CSV version too
summary_df.to_csv(output_dir / "rv_summary_statistics.csv", index=False)

# Save an auxiliary sample-period file
sample_periods = summary_df[["Series", "Start", "End"]].copy()
sample_periods.to_csv(output_dir / "rv_sample_periods.csv", index=False)

# Save ACF values and cross-sectional summaries
acf_df = pd.DataFrame(acf_rows)
acf_df.to_csv(output_dir / f"rv_acf_values_lags_{acf_max_lag}.csv", index=False)
acf_summary_df.to_csv(output_dir / f"rv_acf_stock_cross_section_summary_lags_{acf_max_lag}.csv", index=False)

# Build LaTeX table with sample-period note
latex_df = summary_df.copy()
for col in ["Average", "Median", "Min", "Max", "25th pct.", "75th pct.", "Skewness", "Kurtosis"]:
    latex_df[col] = latex_df[col].map(format_num)

sample_period_note = "; ".join(
    f"{row['Series']}: {row['Start']} to {row['End']}"
    for _, row in summary_df[["Series", "Start", "End"]].iterrows()
)

col_labels = ["Series", "Average", "Median", "Min", "Max", "25th pct.", "75th pct.", "Skewness", "Kurtosis"]
col_format = "l" + "r" * (len(col_labels) - 1)

lines = []
lines.append(r"\begin{table}[!htbp]")
lines.append(r"\centering")
if HAVE_SP500:
    lines.append(r"\caption{Summary statistics for annualized realized volatility series, computed as $100\sqrt{RV}$. For individual equities, $RV$ is based on the selected stock measure (default: $rv5$); for the benchmark market series, $RV$ is based on the original S\&P 500 realized-variance series (default: $rv$).}")
else:
    lines.append(r"\caption{Summary statistics for annualized realized volatility series, computed as $100\sqrt{RV}$. $RV$ is based on the selected stock measure (default: $rv5$).}")
lines.append(r"\label{tab:rv_summary_stats_stocks_sp500}")
lines.append(r"\begin{threeparttable}")
lines.append(r"\scriptsize")
lines.append(rf"\begin{{tabular}}{{{col_format}}}")
lines.append(r"\toprule")
lines.append(" & ".join(col_labels) + r" \\")
lines.append(r"\midrule")

for _, row in latex_df[col_labels].iterrows():
    lines.append(" & ".join(str(row[c]) for c in col_labels) + r" \\")

lines.append(r"\bottomrule")
lines.append(r"\end{tabular}")
lines.append(r"\begin{tablenotes}[flushleft]")
lines.append(r"\footnotesize")
lines.append(r"\item \emph{Notes:} Kurtosis is reported in non-excess form. Sample periods are as follows: " + sample_period_note.replace("&", r"\&") + ".")
lines.append(r"\end{tablenotes}")
lines.append(r"\end{threeparttable}")
lines.append(r"\end{table}")

latex_table = "\n".join(lines)

latex_path = output_dir / "rv_summary_statistics.tex"
latex_path.write_text(latex_table, encoding="utf-8")

fmts = "/".join(FIGURE_FORMATS)
print(f"S&P 500 included: {HAVE_SP500} (INCLUDE_SP500={INCLUDE_SP500!r})")
print(f"Saved stock raw plot to: {output_dir / 'stocks_rv_raw'}.{{{fmts}}}")
print(f"Saved stock smoothed plot to: {output_dir / f'stocks_rv_smoothed_{smooth_window}d'}.{{{fmts}}}")
if HAVE_SP500:
    print(f"Saved S&P 500 RV plot with colored shaded episodes to: {output_dir / 'sp500_rv_raw_shaded_episodes'}.{{{fmts}}}")
    print(f"Saved smoothed S&P 500 RV plot with colored shaded episodes to: {output_dir / f'sp500_rv_smoothed_{smooth_window}d_shaded_episodes'}.{{{fmts}}}")
    print(f"Saved Figure 1 (40 stocks and S&P 500 ACF) to: {output_dir / acf_fig_stem_sp500}.{{{fmts}}}")
print(f"Saved stock-only ACF figure (40 stocks) to: {output_dir / acf_fig_stem_stocks}.{{{fmts}}}")
print(f"Saved ACF CSV to: {output_dir / f'rv_acf_values_lags_{acf_max_lag}.csv'}")
print(f"Saved stock ACF cross-sectional summary CSV to: {output_dir / f'rv_acf_stock_cross_section_summary_lags_{acf_max_lag}.csv'}")
print(f"Saved summary statistics CSV to: {output_dir / 'rv_summary_statistics.csv'}")
print(f"Saved sample periods CSV to: {output_dir / 'rv_sample_periods.csv'}")
print(f"Saved LaTeX summary table to: {latex_path}")
