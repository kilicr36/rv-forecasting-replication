# -*- coding: utf-8 -*-
"""
Read-only diagnostic for the cells where the aligned common sample shrinks
(for example CSCO rolling h1: 1,228 aligned days instead of 1,480).

For each flagged ticker/window/horizon cell, it loads every model's daily file
(paths from stock40_file_availability_report.csv) and computes the daily losses
with the same function the postprocess uses (infer_or_compute_daily_losses from
stocks_40_cross_sectional.py). Then it counts, per model and test year, the days
with a usable (non-NaN) loss. The model whose count falls short in a year is
the one that removes that year from the aligned sample.

Usage: put this file next to stocks_40_cross_sectional.py and stock_batch_settings.py,
then run
    python check_aligned_gaps.py <availability_report.csv> <common_support.csv> [out.csv]
It writes nothing except the optional output CSV.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stocks_40_cross_sectional import infer_or_compute_daily_losses  # noqa: E402

FULL_N = 1480  # aligned N in the regular cells (2020-01-02 to 2025-11-25)


def main() -> None:
    avail = pd.read_csv(sys.argv[1])
    support = pd.read_csv(sys.argv[2])
    out_csv = sys.argv[3] if len(sys.argv) > 3 else None

    s = support[support["metric"] == "MSFE"]
    cells = s.loc[s["nobs_aligned_daily"] < FULL_N, ["ticker", "window", "horizon", "nobs_aligned_daily"]]
    rows = []
    for _, cell in cells.iterrows():
        sub = avail[(avail["ticker"] == cell.ticker) & (avail["window"] == cell.window) & (avail["horizon"] == cell.horizon)]
        for _, r in sub.iterrows():
            p = Path(str(r["daily_path"]))
            if not p.exists():
                rows.append(dict(ticker=cell.ticker, window=cell.window, horizon=cell.horizon, model=r["model"], year="file missing"))
                continue
            d = infer_or_compute_daily_losses(pd.read_csv(p))
            d = d[(d["Date"] >= "2020-01-01") & (d["Date"] <= "2025-11-25")]
            for year, g in d.groupby(d["Date"].dt.year):
                rows.append(dict(
                    ticker=cell.ticker, window=cell.window, horizon=cell.horizon, model=r["model"], year=int(year),
                    n_rows=len(g),
                    n_nan_yhat=int(g["y_hat"].isna().sum()) if "y_hat" in g else None,
                    n_ok_se=int(g["se"].notna().sum()) if "se" in g else None,
                    n_ok_ae=int(g["ae"].notna().sum()) if "ae" in g else None,
                    n_ok_qlike=int(g["qlike"].notna().sum()) if "qlike" in g else None,
                ))
    res = pd.DataFrame(rows)
    if out_csv:
        res.to_csv(out_csv, index=False)

    # Print only the model-years that fall short of the best model in that cell-year.
    ok = res[res["year"].apply(lambda y: isinstance(y, int))].copy()
    # A model with no rows at all in a year counts as 0 usable days.
    keys = ["ticker", "window", "horizon"]
    full = ok[keys + ["model"]].drop_duplicates().merge(ok[keys + ["year"]].drop_duplicates(), on=keys)
    ok = full.merge(ok, on=keys + ["model", "year"], how="left").fillna({"n_rows": 0, "n_ok_se": 0})
    ok["best"] = ok.groupby(["ticker", "window", "horizon", "year"])["n_ok_se"].transform("max")
    # A shortfall of a day or two is a holiday/data-date difference; whole-year gaps are what shrink N.
    short = ok[ok["n_ok_se"] <= ok["best"] - 5]
    pd.set_option("display.width", 200)
    print("Model-years with fewer usable daily losses than the other models in the cell:")
    print(short.to_string(index=False) if not short.empty else "  none")
    missing = res[res["year"] == "file missing"]
    if not missing.empty:
        print("\nDaily files not found:")
        print(missing[["ticker", "window", "horizon", "model"]].to_string(index=False))


if __name__ == "__main__":
    main()
