# -*- coding: utf-8 -*-
"""
Check whether the model forecasts for one realized measure are complete.

Used by run_replication.bat / run_replication.sh to decide whether the model
runs (Step 2 for rv5, Step 4 for rk) can be skipped. It does not run or change
any model. It finds the forecast files exactly as stocks_40_cross_sectional.py
does (same folders, file-name rules and ticker list), so "complete" means
"the table script will find every cell".

A cell (model x ticker x window x horizon) is complete when
  * its *_daily.csv file is found,
  * the file has forecasts, and its dates run from 2020 to at least
    2025-11-01 (first forecast year 2020, data end 2025-11-25), and
  * <MODEL>/<TICKER>/input_data/merge_provenance.json, if present, says the
    model was run on the requested measure (rv5 or rk).

Windows checked: rv5 -> expanding and rolling; rk -> rolling (Tables A3, A4).
Horizons: h1, h5, h22. Models: the 10 models of the paper. Tickers: the 40
VOLARE stocks (stock_batch_settings.SELECTED_TICKERS).

Usage (run from the scripts folder):
    python check_forecasts.py rv5                 check Results-X
    python check_forecasts.py rk                  check Results-X-rk
    python check_forecasts.py rk --settings       check that the 10 model scripts
                                                  are set up for an rk run
    python check_forecasts.py rv5 --backup        rename the existing forecast
                                                  folder (for a forced rerun)
The forecast folder is <root>/results/forecasts/Results-X (rv5) or
Results-X-rk (rk); --dir overrides it.

Exit codes: 0 complete / settings OK / backup done, 1 partial, 2 no
forecasts at all, 4 model settings do not match the measure, 3 other error.
A per-cell report is written to <forecast folder>/_forecast_check_<measure>.csv.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Model script, output folder (as in stocks_40_cross_sectional.MODEL_SPECS),
# and the environment variable that selects tickers for that script.
MODEL_SCRIPTS = {
    "HAR": ("HAR.py", "HAR_STOCK_SYMBOLS"),
    "THAR": ("THAR.py", "THAR_STOCK_SYMBOLS"),
    "STHAR": ("STHAR.py", "STHAR_STOCK_SYMBOLS"),
    "MSHAR": ("MSHAR.py", "MSHAR_STOCK_SYMBOLS"),
    "ARFIMA": ("ARFIMA.py", "ARFIMA_STOCK_SYMBOLS"),
    "XGB": ("XGBOOST.py", "XGBOOST_STOCK_SYMBOLS"),
    "DNN": ("MLP.py", "DNN_STOCK_SYMBOLS"),
    "LSTM": ("LSTM.py", "LSTM_STOCK_SYMBOLS"),
    "LSTM-A": ("LSTM_ATTN.py", "LSTM_ATTN_STOCK_SYMBOLS"),
    "GRU-A": ("GRU.py", "GRU_STOCK_SYMBOLS"),
}
WINDOWS = {"rv5": ["expanding", "rolling"], "rk": ["rolling"]}
HORIZONS = ["h1", "h5", "h22"]
FIRST_YEAR = 2020
LAST_DATE_MIN = "2025-11-01"


def default_dir(measure: str) -> Path:
    import replication_paths as rp
    return rp.FORECASTS_DIR / ("Results-X" if measure == "rv5" else "Results-X-rk")


# ---------------------------------------------------------------------------
# Settings check (reads the model scripts as text; changes nothing)
# ---------------------------------------------------------------------------
def read_settings(script: Path):
    text = script.read_text(encoding="utf-8", errors="replace")
    target = re.search(r'^[ \t]*(?:TAQ_TARGET_RV_COL|TAQ_RV_COL)\s*=\s*["\'](\w+)["\']', text, re.M)
    windows = re.search(r'^[ \t]*WINDOW_TYPES\s*=\s*([\(\[][^\n#]*[\)\]])', text, re.M)
    win = re.findall(r'["\'](\w+)["\']', windows.group(1)) if windows else []
    tline = text[:target.start()].count("\n") + 1 if target else None
    wline = text[:windows.start()].count("\n") + 1 if windows else None
    return (target.group(1) if target else None), win, tline, wline


def check_settings(measure: str) -> int:
    import stock_batch_settings as sb
    bad = []
    if sb.STOCK_SOURCE != "VOLARE":
        bad.append(f"stock_batch_settings.py: STOCK_SOURCE is {sb.STOCK_SOURCE!r}, must be 'VOLARE'")
    if sb.SELECTED_TICKERS is not None:
        bad.append("stock_batch_settings.py: SELECTED_TICKERS must be None (all 40 stocks)")
    need_win = set(WINDOWS[measure])
    for model, (script, _) in MODEL_SCRIPTS.items():
        target, win, tline, wline = read_settings(HERE / script)
        if target != measure:
            bad.append(f"{script} line {tline}: target is {target!r}, must be {measure!r}")
        if set(win) != need_win:
            want = '("expanding", "rolling")' if measure == "rv5" else '("rolling",)'
            bad.append(f"{script} line {wline}: WINDOW_TYPES is {tuple(win)}, must be {want}")
    if bad:
        print(f"[SETTINGS] The model scripts are not set up for the {measure} run:")
        for b in bad:
            print("   ", b)
        print("    Edit these lines (README, Section 6) and run again.")
        return 4
    print(f"[SETTINGS] All 10 model scripts are set up for the {measure} run.")
    return 0


# ---------------------------------------------------------------------------
# Forecast check
# ---------------------------------------------------------------------------
def check_forecasts(measure: str, root: Path) -> int:
    import pandas as pd
    import stock_batch_settings as sb
    import stocks_40_cross_sectional as cs

    tickers = sb.selected_tickers()
    rows = []
    for model in cs.MODEL_ORDER:
        spec = cs.MODEL_SPECS[model]
        for ticker in tickers:
            folder = cs.find_model_stock_folder(root, spec["folders"], ticker) if root.exists() else None
            prov_measure = None
            if folder is not None:
                prov = folder / "input_data" / "merge_provenance.json"
                if prov.exists():
                    try:
                        prov_measure = json.loads(prov.read_text(encoding="utf-8")).get("target_rv_col")
                    except Exception:
                        prov_measure = "unreadable"
            for window in WINDOWS[measure]:
                for horizon in HORIZONS:
                    row = {"model": model, "ticker": ticker, "window": window, "horizon": horizon,
                           "status": "missing", "detail": "", "file": ""}
                    rows.append(row)
                    if folder is None:
                        row["detail"] = "no model/ticker folder"
                        continue
                    if prov_measure not in (None, measure):
                        row["status"] = "wrong_measure"
                        row["detail"] = f"input_data/merge_provenance.json says target {prov_measure}"
                        continue
                    files = []
                    for d in cs.search_dirs_for_cell(folder, window, cs.RETRAIN_FREQ, horizon):
                        files.extend(p for p in d.rglob("*.csv") if p.is_file())
                    files = list(dict.fromkeys(files))
                    cands = [f for f in files if cs.candidate_match(
                        f, model_label=model, kind="daily", spec=spec, window=window,
                        retrain_freq=cs.RETRAIN_FREQ, horizon=horizon, har_variant=cs.HAR_VARIANT,
                        predictor_set_mode=cs.PREDICTOR_SET_MODE, target_transform=cs.TARGET_TRANSFORM,
                        strict=True)] or [f for f in files if cs.candidate_match(
                        f, model_label=model, kind="daily", spec=spec, window=window,
                        retrain_freq=cs.RETRAIN_FREQ, horizon=horizon, har_variant=cs.HAR_VARIANT,
                        predictor_set_mode=cs.PREDICTOR_SET_MODE, target_transform=cs.TARGET_TRANSFORM,
                        strict=False)]
                    if not cands:
                        row["detail"] = "no daily forecast file"
                        continue
                    best = sorted(cands, key=lambda p: cs.score_candidate(
                        p, kind="daily", window=window, retrain_freq=cs.RETRAIN_FREQ, horizon=horizon,
                        har_variant=cs.HAR_VARIANT, predictor_set_mode=cs.PREDICTOR_SET_MODE,
                        target_transform=cs.TARGET_TRANSFORM), reverse=True)[0]
                    row["file"] = str(best)
                    try:
                        head = pd.read_csv(best, nrows=0).columns
                        dcol = next((c for c in head if str(c).lower() in {"date", "forecast_date", "target_date"}), head[0])
                        dates = pd.to_datetime(pd.read_csv(best, usecols=[dcol])[dcol], errors="coerce").dropna()
                    except Exception as exc:
                        row["status"], row["detail"] = "unreadable", f"{type(exc).__name__}: {exc}"
                        continue
                    if dates.empty:
                        row["status"], row["detail"] = "empty", "file has no forecasts"
                        continue
                    first, last = dates.min(), dates.max()
                    row["detail"] = f"{first.date()} to {last.date()}, {len(dates)} rows"
                    if first.year > FIRST_YEAR or last < pd.Timestamp(LAST_DATE_MIN):
                        row["status"] = "short"
                        continue
                    row["status"] = "ok"

    report = pd.DataFrame(rows)
    n_all, n_ok = len(report), int(report["status"].eq("ok").sum())
    if root.exists():
        report.to_csv(root / f"_forecast_check_{measure}.csv", index=False)
    print(f"[CHECK] {measure} forecasts in {root}: {n_ok} of {n_all} cells complete "
          f"({len(cs.MODEL_ORDER)} models x {len(tickers)} tickers x {len(WINDOWS[measure])} window(s) x 3 horizons).")
    if n_ok == n_all:
        return 0
    if n_ok == 0 and not report["status"].isin(["short", "empty", "wrong_measure", "unreadable"]).any():
        print("[CHECK] No forecasts found.")
        return 2

    bad = report[report["status"] != "ok"]
    print("[CHECK] Incomplete. Counts by status:", bad["status"].value_counts().to_dict())
    print("[CHECK] Incomplete cells by model (tickers):")
    for model, g in bad.groupby("model", sort=False):
        print(f"    {model:7s} {g['ticker'].nunique():2d} ticker(s): {', '.join(sorted(g['ticker'].unique()))}")
    for st in ["wrong_measure", "short", "empty", "unreadable"]:
        ex = bad[bad["status"] == st].head(3)
        for _, r in ex.iterrows():
            print(f"    e.g. {st}: {r['model']} {r['ticker']} {r['window']} {r['horizon']}: {r['detail']}")
    print(f"[CHECK] Full list: {root / f'_forecast_check_{measure}.csv'}")
    print("[CHECK] To rerun only these cells: first move these model/ticker folders out of the way")
    print("        (the ML scripts skip a ticker whose folder already has a master summary):")
    win = os.name == "nt"
    for model, g in bad.groupby("model", sort=False):
        for t in sorted(g["ticker"].unique()):
            folder = cs.find_model_stock_folder(root, cs.MODEL_SPECS[model]["folders"], t)
            if folder is not None:
                print(f"          {folder}")
    print("        then run, from the scripts folder:")
    for model, g in bad.groupby("model", sort=False):
        script, env = MODEL_SCRIPTS[model]
        tick = ",".join(sorted(g["ticker"].unique()))
        if win:
            print(f"          set {env}={tick}")
            print(f"          python {script}")
            print(f"          set {env}=")
        else:
            print(f"          {env}={tick} python {script}")
    print("        Or rerun everything for this measure with the force option (see README, Section 6).")
    return 1


def backup(root: Path) -> int:
    if not root.exists():
        print(f"[BACKUP] Nothing to move: {root} does not exist.")
        return 0
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = root.with_name(f"{root.name}_backup_{stamp}")
    root.rename(dest)
    print(f"[BACKUP] Moved existing forecasts to {dest}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("measure", choices=["rv5", "rk"])
    ap.add_argument("--dir", type=Path, default=None, help="forecast folder (default: Results-X or Results-X-rk)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--settings", action="store_true", help="check the model script settings instead")
    g.add_argument("--backup", action="store_true", help="rename the forecast folder to <name>_backup_<time>")
    a = ap.parse_args()
    root = a.dir or default_dir(a.measure)
    # The table script reads the forecast folder from VOL_RR_FORECAST_DIR (or the default).
    os.environ["VOL_RR_FORECAST_DIR"] = str(root)
    if a.settings:
        return check_settings(a.measure)
    if a.backup:
        return backup(root)
    return check_forecasts(a.measure, root)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:  # keep the batch file's logic simple: 3 = error
        print(f"[ERROR] {type(exc).__name__}: {exc}")
        sys.exit(3)
