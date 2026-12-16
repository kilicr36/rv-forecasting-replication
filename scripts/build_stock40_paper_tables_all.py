# -*- coding: utf-8 -*-
"""
Build manuscript Tables 10 and 11 (5-minute RV, "rv5") and appendix Tables
A3 and A4 (realized kernel, "rk") from the outputs of
stocks_40_cross_sectional.py.

This is a stand-alone post-processing step. It does not run or change any
model or evaluation script. It only reads the LaTeX tables that
stocks_40_cross_sectional.py already wrote and re-arranges them:

    Table 10 / A3  = MSHAR/ARFIMA rows of table cs6 (Panels A-C)
                     + BEST_ML rows of table cs5 (Panels D-E),
                     for each window and loss function.
    Table 11 / A4  = table cs4 (rolling window, MSFE loss) as written by the
                     script, with the DNN row relabelled MLP.
    Companions     = the same cs4 table for every other window and loss
                     (expanding/rolling x MSFE/MAE/QLIKE) that has results.

Inputs (read from <RESULTS_ROOT>/_stock40_cross_sectional_tables):
    master_stock40_cross_sectional_tables.tex          (used if present), or
    table_cs4_loss_ratios_*.tex, table_cs5_dm_ml_vs_best_econ_*.tex,
    table_cs6_mshar_arfima_horizon_summary_*.tex         (per-table files)

Outputs (written to the same folder unless --out is given):
    rv5 run:  paper_table10_stock40_compact.tex
              paper_table11_cs4_ratios_rolling_msfe.tex
    rk run:   paper_tableA3_stock40_compact_rk.tex
              paper_tableA4_cs4_ratios_rolling_msfe_rk.tex
    plus, for each other window/loss with results:
              paper_table11_cs4_ratios_<window>_<loss>.tex      (rv5)
              paper_tableA4_cs4_ratios_<window>_<loss>_rk.tex   (rk)
A window or loss with no results is skipped with a message.

Usage (Windows example):
    python build_stock40_paper_tables.py ^
        P:\\qra\\Rehim\\Vol_RR\\replication\\results\\forecasts\\Results-X
    python build_stock40_paper_tables.py ^
        P:\\qra\\Rehim\\Vol_RR\\replication\\results\\forecasts\\Results-X-rk

The measure (rv5 or rk) is taken from the folder name (a name ending in
"-rk" or "_rk" means realized kernel); override it with --measure.
The argument may also point directly at the _stock40_cross_sectional_tables
folder or at a master_stock40_cross_sectional_tables.tex file.

Use --overleaf-labels to give the tables the labels used in the reorganized
Overleaf project (tab:stock40_compact_mshar_arfima_dm, etc.).

Requires Python 3.8+ and the standard library only.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

TABLES_SUBDIR = "_stock40_cross_sectional_tables"
MASTER_NAME = "master_stock40_cross_sectional_tables.tex"
PER_TABLE_GLOBS = (
    "table_cs4_loss_ratios_*.tex",
    "table_cs5_dm_ml_vs_best_econ_*.tex",
    "table_cs6_mshar_arfima_horizon_summary_*.tex",
)

WINDOWS = [("expanding", "Expanding"), ("rolling", "Rolling 5-year")]
METRICS = ["MSFE", "MAE", "QLIKE"]
HORIZONS = ["1", "5", "22"]

# Labels of the inputs, as written by stocks_40_cross_sectional.py.
CS4_LABEL = "tab:stock40_cs4_ratios_{window}_{metric}"
CS5_LABEL = "tab:stock40_cs5_dm_{window}_{metric}"
CS6_LABEL = "tab:stock40_cs6_mshar_arfima_{window}_{metric}"

# Model relabelling used in the manuscript.
MODEL_RENAME = {"DNN": "MLP"}

# --------------------------------------------------------------------------
# Text of the paper tables
# --------------------------------------------------------------------------
TABLE10_NOTES = (
    r"Panels A--C report MSHAR / ARFIMA. Panels A and B report percentages; "
    r"Panel C reports median cross-sectional ranks, where lower ranks indicate "
    r"lower loss. Panels D and E use the BEST ML row from the cross-sectional DM "
    r"summaries. Each DM cell reports lower average loss / DM rejection in favor "
    r"of BEST ML / DM rejection in favor of the indicated benchmark, in percent. "
    r"The best econometric benchmark is selected separately for each stock, "
    r"window, horizon, and loss function from HAR, THAR, STHAR, MSHAR, and "
    r"ARFIMA. Because BEST ML and the best econometric benchmark are selected "
    r"using the same out-of-sample loss realizations, the significance "
    r"comparisons in Panels D and E are descriptive and are not adjusted for "
    r"model selection. Formal multiple-model inference is therefore based on the "
    r"Model Confidence Set results. The cross-sectional stock summary is based "
    r"on the 40 individual VOLARE stocks and excludes the S\&P 500 from the "
    r"denominators."
)

TABLEA3_NOTES = (
    r"The table reports the stock-level robustness exercise in which realized "
    r"volatility is measured using the realized-kernel measure rather than the "
    r"baseline 5-minute realized-variance measure. Panels A--C report results "
    r"for MSHAR / ARFIMA. Panels A and B report percentages; Panel C reports "
    r"median cross-sectional ranks, where lower ranks indicate lower loss. "
    r"Panels D and E summarize Diebold--Mariano (DM) comparisons involving the "
    r"best-performing ML model (BEST ML). Each cell reports, in percent, lower "
    r"average loss / DM rejection in favor of BEST ML / DM rejection in favor of "
    r"the indicated benchmark. The best econometric benchmark is selected "
    r"separately for each stock, window, horizon, and loss function from HAR, "
    r"THAR, STHAR, MSHAR, and ARFIMA. Because BEST ML and the best econometric "
    r"benchmark are selected using the same out-of-sample loss realizations, "
    r"comparisons involving selected-best models are descriptive and the "
    r"associated DM tests are not adjusted for model selection. Formal "
    r"multiple-model inference is therefore based on the Model Confidence Set "
    r"results. The cross-sectional summary is based on the 40 individual VOLARE "
    r"stocks and excludes the S\&P 500 from the denominators."
)

# measure -> settings for the compact table (Table 10 / A3)
COMPACT_SPEC = {
    "rv5": dict(
        filename="paper_table10_stock40_compact.tex",
        header=[
            "% Table 10 updated from the 2026-12-07 rerun (18 candidate predictors; MSHAR fit fix).",
            r"% Requires \usepackage{booktabs,multirow}.",
        ],
        size=r"\small",
        caption="Compact cross-sectional stock-level summary",
        label="tab:stock40_compact",
        overleaf_label="tab:stock40_compact_mshar_arfima_dm",
        notes=TABLE10_NOTES,
    ),
    "rk": dict(
        filename="paper_tableA3_stock40_compact_rk.tex",
        header=[
            "% Table A3 (realized-kernel robustness), built by build_stock40_paper_tables.py.",
            r"% Requires \usepackage{booktabs,multirow}.",
        ],
        size=r"\small",
        caption="Compact cross-sectional stock-level summary: realized-kernel robustness",
        label="tab:stock40_compact_rk",
        overleaf_label="tab:stock40_compact_rk_mshar_arfima_dm",
        notes=TABLEA3_NOTES,
    ),
}

# measure -> settings for the loss-ratio table (Table 11 / A4)
RATIO_SPEC = {
    "rv5": dict(
        filename="paper_table11_cs4_ratios_rolling_msfe.tex",
        header=[
            "% Table 11 updated from the 2026-12-07 rerun (stocks_40_cross_sectional.py cs4, "
            "rolling, MSFE). DNN row relabelled MLP as in the manuscript.",
        ],
        label=None,  # keep the label written by stocks_40_cross_sectional.py
        overleaf_label="tab:stock40_cs4_ratios_rolling_msfe",
    ),
    "rk": dict(
        filename="paper_tableA4_cs4_ratios_rolling_msfe_rk.tex",
        header=[
            "% Table A4 (realized-kernel robustness): stocks_40_cross_sectional.py cs4, "
            "rolling, MSFE, rk run. DNN row relabelled MLP as in the manuscript.",
        ],
        label="tab:stock40_cs4_ratios_rolling_msfe-rk",
        overleaf_label="tab:stock40_cs4_ratios_rolling_msfe-rk",
    ),
}


# --------------------------------------------------------------------------
# Reading the script's LaTeX output
# --------------------------------------------------------------------------
TABLE_RE = re.compile(r"\\begin\{table\}.*?\\end\{table\}", re.S)
LABEL_RE = re.compile(r"\\label\{([^}]*)\}")


def norm_label(label: str) -> str:
    return label.replace(r"\_", "_").strip()


def resolve_tables_dir(path: Path) -> Tuple[Path, Path]:
    """Return (tables_dir, results_root) for a results root, tables dir or master file."""
    path = path.expanduser()
    if path.is_file():
        tables_dir = path.parent
    elif (path / TABLES_SUBDIR).is_dir():
        tables_dir = path / TABLES_SUBDIR
    else:
        tables_dir = path
    root = tables_dir.parent if tables_dir.name == TABLES_SUBDIR else tables_dir
    return tables_dir, root


def load_tables(path: Path) -> Tuple[Dict[str, str], List[Path]]:
    """Map each table's (unescaped) label to its \\begin{table}...\\end{table} text."""
    tables_dir, _ = resolve_tables_dir(path)
    if path.is_file():
        sources = [path]
    elif (tables_dir / MASTER_NAME).is_file():
        sources = [tables_dir / MASTER_NAME]
    else:
        sources = sorted({p for g in PER_TABLE_GLOBS for p in tables_dir.glob(g)})
    if not sources:
        raise SystemExit(
            f"[ERROR] No {MASTER_NAME} or table_cs*.tex files found in {tables_dir}.\n"
            "        Run stocks_40_cross_sectional.py for this results root first."
        )
    blocks: Dict[str, str] = {}
    for src in sources:
        text = src.read_text(encoding="utf-8")  # universal newlines (CRLF-safe)
        for m in TABLE_RE.finditer(text):
            block = m.group(0)
            lab = LABEL_RE.search(block)
            if lab:
                blocks[norm_label(lab.group(1))] = block
    return blocks, sources


def get_block(blocks: Dict[str, str], label: str) -> str:
    if label not in blocks:
        raise SystemExit(f"[ERROR] Table '{label}' not found in the inputs.")
    return blocks[label]


def has_results(blocks: Dict[str, str], label: str) -> bool:
    """True if the table exists and has at least one numeric data cell.

    stocks_40_cross_sectional.py writes a table for every configured window
    even when no forecasts exist for it; such tables have only empty cells.
    """
    block = blocks.get(label)
    if block is None:
        return False
    for line in block.splitlines():
        if "&" in line and "$h=" not in line and re.search(r"\d+\.\d+", line.split("&", 1)[1]):
            return True
    return False


def split_row(line: str) -> List[str]:
    line = line.strip()
    if line.endswith(r"\\"):
        line = line[:-2]
    return [c.strip() for c in line.split("&")]


def horizon_columns(block: str, first_cells: int) -> Dict[str, int]:
    """Locate the h=1/5/22 columns from the header row."""
    for line in block.splitlines():
        if "$h=" in line:
            cells = split_row(line)
            cols = {}
            for i, c in enumerate(cells[first_cells:], start=first_cells):
                m = re.fullmatch(r"\$h=(\d+)\$", c)
                if m:
                    cols[m.group(1)] = i
            missing = [h for h in HORIZONS if h not in cols]
            if missing:
                raise SystemExit(f"[ERROR] Horizons {missing} missing from a table header.")
            return cols
    raise SystemExit("[ERROR] Could not find the horizon header row.")


def parse_cs6(block: str) -> Dict[str, Dict[str, str]]:
    """Statistic label -> {horizon: cell text}."""
    cols = horizon_columns(block, 1)
    out: Dict[str, Dict[str, str]] = {}
    for line in block.splitlines():
        if "&" not in line or "$h=" in line:
            continue
        cells = split_row(line)
        out[cells[0]] = {h: cells[i] for h, i in cols.items()}
    return out


def parse_cs5_best_ml(block: str) -> Dict[str, Dict[str, str]]:
    """Benchmark ('HAR' or 'Best econ.') -> {horizon: BEST_ML cell text}."""
    cols = horizon_columns(block, 2)
    out: Dict[str, Dict[str, str]] = {}
    for line in block.splitlines():
        if "&" not in line or "$h=" in line:
            continue
        cells = split_row(line)
        if cells[1] in (r"BEST\_ML", "BEST_ML"):
            out[cells[0]] = {h: cells[i] for h, i in cols.items()}
    for bench in ("HAR", "Best econ."):
        if bench not in out:
            raise SystemExit(f"[ERROR] BEST_ML row relative to {bench} not found in a cs5 table.")
    return out


def pair(a: str, b: str) -> str:
    return f"{a} / {b}"


# --------------------------------------------------------------------------
# Building the tables
# --------------------------------------------------------------------------
def build_compact(blocks: Dict[str, str], measure: str, windows: Sequence[str],
                  overleaf: bool) -> str:
    spec = COMPACT_SPEC[measure]
    win_list = [(w, name) for w, name in WINDOWS if w in windows]
    cs6 = {(w, m): parse_cs6(get_block(blocks, CS6_LABEL.format(window=w, metric=m.lower())))
           for w, _ in win_list for m in METRICS}
    cs5 = {(w, m): parse_cs5_best_ml(get_block(blocks, CS5_LABEL.format(window=w, metric=m.lower())))
           for w, _ in win_list for m in METRICS}

    def stat(name: str):
        def f(w, m, h):
            try:
                return cs6[(w, m)][name][h]
            except KeyError:
                raise SystemExit(f"[ERROR] '{name}' missing from cs6 {w} {m}.")
        return f

    panels = [
        ("Panel A: Win share, MSHAR / ARFIMA",
         lambda w, m, h: pair(stat("MSHAR win share")(w, m, h), stat("ARFIMA win share")(w, m, h))),
        ("Panel B: MCS inclusion share, MSHAR / ARFIMA",
         lambda w, m, h: pair(stat("MSHAR MCS inclusion share")(w, m, h),
                              stat("ARFIMA MCS inclusion share")(w, m, h))),
        ("Panel C: Median rank, MSHAR / ARFIMA",
         lambda w, m, h: pair(stat("MSHAR median rank")(w, m, h), stat("ARFIMA median rank")(w, m, h))),
        ("Panel D: DM summary, BEST ML relative to HAR",
         lambda w, m, h: cs5[(w, m)]["HAR"][h]),
        ("Panel E: DM summary, BEST ML relative to best econometric benchmark",
         lambda w, m, h: cs5[(w, m)]["Best econ."][h]),
    ]

    label = spec["overleaf_label"] if overleaf else spec["label"]
    h_header = " & ".join(f"$h={h}$" for h in HORIZONS)
    L: List[str] = list(spec["header"]) + [
        r"\begin{table}[!htbp]",
        r"\centering",
        spec["size"],
        rf"\caption{{{spec['caption']}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        rf"Window & Loss & {h_header} \\",
    ]
    for title, cell in panels:
        L.append(r"\midrule")
        L.append(rf"\multicolumn{{5}}{{l}}{{\textit{{{title}}}}} \\")
        for k, (w, wname) in enumerate(win_list):
            if k > 0:
                L.append(r"\cmidrule(lr){1-5}")
            for j, m in enumerate(METRICS):
                first = rf"\multirow{{{len(METRICS)}}}{{*}}{{{wname}}}" if j == 0 else ""
                vals = " & ".join(cell(w, m, h) for h in HORIZONS)
                L.append(f"{first} & {m} & {vals} \\\\")
    L += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{0.15cm}",
        r"\begin{minipage}{0.98\textwidth}\footnotesize \textit{Notes:} "
        + spec["notes"] + r"\end{minipage}",
        r"\end{table}",
    ]
    return "\n".join(L) + "\n"


def ratio_filename(measure: str, window: str, metric: str) -> str:
    """File name of a loss-ratio table; rolling/MSFE keeps the Table 11 / A4 name."""
    if window == "rolling" and metric == "MSFE":
        return RATIO_SPEC[measure]["filename"]
    if measure == "rk":
        return f"paper_tableA4_cs4_ratios_{window}_{metric.lower()}_rk.tex"
    return f"paper_table11_cs4_ratios_{window}_{metric.lower()}.tex"


def build_ratio(blocks: Dict[str, str], measure: str, overleaf: bool,
                window: str = "rolling", metric: str = "MSFE") -> str:
    """cs4 loss-ratio table for one window and loss, with DNN relabelled MLP.

    Rolling/MSFE is manuscript Table 11 (rv5) or Table A4 (rk). The other
    window/loss combinations are companion tables in the same layout.
    """
    spec = RATIO_SPEC[measure]
    main_table = window == "rolling" and metric == "MSFE"
    block = get_block(blocks, CS4_LABEL.format(window=window, metric=metric.lower()))
    if main_table:
        header = list(spec["header"])
        new_label = spec["overleaf_label"] if overleaf else spec["label"]
    else:
        which = "Table A4" if measure == "rk" else "Table 11"
        header = [f"% Companion to {which} ({measure} run): stocks_40_cross_sectional.py cs4, "
                  f"{window}, {metric}. DNN row relabelled MLP as in the manuscript."]
        base = f"tab:stock40_cs4_ratios_{window}_{metric.lower()}"
        new_label = base + "-rk" if measure == "rk" else None
    out: List[str] = []
    for line in block.splitlines():
        cells = line.split("&", 1)
        if len(cells) == 2 and cells[0].strip() in MODEL_RENAME:
            line = MODEL_RENAME[cells[0].strip()] + " &" + cells[1]
        if line.startswith(r"\label{") and new_label:
            line = rf"\label{{{new_label}}}"
        out.append(line)
    return "\n".join(header + out) + "\n"


def detect_measure(root: Path) -> str:
    name = root.name.lower()
    return "rk" if name.endswith(("-rk", "_rk")) or "-rk-" in name else "rv5"


def main(argv: Sequence[str] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_root", type=Path,
                    help="Results root (e.g. ...\\Results-X or ...\\Results-X-rk), its "
                         "_stock40_cross_sectional_tables folder, or the master tex file.")
    ap.add_argument("--measure", choices=["rv5", "rk"], default=None,
                    help="rv5 -> Tables 10 and 11; rk -> Tables A3 and A4. "
                         "Default: rk if the results-root name ends in -rk, else rv5.")
    ap.add_argument("--out", type=Path, default=None,
                    help="Output folder (default: the _stock40_cross_sectional_tables folder).")
    ap.add_argument("--windows", default=None,
                    help="Comma-separated windows for the compact table "
                         "(default: expanding,rolling for rv5; rolling for rk, as in the manuscript).")
    ap.add_argument("--overleaf-labels", action="store_true",
                    help="Use the labels of the reorganized Overleaf project.")
    args = ap.parse_args(argv)

    tables_dir, root = resolve_tables_dir(args.results_root)
    measure = args.measure or detect_measure(root)
    if args.windows:
        windows = [w.strip().lower() for w in args.windows.split(",") if w.strip()]
        bad = [w for w in windows if w not in dict(WINDOWS)]
        if bad:
            raise SystemExit(f"[ERROR] Unknown window(s): {bad}")
    else:
        windows = ["expanding", "rolling"] if measure == "rv5" else ["rolling"]
    out_dir = args.out or tables_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    blocks, sources = load_tables(args.results_root)
    print(f"[INFO] Measure: {measure}")
    for s in sources:
        print(f"[INFO] Input: {s}")

    outputs: List[Tuple[str, str]] = []

    # Compact table (Table 10 / A3): only windows whose cs5 and cs6 tables exist.
    have = [w for w in windows
            if all(has_results(blocks, CS6_LABEL.format(window=w, metric=m.lower()))
                   and has_results(blocks, CS5_LABEL.format(window=w, metric=m.lower()))
                   for m in METRICS)]
    for w in windows:
        if w not in have:
            print(f"[INFO] No complete cs5/cs6 results for the {w} window; "
                  "left out of the compact table.")
    if have:
        outputs.append((COMPACT_SPEC[measure]["filename"],
                        build_compact(blocks, measure, have, args.overleaf_labels)))
    else:
        print("[WARN] Compact table not built: no window has complete cs5/cs6 results.")

    # Loss-ratio tables (Table 11 / A4 and companions): every window and loss
    # for which the cs4 table exists.
    for w, _ in WINDOWS:
        for m in METRICS:
            if not has_results(blocks, CS4_LABEL.format(window=w, metric=m.lower())):
                print(f"[INFO] No cs4 results for {w} / {m}; table skipped.")
                continue
            outputs.append((ratio_filename(measure, w, m),
                            build_ratio(blocks, measure, args.overleaf_labels, w, m)))

    for name, text in outputs:
        path = out_dir / name
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        print(f"[INFO] Wrote {path}")


if __name__ == "__main__":
    main()
