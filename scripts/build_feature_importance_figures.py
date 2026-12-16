# -*- coding: utf-8 -*-
"""
Appendix D figures: feature-importance bars and predictor-inclusion /
feature-rank heatmaps, rebuilt from the MASTER_DIAGNOSTICS_REPORT output.

Inputs (all in --report_dir, e.g. MASTER_DIAGNOSTICS_REPORT_standard_screened):
    combined_feature_importance_summary_long.csv   -> importance bars
    combined_feature_rank_long.csv                 -> rank heatmap
    combined_feature_inclusion_frequency_long.csv  -> inclusion heatmap
The per-window matrix CSVs in <window>/<freq>/ are used only as a check.

Outputs (in --out_dir/<window>/<freq>/), each as PNG (300 dpi) and PDF
(vector, embedded TrueType fonts):
    feature_importance_bar_<Model>_<window>_<freq>_h<h>.{png,pdf}
    feature_inclusion_frequency_heatmap_<window>_<freq>.{png,pdf}
    feature_rank_heatmap_<window>_<freq>.{png,pdf}
plus the matrices actually plotted and matrix_check_<window>_<freq>.csv.

The script only reads and plots the archived numbers; nothing is re-estimated.

Rules reproduced from the archived figures:
    - columns: models in --models order, horizons 1, 5, 22 within model,
      white vertical lines between models;
    - rank heatmap rows: mean rank across columns (NaN skipped), ascending,
      ties alphabetical; colormap viridis reversed (yellow = rank 1);
    - inclusion heatmap: never-selected = 0 %; rows by mean inclusion %
      descending, ties alphabetical;
      viridis, 0-100;
    - bars: importance_mean, largest at the top.

Run, e.g.:
    python build_feature_importance_figures.py --report_dir <...>/MASTER_DIAGNOSTICS_REPORT_standard_screened --out_dir <...>/appendix_D_figures
Designed to run in Spyder too (edit SPYDER_DEFAULTS below).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

FIG_DPI = 300
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

SPYDER_DEFAULTS = {
    "report_dir": r"P:\qra\Rehim\Vol_RR\Results-X\MASTER_DIAGNOSTICS_REPORT_standard_screened",
    "out_dir": r"P:\qra\Rehim\Vol_RR\Results-X\MASTER_DIAGNOSTICS_REPORT_standard_screened\appendix_D_figures",
}

DEFAULT_MODELS = ["DNN", "LSTM", "LSTM-A", "GRU-A", "XGBoost"]
DEFAULT_HORIZONS = [1, 5, 22]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def save_png_and_pdf(out_fp: Path) -> List[Path]:
    out_fp = Path(out_fp)
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    png = out_fp.with_suffix(".png")
    pdf = out_fp.with_suffix(".pdf")
    plt.savefig(png, dpi=FIG_DPI, bbox_inches="tight", pad_inches=0.05)
    plt.savefig(pdf, bbox_inches="tight", pad_inches=0.05)
    plt.close()
    return [png, pdf]


def parse_rename(items: List[str]) -> Dict[str, str]:
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        if k and v:
            out[k.strip()] = v.strip()
    return out


def column_labels(models: List[str], horizons: List[int], rename: Dict[str, str]) -> List[str]:
    return [f"{rename.get(m, m)}\nh={h}" for m in models for h in horizons]


def build_matrix(long_df: pd.DataFrame, value_col: str, window: str, freq: str,
                 models: List[str], horizons: List[int]) -> pd.DataFrame:
    d = long_df[(long_df["window_type"] == window) & (long_df["retrain_freq"] == freq)]
    cols = pd.MultiIndex.from_product([models, horizons], names=["Model", "Horizon"])
    piv = d.pivot_table(index="feature", columns=["model_label", "horizon_value"],
                        values=value_col, aggfunc="first")
    piv.columns = piv.columns.set_names(["Model", "Horizon"])
    return piv.reindex(columns=cols)


def order_rows(mat: pd.DataFrame, ascending: bool) -> pd.DataFrame:
    key = pd.DataFrame({"m": mat.mean(axis=1, skipna=True), "f": mat.index})
    key = key.sort_values(["m", "f"], ascending=[ascending, True])
    return mat.loc[key["f"]]


def read_archived_matrix(fp: Path) -> pd.DataFrame | None:
    if not fp.exists():
        return None
    m = pd.read_csv(fp, header=[0, 1], index_col=0)
    m = m[m.index != "feature"].astype(float)
    m.columns = pd.MultiIndex.from_tuples(
        [(a, int(str(b).replace("h=", ""))) for a, b in m.columns], names=["Model", "Horizon"])
    return m


def check_against_archive(mat: pd.DataFrame, arch: pd.DataFrame | None, name: str) -> dict:
    if arch is None:
        return {"matrix": name, "archived_file_found": False}
    a = arch.reindex(index=mat.index, columns=mat.columns)
    diff = (mat - a).abs()
    both_nan = mat.isna() & a.isna()
    return {
        "matrix": name,
        "archived_file_found": True,
        "same_features": set(mat.index) == set(arch.index),
        "same_row_order": list(mat.index) == list(arch.index),
        "max_abs_diff": float(np.nanmax(diff.values)) if np.isfinite(diff.values).any() else 0.0,
        "nan_pattern_equal": bool(((mat.isna() == a.isna()) | both_nan).all().all()),
    }


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------

def plot_heatmap(mat: pd.DataFrame, labels: List[str], n_h: int, cmap, vmin, vmax,
                 cbar_label: str, title: str | None, out_fp: Path) -> List[Path]:
    nrow, ncol = mat.shape
    fig, ax = plt.subplots(figsize=(15.5, max(4.0, 0.52 * nrow + 1.6)))
    data = np.ma.masked_invalid(mat.values.astype(float))
    cm = matplotlib.colormaps[cmap].with_extremes(bad="white")
    im = ax.imshow(data, aspect="auto", cmap=cm, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_yticks(range(nrow))
    ax.set_yticklabels(mat.index)
    ax.set_xticks(range(ncol))
    ax.set_xticklabels(labels, fontsize=9.5)
    for k in range(n_h, ncol, n_h):
        ax.axvline(k - 0.5, color="white", linewidth=1.5)
    cb = fig.colorbar(im, ax=ax)
    cb.set_label(cbar_label)
    if title:
        ax.set_title(title)
    return save_png_and_pdf(out_fp)


def plot_bar(d: pd.DataFrame, xlabel: str, title: str | None, out_fp: Path) -> List[Path]:
    d = d.sort_values("importance_mean", ascending=True)
    n = len(d)
    fig, ax = plt.subplots(figsize=(8.5, max(3.0, 0.42 * n + 0.9)))
    ax.barh(d["feature"], d["importance_mean"], color="#1f77b4")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Feature")
    ax.set_xlim(left=0)
    if title:
        ax.set_title(title)
    return save_png_and_pdf(out_fp)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Appendix D feature-importance figures")
    p.add_argument("--report_dir", type=str, default=None)
    p.add_argument("--out_dir", type=str, default=None)
    p.add_argument("--windows", nargs="+", default=["rolling", "expanding"])
    p.add_argument("--retrain_freq", type=str, default="yearly")
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--horizons", nargs="+", type=int, default=DEFAULT_HORIZONS)
    p.add_argument("--rename", nargs="*", default=[],
                   help="display/file renames, e.g. DNN=MLP (default: none, as in the archive)")
    p.add_argument("--titles", type=int, default=0, choices=[0, 1],
                   help="1 = draw titles; 0 (default) = no titles, as in the paper")
    if len(sys.argv) <= 1 and (("SPYDER_ARGS" in os.environ) or ("ipykernel" in sys.modules)):
        a = p.parse_args([])
        for k, v in SPYDER_DEFAULTS.items():
            setattr(a, k, v)
        return a
    a = p.parse_args()
    if not a.report_dir:
        raise ValueError("--report_dir is required")
    if not a.out_dir:
        a.out_dir = str(Path(a.report_dir) / "appendix_D_figures")
    return a


def main() -> None:
    a = parse_args()
    rd, od = Path(a.report_dir), Path(a.out_dir)
    rename = parse_rename(a.rename)
    models, hz, freq = list(a.models), list(a.horizons), a.retrain_freq

    imp = pd.read_csv(rd / "combined_feature_importance_summary_long.csv")
    rank = pd.read_csv(rd / "combined_feature_rank_long.csv")
    inc = pd.read_csv(rd / "combined_feature_inclusion_frequency_long.csv")

    written, checks = [], []
    for w in a.windows:
        wdir = od / w / freq
        wdir.mkdir(parents=True, exist_ok=True)
        labels = column_labels(models, hz, rename)
        W = w.capitalize()

        # rank heatmap
        rm = order_rows(build_matrix(rank, "rank", w, freq, models, hz), ascending=True)
        if rm.notna().any().any():
            rm.to_csv(wdir / f"plotted_feature_rank_matrix_{w}_{freq}.csv")
            checks.append({"window": w, **check_against_archive(
                rm, read_archived_matrix(rd / w / freq / f"feature_rank_heatmap_matrix_{w}_{freq}.csv"), "rank")})
            written += plot_heatmap(
                rm, labels, len(hz), "viridis_r", 1, np.nanmax(rm.values),
                "Rank (1 = most important)",
                f"Feature-rank heatmap | {W} | {freq.capitalize()}" if a.titles else None,
                wdir / f"feature_rank_heatmap_{w}_{freq}")

        # inclusion heatmap
        # a predictor never selected for a model/horizon has no row in the long file:
        # it is 0 % included (the archived matrix stores 0 as well)
        im = build_matrix(inc, "freq_pct", w, freq, models, hz).fillna(0.0)
        im = order_rows(im, ascending=False)
        if im.notna().any().any():
            im.to_csv(wdir / f"plotted_feature_inclusion_frequency_matrix_{w}_{freq}.csv")
            checks.append({"window": w, **check_against_archive(
                im, read_archived_matrix(rd / w / freq / f"feature_inclusion_frequency_matrix_{w}_{freq}.csv"), "inclusion")})
            written += plot_heatmap(
                im, labels, len(hz), "viridis", 0, 100, "Inclusion frequency (%)",
                f"Predictor-inclusion frequency | {W} | {freq.capitalize()}" if a.titles else None,
                wdir / f"feature_inclusion_frequency_heatmap_{w}_{freq}")

        # importance bars
        for m in models:
            for h in hz:
                d = imp[(imp["window_type"] == w) & (imp["retrain_freq"] == freq)
                        & (imp["model_label"] == m) & (imp["horizon_value"] == h)]
                if d.empty:
                    print(f"[skip] no importance rows for {m} {w} {freq} h{h}")
                    continue
                meth = str(d["chosen_method"].iloc[0]) if "chosen_method" in d else ""
                mm = rename.get(m, m)
                written += plot_bar(
                    d, "Mean importance",
                    f"{mm} | {W} | {freq.capitalize()} | h={h} | {meth}" if a.titles else None,
                    wdir / f"feature_importance_bar_{mm}_{w}_{freq}_h{h}")

    pd.DataFrame(checks).to_csv(od / "matrix_check.csv", index=False)
    pd.DataFrame({"file": [str(p) for p in written]}).to_csv(od / "figure_index.csv", index=False)
    print(pd.DataFrame(checks).to_string(index=False))
    print(f"\nWrote {len(written)} files ({len(written)//2} figures x PNG+PDF) under {od}")


if __name__ == "__main__":
    main()
