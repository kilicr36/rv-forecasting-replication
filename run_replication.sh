#!/usr/bin/env bash
# Replication run, 40-stock results (README.md, Section 6). Same logic as run_replication.bat.
#
#   ./run_replication.sh             all steps; model runs are skipped when their
#                                    forecasts are complete
#   ./run_replication.sh 3           one step only (1, 2, 3, 4 or 5)
#   ./run_replication.sh all force   rerun the models even if forecasts exist
#   ./run_replication.sh 2 force     (old ones are renamed to ..._backup_<time>, not deleted)
#
# Step 1 Table 1, Table C2, Figure 1 (+ Appendix J if TAQ files exist)
# Step 2 model forecasts, rv5 -> results/forecasts/Results-X
# Step 3 Sec 5.3, Tables 10, 11, H1-H36, I1-I18 (from Results-X)
# Step 4 model forecasts, rk  -> results/forecasts/Results-X-rk
# Step 5 Tables A3, A4 (from Results-X-rk)
# Completeness is checked by scripts/check_forecasts.py. Partial forecasts stop the run.
# The run never edits a script: Step 4 stops with instructions while the scripts are set for rv5.
set -uo pipefail
STEP="${1:-all}"; FORCE=0
[ "${2:-}" = "force" ] && FORCE=1
[ "$STEP" = "force" ] && { STEP=all; FORCE=1; }
ROOT="${VOL_RR_REPLICATION_ROOT:-$(cd "$(dirname "$0")" && pwd)}"
export VOL_RR_REPLICATION_ROOT="$ROOT"
RV5_DIR="$ROOT/results/forecasts/Results-X"
RK_DIR="$ROOT/results/forecasts/Results-X-rk"
MODELS="HAR THAR STHAR MSHAR ARFIMA XGBOOST MLP LSTM LSTM_ATTN GRU"
PY="${PYTHON:-python}"
cd "$ROOT/scripts" || { echo "Cannot find $ROOT/scripts"; exit 3; }
mkdir -p "$ROOT/results"
echo "Replication root: $ROOT   step: $STEP   force: $FORCE"

step1() {
  echo; echo "===== Step 1: Table 1, Table C2, Figure 1 ====="
  "$PY" -m pip freeze > "$ROOT/results/environment_pip_freeze.txt" 2>/dev/null
  "$PY" compute_referee_summary_stats_rv_harx_tables.py || return 1
  FIG1_INCLUDE_SP500=no "$PY" stocks_rv_plots_revised_shaded_acf_all40.py || return 1
  if [ -f "$ROOT/data/stocks/TAQ_Data/AAPL_RV.csv" ]; then
    echo "TAQ files found: building Appendix J (optional)."
    "$PY" volare_taq_rv_comparison.py || echo "[exit code $?] Appendix J script failed (optional, the run continues)"
  else
    echo "No TAQ files: Appendix J skipped, it is optional."
  fi
}

set_measure() {  # $1 = rv5|rk
  if [ "$1" = "rk" ]; then export VOL_RR_FORECAST_DIR="$RK_DIR"; else unset VOL_RR_FORECAST_DIR; fi
}

models() {  # $1 = rv5|rk
  local m="$1" ms=2 rc; [ "$m" = "rk" ] && ms=4
  set_measure "$m"
  echo; echo "===== Step $ms: model forecasts, $m ====="
  if [ "$FORCE" != "1" ]; then
    "$PY" check_forecasts.py "$m"; rc=$?
    case $rc in
      0) echo "Forecasts for $m are complete: Step $ms skipped, the existing forecasts are used."; return 0 ;;
      1) echo; echo "The $m forecasts are only partly there. Fill the gaps as listed above,"
         echo "or rerun all models for $m with:  ./run_replication.sh $ms force"; return 1 ;;
      2) ;;
      *) echo "STOPPED: the forecast check failed, see the message above."; return 3 ;;
    esac
  fi
  if ! "$PY" check_forecasts.py "$m" --settings; then
    echo; echo "Set the lines listed above in each model script,"
    echo "then run:  ./run_replication.sh $ms"
    [ "$m" = "rk" ] && echo "Afterwards set them back to target rv5 and both windows."
    return 4
  fi
  if [ "$FORCE" = "1" ]; then "$PY" check_forecasts.py "$m" --backup || return 3; fi
  for s in $MODELS; do
    echo "--- $s.py, $m ---"
    "$PY" "$s.py" || { echo "STOPPED: $s.py failed."; return 1; }
  done
  "$PY" check_forecasts.py "$m" || { echo "STOPPED: the $m model runs finished but the forecasts are still incomplete, see above."; return 1; }
}

tables() {  # $1 = rv5|rk
  local m="$1" ts=3 dir="$RV5_DIR"; [ "$m" = "rk" ] && { ts=5; dir="$RK_DIR"; }
  set_measure "$m"
  echo; echo "===== Step $ts: tables from the $m forecasts ====="
  "$PY" check_forecasts.py "$m" || { echo "STOPPED: the $m forecasts are not complete, so the tables would be wrong. See above."; return 1; }
  "$PY" stocks_40_cross_sectional.py || return 1
  "$PY" build_stock40_paper_tables_all.py "$dir" || return 1
}

run_step() {  # $1 = step number, then the function and its argument
  local n="$1"; shift
  "$@"; local rc=$?
  if [ $rc -ne 0 ]; then
    echo; echo "======================================================================"
    echo "STOPPED in Step $n (exit code $rc). See the messages above."
    echo "======================================================================"
    exit $rc
  fi
  echo "Step $n finished."
}

case "$STEP" in
  all) run_step 1 step1; run_step 2 models rv5; run_step 3 tables rv5; run_step 4 models rk; run_step 5 tables rk
       echo; echo "All steps finished. README.md, Section 7, lists where each table and figure is." ;;
  1) run_step 1 step1 ;;
  2) run_step 2 models rv5 ;;
  3) run_step 3 tables rv5 ;;
  4) run_step 4 models rk ;;
  5) run_step 5 tables rk ;;
  *) echo "Unknown step '$STEP'. Use all, 1, 2, 3, 4 or 5, optionally followed by force."; exit 3 ;;
esac
exit 0
