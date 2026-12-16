@echo off
rem ======================================================================
rem  Replication run, 40-stock results (README.md, Section 6).
rem
rem    run_replication.bat              all steps; model runs are skipped
rem                                     when their forecasts are complete
rem    run_replication.bat 3            one step only (1, 2, 3, 4 or 5)
rem    run_replication.bat all force    rerun the models even if forecasts
rem    run_replication.bat 2 force      exist (old ones are renamed to
rem                                     Results-X..._backup_<time>, not deleted)
rem
rem  Step 1  Table 1, Table C2, Figure 1 (+ Appendix J if TAQ files exist)
rem  Step 2  model forecasts, rv5   -> results\forecasts\Results-X
rem  Step 3  Sec 5.3, Tables 10, 11, H1-H36, I1-I18 (from Results-X)
rem  Step 4  model forecasts, rk    -> results\forecasts\Results-X-rk
rem  Step 5  Tables A3, A4 (from Results-X-rk)
rem
rem  Completeness is checked by scripts\check_forecasts.py. Partial forecasts
rem  stop the run with a list of what is missing. The run never edits a
rem  script: Step 4 stops with instructions while the scripts are set for rv5.
rem  Every stop prints "STOPPED in Step N (exit code X)".
rem ======================================================================
setlocal EnableExtensions
set "STEP=%~1"
if "%STEP%"=="" set "STEP=all"
set "FORCE=0"
if /i "%~2"=="force" set "FORCE=1"
if /i "%~1"=="force" set "STEP=all"
if /i "%~1"=="force" set "FORCE=1"

if "%VOL_RR_REPLICATION_ROOT%"=="" set "VOL_RR_REPLICATION_ROOT=%~dp0."
for %%I in ("%VOL_RR_REPLICATION_ROOT%") do set "VOL_RR_REPLICATION_ROOT=%%~fI"
set "RV5_DIR=%VOL_RR_REPLICATION_ROOT%\results\forecasts\Results-X"
set "RK_DIR=%VOL_RR_REPLICATION_ROOT%\results\forecasts\Results-X-rk"
set "MODELS=HAR THAR STHAR MSHAR ARFIMA XGBOOST MLP LSTM LSTM_ATTN GRU"
set "RC=0"
set "WHERE=start-up"
if not exist "%VOL_RR_REPLICATION_ROOT%\scripts\" goto :noscripts
cd /d "%VOL_RR_REPLICATION_ROOT%\scripts"
if not exist "%VOL_RR_REPLICATION_ROOT%\results" mkdir "%VOL_RR_REPLICATION_ROOT%\results"
echo Replication root: %VOL_RR_REPLICATION_ROOT%   step: %STEP%   force: %FORCE%

if /i "%STEP%"=="all" goto :all
if "%STEP%"=="1" goto :one1
if "%STEP%"=="2" goto :one2
if "%STEP%"=="3" goto :one3
if "%STEP%"=="4" goto :one4
if "%STEP%"=="5" goto :one5
echo Unknown step "%STEP%". Use all, 1, 2, 3, 4 or 5, optionally followed by force.
set "RC=3"
goto :end

:one1
set "WHERE=Step 1"
call :step1
goto :finish
:one2
set "WHERE=Step 2"
call :models rv5
goto :finish
:one3
set "WHERE=Step 3"
call :tables rv5
goto :finish
:one4
set "WHERE=Step 4"
call :models rk
goto :finish
:one5
set "WHERE=Step 5"
call :tables rk
goto :finish

:all
set "WHERE=Step 1"
call :step1
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" goto :stopped
set "WHERE=Step 2"
call :models rv5
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" goto :stopped
set "WHERE=Step 3"
call :tables rv5
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" goto :stopped
set "WHERE=Step 4"
call :models rk
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" goto :stopped
set "WHERE=Step 5"
call :tables rk
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" goto :stopped
echo.
echo All steps finished. README.md, Section 7, lists where each table and figure is.
goto :end

:finish
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" goto :stopped
echo.
echo %WHERE% finished.
goto :end

:stopped
echo.
echo ======================================================================
echo STOPPED in %WHERE% (exit code %RC%). See the messages above.
echo ======================================================================
goto :end

:noscripts
echo Cannot find %VOL_RR_REPLICATION_ROOT%\scripts
set "RC=3"
goto :end

rem ---------------------------------------------------------------------
rem  call :py "description" script.py [args]  - run Python, report a failure
:py
set "PYDESC=%~1"
shift
python %1 %2 %3 %4 %5 %6
set "PYRC=%ERRORLEVEL%"
if not "%PYRC%"=="0" echo [exit code %PYRC%] %PYDESC%
exit /b %PYRC%

rem ---------------------------------------------------------------------
:step1
echo.
echo ===== Step 1: Table 1, Table C2, Figure 1 =====
python -m pip freeze > "%VOL_RR_REPLICATION_ROOT%\results\environment_pip_freeze.txt" 2>nul
call :py "Table 1 / Table C2 script failed" compute_referee_summary_stats_rv_harx_tables.py
if errorlevel 1 exit /b 1
set "FIG1_INCLUDE_SP500=no"
call :py "Figure 1 script failed" stocks_rv_plots_revised_shaded_acf_all40.py
if errorlevel 1 exit /b 1
if not exist "%VOL_RR_REPLICATION_ROOT%\data\stocks\TAQ_Data\AAPL_RV.csv" goto :step1_noj
echo TAQ files found: building Appendix J (optional).
call :py "Appendix J script failed (optional, the run continues)" volare_taq_rv_comparison.py
echo Step 1 finished.
exit /b 0
:step1_noj
echo No TAQ files: Appendix J skipped, it is optional.
echo Step 1 finished.
exit /b 0

rem ---------------------------------------------------------------------
rem  call :models rv5   or   call :models rk
:models
set "M=%~1"
set "MSTEP=2"
set "VOL_RR_FORECAST_DIR="
if "%M%"=="rk" set "MSTEP=4"
if "%M%"=="rk" set "VOL_RR_FORECAST_DIR=%RK_DIR%"
echo.
echo ===== Step %MSTEP%: model forecasts, %M% =====
if "%FORCE%"=="1" goto :models_run
python check_forecasts.py %M%
set "CK=%ERRORLEVEL%"
if "%CK%"=="0" goto :models_skip
if "%CK%"=="2" goto :models_run
if "%CK%"=="1" goto :models_partial
echo The forecast check failed (exit code %CK%), see the message above.
exit /b 3
:models_skip
echo Forecasts for %M% are complete: Step %MSTEP% skipped, the existing forecasts are used.
exit /b 0
:models_partial
echo.
echo The %M% forecasts are only partly there. Fill the gaps as listed above,
echo or rerun all models for %M% with:  run_replication.bat %MSTEP% force
exit /b 1
:models_run
python check_forecasts.py %M% --settings
if not errorlevel 1 goto :models_settings_ok
echo.
echo Set the lines listed above in each model script, then run:  run_replication.bat %MSTEP%
if "%M%"=="rk" echo Afterwards set them back to target rv5 and both windows.
exit /b 4
:models_settings_ok
if not "%FORCE%"=="1" goto :models_loop
python check_forecasts.py %M% --backup
if errorlevel 1 exit /b 3
:models_loop
for %%S in (%MODELS%) do (
    call :py "%%S.py failed" %%S.py
    if errorlevel 1 exit /b 1
)
python check_forecasts.py %M%
if errorlevel 1 echo The %M% model runs finished but the forecasts are still incomplete, see above.
if errorlevel 1 exit /b 1
exit /b 0

rem ---------------------------------------------------------------------
rem  call :tables rv5   or   call :tables rk
:tables
set "M=%~1"
set "TSTEP=3"
set "TDIR=%RV5_DIR%"
set "VOL_RR_FORECAST_DIR="
if "%M%"=="rk" set "TSTEP=5"
if "%M%"=="rk" set "TDIR=%RK_DIR%"
if "%M%"=="rk" set "VOL_RR_FORECAST_DIR=%RK_DIR%"
echo.
echo ===== Step %TSTEP%: tables from the %M% forecasts =====
python check_forecasts.py %M%
if errorlevel 1 echo The %M% forecasts are not complete, so the tables would be wrong. See above.
if errorlevel 1 exit /b 1
call :py "stocks_40_cross_sectional.py failed" stocks_40_cross_sectional.py
if errorlevel 1 exit /b 1
call :py "build_stock40_paper_tables_all.py failed" build_stock40_paper_tables_all.py "%TDIR%"
if errorlevel 1 exit /b 1
echo Step %TSTEP% finished.
exit /b 0

:end
endlocal & exit /b %RC%
