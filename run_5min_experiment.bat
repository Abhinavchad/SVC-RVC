@echo off
rem 5-min singing fine-tune (40 epochs) + conversion + scoring. About 1 hour. Close other GPU apps first.
cd /d "%~dp0"
call "%~dp0run_py.bat" scripts\five_min_experiment.py %*
echo.
echo Results: outputs\exp_5min\summary.json and results.csv
pause
