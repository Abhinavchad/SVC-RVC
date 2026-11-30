@echo off
rem 2.5-min singing fine-tune to 120 epochs, outputs at e40/e80/e120 + scoring. About 1 hour.
cd /d "%~dp0"
call "%~dp0run_py.bat" scripts\five_min_experiment.py --minutes 2.5 --epochs 120 --eval-epochs 40,80,120 %*
echo.
echo Results: outputs\exp_2p5min\summary.json and results.csv
pause
