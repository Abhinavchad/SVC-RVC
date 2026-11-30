@echo off
rem Tonight's queue (about 2.5 h): CSD download in a second window, then
rem 1) singerA 1-min fine-tune to 120 epochs (outputs e40/e80/e120)  2) ground-truth test incl. 1-min  3) new singer CSD 10 min, 40 epochs
cd /d "%~dp0"
start "CSD download" /min "%~dp0run_py.bat" scripts\download_csd.py
call "%~dp0run_py.bat" scripts\five_min_experiment.py --minutes 1 --epochs 120 --eval-epochs 40,80,120
call "%~dp0run_py.bat" scripts\reconstruction_test.py
call "%~dp0run_py.bat" scripts\csd_experiment.py --minutes 10 --epochs 40
echo.
echo ALL DONE. Results: outputs\exp_1min, outputs\exp_recon, outputs\exp_csd
pause
