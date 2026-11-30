@echo off
rem 10-min vs 30-min training experiment (PC). Takes about 2 hours on the RTX 3050 Laptop.
rem Do not run other GPU work (training, web UI conversions) at the same time.
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" -m pip install --quiet webrtcvad-wheels
"%~dp0.venv\Scripts\python.exe" -m pip install --quiet --no-deps resemblyzer
call "%~dp0run_py.bat" scripts\data_size_experiment.py %*
echo.
echo Results: outputs\exp_data_size\summary.json and results.csv ; training times: RVC\logs\singerA10\timing.json
pause
