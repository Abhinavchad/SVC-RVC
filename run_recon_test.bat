@echo off
rem Ground-truth reconstruction test on held-out real singerA clips (~20 min, no training).
cd /d "%~dp0"
call "%~dp0run_py.bat" scripts\reconstruction_test.py %*
echo.
echo Results: outputs\exp_recon\summary.json
pause
