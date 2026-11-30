@echo off
rem Conversion-strength test: index rate / protect sweep + untrained base control (PC, about 15-20 min, no training).
cd /d "%~dp0"
call "%~dp0run_py.bat" scripts\conversion_strength_test.py %*
echo.
echo Results: outputs\exp_strength\summary.json and results.csv
pause
