@echo off
rem Convert everything in test_inputs_richa with Richa e40 (index 0).
cd /d "%~dp0"
call "%~dp0run_py.bat" scripts\convert_folder.py --model richa_e40_s1120.pth --index-rate 0 --src test_inputs_richa --dst outputs\exp_richa\custom_e40_idx0
echo.
echo Outputs: outputs\exp_richa\custom_e40_idx0
pause
